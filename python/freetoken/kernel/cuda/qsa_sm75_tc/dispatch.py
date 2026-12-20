# SPDX-License-Identifier: Apache-2.0
"""Env-gated, capability-gated dispatch helpers for the sm_75 QSA Tensor Core backend.

This module depends only on the Python standard library so dispatch and SMEM-clamp
logic can be unit-tested on CPU-only hosts without torch or triton installed.
"""

from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

QSA_SM75_TC_ENV = "FREETOKEN_QSA_SM75_TC"
HEAD_DIM = 256
Q_BLOCK_SIZE = 64
PAGE_ALIGN = 16
V5_PACKED_BYTES = (HEAD_DIM * 5) // 8  # 160 bytes per packed int5 head row

_FALSE_VALUES = frozenset({"0", "false", "off", "no"})
_TRUE_VALUES = frozenset({"1", "true", "on", "yes"})
_AUTO_VALUES = frozenset({"", "auto"})

_ext_available: bool | None = None
_warned_keys: set[str] = set()


def reset_sm75_tc_cache() -> None:
    """Clear cached extension probe and one-time warning state (intended for tests)."""
    global _ext_available
    _ext_available = None
    _warned_keys.clear()


def warn_once(key: str, message: str) -> None:
    """Emit a warning once per process for a given key to avoid hot-path log spam."""
    if key not in _warned_keys:
        _warned_keys.add(key)
        logger.warning(message)


def qsa_sm75_tc_mode(env_value: str | None = None) -> str:
    """Resolve ``FREETOKEN_QSA_SM75_TC`` to ``'auto'``, ``'0'``, or ``'1'``."""
    raw = os.getenv(QSA_SM75_TC_ENV, "auto") if env_value is None else env_value
    norm = raw.strip().lower()
    if norm in _AUTO_VALUES:
        return "auto"
    if norm in _FALSE_VALUES:
        return "0"
    if norm in _TRUE_VALUES:
        return "1"
    warn_once(
        f"invalid_env:{norm}",
        f"Invalid {QSA_SM75_TC_ENV}={raw!r}; expected auto, 0, or 1. Defaulting to 'auto'.",
    )
    return "auto"


def cuda_device_capability(device: Any = None, *, torch_mod: Any = None) -> tuple[int, int]:
    """Return ``(major, minor)`` for ``device`` without host-device sync, or ``(0, 0)``."""
    if torch_mod is None:
        try:
            import torch as torch_mod
        except ImportError:
            return (0, 0)
    if getattr(getattr(torch_mod, "version", None), "hip", None) is not None:
        return (0, 0)
    cuda = getattr(torch_mod, "cuda", None)
    if cuda is None or not cuda.is_available():
        return (0, 0)
    try:
        major, minor = cuda.get_device_capability(device)
    except (RuntimeError, AttributeError, ValueError, TypeError, AssertionError):
        return (0, 0)
    return (int(major), int(minor))


def is_qsa_sm75_tc_available() -> bool:
    """Return True if the compiled ``_ext`` module beside this package is importable."""
    global _ext_available
    if _ext_available is not None:
        return _ext_available
    try:
        from . import _ext  # noqa: F401
    except ImportError:
        _ext_available = False
    else:
        _ext_available = True
    return _ext_available


def clamp_block_n_for_sm75(
    block_n: int,
    head_dim: int,
    elem_bytes: int,
    num_stages: int,
    smem_budget: int,
) -> int:
    """Halve ``block_n`` down to ``tl.dot``'s 16-row minimum so staged K+V tiles fit sm_75 SMEM."""
    budget = smem_budget or 64 * 1024
    stages = max(1, num_stages)
    while block_n > 16 and 2 * stages * block_n * head_dim * elem_bytes + 2048 > budget:
        block_n //= 2
    return block_n


def _kv_format_name(kv_format: Any) -> str:
    return kv_format.name if hasattr(kv_format, "name") else str(kv_format)


def _dtype_matches(dtype: Any, name: str, torch_mod: Any) -> bool:
    if torch_mod is not None and hasattr(torch_mod, name):
        return dtype == getattr(torch_mod, name)
    return str(dtype) == f"torch.{name}"


def _tensor_aligned(tensor: Any, alignment: int) -> bool:
    ptr = tensor.data_ptr()
    return (ptr & (alignment - 1)) == 0


def _strides_aligned(tensor: Any, dims: tuple[int, ...], alignment: int) -> bool:
    return all((tensor.stride(d) % alignment) == 0 for d in dims)


def should_use_qsa_sm75_tc(
    q: Any,
    *,
    kv_format: Any = "none",
    page_size: int | None = None,
    k_pages: Any = None,
    v_pages: Any = None,
    k_scales: Any = None,
    v_scales: Any = None,
    v_zeros: Any = None,
    block_indices: Any = None,
    block_counts: Any = None,
    device: Any = None,
    env_value: str | None = None,
    capability: tuple[int, int] | None = None,
    ext_available: bool | None = None,
    torch_mod: Any = None,
) -> tuple[bool, str]:
    """Decide whether to dispatch to the sm_75 Tensor Core kernel without host syncs.

    Returns ``(use_tc, reason)``. Non-sm_75 GPUs (sm_80+, ROCm, CPU) always return False
    so existing Triton paths stay untouched.
    """
    mode = qsa_sm75_tc_mode(env_value)
    if mode == "0":
        return False, f"disabled by {QSA_SM75_TC_ENV}=0"

    if torch_mod is None and capability is None:
        try:
            import torch as torch_mod
        except ImportError:
            torch_mod = None

    if torch_mod is not None and getattr(getattr(torch_mod, "version", None), "hip", None) is not None:
        return False, "ROCm backend is not supported by sm_75 CUDA kernel"

    dev = device if device is not None else getattr(q, "device", None)
    cap = capability if capability is not None else cuda_device_capability(dev, torch_mod=torch_mod)
    if cap != (7, 5):
        return False, f"device capability {cap} is not sm_75 (7, 5)"

    avail = ext_available if ext_available is not None else is_qsa_sm75_tc_available()
    if not avail:
        return False, "qsa_sm75_tc CUDA extension is not built"

    fmt = _kv_format_name(kv_format)
    if fmt not in ("none", "k8v5"):
        return False, f"unsupported kv_format {fmt!r} (supported: 'none', 'k8v5')"

    if block_indices is None or block_counts is None:
        return False, "requires block-level block_indices and block_counts (token-level logical_indices uses Triton)"

    if not getattr(q, "is_cuda", False):
        return False, "q must be a CUDA tensor"
    if q.ndim != 3 or q.shape[2] != HEAD_DIM:
        return False, f"expected q shape [Tq, Hq, {HEAD_DIM}], got {tuple(q.shape)}"
    if not _dtype_matches(q.dtype, "float16", torch_mod):
        return False, f"expected q dtype float16, got {q.dtype}"
    if q.stride(2) != 1 or not _strides_aligned(q, (0, 1), 8) or not _tensor_aligned(q, 16):
        return False, "q layout must have stride(2)==1, 8-elem aligned strides, and 16B aligned pointer"

    tq, hq, _ = q.shape
    q_blocks = (tq + Q_BLOCK_SIZE - 1) // Q_BLOCK_SIZE

    if k_pages is None:
        if page_size is not None and (page_size <= 0 or (page_size % PAGE_ALIGN) != 0):
            return False, f"page_size must be a positive multiple of {PAGE_ALIGN}, got {page_size}"
        if not getattr(block_indices, "is_cuda", False) or not getattr(block_counts, "is_cuda", False):
            return False, "block_indices and block_counts must be CUDA tensors"
        if block_indices.ndim != 3 or block_counts.ndim != 2:
            return False, "invalid block_indices/block_counts rank"
        if not _dtype_matches(block_indices.dtype, "int32", torch_mod) or not _dtype_matches(
            block_counts.dtype, "int32", torch_mod
        ):
            return False, "block_indices and block_counts must be int32"
        if block_indices.shape[0] != q_blocks or block_counts.shape != (q_blocks, block_indices.shape[1]):
            return False, "block_indices/block_counts shape mismatch"
        if block_indices.shape[1] <= 0 or hq <= 0 or (hq % block_indices.shape[1]) != 0:
            return False, "Hq must be a positive multiple of Hkv"
        if block_indices.shape[2] < 0:
            return False, "max_selected must be non-negative"
        return True, f"sm75_tc_{fmt}"

    if not getattr(k_pages, "is_cuda", False) or k_pages.ndim != 4:
        return False, "k_pages must be a 4D CUDA tensor"
    if k_pages.device != q.device:
        return False, "k_pages device does not match q device"
    num_pages, ps, hkv, k_dim = k_pages.shape
    resolved_ps = ps if page_size is None else page_size
    if resolved_ps != ps or ps <= 0 or (ps % PAGE_ALIGN) != 0:
        return False, f"page_size must be a positive multiple of {PAGE_ALIGN}, got {ps}"
    if hkv <= 0 or hq <= 0 or (hq % hkv) != 0:
        return False, f"Hq ({hq}) must be divisible by Hkv ({hkv})"
    if k_dim != HEAD_DIM:
        return False, f"expected k_pages head_dim {HEAD_DIM}, got {k_dim}"
    if v_pages is None or not getattr(v_pages, "is_cuda", False) or v_pages.ndim != 4:
        return False, "v_pages must be a 4D CUDA tensor"
    if v_pages.device != q.device:
        return False, "v_pages device does not match q device"

    if fmt == "none":
        if not _dtype_matches(k_pages.dtype, "float16", torch_mod) or not _dtype_matches(
            v_pages.dtype, "float16", torch_mod
        ):
            return False, "fp16 sm_75 path requires float16 k_pages and v_pages"
        if v_pages.shape != k_pages.shape:
            return False, "v_pages shape must match k_pages shape"
        if (
            k_pages.stride(3) != 1
            or v_pages.stride(3) != 1
            or not _strides_aligned(k_pages, (0, 1, 2), 8)
            or not _strides_aligned(v_pages, (0, 1, 2), 8)
            or not _tensor_aligned(k_pages, 16)
            or not _tensor_aligned(v_pages, 16)
        ):
            return False, "k_pages/v_pages must be 16B aligned with stride(3)==1"
    else:
        if not _dtype_matches(k_pages.dtype, "int8", torch_mod):
            return False, "k8v5 sm_75 path requires int8 k_pages"
        if not _dtype_matches(v_pages.dtype, "uint8", torch_mod):
            return False, "k8v5 sm_75 path requires uint8 v_pages"
        if v_pages.shape != (num_pages, ps, hkv, V5_PACKED_BYTES):
            return False, f"k8v5 v_pages must have shape [P, S, Hkv, {V5_PACKED_BYTES}]"
        if (
            k_pages.stride(3) != 1
            or v_pages.stride(3) != 1
            or not _strides_aligned(k_pages, (0, 1, 2), 8)
            or not _strides_aligned(v_pages, (0, 1, 2), 4)
            or not _tensor_aligned(k_pages, 8)
            or not _tensor_aligned(v_pages, 4)
        ):
            return False, "k8v5 k_pages/v_pages alignment requirements violated"
        for name, tensor in (("k_scales", k_scales), ("v_scales", v_scales)):
            if tensor is None or not getattr(tensor, "is_cuda", False):
                return False, f"k8v5 sm_75 path requires CUDA {name}"
            if tensor.device != q.device:
                return False, f"{name} device does not match q device"
            if tuple(tensor.shape) != (num_pages, ps, hkv) or not _dtype_matches(
                tensor.dtype, "float32", torch_mod
            ):
                return False, f"{name} must be float32 [{num_pages}, {ps}, {hkv}]"
        if v_zeros is not None:
            if not getattr(v_zeros, "is_cuda", False) or v_zeros.device != q.device:
                return False, "v_zeros must be a CUDA tensor on q.device"
            if tuple(v_zeros.shape) != (num_pages, ps, hkv) or not _dtype_matches(
                v_zeros.dtype, "float32", torch_mod
            ):
                return False, f"v_zeros must be float32 [{num_pages}, {ps}, {hkv}]"

    if not getattr(block_indices, "is_cuda", False) or not getattr(block_counts, "is_cuda", False):
        return False, "block_indices and block_counts must be CUDA tensors"
    if block_indices.device != q.device or block_counts.device != q.device:
        return False, "block_indices/block_counts device does not match q device"
    if not _dtype_matches(block_indices.dtype, "int32", torch_mod) or not _dtype_matches(
        block_counts.dtype, "int32", torch_mod
    ):
        return False, "block_indices and block_counts must be int32"
    if block_indices.ndim != 3 or tuple(block_indices.shape[:2]) != (q_blocks, hkv) or block_indices.shape[2] < 0:
        return False, f"block_indices must have shape [{q_blocks}, {hkv}, max_selected]"
    if block_counts.ndim != 2 or tuple(block_counts.shape) != (q_blocks, hkv):
        return False, f"block_counts must have shape [{q_blocks}, {hkv}]"

    return True, f"sm75_tc_{fmt}"


__all__ = [
    "HEAD_DIM",
    "PAGE_ALIGN",
    "QSA_SM75_TC_ENV",
    "Q_BLOCK_SIZE",
    "V5_PACKED_BYTES",
    "clamp_block_n_for_sm75",
    "cuda_device_capability",
    "is_qsa_sm75_tc_available",
    "qsa_sm75_tc_mode",
    "reset_sm75_tc_cache",
    "should_use_qsa_sm75_tc",
    "warn_once",
]
