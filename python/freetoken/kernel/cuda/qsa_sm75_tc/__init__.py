# SPDX-License-Identifier: Apache-2.0
"""Optional Turing (sm_75) Tensor Core head_dim=256 Sparse QSA Prefill backend.

Provides:
- ``qsa_prefill_fp16_sm75``: FP16 paged KV sparse prefill via inline-PTX m16n8k8 MMA.
- ``qsa_prefill_k8v5_sm75``: K8V5 (int8 K + packed 5-bit V) paged KV sparse prefill.
- ``qsa_block_sparse_paged_attention_sm75``: env-gated and capability-gated dispatcher
  that routes compatible sm_75 workloads to the CUDA extension and falls back safely.
- ``pack_int5`` / ``unpack_int5`` / ``pack_k8v5`` / ``unpack_k8v5``: wire-layout helpers
  matching the K8V5 bit-packing contract (8 x 5-bit fields per 5-byte LE group).

K8V5 Storage Contract:
- ``k_int8_pages``: ``[num_pages, page_size, Hkv, 256]`` int8
- ``k_scales``:     ``[num_pages, page_size, Hkv]`` float32 (``k = k_int8 * k_scale``)
- ``v_q5_pages``:   ``[num_pages, page_size, Hkv, 160]`` uint8 (5 bytes per 8 dims, LE)
- ``v_scales``:     ``[num_pages, page_size, Hkv]`` float32
- ``v_zeros``:      optional ``[num_pages, page_size, Hkv]`` float32
  * If ``v_zeros is None``: signed two's-complement 5-bit ``[-16, 15]`` decoded via
    ``(f ^ 16) - 16``, ``v = signed_v * v_scale``.
  * If ``v_zeros is not None``: unsigned 5-bit ``[0, 31]``, ``v = f * v_scale + v_zero``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from .dispatch import (
    HEAD_DIM,
    PAGE_ALIGN,
    Q_BLOCK_SIZE,
    QSA_SM75_TC_ENV,
    V5_PACKED_BYTES,
    clamp_block_n_for_sm75,
    cuda_device_capability,
    is_qsa_sm75_tc_available,
    qsa_sm75_tc_mode,
    reset_sm75_tc_cache,
    should_use_qsa_sm75_tc,
    warn_once,
)

if TYPE_CHECKING:
    import torch


def _load_ext():
    try:
        from . import _ext

        return _ext
    except ImportError as exc:
        raise ImportError(
            "freetoken.kernel.cuda.qsa_sm75_tc CUDA extension is not built yet. Build it with:\n"
            "  cd python/freetoken/kernel/cuda/qsa_sm75_tc && python3 setup.py build_ext --inplace"
        ) from exc


def qsa_prefill_fp16_sm75(
    q: torch.Tensor,
    k_pages: torch.Tensor,
    v_pages: torch.Tensor,
    block_indices: torch.Tensor,
    block_counts: torch.Tensor,
    scale: float | None = None,
    causal: bool = True,
    q_offset: int | None = None,
    fp16_acc_pv: bool = False,
) -> torch.Tensor:
    """Run FP16 sparse-paged QSA prefill using Turing sm_75 m16n8k8 Tensor Cores."""
    if scale is None:
        scale = HEAD_DIM**-0.5
    return _load_ext().qsa_prefill_fp16_sm75(
        q,
        k_pages,
        v_pages,
        block_indices,
        block_counts,
        float(scale),
        bool(causal),
        q_offset,
        bool(fp16_acc_pv),
    )


def qsa_prefill_k8v5_sm75(
    q: torch.Tensor,
    k_int8_pages: torch.Tensor,
    k_scales: torch.Tensor,
    v_q5_pages: torch.Tensor,
    v_scales: torch.Tensor,
    v_zeros: torch.Tensor | None,
    block_indices: torch.Tensor,
    block_counts: torch.Tensor,
    scale: float | None = None,
    causal: bool = True,
    q_offset: int | None = None,
    fp16_acc_pv: bool = False,
) -> torch.Tensor:
    """Run K8V5 (int8 K + packed 5-bit V) sparse-paged QSA prefill on Turing sm_75."""
    if scale is None:
        scale = HEAD_DIM**-0.5
    return _load_ext().qsa_prefill_k8v5_sm75(
        q,
        k_int8_pages,
        k_scales,
        v_q5_pages,
        v_scales,
        v_zeros,
        block_indices,
        block_counts,
        float(scale),
        bool(causal),
        q_offset,
        bool(fp16_acc_pv),
    )


def _block_sparse_fallback(
    q: torch.Tensor,
    k_pages: torch.Tensor,
    v_pages: torch.Tensor,
    block_indices: torch.Tensor,
    block_counts: torch.Tensor,
    *,
    scale: float,
    causal: bool,
    q_offset: int | None,
    kv_format: str,
    k_scales: torch.Tensor | None,
    v_scales: torch.Tensor | None,
    v_zeros: torch.Tensor | None,
) -> torch.Tensor:
    """Exact pure-PyTorch fallback for block-level sparse-paged QSA attention."""
    import torch

    tq, hq, hd = q.shape
    out = torch.zeros((tq, hq, hd), dtype=q.dtype, device=q.device)
    if tq == 0:
        return out

    if kv_format == "k8v5":
        if k_scales is None or v_scales is None:
            raise ValueError("k8v5 fallback requires k_scales and v_scales")
        kf, vf = unpack_k8v5(k_pages, k_scales, v_pages, v_scales, v_zeros)
    else:
        kf = k_pages.float()
        vf = v_pages.float()

    num_pages, page_size, hkv, _ = kf.shape
    grp = hq // hkv
    tkv = num_pages * page_size
    offs = (tkv - tq) if q_offset is None else q_offset
    max_selected = block_indices.shape[2]
    q_blocks = (tq + Q_BLOCK_SIZE - 1) // Q_BLOCK_SIZE
    qf = q.float()
    tok_offs = torch.arange(page_size, device=q.device, dtype=torch.int64)

    for qb in range(q_blocks):
        m0 = qb * Q_BLOCK_SIZE
        m1 = min(m0 + Q_BLOCK_SIZE, tq)
        q_pos = torch.arange(m0, m1, device=q.device, dtype=torch.int64) + offs
        for hk in range(hkv):
            cnt = max(0, min(int(block_counts[qb, hk].item()), max_selected))
            if cnt == 0:
                continue
            pids = block_indices[qb, hk, :cnt].to(torch.int64)
            valid_pids = pids[(pids >= 0) & (pids < num_pages)]
            if valid_pids.numel() == 0:
                continue
            k_sel = kf[valid_pids, :, hk, :].reshape(-1, hd)
            v_sel = vf[valid_pids, :, hk, :].reshape(-1, hd)
            key_pos = (valid_pids[:, None] * page_size + tok_offs[None, :]).reshape(-1)
            q_sl = qf[m0:m1, hk * grp : (hk + 1) * grp, :].permute(1, 0, 2)
            scores = torch.matmul(q_sl, k_sel.transpose(0, 1)) * scale
            if causal:
                mask = key_pos[None, :] > q_pos[:, None]
                scores = scores.masked_fill(mask.unsqueeze(0), -float("inf"))
            row_max = scores.amax(dim=-1, keepdim=True)
            has_valid = torch.isfinite(row_max)
            safe_max = torch.where(has_valid, row_max, torch.zeros_like(row_max))
            weights = torch.exp(scores - safe_max)
            weights = torch.where(has_valid, weights, torch.zeros_like(weights))
            denom = weights.sum(dim=-1, keepdim=True)
            probs = torch.where(denom > 0, weights / denom.clamp_min(1e-20), torch.zeros_like(weights))
            o_sl = torch.matmul(probs, v_sel).permute(1, 0, 2)
            out[m0:m1, hk * grp : (hk + 1) * grp, :] = o_sl.to(q.dtype)
    return out


def qsa_block_sparse_paged_attention_sm75(
    q: torch.Tensor,
    k_pages: torch.Tensor,
    v_pages: torch.Tensor,
    block_indices: torch.Tensor,
    block_counts: torch.Tensor,
    *,
    scale: float | None = None,
    causal: bool = True,
    q_offset: int | None = None,
    fp16_acc_pv: bool = False,
    kv_format: Any = "none",
    k_scales: torch.Tensor | None = None,
    v_scales: torch.Tensor | None = None,
    v_zeros: torch.Tensor | None = None,
    fallback: Callable[..., torch.Tensor] | None = None,
) -> torch.Tensor:
    """Dispatch block-level sparse-paged QSA prefill to sm_75 TC when eligible.

    Env knob ``FREETOKEN_QSA_SM75_TC``:
    - ``auto`` (default): use sm_75 TC only on compute capability (7, 5) with ``_ext`` built
      and supported inputs.
    - ``0``: always use ``fallback`` (or the exact pure-PyTorch fallback).
    - ``1``: prefer sm_75 TC; log a one-time warning and fall back if ineligible.
    """
    resolved_scale = float(q.shape[2] ** -0.5) if scale is None else float(scale)
    fmt = kv_format.name if hasattr(kv_format, "name") else str(kv_format)
    use_tc, reason = should_use_qsa_sm75_tc(
        q,
        kv_format=fmt,
        k_pages=k_pages,
        v_pages=v_pages,
        k_scales=k_scales,
        v_scales=v_scales,
        v_zeros=v_zeros,
        block_indices=block_indices,
        block_counts=block_counts,
    )
    if use_tc:
        if fmt == "k8v5":
            return qsa_prefill_k8v5_sm75(
                q,
                k_pages,
                k_scales,
                v_pages,
                v_scales,
                v_zeros,
                block_indices,
                block_counts,
                scale=resolved_scale,
                causal=causal,
                q_offset=q_offset,
                fp16_acc_pv=fp16_acc_pv,
            )
        return qsa_prefill_fp16_sm75(
            q,
            k_pages,
            v_pages,
            block_indices,
            block_counts,
            scale=resolved_scale,
            causal=causal,
            q_offset=q_offset,
            fp16_acc_pv=fp16_acc_pv,
        )

    if qsa_sm75_tc_mode() == "1":
        warn_once(
            f"fallback:{reason}",
            f"{QSA_SM75_TC_ENV}=1 requested sm_75 Tensor Core QSA kernel, falling back: {reason}",
        )
    if fallback is not None:
        return fallback(
            q,
            k_pages,
            v_pages,
            block_indices,
            block_counts,
            scale=resolved_scale,
            causal=causal,
            q_offset=q_offset,
            kv_format=fmt,
            k_scales=k_scales,
            v_scales=v_scales,
            v_zeros=v_zeros,
        )
    return _block_sparse_fallback(
        q,
        k_pages,
        v_pages,
        block_indices,
        block_counts,
        scale=resolved_scale,
        causal=causal,
        q_offset=q_offset,
        kv_format=fmt,
        k_scales=k_scales,
        v_scales=v_scales,
        v_zeros=v_zeros,
    )


def pack_int5(values: torch.Tensor) -> torch.Tensor:
    """Pack int5 (signed ``[-16, 15]``) or uint5 (``[0, 31]``) into 5-byte LE groups."""
    import torch

    if values.shape[-1] % 8 != 0:
        raise ValueError(f"Last dim must be divisible by 8, got {values.shape[-1]}")
    u = (values.to(torch.int64) & 0x1F).reshape(*values.shape[:-1], -1, 8)
    bit_shifts = torch.arange(8, dtype=torch.int64, device=values.device) * 5
    acc = (u << bit_shifts).sum(dim=-1, keepdim=True)
    byte_shifts = torch.arange(5, dtype=torch.int64, device=values.device) * 8
    packed = ((acc >> byte_shifts) & 0xFF).to(torch.uint8)
    return packed.reshape(*values.shape[:-1], -1).contiguous()


def unpack_int5(packed: torch.Tensor, signed: bool = True) -> torch.Tensor:
    """Unpack 5-byte LE groups back to int32 values (signed ``[-16, 15]`` or unsigned ``[0, 31]``)."""
    import torch

    if packed.dtype != torch.uint8:
        raise TypeError(f"packed must be uint8, got {packed.dtype}")
    if packed.shape[-1] % 5 != 0:
        raise ValueError(f"Last dim must be divisible by 5, got {packed.shape[-1]}")
    groups = packed.to(torch.int64).reshape(*packed.shape[:-1], -1, 5)
    byte_shifts = torch.arange(5, dtype=torch.int64, device=packed.device) * 8
    acc = (groups << byte_shifts).sum(dim=-1, keepdim=True)
    bit_shifts = torch.arange(8, dtype=torch.int64, device=packed.device) * 5
    fields = ((acc >> bit_shifts) & 0x1F).to(torch.int32)
    if signed:
        fields = (fields ^ 16) - 16
    return fields.reshape(*packed.shape[:-1], -1).contiguous()


def pack_k8v5(
    k_pages: torch.Tensor,
    v_pages: torch.Tensor,
    asymmetric: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Quantize and pack FP16/FP32 paged K/V into K8V5 layout."""
    import torch

    kf = k_pages.float()
    k_amax = kf.abs().amax(dim=-1, keepdim=True)
    k_scales = (k_amax / 127.0).clamp_min(1e-8).squeeze(-1).contiguous()
    k_int8 = torch.round(kf / k_scales.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8).contiguous()

    vf = v_pages.float()
    if asymmetric:
        v_min = vf.amin(dim=-1, keepdim=True)
        v_max = vf.amax(dim=-1, keepdim=True)
        v_scales = ((v_max - v_min) / 31.0).clamp_min(1e-8).squeeze(-1).contiguous()
        v_zeros: torch.Tensor | None = v_min.squeeze(-1).contiguous()
        v_u = torch.round((vf - v_min) / v_scales.unsqueeze(-1)).clamp(0.0, 31.0).to(torch.uint8)
        v_q5 = pack_int5(v_u)
    else:
        v_amax = vf.abs().amax(dim=-1, keepdim=True)
        v_scales = (v_amax / 15.0).clamp_min(1e-8).squeeze(-1).contiguous()
        v_q = torch.round(vf / v_scales.unsqueeze(-1)).clamp(-15.0, 15.0).to(torch.int8)
        v_q5 = pack_int5(v_q)
        v_zeros = None

    return k_int8, k_scales, v_q5, v_scales, v_zeros


def unpack_k8v5(
    k_int8_pages: torch.Tensor,
    k_scales: torch.Tensor,
    v_q5_pages: torch.Tensor,
    v_scales: torch.Tensor,
    v_zeros: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize K8V5 paged buffers to FP32 ``(k_fp32, v_fp32)`` for reference checks."""
    k_fp32 = k_int8_pages.float() * k_scales.float().unsqueeze(-1)
    if v_zeros is None:
        v_vals = unpack_int5(v_q5_pages, signed=True).float()
        v_fp32 = v_vals * v_scales.float().unsqueeze(-1)
    else:
        v_vals = unpack_int5(v_q5_pages, signed=False).float()
        v_fp32 = v_vals * v_scales.float().unsqueeze(-1) + v_zeros.float().unsqueeze(-1)
    return k_fp32, v_fp32


__all__ = [
    "HEAD_DIM",
    "PAGE_ALIGN",
    "QSA_SM75_TC_ENV",
    "Q_BLOCK_SIZE",
    "V5_PACKED_BYTES",
    "clamp_block_n_for_sm75",
    "cuda_device_capability",
    "is_qsa_sm75_tc_available",
    "pack_int5",
    "pack_k8v5",
    "qsa_block_sparse_paged_attention_sm75",
    "qsa_prefill_fp16_sm75",
    "qsa_prefill_k8v5_sm75",
    "qsa_sm75_tc_mode",
    "reset_sm75_tc_cache",
    "should_use_qsa_sm75_tc",
    "unpack_int5",
    "unpack_k8v5",
    "warn_once",
]
