# SPDX-License-Identifier: Apache-2.0
"""Unit tests for sm_75 QSA Tensor Core dispatch gating, SMEM clamping, and CUDA parity.

CPU dispatch tests depend only on the stdlib and run without torch or triton installed.
Optional CUDA accuracy and CUDA-graph tests skip cleanly on CPU-only hosts or when the
optional ``_ext`` module has not been compiled yet.
"""

from __future__ import annotations

import importlib.util
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

_DISPATCH_PATH = (
    Path(__file__).resolve().parents[1] / "python" / "freetoken" / "kernel" / "cuda" / "qsa_sm75_tc" / "dispatch.py"
)
_SPEC = importlib.util.spec_from_file_location("freetoken_qsa_sm75_tc_dispatch", _DISPATCH_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_DISPATCH = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_DISPATCH)

HEAD_DIM = _DISPATCH.HEAD_DIM
QSA_SM75_TC_ENV = _DISPATCH.QSA_SM75_TC_ENV
V5_PACKED_BYTES = _DISPATCH.V5_PACKED_BYTES
clamp_block_n_for_sm75 = _DISPATCH.clamp_block_n_for_sm75
cuda_device_capability = _DISPATCH.cuda_device_capability
qsa_sm75_tc_mode = _DISPATCH.qsa_sm75_tc_mode
reset_sm75_tc_cache = _DISPATCH.reset_sm75_tc_cache
should_use_qsa_sm75_tc = _DISPATCH.should_use_qsa_sm75_tc
warn_once = _DISPATCH.warn_once


class _FakeTensor:
    """Minimal duck-typed tensor that traps host-sync calls (.item() / .cpu())."""

    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: str = "torch.float16",
        *,
        is_cuda: bool = True,
        device: str = "cuda:0",
        strides: tuple[int, ...] | None = None,
        ptr: int = 0x1000,
    ) -> None:
        self.shape = shape
        self.ndim = len(shape)
        self.dtype = dtype
        self.is_cuda = is_cuda
        self.device = device
        self._ptr = ptr
        if strides is None:
            computed = [1] * len(shape)
            for idx in range(len(shape) - 2, -1, -1):
                computed[idx] = computed[idx + 1] * shape[idx + 1]
            self._strides = tuple(computed)
        else:
            self._strides = strides

    def stride(self, dim: int) -> int:
        return self._strides[dim]

    def data_ptr(self) -> int:
        return self._ptr

    def item(self):
        raise AssertionError("hot-path dispatch must not call .item() (breaks CUDA graphs)")

    def cpu(self):
        raise AssertionError("hot-path dispatch must not call .cpu() (breaks CUDA graphs)")


def _make_fp16_inputs(tq: int = 128, hq: int = 16, hkv: int = 2, num_pages: int = 16, page_size: int = 64, max_sel: int = 8):
    q_blocks = (tq + 63) // 64
    return {
        "q": _FakeTensor((tq, hq, HEAD_DIM), "torch.float16"),
        "k_pages": _FakeTensor((num_pages, page_size, hkv, HEAD_DIM), "torch.float16"),
        "v_pages": _FakeTensor((num_pages, page_size, hkv, HEAD_DIM), "torch.float16"),
        "block_indices": _FakeTensor((q_blocks, hkv, max_sel), "torch.int32"),
        "block_counts": _FakeTensor((q_blocks, hkv), "torch.int32"),
    }


def _make_k8v5_inputs(
    tq: int = 128,
    hq: int = 16,
    hkv: int = 2,
    num_pages: int = 16,
    page_size: int = 64,
    max_sel: int = 8,
    with_zeros: bool = False,
):
    q_blocks = (tq + 63) // 64
    return {
        "q": _FakeTensor((tq, hq, HEAD_DIM), "torch.float16"),
        "k_pages": _FakeTensor((num_pages, page_size, hkv, HEAD_DIM), "torch.int8"),
        "v_pages": _FakeTensor((num_pages, page_size, hkv, V5_PACKED_BYTES), "torch.uint8"),
        "k_scales": _FakeTensor((num_pages, page_size, hkv), "torch.float32"),
        "v_scales": _FakeTensor((num_pages, page_size, hkv), "torch.float32"),
        "v_zeros": _FakeTensor((num_pages, page_size, hkv), "torch.float32") if with_zeros else None,
        "block_indices": _FakeTensor((q_blocks, hkv, max_sel), "torch.int32"),
        "block_counts": _FakeTensor((q_blocks, hkv), "torch.int32"),
    }


@pytest.fixture(autouse=True)
def _reset_cache():
    reset_sm75_tc_cache()
    yield
    reset_sm75_tc_cache()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("auto", "auto"),
        ("AUTO", "auto"),
        ("", "auto"),
        ("0", "0"),
        ("false", "0"),
        ("off", "0"),
        ("no", "0"),
        ("1", "1"),
        ("true", "1"),
        ("on", "1"),
        ("yes", "1"),
        ("  1  ", "1"),
    ],
)
def test_env_mode_parsing(raw: str, expected: str, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(QSA_SM75_TC_ENV, raw)
    assert qsa_sm75_tc_mode() == expected


def test_invalid_env_defaults_to_auto_and_warns_once(caplog: pytest.LogCaptureFixture):
    with caplog.at_level(logging.WARNING):
        assert qsa_sm75_tc_mode("bogus") == "auto"
        assert qsa_sm75_tc_mode("bogus") == "auto"
    assert len([r for r in caplog.records if QSA_SM75_TC_ENV in r.message]) == 1


@pytest.mark.parametrize(
    ("env_val", "cap", "ext_avail", "expected"),
    [
        ("auto", (7, 5), True, True),
        ("1", (7, 5), True, True),
        ("0", (7, 5), True, False),
        ("auto", (7, 5), False, False),
        ("1", (7, 5), False, False),
        ("auto", (8, 0), True, False),
        ("1", (8, 0), True, False),
        ("auto", (9, 0), True, False),
        ("auto", (12, 0), True, False),
        ("auto", (0, 0), True, False),
    ],
)
def test_env_and_capability_gating(env_val: str, cap: tuple[int, int], ext_avail: bool, expected: bool):
    inputs = _make_fp16_inputs()
    use_tc, reason = should_use_qsa_sm75_tc(
        **inputs,
        kv_format="none",
        env_value=env_val,
        capability=cap,
        ext_available=ext_avail,
    )
    assert use_tc is expected
    assert isinstance(reason, str) and reason


def test_rocm_always_disabled():
    fake_rocm = SimpleNamespace(
        version=SimpleNamespace(hip="6.2.0"),
        cuda=SimpleNamespace(is_available=lambda: True, get_device_capability=lambda _d=None: (7, 5)),
    )
    assert cuda_device_capability("cuda:0", torch_mod=fake_rocm) == (0, 0)
    use_tc, reason = should_use_qsa_sm75_tc(
        **_make_fp16_inputs(),
        env_value="1",
        ext_available=True,
        torch_mod=fake_rocm,
    )
    assert not use_tc
    assert "ROCm" in reason


def test_k8v5_symmetric_and_asymmetric_eligible():
    for with_zeros in (False, True):
        use_tc, reason = should_use_qsa_sm75_tc(
            **_make_k8v5_inputs(with_zeros=with_zeros),
            kv_format="k8v5",
            env_value="auto",
            capability=(7, 5),
            ext_available=True,
        )
        assert use_tc is True
        assert reason == "sm75_tc_k8v5"


def test_token_level_caller_stays_on_triton():
    q = _FakeTensor((128, 16, HEAD_DIM), "torch.float16")
    use_tc, reason = should_use_qsa_sm75_tc(
        q,
        kv_format="none",
        block_indices=None,
        block_counts=None,
        env_value="1",
        capability=(7, 5),
        ext_available=True,
    )
    assert not use_tc
    assert "logical_indices" in reason


@pytest.mark.parametrize("kv_format", ["fp8_per_token_head", "int8_per_token_head", "nvfp4"])
def test_unsupported_kv_formats_fallback(kv_format: str):
    use_tc, reason = should_use_qsa_sm75_tc(
        **_make_fp16_inputs(),
        kv_format=SimpleNamespace(name=kv_format),
        env_value="auto",
        capability=(7, 5),
        ext_available=True,
    )
    assert not use_tc
    assert "unsupported kv_format" in reason


def test_unsupported_shapes_dtypes_and_alignment_fallback():
    base = _make_fp16_inputs()

    bad_cases = [
        ("head_dim_128", {**base, "q": _FakeTensor((128, 16, 128), "torch.float16")}),
        ("q_bf16", {**base, "q": _FakeTensor((128, 16, HEAD_DIM), "torch.bfloat16")}),
        ("q_cpu", {**base, "q": _FakeTensor((128, 16, HEAD_DIM), "torch.float16", is_cuda=False)}),
        ("q_unaligned_ptr", {**base, "q": _FakeTensor((128, 16, HEAD_DIM), "torch.float16", ptr=0x1002)}),
        ("q_unaligned_stride", {**base, "q": _FakeTensor((128, 16, HEAD_DIM), "torch.float16", strides=(4097, 256, 1))}),
        ("bad_page_size", _make_fp16_inputs(page_size=24)),
        ("bad_gqa", _make_fp16_inputs(hq=15, hkv=2)),
        ("cross_device", {**base, "k_pages": _FakeTensor((16, 64, 2, HEAD_DIM), "torch.float16", device="cuda:1")}),
        ("bad_bi_dtype", {**base, "block_indices": _FakeTensor((2, 2, 8), "torch.int64")}),
        ("bad_bc_shape", {**base, "block_counts": _FakeTensor((2, 1), "torch.int32")}),
        ("k_bf16", {**base, "k_pages": _FakeTensor((16, 64, 2, HEAD_DIM), "torch.bfloat16")}),
        ("v_shape_mismatch", {**base, "v_pages": _FakeTensor((16, 64, 2, 128), "torch.float16")}),
    ]
    for name, kwargs in bad_cases:
        use_tc, reason = should_use_qsa_sm75_tc(
            **kwargs,
            kv_format="none",
            env_value="1",
            capability=(7, 5),
            ext_available=True,
        )
        assert not use_tc, f"{name} should have fallen back, got True ({reason})"

    k8v5 = _make_k8v5_inputs(with_zeros=True)
    bad_k8v5_cases = [
        ("missing_k_scales", {**k8v5, "k_scales": None}),
        ("wrong_v_width", {**k8v5, "v_pages": _FakeTensor((16, 64, 2, HEAD_DIM), "torch.uint8")}),
        ("wrong_vz_dtype", {**k8v5, "v_zeros": _FakeTensor((16, 64, 2), "torch.float16")}),
    ]
    for name, kwargs in bad_k8v5_cases:
        use_tc, reason = should_use_qsa_sm75_tc(
            **kwargs,
            kv_format="k8v5",
            env_value="1",
            capability=(7, 5),
            ext_available=True,
        )
        assert not use_tc, f"{name} should have fallen back, got True ({reason})"


def test_clamp_block_n_for_sm75():
    assert clamp_block_n_for_sm75(64, head_dim=256, elem_bytes=2, num_stages=2, smem_budget=65536) == 16
    assert clamp_block_n_for_sm75(64, head_dim=256, elem_bytes=2, num_stages=1, smem_budget=65536) == 32
    assert clamp_block_n_for_sm75(64, head_dim=128, elem_bytes=2, num_stages=2, smem_budget=65536) == 32
    assert clamp_block_n_for_sm75(16, head_dim=256, elem_bytes=2, num_stages=2, smem_budget=65536) == 16
    assert clamp_block_n_for_sm75(64, head_dim=256, elem_bytes=2, num_stages=2, smem_budget=228 * 1024) == 64


def test_warn_once_deduplicates(caplog: pytest.LogCaptureFixture):
    with caplog.at_level(logging.WARNING):
        warn_once("k1", "first warning")
        warn_once("k1", "second warning suppressed")
        warn_once("k2", "distinct warning")
    messages = [r.message for r in caplog.records]
    assert messages == ["first warning", "distinct warning"]


def test_cuda_sm75_tc_accuracy_and_graph(monkeypatch: pytest.MonkeyPatch):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device unavailable")
    if torch.cuda.get_device_capability() != (7, 5):
        pytest.skip(f"sm_75 device required, got {torch.cuda.get_device_capability()}")

    from freetoken.kernel.cuda.qsa_sm75_tc import (
        is_qsa_sm75_tc_available,
        pack_k8v5,
        qsa_block_sparse_paged_attention_sm75,
    )

    if not is_qsa_sm75_tc_available():
        pytest.skip("qsa_sm75_tc _ext is not built")

    torch.manual_seed(0)
    tq, hq, hkv, num_pages, page_size, max_sel = 128, 16, 2, 32, 64, 8
    q = torch.randn(tq, hq, HEAD_DIM, device="cuda", dtype=torch.float16) * 0.5
    k = torch.randn(num_pages, page_size, hkv, HEAD_DIM, device="cuda", dtype=torch.float16) * 0.5
    v = torch.randn(num_pages, page_size, hkv, HEAD_DIM, device="cuda", dtype=torch.float16) * 0.5
    q_blocks = (tq + 63) // 64
    bi = torch.randint(0, num_pages, (q_blocks, hkv, max_sel), device="cuda", dtype=torch.int32)
    bc = torch.full((q_blocks, hkv), max_sel, device="cuda", dtype=torch.int32)

    monkeypatch.setenv(QSA_SM75_TC_ENV, "1")
    out_tc = qsa_block_sparse_paged_attention_sm75(q, k, v, bi, bc, causal=True, kv_format="none")
    monkeypatch.setenv(QSA_SM75_TC_ENV, "0")
    ref = qsa_block_sparse_paged_attention_sm75(q, k, v, bi, bc, causal=True, kv_format="none")
    assert out_tc.shape == (tq, hq, HEAD_DIM) and out_tc.dtype == torch.float16
    torch.testing.assert_close(out_tc, ref, atol=2e-3, rtol=2e-3)

    for asymmetric in (False, True):
        k_i8, k_sc, v_q5, v_sc, v_z = pack_k8v5(k, v, asymmetric=asymmetric)
        monkeypatch.setenv(QSA_SM75_TC_ENV, "1")
        out_k8 = qsa_block_sparse_paged_attention_sm75(
            q, k_i8, v_q5, bi, bc, causal=True, kv_format="k8v5", k_scales=k_sc, v_scales=v_sc, v_zeros=v_z
        )
        monkeypatch.setenv(QSA_SM75_TC_ENV, "0")
        ref_k8 = qsa_block_sparse_paged_attention_sm75(
            q, k_i8, v_q5, bi, bc, causal=True, kv_format="k8v5", k_scales=k_sc, v_scales=v_sc, v_zeros=v_z
        )
        torch.testing.assert_close(out_k8, ref_k8, atol=2e-3, rtol=2e-3)

    monkeypatch.setenv(QSA_SM75_TC_ENV, "1")
    _ = qsa_block_sparse_paged_attention_sm75(q, k, v, bi, bc, causal=True, kv_format="none")
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_graph = qsa_block_sparse_paged_attention_sm75(q, k, v, bi, bc, causal=True, kv_format="none")
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out_graph, ref, atol=2e-3, rtol=2e-3)
