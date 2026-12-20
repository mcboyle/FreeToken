# Turing (`sm_75`) Tensor Core `head_dim=256` Sparse QSA Prefill Backend

Optional Apache-2.0 PyTorch CUDA extension delivering native Turing (`sm_75`)
Tensor Core (`mma.sync.aligned.m16n8k8` + `ldmatrix.sync.aligned.m8n8.x4(.trans)`)
sparse-paged QSA prefill attention for `head_dim=256` inside a `32,768 B`
per-CTA static shared-memory budget (2 CTAs/SM on Turing's 64 KiB SMEM).

## Why

On `sm_75`, Triton 3.6 lowers `tl.dot(fp16, fp16)` to scalar FP16 FMA ops with
0 Tensor Core `mma` instructions, and `qsa_sparse_paged_attention`'s default
`BLOCK_N=64, num_stages=2` tile overflows Turing's 64 KiB shared-memory limit.

This directory provides:
- `qsa_prefill_fp16_sm75` and `qsa_prefill_k8v5_sm75` CUDA kernels (0 `cp.async`,
  0 host-device syncs, CUDA-graph safe via `at::cuda::getCurrentCUDAStream()`).
- `qsa_block_sparse_paged_attention_sm75` env-gated (`FREETOKEN_QSA_SM75_TC`)
  and capability-gated (`sm_75` only) dispatcher with fail-safe fallback.
- `clamp_block_n_for_sm75` used by `freetoken.kernel.triton.qsa.attend` on
  `sm_75` so the Triton fallback stays within 64 KiB shared memory (`sm_80+`
  is untouched).

## Contract Note

These CUDA kernels consume **block-level** sparse page selection:
- `block_indices`: `[ceil(Tq/64), Hkv, max_selected]` int32 physical page IDs
- `block_counts`: `[ceil(Tq/64), Hkv]` int32 valid page counts

Upstream `qsa_sparse_paged_attention` consumes **token-level** per-row
`logical_indices [Tq, TOPK]`. Because those indexing schemes are not
interchangeable without changing attention semantics, `qsa_sparse_paged_attention`
continues to run the SMEM-clamped Triton kernel for token-level callers.

## Build

```bash
cd python/freetoken/kernel/cuda/qsa_sm75_tc
python3 setup.py build_ext --inplace
```

Defaults to `TORCH_CUDA_ARCH_LIST=7.5`. Set `FREETOKEN_QSA_SM75_TC=0` to disable
dispatch or `FREETOKEN_QSA_SM75_TC=1` to log a one-time warning when falling back.

## License

Apache-2.0.
