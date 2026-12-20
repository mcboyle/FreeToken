// SPDX-License-Identifier: Apache-2.0
// pybind11 bindings for qsa_sm75_tc CUDA extension.

#include <torch/extension.h>

#include "qsa_sm75_tc.cuh"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.doc() = "Turing (sm_75) Tensor Core head_dim=256 sparse-paged QSA prefill kernels";

    m.def(
        "qsa_prefill_fp16_sm75",
        &qsa_prefill_fp16_sm75,
        "Sparse-paged FP16 QSA prefill using sm_75 mma.sync.m16n8k8 (head_dim=256)",
        py::arg("q"),
        py::arg("k_pages"),
        py::arg("v_pages"),
        py::arg("block_indices"),
        py::arg("block_counts"),
        py::arg("scale"),
        py::arg("causal"),
        py::arg("q_offset") = py::none(),
        py::arg("fp16_acc_pv") = false);

    m.def(
        "qsa_prefill_k8v5_sm75",
        &qsa_prefill_k8v5_sm75,
        "Sparse-paged K8V5 (int8 K + packed 5-bit V) QSA prefill using sm_75 mma.sync.m16n8k8 (head_dim=256)",
        py::arg("q"),
        py::arg("k_int8_pages"),
        py::arg("k_scales"),
        py::arg("v_q5_pages"),
        py::arg("v_scales"),
        py::arg("v_zeros") = py::none(),
        py::arg("block_indices"),
        py::arg("block_counts"),
        py::arg("scale"),
        py::arg("causal"),
        py::arg("q_offset") = py::none(),
        py::arg("fp16_acc_pv") = false);
}
