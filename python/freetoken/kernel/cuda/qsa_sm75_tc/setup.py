# SPDX-License-Identifier: Apache-2.0
"""Build script for the optional Turing (sm_75) QSA Tensor Core extension."""

from __future__ import annotations

import os
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

# Default to Turing (sm_75); override with TORCH_CUDA_ARCH_LIST="7.5;8.6" if desired.
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "7.5")

ROOT = Path(__file__).resolve().parent

setup(
    name="freetoken_qsa_sm75_tc",
    version="0.1.0",
    description="Turing (sm_75) Tensor Core head_dim=256 sparse-paged QSA prefill kernel",
    license="Apache-2.0",
    packages=[],
    ext_modules=[
        CUDAExtension(
            name="_ext",
            sources=["binding.cpp", "qsa_sm75_tc.cu"],
            include_dirs=[str(ROOT)],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++17"],
                "nvcc": [
                    "-O3",
                    "-std=c++17",
                    "-Xptxas=-v",
                ],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
    python_requires=">=3.10",
)
