# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Regression coverage for the CPU int4 QZero benchmark runner (#10170).

The benchmark must not call the raw ATen int4pack op with BF16 activations and
FP32 affine metadata. It should use TorchAtenLinear's dtype-aware dispatch and
identify the resulting compute dtype in the report.
"""

from __future__ import annotations

import sys

import pytest
import torch

from gptqmodel.nn_modules.qlinear.torch_cpu_avx512 import TorchCpuAvx512Linear
from tests.benchmark import benchmark_int4_qzero_group_scaled_cpu as bench


pytestmark = [pytest.mark.cpu]


def _aten_int4pack_available() -> bool:
    return hasattr(torch.ops.aten, "_convert_weight_to_int4pack_for_cpu") and hasattr(
        torch.ops.aten, "_weight_int4pack_mm_for_cpu"
    )


@pytest.mark.skipif(
    not _aten_int4pack_available(),
    reason="CPU int4pack ATen ops are unavailable in this PyTorch build.",
)
def test_benchmark_uses_aten_dtype_dispatch(monkeypatch, capsys):
    def fake_pack(qweight, qzeros, ret_idx, out_features, in_features):
        return qweight, qzeros

    def fake_gemm(x, qweight, qzeros, scales, group_size, bias=None):
        return torch.zeros(
            (x.shape[0], scales.shape[-1]),
            dtype=x.dtype,
            device=x.device,
        )

    monkeypatch.setattr(
        TorchCpuAvx512Linear,
        "pack_gptq_int4_kernel",
        staticmethod(fake_pack),
    )
    monkeypatch.setattr(
        TorchCpuAvx512Linear,
        "gemm_int4_qzero_group_scaled_cpu_kernel",
        staticmethod(fake_gemm),
    )
    monkeypatch.setattr(bench, "has_avx512_bf16", lambda: True)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark_int4_qzero_group_scaled_dtype",
            "--shapes",
            "128x128",
            "--tokens",
            "1",
            "--threads",
            "1",
            "--skip-pack",
            "--skip-torchao",
            "--warmup",
            "1",
            "--iters",
            "1",
        ],
    )

    assert bench.main() == 0
    output = capsys.readouterr().out
    assert "ATen int4pack (FP32)" in output
    assert "AVX512 port" in output
