# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""CPTC keeps per-wave validity on device instead of reading a scalar (#8574)."""

import pytest
import torch

from gptqmodel.quantization.cptc import CPTCSpec
from gptqmodel.quantization.cptc_hessian import HessianSketch
from gptqmodel.quantization.cptc_yaqa import quantize_calibrated_weight


pytestmark = [pytest.mark.cpu]


def _scalar_reads(call) -> int:
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        call()
    return next(
        (entry.count for entry in profile.key_averages() if entry.key == "aten::_local_scalar_dense"),
        0,
    )


def test_yaqa_e2m5_observes_validity_once_after_the_waves():
    generator = torch.Generator().manual_seed(0)
    weight = torch.randn(256, 256, generator=generator, dtype=torch.float32)
    spec = CPTCSpec(bits=4, trellis_depth=4)
    device = torch.device("cpu")
    sketch = HessianSketch(torch.eye(256), torch.eye(256))

    reads = _scalar_reads(
        lambda: quantize_calibrated_weight(
            weight,
            spec,
            sketch,
            device=device,
            seed=123,
            name="probe",
            codebook_format="e2m5",
        )
    )

    # 47 tile waves used to drain the stream twice each (~103 reads); the
    # encoder now carries both flags on device and observes them once.
    assert reads <= 12
