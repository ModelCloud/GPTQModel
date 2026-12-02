# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""``block_ldl`` must not issue a pageable CUDA device-to-host copy.

A pageable D2H copy can spin inside the driver on GB10 while holding the
driver's context lock; every other CUDA call in the process then blocks
behind it. EXL3's Hessian finalize copies the Hessian to the host, so one
stalled copy wedges the whole quantize (observed: dense EXL3 deadlocked at
layer 6 for >30 minutes). The Hessian now moves through the shared pinned
staging helper.
"""

from __future__ import annotations

import pytest
import torch

from gptqmodel.exllamav3.modules.quant.exl3_lib.quantize import block_ldl


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for block_ldl")
def test_block_ldl_does_not_pageable_copy_the_hessian(monkeypatch):
    """The Hessian host copy goes through pinned staging, not ``.cpu()``."""

    real_cpu = torch.Tensor.cpu

    def guarded(self, *args, **kwargs):
        if self.device.type == "cuda":
            raise AssertionError("block_ldl issued a pageable CUDA device-to-host copy")
        return real_cpu(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "cpu", guarded)

    generator = torch.Generator(device="cuda").manual_seed(0)
    basis = torch.randn(64, 64, generator=generator, device="cuda", dtype=torch.float32)
    hessian = basis @ basis.T + torch.eye(64, device="cuda", dtype=torch.float32) * 0.5

    factor, host_hessian = block_ldl(hessian, 16, False)

    assert factor.device.type == "cuda"
    assert host_hessian.device.type == "cpu"
    assert factor.shape == (64, 64)
    assert host_hessian.shape == (64, 64)
    assert torch.isfinite(factor).all()
    assert torch.isfinite(host_hessian).all()
