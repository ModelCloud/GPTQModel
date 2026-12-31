# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Exercise the selected package kernel on prefill and decode against FP32."""

from types import SimpleNamespace

import pytest
import torch

from gptqmodel import ATTN
from gptqmodel.models.attn_support import attn_issue
from gptqmodel.models.ports.runtime import ALL_ATTN_FUNCTIONS


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")
@pytest.mark.parametrize("backend", [ATTN.SDPA, ATTN.FLEX, ATTN.FLASH2, ATTN.FLASH3, ATTN.FLASH4])
@pytest.mark.parametrize("length", [1, 128])
def test_attn_gpu_forward(backend, length):
    device = torch.device("cuda", torch.cuda.current_device())
    config = SimpleNamespace(_attn_implementation=backend.value, head_dim=64)
    issue = attn_issue(backend, config, device, torch.float16, local_only=True)
    if issue:
        pytest.skip(issue)
    rng = torch.Generator(device=device).manual_seed(1234)
    module = torch.nn.Module().eval()
    module.config = config
    module.is_causal = False
    module.kv_groups = 1
    q, k, v = [
        torch.randn((1, 4, size, 64), device=device, dtype=torch.float16, generator=rng)
        for size in (length, 128, 128)
    ]
    expected = ((q.float() @ k.float().transpose(-1, -2)) / 8).softmax(-1) @ v.float()
    with torch.no_grad():
        output, _ = ALL_ATTN_FUNCTIONS[backend.value](module, q, k, v, None, scaling=0.125, is_causal=False)
    torch.testing.assert_close(output.float(), expected.transpose(1, 2), atol=0.002, rtol=0.002)
