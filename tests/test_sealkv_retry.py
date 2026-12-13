# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel import SealKVConfig
from gptqmodel.models.ports.native.llama.modeling_llama import LlamaConfig
from gptqmodel.utils.turboquant import make_kv_quant_cache
from tests.accelerator_gates import requires_nvidia_cuda


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")),
])
@pytest.mark.parametrize("had_prefix", [False, True])
def test_sealkv_failed_seal_can_retry(device, had_prefix, monkeypatch):
    config = LlamaConfig(hidden_size=32, head_dim=32, num_attention_heads=1, num_hidden_layers=1)
    layer = make_kv_quant_cache(config, SealKVConfig()).layers[0]
    generator = torch.Generator().manual_seed(8355)
    first = torch.randn(1, 1, 401, 32, generator=generator).to(device)
    if had_prefix:
        prefix = first[..., :384, :]
        layer.update(prefix, -prefix)
        baseline = layer.materialize()
        previous_storage = layer.storage_bytes()
        failed_input = first[..., 384:, :]
        retry = failed_input
    else:
        failed_input = first
        retry = first.expand(2, -1, -1, -1).contiguous()

    def fail(_block):
        raise torch.OutOfMemoryError("sealing scratch failed")

    with monkeypatch.context() as patches:
        patches.setattr(layer, "_seal", fail)
        with pytest.raises(torch.OutOfMemoryError, match="sealing scratch"):
            layer.update(failed_input, -failed_input)

    assert layer.is_initialized is had_prefix
    assert layer.get_seq_length() == (384 if had_prefix else 0)
    if had_prefix:
        assert layer.storage_bytes() == previous_storage
        for current, previous in zip(layer.materialize(), baseline):
            torch.testing.assert_close(current, previous, rtol=0, atol=0)
    else:
        assert layer.storage_bytes() == 0
    layer.update(retry, -retry)
    fresh = make_kv_quant_cache(config, SealKVConfig()).layers[0]
    fresh_input = first if had_prefix else retry
    fresh.update(fresh_input, -fresh_input)
    for current, expected in zip(layer.materialize(), fresh.materialize()):
        torch.testing.assert_close(current, expected, rtol=0, atol=0)
    assert layer.get_seq_length() == fresh.get_seq_length() == 401
