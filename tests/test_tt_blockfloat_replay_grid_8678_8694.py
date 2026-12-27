# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from gptqmodel.utils.tt_blockfloat_quant import (
    decompose_blockfloat,
    is_on_blockfloat_grid,
    quantize_model_blockfloat,
)


@pytest.mark.parametrize("sequential", [False, True])
@pytest.mark.parametrize("peak", [60000, 65504])
def test_tt_quantizer_validates_fp16_replay_weight_before_write(sequential, peak, caplog):
    from gptqmodel.models.ports.native.llama.configuration_llama import LlamaConfig
    from gptqmodel.models.ports.native.llama.modeling_llama import LlamaForCausalLM

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(15)
        model = LlamaForCausalLM(LlamaConfig(
            vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2,
        )).to(torch.float16).eval()
    projection = model.model.layers[0].mlp.down
    def tokenizer(*_args, **_kwargs):
        return SimpleNamespace(input_ids=torch.arange(96).unsqueeze(0))

    ids = torch.arange(16).unsqueeze(0)
    with torch.no_grad():
        projection.weight.zero_()
        projection.weight[0, 0] = peak
        before = projection.weight.clone()
        assert torch.isfinite(model(ids).logits).all()
    kwargs = {"bits": 4, "text": "fixed", "nsamples": 2, "seqlen": 32,
              "block_axis": "out", "sequential": sequential}
    report = quantize_model_blockfloat(model, tokenizer, **kwargs)
    if peak == 65504:
        assert "0.mlp.down" not in report
        assert "cannot be stored on its finite grid in torch.float16" in caplog.text
        torch.testing.assert_close(projection.weight, before, rtol=0, atol=0)
    else:
        assert report["0.mlp.down"]["on_grid"]
        assert projection.weight[0, 0].item() == 57344
    with torch.no_grad():
        assert torch.isfinite(model(ids).logits).all()
    assert projection.weight.dtype == torch.float16


@pytest.mark.parametrize("axis", ["in", "out"])
def test_tt_grid_check_agrees_with_exact_packing_for_tiny_weights(axis):
    step = 2.0 ** -27
    exact = (torch.arange(16) % 8).float().reshape(1, 16) * step
    off_grid = exact.clone()
    off_grid[0, 0] = step / 3
    def reshape(w):
        return w if axis == "in" else w.T

    assert is_on_blockfloat_grid(reshape(exact), bits=4, block_axis=axis)
    decompose_blockfloat(exact, bits=4)
    with pytest.raises(ValueError, match="not exactly on"):
        decompose_blockfloat(off_grid, bits=4)
    assert not is_on_blockfloat_grid(reshape(off_grid), bits=4, block_axis=axis)
