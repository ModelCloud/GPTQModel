# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from gptqmodel.utils.tt_blockfloat_quant import (
    collect_layer_hessians,
    gptq_solve_blockfloat,
    quantize_model_blockfloat,
)


def _tokenizer(*_args, **_kwargs):
    return SimpleNamespace(input_ids=torch.arange(96).unsqueeze(0))


def test_tt_capture_keeps_hessian_fp32_under_bf16_autocast():
    from gptqmodel.models.ports.native.llama.configuration_llama import LlamaConfig
    from gptqmodel.models.ports.native.llama.modeling_llama import LlamaForCausalLM

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(13)
        model = LlamaForCausalLM(LlamaConfig(
            vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2,
        )).eval()
    projection = model.model.layers[0].self_attn.q
    seen = []
    hook = projection.register_forward_pre_hook(lambda _, args: seen.append(args[0].detach().clone()))
    kwargs = {"text": "fixed tokens", "nsamples": 2, "seqlen": 32}
    try:
        plain = collect_layer_hessians(model, _tokenizer, **kwargs)["0.self_attn.q"]
        with torch.autocast("cpu", dtype=torch.bfloat16):
            actual = collect_layer_hessians(model, _tokenizer, **kwargs)["0.self_attn.q"]
            assert torch.is_autocast_enabled("cpu")
    finally:
        hook.remove()
    assert len(seen) == 4
    assert all(torch.equal(a, b) for a, b in zip(seen[:2], seen[2:], strict=True))
    operand = torch.cat([t.reshape(-1, 64) for t in seen[:2]]).double()
    oracle = operand.T @ operand
    torch.testing.assert_close(plain.double(), oracle, rtol=5e-6, atol=2e-5)
    torch.testing.assert_close(actual, plain, rtol=0, atol=0)


class _CalibrationBranches(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(32, 32, bias=False)
        self.transposed = nn.Linear(32, 32, bias=False)
        self.twin = nn.Linear(32, 32, bias=False)

    def forward(self, x, **_kwargs):
        other = x.transpose(-1, -2)
        assert other.shape == x.shape and other.data_ptr() == x.data_ptr()
        assert other.stride() != x.stride()
        return self.proj(x) + self.transposed(other) + self.twin(x)


class _CalibrationBackbone(nn.Module):
    def __init__(self, values):
        super().__init__()
        self.layers = nn.ModuleList([_CalibrationBranches()])
        self.register_buffer("values", values)

    def forward(self, ids):
        return self.layers[0](self.values[ids])


class _CalibrationModel(nn.Module):
    def __init__(self, values):
        super().__init__()
        self.model = _CalibrationBackbone(values)

    def forward(self, ids):
        return self.model(ids)


@pytest.mark.parametrize("sequential", [False, True])
def test_tt_calibration_does_not_share_gram_between_distinct_views(sequential):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(13)
        source = torch.randn(96, 32)
        baseline = _CalibrationModel(source).eval()
    model = deepcopy(baseline)
    x = source[:32].double()
    gram = x @ x.T
    weight = baseline.model.layers[0].transposed.weight
    expected = gptq_solve_blockfloat(weight, gram, bits=4, block_axis="out")
    wrong = gptq_solve_blockfloat(weight, x.T @ x, bits=4, block_axis="out")
    assert not torch.equal(expected, wrong)

    if not sequential:
        collected = collect_layer_hessians(model, _tokenizer, text="fixed tokens", nsamples=1, seqlen=32)
        assert collected["0.proj"] is collected["0.twin"]
        torch.testing.assert_close(collected["0.transposed"].double(), gram, rtol=1e-5, atol=2e-5)

    quantize_model_blockfloat(model, _tokenizer, bits=4, text="fixed tokens", nsamples=1,
                              seqlen=32, block_axis="out", sequential=sequential)
    torch.testing.assert_close(model.model.layers[0].transposed.weight, expected, rtol=0, atol=0)


class _InplaceCalibrationBranches(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = nn.Linear(32, 32, bias=False)
        self.k = nn.Linear(32, 32, bias=False)
        self.activate = nn.ReLU(inplace=True)

    def forward(self, x, **_kwargs):
        return self.q(x) + self.k(self.activate(x))


@pytest.mark.parametrize("sequential", [False, True])
def test_tt_calibration_refreshes_gram_after_inplace_update(sequential):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(13)
        values = torch.randn(96, 32)
        model = _CalibrationModel(values).eval()
        model.model.layers[0] = _InplaceCalibrationBranches()
    x = values[:32].double()
    source_q = x.T @ x
    relu = x.relu()
    source_k = relu.T @ relu
    weight = model.model.layers[0].k.weight.detach().clone()
    expected = gptq_solve_blockfloat(weight, source_k, bits=4, block_axis="out")
    assert not torch.equal(expected, gptq_solve_blockfloat(weight, source_q, bits=4, block_axis="out"))

    kwargs = {"text": "fixed tokens", "nsamples": 1, "seqlen": 32}
    if not sequential:
        for context in (torch.no_grad(), torch.inference_mode()):
            with context:
                result = collect_layer_hessians(model, _tokenizer, **kwargs)
            torch.testing.assert_close(result["0.q"].double(), source_q, rtol=1e-5, atol=2e-5)
            torch.testing.assert_close(result["0.k"].double(), source_k, rtol=1e-5, atol=2e-5)

    report = quantize_model_blockfloat(
        model, _tokenizer, bits=4, block_axis="out", sequential=sequential, **kwargs
    )
    assert report["0.k"]["on_grid"]
    assert torch.equal(model.model.layers[0].k.weight, expected)
