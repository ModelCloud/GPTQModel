# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Regression for interleaved GPT-OSS expert banks (#9679).

GPT-OSS stores its fused ``gate_up_proj`` as ``[experts, hidden, 2 * inter]``
with the last dimension interleaved as ``[gate_0, up_0, gate_1, up_1, ...]``.
The generic expert defuser must deinterleave that bank into separate gate/up
linears and re-interleave them before calling the model's ``_apply_gate``.
Splitting it with ``chunk`` instead mixes gate and up rows, so every quantized
GPT-OSS checkpoint produces wrong expert outputs without any error.
"""

import pytest
import torch
from test_tiny_moe_quant_smoke import _build_local_tokenizer

from gptqmodel import BACKEND, GPTQModel, PlacementConfig
from gptqmodel.models.ports.native.gpt_oss.configuration_gpt_oss import GptOssConfig
from gptqmodel.models.ports.native.gpt_oss.modeling_gpt_oss import GptOssForCausalLM
from gptqmodel.quantization.config import ExpertsRoutingOverride, MoEConfig, RTNConfig


pytestmark = [pytest.mark.cpu, pytest.mark.slow]

_EXPERTS = 4
_HIDDEN = 32
_INTERMEDIATE = 16
_GATE = [1.0, 2.0, 4.0, 8.0]
_UP = [10.0 * value for value in _GATE]
_DOWN = [100.0 * value for value in _GATE]


def _tiny_gpt_oss() -> GptOssForCausalLM:
    config = GptOssConfig(
        num_hidden_layers=1,
        hidden_size=_HIDDEN,
        intermediate_size=_INTERMEDIATE,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=8,
        vocab_size=128,
        num_local_experts=_EXPERTS,
        num_experts_per_tok=2,
        max_position_embeddings=128,
        sliding_window=64,
        layer_types=["sliding_attention"],
    )
    model = GptOssForCausalLM(config).eval()
    experts = model.model.layers[0].mlp.experts
    with torch.no_grad():
        for index in range(_EXPERTS):
            gate_up = torch.empty(_HIDDEN, 2 * _INTERMEDIATE)
            gate_up[:, 0::2] = _GATE[index]
            gate_up[:, 1::2] = _UP[index]
            experts.gate_up_proj[index] = gate_up
            experts.gate_up_proj_bias[index] = 0.0
            experts.down[index] = _DOWN[index]
            experts.down_proj_bias[index] = 0.0
        router = torch.zeros(_EXPERTS, _HIDDEN)
        for index in range(_EXPERTS):
            router[index, index] = 10.0
        model.model.layers[0].mlp.router.weight.copy_(router)
        model.model.layers[0].mlp.router.bias.zero_()
    return model


def _quantize(model: GptOssForCausalLM, path):
    native = path / "native"
    model.save(native)
    _build_local_tokenizer(native)
    config = RTNConfig(
        bits=4,
        group_size=16,
        desc_act=False,
        sym=True,
        placement=PlacementConfig(device="cpu"),
        moe=MoEConfig(routing=ExpertsRoutingOverride()),
    )
    quantized = GPTQModel.load(str(native), quantization=config, backend=BACKEND.TORCH)
    quantized.quantize(backend=BACKEND.TORCH)
    return quantized


def _assert_gate_up_mapping(mlp) -> None:
    experts = mlp.experts
    assert hasattr(experts, "0") or hasattr(experts, 0), "GPT-OSS experts were not defused"
    for index in range(_EXPERTS):
        gate = experts[index].gate.dequantize_weight().float().mean().item()
        up = experts[index].up.dequantize_weight().float().mean().item()
        assert abs(gate - _GATE[index]) <= 0.15 * _GATE[index], (
            f"expert {index} gate weight is {gate:.4f}, expected ~{_GATE[index]}: "
            "interleaved gate_up_proj was chunk-split instead of deinterleaved"
        )
        assert abs(up - _UP[index]) <= 0.15 * _UP[index], (
            f"expert {index} up weight is {up:.4f}, expected ~{_UP[index]}: "
            "interleaved gate_up_proj was chunk-split instead of deinterleaved"
        )


def _manual_expert_output(mlp, hidden: torch.Tensor, expert_index: int) -> torch.Tensor:
    """Independent GPT-OSS expert oracle from the dequantized gate/up/down weights."""

    container = mlp.experts[expert_index]
    gate_weight = container.gate.dequantize_weight().float()
    up_weight = container.up.dequantize_weight().float()
    down_weight = container.down.dequantize_weight().float()
    x = hidden.float()
    gate = x @ gate_weight
    up = x @ up_weight
    limit = mlp.experts.limit
    gate = gate.clamp(max=limit)
    up = up.clamp(-limit, limit)
    activated = (gate * (mlp.experts.alpha * gate).sigmoid()) * (up + 1)
    return activated @ down_weight


def _assert_forward_matches_oracle(mlp) -> None:
    torch.manual_seed(7)
    hidden = torch.randn(3, _HIDDEN).to(mlp.router.weight.dtype)
    for expert_index in range(_EXPERTS):
        indices = torch.full((hidden.shape[0], 1), expert_index, dtype=torch.long)
        weights = torch.ones(hidden.shape[0], 1, dtype=hidden.dtype)
        with torch.no_grad():
            actual = mlp.experts(hidden, indices, weights).float()
            expected = _manual_expert_output(mlp, hidden, expert_index)
        torch.testing.assert_close(actual, expected, atol=2e-2, rtol=5e-2)


def test_gpt_oss_interleaved_experts_survive_quantize_save_reload(tmp_path):
    quantized = _quantize(_tiny_gpt_oss(), tmp_path)
    mlp = quantized.model.model.layers[0].mlp
    _assert_gate_up_mapping(mlp)
    _assert_forward_matches_oracle(mlp)

    saved = tmp_path / "quantized"
    quantized.save(str(saved))
    reloaded = GPTQModel.load(str(saved), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"))
    reloaded_mlp = reloaded.model.model.layers[0].mlp
    _assert_gate_up_mapping(reloaded_mlp)
    _assert_forward_matches_oracle(reloaded_mlp)
