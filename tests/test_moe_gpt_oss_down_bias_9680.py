# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Regression for dropped expert bias aliases (#9680).

GPT-OSS names its per-expert down bias ``down_proj_bias`` while the runtime
projection is canonical ``down``. The generic defuser only looked for
``down_bias`` and silently left the bias on the parent module, so quantized
GPT-OSS experts lost their down bias.
"""

import pytest
import torch
from test_tiny_moe_quant_smoke import _build_local_tokenizer
from torch import nn

from gptqmodel import BACKEND, GPTQModel, PlacementConfig
from gptqmodel.models.ports.native.gpt_oss.configuration_gpt_oss import GptOssConfig
from gptqmodel.models.ports.native.gpt_oss.modeling_gpt_oss import GptOssForCausalLM
from gptqmodel.quantization.config import ExpertsRoutingOverride, MoEConfig, RTNConfig
from gptqmodel_torch.defusing.modeling.moe_experts_interface import (
    _unfuse_experts_weights_inplace,
)
from gptqmodel_torch.expert_storage import ExpertStorageTraits


pytestmark = [pytest.mark.cpu, pytest.mark.slow]

_EXPERTS = 2
_HIDDEN = 32
_INTERMEDIATE = 16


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
        num_experts_per_tok=1,
        max_position_embeddings=128,
        sliding_window=64,
        layer_types=["sliding_attention"],
    )
    model = GptOssForCausalLM(config).eval()
    experts = model.model.layers[0].mlp.experts
    with torch.no_grad():
        for index in range(_EXPERTS):
            experts.gate_up_proj[index].zero_()
            experts.gate_up_proj_bias[index].zero_()
            experts.down[index].zero_()
            experts.down_proj_bias[index].fill_(100.0 * (index + 1))
        router = torch.zeros(_EXPERTS, _HIDDEN)
        for index in range(_EXPERTS):
            router[index, index] = 10.0
        model.model.layers[0].mlp.router.weight.copy_(router)
        model.model.layers[0].mlp.router.bias.zero_()
    return model


def _quantize(model, path):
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


def _assert_down_bias_present(mlp) -> None:
    for index in range(_EXPERTS):
        bias = mlp.experts[index].down.bias
        assert bias is not None, f"expert {index} lost down_proj_bias during defusion"
        expected = 100.0 * (index + 1)
        assert torch.allclose(bias.float(), torch.full_like(bias.float(), expected)), (
            f"expert {index} down bias is {bias.float().tolist()}, expected {expected}"
        )
    assert not hasattr(mlp.experts, "down_proj_bias"), (
        "down_proj_bias was absorbed into the per-expert down linears but left on the parent"
    )

    hidden = torch.zeros(_EXPERTS, _HIDDEN, dtype=mlp.router.weight.dtype)
    for index in range(_EXPERTS):
        hidden[index, index] = 1.0
    with torch.no_grad():
        output = mlp(hidden)
        output = output[0] if isinstance(output, tuple) else output
    expected = torch.tensor([100.0, 200.0], dtype=output.dtype)
    assert torch.allclose(output[:, 0], expected, atol=1e-3), (
        f"expert output lost the down bias: got {output[:, 0].tolist()}, expected {expected.tolist()}"
    )


def test_gpt_oss_down_proj_bias_survives_quantize_save_reload(tmp_path):
    quantized = _quantize(_tiny_gpt_oss(), tmp_path)
    mlp = quantized.model.model.layers[0].mlp
    _assert_down_bias_present(mlp)

    saved = tmp_path / "quantized"
    quantized.save(str(saved))
    reloaded = GPTQModel.load(str(saved), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"))
    _assert_down_bias_present(reloaded.model.model.layers[0].mlp)


class _ExpertBank(nn.Module):
    """Minimal fused expert module with one projection and one bias spelling."""

    def __init__(self, projection: str, bias_name: str):
        super().__init__()
        self.num_experts = 2
        self.is_transposed = False
        if projection in {"gate_up_proj", "fused_gate_up"}:
            out_features = 2 * _INTERMEDIATE
            weight_shape = (self.num_experts, out_features, _HIDDEN)
        elif projection in {"down", "down_proj"}:
            out_features = _HIDDEN
            weight_shape = (self.num_experts, out_features, _INTERMEDIATE)
        else:
            out_features = _INTERMEDIATE
            weight_shape = (self.num_experts, out_features, _HIDDEN)

        weight = torch.arange(torch.tensor(weight_shape).prod().item(), dtype=torch.float32)
        self.register_parameter(projection, nn.Parameter(weight.reshape(weight_shape)))
        bias = torch.arange(self.num_experts * out_features, dtype=torch.float32)
        self.register_parameter(
            bias_name,
            nn.Parameter(bias.reshape(self.num_experts, out_features)),
        )


_BIAS_CASES = [
    # (projection, checkpoint bias spelling, container leaves)
    ("gate_up_proj", "gate_up_proj_bias", ("gate", "up")),
    ("fused_gate_up", "gate_up_proj_bias", ("gate", "up")),
    ("fused_gate_up", "fused_gate_up_bias", ("gate", "up")),
    ("gate", "gate_bias", ("gate",)),
    ("gate", "gate_proj_bias", ("gate",)),
    ("gate_proj", "gate_proj_bias", ("gate",)),
    ("up", "up_bias", ("up",)),
    ("up", "up_proj_bias", ("up",)),
    ("up_proj", "up_proj_bias", ("up",)),
    ("down", "down_bias", ("down",)),
    ("down", "down_proj_bias", ("down",)),
    ("down_proj", "down_proj_bias", ("down",)),
]


@pytest.mark.parametrize(("projection", "bias_name", "leaves"), _BIAS_CASES)
def test_defuse_preserves_every_expert_bias_spelling(projection, bias_name, leaves):
    module = _ExpertBank(projection, bias_name)
    original_bias = getattr(module, bias_name).detach().clone()

    assert _unfuse_experts_weights_inplace(module, storage=ExpertStorageTraits(transposed=module.is_transposed))
    assert not hasattr(module, bias_name), f"{bias_name} was not consumed by the defuser"

    for expert in range(module.num_experts):
        container = getattr(module, str(expert))
        if projection in {"gate_up_proj", "fused_gate_up"}:
            split = original_bias.shape[1] // 2
            expected = {
                "gate": original_bias[expert, :split],
                "up": original_bias[expert, split:],
            }
        else:
            expected = {leaves[0]: original_bias[expert]}

        for leaf in leaves:
            linear = getattr(container, leaf)
            assert linear.bias is not None, f"expert {expert} {leaf} lost its bias"
            assert torch.equal(linear.bias.detach(), expected[leaf]), (
                f"expert {expert} {leaf} bias mismatch for {projection}.{bias_name}"
            )
