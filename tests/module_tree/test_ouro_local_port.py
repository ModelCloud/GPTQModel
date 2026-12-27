# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Independent checkpoint inventory and effective plan coverage for physical Ouro layers."""

import hashlib
import json
from pathlib import Path

import pytest
import torch

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.definitions.ouro import OuroQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.ouro import OuroConfig, OuroForCausalLM
from gptqmodel_torch.attention_keys import default_checkpoint_attention_key
from gptqmodel_torch.checkpoint_keys import default_checkpoint_leaf


EXPECTED_BLOCKS = [
    ["input_layernorm:!"],
    ["self_attn.q", "self_attn.k", "self_attn.v"],
    ["self_attn.out"],
    ["input_layernorm_2:!"],
    ["post_attention_layernorm:!"],
    ["mlp.gate", "mlp.up"],
    ["mlp.down"],
    ["post_attention_layernorm_2:!"],
]


# sha256 over sorted "key:(shape)" lines of the pinned released safetensors
# inventories (legacy spelling) and of the canonical runtime names they map
# to. The -Thinking releases share these exact inventories.
RELEASES = {
    "Ouro-1.4B": (
        24,
        269,
        "2d8dceb723a4ab706091eaae135957978ce61305d14bf94bbc87f19797232189",
        "1a29dec7bda8dde518633c12f640ac8460643a92c8bb034c4568d7301f97e66e",
    ),
    "Ouro-2.6B": (
        48,
        533,
        "3a75dad1ff92fbb0042500a865ffa91853c9d2b0d0f78f05f184e91b91791e2b",
        "8d23df9b1b3ac71522b7ab68a5bfc80ef5ae85d01f853bf744de06c5ea697a71",
    ),
}


@pytest.mark.parametrize("release", sorted(RELEASES))
def test_every_pinned_released_key_and_shape_matches_meta(release):
    layers, count, legacy_digest, canonical_digest = RELEASES[release]
    config = OuroConfig(
        vocab_size=49152, hidden_size=2048, intermediate_size=5632, num_hidden_layers=layers,
        num_attention_heads=16, num_key_value_heads=16, head_dim=128, max_position_embeddings=65536,
        max_window_layers=layers, rope_theta=1000000.0, total_ut_steps=4, bos_token_id=1, eos_token_id=2,
    )
    with torch.device("meta"):
        model = OuroForCausalLM(config)
    state = model.state_dict()
    inventory = sorted(f"{k}:{tuple(v.shape)}" for k, v in state.items())
    assert len(inventory) == count
    assert hashlib.sha256("\n".join(inventory).encode()).hexdigest() == canonical_digest
    # The released inventory is the same shape map under the published
    # spellings: only the canonical leaves were renamed.
    released = sorted(
        f"{default_checkpoint_leaf(default_checkpoint_attention_key(k))}:{tuple(v.shape)}"
        for k, v in state.items()
    )
    assert hashlib.sha256("\n".join(released).encode()).hexdigest() == legacy_digest
    assert model.model.early_exit_gate.weight.shape == (1, 2048)


@pytest.mark.parametrize("kv_heads", [1, 2, 4])
@pytest.mark.parametrize("head_dim", [8, 12])
@pytest.mark.parametrize("sliding", [False, True])
def test_live_checkpoint_weight_owners_and_alias(kv_heads, head_dim, sliding):
    config = OuroConfig(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=kv_heads,
        head_dim=head_dim,
        use_sliding_window=sliding,
        sliding_window=3,
        max_window_layers=1,
    )
    model = OuroForCausalLM(config).eval()
    wrapper = OuroQModel(model=model, quantized=False, quantize_config=None)
    plan = wrapper.module_plan()
    assert MODEL_MAP["ouro"] is OuroQModel
    assert wrapper.extract_layers_node() == ["model.layers"]
    quantized = {name for block in wrapper.simple_layer_modules(config, wrapper.quantize_config) for name in block}
    assert quantized == {
        "self_attn.q",
        "self_attn.k",
        "self_attn.v",
        "self_attn.out",
        "mlp.gate",
        "mlp.up",
        "mlp.down",
    }
    for layer in model.model.layers:
        for key in layer.state_dict():
            owner = key.rsplit(".", 1)[0]
            spec = plan.find(owner)
            assert spec is not None, key
            if spec.quantize:
                assert owner in quantized
            else:
                assert set(spec.flags) & {"!", "?"}
    assert plan.find("early_exit_gate") is None
    assert plan.find("self_attn.q_proj.extra") is None
    assert not wrapper.fusable
    with torch.inference_mode():
        assert torch.isfinite(model(torch.tensor([[4, 5, 6]]), use_cache=False).logits).all()


def test_registered_plan_baseline_remains_exact():
    fixture = json.loads((Path(__file__).parent / "fixtures/registered_module_plans.json").read_text())
    case = fixture["cases"]["OuroQModel/gptq"]
    assert case["blocks"] == EXPECTED_BLOCKS
    plan = ModulePlan.from_tree(OuroQModel.module_tree)
    assert plan.find("input_layernorm_2").quantize is False
    assert plan.find("post_attention_layernorm_2").quantize is False
    for name in ("self_attn.q", "self_attn.k", "self_attn.v", "mlp.gate", "mlp.up"):
        assert set(plan.find(name).flags) == {"0", "in=x"}
    for name in ("self_attn.out", "mlp.down"):
        assert plan.find(name).flags == ("1",)
