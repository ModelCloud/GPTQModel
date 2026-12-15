# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native Hunyuan MoE keeps canonical ``shared_experts`` and loads released ``shared_mlp``."""

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.ports.native.hunyuan_v1_moe.configuration_hunyuan_v1_moe import HunYuanMoEV1Config
from gptqmodel.models.ports.native.hunyuan_v1_moe.modeling_hunyuan_v1_moe import HunYuanMoEV1ForCausalLM


FIXTURES = Path(__file__).resolve().parent / "fixtures" / "ports"


def _tiny_config() -> HunYuanMoEV1Config:
    payload = json.loads((FIXTURES / "hunyuan_v1_moe" / "released_config.json").read_text())
    payload.update(
        hidden_size=64,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        attention_head_dim=16,
        num_experts=4,
        moe_topk=2,
        moe_intermediate_size=[64],
        num_shared_expert=[1],
        vocab_size=32,
        tie_word_embeddings=True,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        eod_token_id=3,
        sep_token_id=4,
    )
    payload.pop("auto_map", None)
    return HunYuanMoEV1Config(**payload)


def test_hunyuan_checkpoint_key_mapping_preserves_the_released_schema():
    definition = MODEL_MAP["hunyuan_v1_moe"]
    prefix = "model.layers.0.mlp."
    for canonical, released in (
        ("shared_experts.gate", "shared_mlp.gate"),
        ("shared_experts.up", "shared_mlp.up"),
        ("shared_experts.down", "shared_mlp.down"),
    ):
        assert (
            definition.checkpoint_key_for_save(prefix + canonical + ".weight")
            == prefix + released + ".weight"
        )
        assert (
            definition.checkpoint_key_for_load(prefix + released + ".weight")
            == prefix + canonical + ".weight"
        )


def test_standalone_hunyuan_exports_shared_mlp():
    from gptqmodel_torch.hunyuan import StandaloneHunyuanMoe

    assert (
        StandaloneHunyuanMoe.checkpoint_export_key(
            "model.layers.0.mlp.shared_experts.gate.weight"
        )
        == "model.layers.0.mlp.shared_mlp.gate.weight"
    )


@pytest.mark.parametrize("layout", ["released", "canonical"])
def test_native_hunyuan_loads_shared_experts_layouts(tmp_path, layout):
    torch.manual_seed(7411)
    source = HunYuanMoEV1ForCausalLM(_tiny_config()).eval()
    prefix = "model.layers.0.mlp.shared_experts."
    state = source.state_dict()
    sentinel_values = {"gate": 0.125, "up": -0.375, "down": 0.625}
    for leaf, value in sentinel_values.items():
        state[f"{prefix}{leaf}.weight"].fill_(value)

    checkpoint_path = tmp_path / layout
    checkpoint_path.mkdir()
    source.config.save_pretrained(checkpoint_path)
    if layout == "released":
        disk_state = {
            name.replace(".shared_experts.", ".shared_mlp."): tensor.contiguous().clone()
            for name, tensor in state.items()
        }
    else:
        disk_state = {name: tensor.contiguous().clone() for name, tensor in state.items()}
    save_file(disk_state, str(checkpoint_path / "model.safetensors"), metadata={"format": "pt"})

    loaded, info = MODEL_MAP["hunyuan_v1_moe"].loader.from_pretrained(
        checkpoint_path,
        dtype=torch.float32,
        output_loading_info=True,
    )
    loaded.eval()
    assert not info["missing_keys"], info["missing_keys"]
    assert not info["unexpected_keys"], info["unexpected_keys"]

    loaded_state = loaded.state_dict()
    for leaf, value in sentinel_values.items():
        key = f"{prefix}{leaf}.weight"
        assert key in loaded_state
        torch.testing.assert_close(
            loaded_state[key],
            torch.full_like(loaded_state[key], value),
            rtol=0,
            atol=0,
        )

    input_ids = torch.tensor([[1, 3, 5, 7]])
    with torch.inference_mode():
        expected_logits = source(input_ids, use_cache=False).logits
        actual_logits = loaded(input_ids, use_cache=False).logits
    torch.testing.assert_close(actual_logits, expected_logits, rtol=0, atol=0)
