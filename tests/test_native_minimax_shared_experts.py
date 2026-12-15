# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-Text-01 keeps canonical ``shared_experts`` and loads released ``shared_mlp``."""

import pytest
import torch
from safetensors.torch import save_file

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.ports.minimax_m2.configuration_minimax import MiniMaxText01Config
from gptqmodel_torch.minimax01 import StandaloneMiniMax01


def _tiny_config() -> MiniMaxText01Config:
    return MiniMaxText01Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_local_experts=3,
        num_experts_per_tok=2,
        max_position_embeddings=64,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        tie_word_embeddings=False,
        rotary_dim=4,
        block_size=4,
        attention_dropout=0.0,
        layer_types=["linear_attention", "full_attention"],
        full_attn_alpha_factor=1.3,
        full_attn_beta_factor=0.7,
        linear_attn_alpha_factor=1.2,
        linear_attn_beta_factor=0.8,
        mlp_alpha_factor=1.1,
        mlp_beta_factor=0.6,
        postnorm=True,
        shared_intermediate_size=32,
        head_dim=8,
    )


def test_minimax_checkpoint_key_mapping_preserves_the_released_schema():
    definition = MODEL_MAP["minimax"]
    prefix = "model.layers.0."
    for leaf in ("gate", "up", "down"):
        canonical = f"{prefix}shared_experts.{leaf}.weight"
        released = f"{prefix}shared_mlp.{leaf}.weight"
        assert definition.checkpoint_key_for_save(canonical) == released
        assert definition.checkpoint_key_for_load(released) == canonical


def test_standalone_minimax_exports_shared_mlp():
    assert (
        StandaloneMiniMax01.checkpoint_export_key(
            "model.layers.0.shared_experts.gate.weight"
        )
        == "model.layers.0.shared_mlp.gate.weight"
    )


@pytest.mark.parametrize("layout", ["released", "canonical"])
def test_native_minimax_loads_shared_experts_layouts(tmp_path, layout):
    torch.manual_seed(7411)
    source = MODEL_MAP["minimax"].loader.from_config(_tiny_config()).eval()
    prefix = "model.layers.0.shared_experts."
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

    loaded, info = MODEL_MAP["minimax"].loader.from_pretrained(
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
