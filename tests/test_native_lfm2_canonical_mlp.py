# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native LFM2 keeps canonical MLP leaves at runtime and released names on disk."""

from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.ports.native.lfm2.configuration_lfm2 import Lfm2Config
from gptqmodel.models.ports.native.lfm2.modeling_lfm2 import Lfm2ForCausalLM


def _to_canonical(name: str) -> str:
    """Independent spelling used by the published released checkpoint."""
    return (
        name.replace(".mlp.w1.", ".mlp.gate.")
        .replace(".mlp.w3.", ".mlp.up.")
        .replace(".mlp.w2.", ".mlp.down.")
    )


def _to_released(name: str) -> str:
    return (
        name.replace(".mlp.gate.", ".mlp.w1.")
        .replace(".mlp.up.", ".mlp.w3.")
        .replace(".mlp.down.", ".mlp.w2.")
    )


def _tiny_config() -> Lfm2Config:
    return Lfm2Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        layer_types=["full_attention"],
        block_multiple_of=8,
        conv_L_cache=2,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )


def _write_checkpoint(path: Path, model: Lfm2ForCausalLM, layout: str) -> None:
    model.config.save_pretrained(path)
    key_for_disk = _to_canonical if layout == "canonical" else _to_released
    state = {key_for_disk(name): tensor.contiguous().clone() for name, tensor in model.state_dict().items()}
    save_file(state, str(path / "model.safetensors"), metadata={"format": "pt"})


def test_lfm2_checkpoint_key_mapping_preserves_the_released_schema():
    definition = MODEL_MAP["lfm2"]
    prefix = "model.layers.0.mlp."
    for canonical, released in (("gate", "w1"), ("up", "w3"), ("down", "w2")):
        assert definition.checkpoint_key_for_save(prefix + canonical + ".weight") == prefix + released + ".weight"
        assert definition.checkpoint_key_for_load(prefix + released + ".weight") == prefix + canonical + ".weight"


@pytest.mark.parametrize("layout", ["released", "canonical"])
def test_native_lfm2_loads_mlp_layouts_into_canonical_runtime_leaves(tmp_path, layout):
    torch.manual_seed(9522)
    source = Lfm2ForCausalLM(_tiny_config()).eval()
    prefix = "model.layers.0.mlp."
    # The source may still spell the released leaves; normalize the sentinel
    # values through the canonical checkpoint name before writing.
    source_state = source.state_dict()
    sentinel_values = {
        "gate": 0.125,
        "up": -0.375,
        "down": 0.625,
    }
    for key in list(source_state):
        canonical = _to_canonical(key)
        for leaf, value in sentinel_values.items():
            if canonical == f"{prefix}{leaf}.weight":
                source_state[key].fill_(value)

    checkpoint_path = tmp_path / layout
    checkpoint_path.mkdir()
    _write_checkpoint(checkpoint_path, source, layout)

    loaded, info = MODEL_MAP["lfm2"].loader.from_pretrained(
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
