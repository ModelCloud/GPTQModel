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
from gptqmodel_torch.lfm2 import export_lfm_mlp_key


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
    key_for_disk = export_lfm_mlp_key if layout == "released" else lambda name: name
    state = {
        key_for_disk(name): tensor.contiguous().clone()
        for name, tensor in model.state_dict().items()
    }
    save_file(state, str(path / "model.safetensors"), metadata={"format": "pt"})


@pytest.mark.parametrize("layout", ["released", "canonical"])
def test_native_lfm2_loads_mlp_layouts_into_canonical_runtime_leaves(tmp_path, layout):
    torch.manual_seed(9522)
    source = Lfm2ForCausalLM(_tiny_config()).eval()
    source_state = source.state_dict()
    prefix = "model.layers.0.mlp."
    sentinels = {
        "gate.weight": torch.full_like(source_state[prefix + "gate.weight"], 0.125),
        "up.weight": torch.full_like(source_state[prefix + "up.weight"], -0.375),
        "down.weight": torch.full_like(source_state[prefix + "down.weight"], 0.625),
    }
    for name, value in sentinels.items():
        source_state[prefix + name].copy_(value)

    checkpoint_path = tmp_path / layout
    checkpoint_path.mkdir()
    _write_checkpoint(checkpoint_path, source, layout)
    if layout == "released":
        disk_keys = {
            export_lfm_mlp_key(prefix + "gate.weight"),
            export_lfm_mlp_key(prefix + "up.weight"),
            export_lfm_mlp_key(prefix + "down.weight"),
        }
        assert disk_keys == {prefix + "w1.weight", prefix + "w3.weight", prefix + "w2.weight"}

    loaded = MODEL_MAP["lfm2"].loader.from_pretrained(checkpoint_path, dtype=torch.float32).eval()
    loaded_state = loaded.state_dict()
    for name, expected in sentinels.items():
        assert prefix + name in loaded_state
        torch.testing.assert_close(loaded_state[prefix + name], expected, rtol=0, atol=0)

    control = Lfm2ForCausalLM(_tiny_config()).eval()
    control.load_state_dict(source_state, strict=True)
    input_ids = torch.tensor([[1, 3, 5, 7]])
    with torch.inference_mode():
        expected_logits = control(input_ids, use_cache=False).logits
        actual_logits = loaded(input_ids, use_cache=False).logits
    torch.testing.assert_close(actual_logits, expected_logits, rtol=0, atol=0)
