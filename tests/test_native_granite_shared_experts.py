# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Granite MoE variants keep canonical ``shared_experts`` and load released ``shared_mlp``."""

import json

import pytest
import torch
from safetensors.torch import save_file

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.ports.granitemoeshared import GraniteMoeSharedConfig
from gptqmodel.models.ports.native.granitemoe.configuration_granitemoe import GraniteMoeConfig
from gptqmodel.models.ports.native.granitemoe_swa.configuration_granitemoe_swa import GraniteMoeSWAConfig
from gptqmodel.models.ports.native.granitemoehybrid.configuration_granitemoehybrid import (
    GraniteMoeHybridConfig,
)
from gptqmodel_torch.granitemoe import StandaloneGraniteMoe, StandaloneGraniteMoeShared
from gptqmodel_torch.granitemoehybrid import StandaloneGraniteMoeHybrid


def _config(family: str):
    if family == "granitemoe":
        return GraniteMoeConfig(
            vocab_size=128,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_local_experts=4,
            num_experts_per_tok=2,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
        )
    if family == "granitemoe_swa":
        return GraniteMoeSWAConfig(
            vocab_size=128,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_local_experts=4,
            num_experts_per_tok=2,
            shared_intermediate_size=64,
            layer_types=["full_attention", "sliding_attention"],
            layer_rope_theta=[0, 10000],
            sliding_window=16,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
        )
    if family == "granitemoehybrid":
        return GraniteMoeHybridConfig(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_local_experts=2,
            num_experts_per_tok=1,
            shared_intermediate_size=16,
            mamba_n_heads=4,
            mamba_n_groups=1,
            mamba_d_state=8,
            mamba_d_head=16,
            mamba_d_conv=4,
            mamba_expand=2,
            layer_types=["linear_attention", "full_attention"],
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
        )
    return GraniteMoeSharedConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_local_experts=4,
        num_experts_per_tok=2,
        shared_intermediate_size=64,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )


@pytest.mark.parametrize(
    "family, definition_name",
    [
        ("granitemoe_swa", "GraniteMoeSWAQModel"),
        ("granitemoeshared", "GraniteMoeSharedQModel"),
        ("granitemoehybrid", "GraniteMoeHybridQModel"),
    ],
)
def test_granite_checkpoint_key_mapping_preserves_the_released_schema(family, definition_name):
    definition = MODEL_MAP[family]
    assert definition.__name__ == definition_name
    prefix = "model.layers.0."
    for leaf in ("input_linear", "output_linear"):
        canonical = f"{prefix}shared_experts.{leaf}.weight"
        released = f"{prefix}shared_mlp.{leaf}.weight"
        assert definition.checkpoint_key_for_save(canonical) == released
        assert definition.checkpoint_key_for_load(released) == canonical
    for suffix in ("router.weight", "experts.0.gate.weight"):
        canonical = f"{prefix}mlp.{suffix}"
        released = f"{prefix}block_sparse_moe.{suffix}"
        assert definition.checkpoint_key_for_save(canonical) == released
        assert definition.checkpoint_key_for_load(released) == canonical


def test_standalone_granite_exports_shared_mlp():
    key = "model.layers.0.shared_experts.input_linear.weight"
    released = "model.layers.0.shared_mlp.input_linear.weight"
    for cls in (StandaloneGraniteMoe, StandaloneGraniteMoeShared, StandaloneGraniteMoeHybrid):
        assert cls.checkpoint_export_key(key) == released


@pytest.mark.parametrize("family", ["granitemoe_swa", "granitemoeshared", "granitemoehybrid"])
@pytest.mark.parametrize("layout", ["released", "canonical"])
def test_native_granite_loads_shared_experts_layouts(tmp_path, family, layout):
    torch.manual_seed(7411)
    source = MODEL_MAP[family].loader.from_config(_config(family)).eval()
    prefix = "model.layers.0.shared_experts."
    state = source.state_dict()
    sentinel_values = {"input_linear": 0.125, "output_linear": -0.375}
    for leaf, value in sentinel_values.items():
        state[f"{prefix}{leaf}.weight"].fill_(value)

    checkpoint_path = tmp_path / f"{family}-{layout}"
    checkpoint_path.mkdir()
    source.config.save_pretrained(checkpoint_path)
    if layout == "released":
        disk_state = {
            name.replace(".mlp.", ".block_sparse_moe.").replace(".shared_experts.", ".shared_mlp."): tensor.contiguous().clone()
            for name, tensor in state.items()
        }
    else:
        disk_state = {name: tensor.contiguous().clone() for name, tensor in state.items()}
    save_file(disk_state, str(checkpoint_path / "model.safetensors"), metadata={"format": "pt"})

    loaded, info = MODEL_MAP[family].loader.from_pretrained(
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


@pytest.mark.parametrize("family", ["granitemoe", "granitemoe_swa", "granitemoeshared", "granitemoehybrid"])
def test_lazy_granite_materializes_released_experts_down_proj(tmp_path, family):
    from gptqmodel.weight_loader.source import CheckpointSource

    definition = MODEL_MAP[family]
    config = _config(family)
    with torch.device("meta"):
        shell = definition.loader.from_config(config)
    source = definition.loader.from_config(config)
    released = {}
    for name, tensor in source.state_dict().items():
        key = name.replace(".mlp.", ".block_sparse_moe.").replace(".shared_experts.", ".shared_mlp.")
        if key.endswith(".experts.down"):
            key = f"{key}_proj"
        released[key] = tensor.detach().clone().contiguous()
    checkpoint_path = tmp_path / family
    checkpoint_path.mkdir()
    save_file(released, str(checkpoint_path / "model.safetensors"))
    (checkpoint_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(released, "model.safetensors")})
    )

    turtle = CheckpointSource.from_checkpoint(
        model_local_path=str(checkpoint_path),
        config=config,
        target_model=shell,
        hf_conversion_map_reversed=definition.resolve_hf_conversion_map_reversed(shell),
        checkpoint_aliases=definition.lazy_checkpoint_aliases,
    )
    assert turtle is not None
    expected_key = "model.layers.0.block_sparse_moe.experts.down_proj"
    assert turtle.resolve_tensor_source("model.layers.0.mlp.experts", "down")[0] == expected_key
    turtle.materialize_submodule(
        target_model=shell,
        target_submodule=shell.model.layers[0].mlp,
        module_path="model.layers.0.mlp",
        device=torch.device("cpu"),
        recurse=True,
        show_progress=False,
    )
    assert shell.model.layers[0].mlp.experts.down.device.type == "cpu"
    torch.testing.assert_close(shell.model.layers[0].mlp.experts.down, released[expected_key])
