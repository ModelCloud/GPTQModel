# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""CPM-Ant registers canonical attention projections and keeps released checkpoint names at the boundary."""

import json

import torch
from safetensors.torch import load_file, save_file
from transformers import CpmAntConfig as HFCpmAntConfig
from transformers import CpmAntForCausalLM as HFCpmAntForCausalLM

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.ports.cpmant import CpmAntConfig, CpmAntForCausalLM
from gptqmodel_torch.attention_keys import (
    attention_checkpoint_key_candidates,
    canonicalize_attention_key,
    resolve_projection_name,
)
from gptqmodel_torch.cpmant import StandaloneCpmAnt


def _tiny_config():
    return CpmAntConfig(
        vocab_size=48,
        hidden_size=32,
        dim_head=8,
        num_attention_heads=4,
        dim_ff=64,
        num_hidden_layers=2,
        prompt_length=3,
        prompt_types=3,
        segment_types=4,
        position_bias_num_buckets=8,
        position_bias_max_distance=32,
        tie_word_embeddings=False,
    )


def test_cpmant_runtime_registers_canonical_attention_projections():
    model = CpmAntForCausalLM(_tiny_config()).eval()
    attention = model.cpmant.encoder.layers[0].self_attn.attention

    for role in ("q", "k", "v", "out"):
        assert getattr(attention, role) is not None
        assert resolve_projection_name(attention, role) == role

    attention_keys = {key for key in model.state_dict() if ".self_attn.attention." in key}
    expected = {
        f"cpmant.encoder.layers.{layer}.self_attn.attention.{role}.weight"
        for layer in range(2)
        for role in ("q", "k", "v", "out")
    }
    assert attention_keys == expected


def test_cpmant_released_projection_names_map_to_canonical_runtime():
    definition = MODEL_MAP["cpmant"]
    for released, canonical in (
        ("project_q", "q"),
        ("project_k", "k"),
        ("project_v", "v"),
        ("attention_out", "out"),
    ):
        released_key = f"cpmant.encoder.layers.0.self_att.self_attention.{released}.weight"
        canonical_key = f"cpmant.encoder.layers.0.self_attn.attention.{canonical}.weight"
        assert definition.checkpoint_key_for_load(released_key) == canonical_key
        assert definition.checkpoint_key_for_save(canonical_key) == released_key
        assert StandaloneCpmAnt.checkpoint_export_key(canonical_key) == released_key
        assert canonicalize_attention_key(
            f"cpmant.encoder.layers.0.self_attn.attention.{released}.weight"
        ) == canonical_key
        assert (
            f"cpmant.encoder.layers.0.self_attn.attention.{released}.weight"
            in attention_checkpoint_key_candidates(canonical_key)
        )


def _write_released_checkpoint(path, model):
    path.mkdir(parents=True, exist_ok=True)
    payload = model.config.to_dict()
    payload.pop("transformers_version", None)
    (path / "config.json").write_text(json.dumps(payload))
    state = {name: tensor.contiguous().clone() for name, tensor in model.state_dict().items()}
    save_file(state, str(path / "model.safetensors"), metadata={"format": "pt"})


def test_cpmant_released_checkpoint_round_trip(tmp_path):
    torch.manual_seed(731)
    config = HFCpmAntConfig(
        vocab_size=48,
        hidden_size=32,
        dim_head=8,
        num_attention_heads=4,
        dim_ff=64,
        num_hidden_layers=2,
        prompt_length=3,
        prompt_types=3,
        segment_types=4,
        position_bias_num_buckets=8,
        position_bias_max_distance=32,
        tie_word_embeddings=False,
    )
    reference = HFCpmAntForCausalLM(config).eval()
    released_dir = tmp_path / "released"
    _write_released_checkpoint(released_dir, reference)

    local, info = CpmAntForCausalLM.from_pretrained(released_dir, output_loading_info=True)
    local.eval()
    assert not info["missing_keys"], info["missing_keys"]
    assert not info["unexpected_keys"], info["unexpected_keys"]

    state = local.state_dict()
    for layer in range(2):
        for role in ("q", "k", "v", "out"):
            assert f"cpmant.encoder.layers.{layer}.self_attn.attention.{role}.weight" in state
    assert not any(".project_q." in name or ".attention_out." in name for name in state)

    ids = torch.tensor([[2, 5, 7, 9], [0, 0, 4, 11]])
    with torch.inference_mode():
        expected = reference(ids).logits
        actual = local(ids).logits
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)

    round_trip_dir = tmp_path / "round_trip"
    local.save_pretrained(round_trip_dir)
    saved = load_file(str(round_trip_dir / "model.safetensors"))
    for layer in range(2):
        for released in ("project_q", "project_k", "project_v", "attention_out"):
            assert f"cpmant.encoder.layers.{layer}.self_att.self_attention.{released}.weight" in saved

    restored = CpmAntForCausalLM.from_pretrained(round_trip_dir).eval()
    with torch.inference_mode():
        torch.testing.assert_close(restored(ids).logits, expected, atol=2e-6, rtol=1e-5)
