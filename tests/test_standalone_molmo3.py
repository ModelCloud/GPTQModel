# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
import torch
from datashoal import SafeTensors

from gptqmodel_torch import load_checkpoint
from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_checkpoint
from tests.test_standalone_beam import unpack_weights


def _reference():
    from gptqmodel.models.ports.molmo3.modeling_molmo3 import Molmo3ForConditionalGeneration
    from tests.test_molmo3_port import tiny_molmo3_config

    config = tiny_molmo3_config()
    config.architectures = ["Molmo3ForConditionalGeneration"]
    model = Molmo3ForConditionalGeneration._from_config(config, attn_implementation="eager").eval()
    rng = torch.Generator().manual_seed(414)
    for name, parameter in sorted(model.named_parameters()):
        center = 1.0 if name.endswith("norm.weight") else 0.0
        parameter.copy_(torch.rand(parameter.shape, generator=rng) * 0.3 - 0.15 + center)
    return model


def _write_source(directory, model):
    directory.mkdir()
    config = model.config.to_dict()
    config["auto_map"] = {"AutoModelForImageTextToText": "must_not_import.Model"}
    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
    state = dict(model.state_dict())
    for layer in range(config["text_config"]["num_hidden_layers"]):
        current = f"model.language_model.layers.{layer}."
        original = f"model.transformer.blocks.{layer}."
        state[original + "att_proj.weight"] = torch.cat([
            state.pop(current + f"self_attn.{part}.weight") for part in "qkv"
        ])
        state[original + "ff_proj.weight"] = torch.cat([
            state.pop(current + f"mlp.{part}.weight") for part in ("up", "gate")
        ])
    for canonical, original in {
        "model.vision_tower.layers.0.self_attn.k.weight": "model.vit.transformer.resblocks.0.attention.wk.weight",
        "model.multi_modal_projector.positional_embeddings.bias": "model.connector.positional_embeddings.bias",
        "model.patch_position_embedding.proj.weight": "model.subpatch_pos_embed.proj.weight",
        "model.language_model.layers.0.input_layernorm.weight": "model.transformer.blocks.0.attn_norm.weight",
        "model.grounding.head.pooled_patch_q_proj.weight": "model.patch_q.weight",
    }.items():
        state[original] = state.pop(canonical)
    for name in list(state):
        release = name
        if ".vision_tower.layers." in name:
            release = release.replace(".mlp.up.", ".mlp.fc1.").replace(".mlp.down.", ".mlp.fc2.")
        release = release.replace(
            "model.grounding.image_encoder.subpatch_location_k_mlp.subpatch_gate_up_proj.",
            "model.subpatch_loc_k.w_in1.",
        ).replace(
            "model.grounding.image_encoder.subpatch_location_k_mlp.pooled_patch_gate_up_proj.",
            "model.subpatch_loc_k.w_in2.",
        ).replace(
            "model.grounding.image_encoder.subpatch_location_k_mlp.down.",
            "model.subpatch_loc_k.w_out.",
        )
        if release != name:
            state[release] = state.pop(name)
    base, extra = state.pop("model.language_model.token_embedding.weight").split((60, 4))
    state.update({"model.transformer.wte.embedding": base, "model.transformer.wte.new_embedding": extra})
    SafeTensors.save(directory / "model.safetensors", state, metadata={"format": "pt"})


def _to_oracle_names(weights):
    renamed = {}
    for name, value in weights.items():
        target = name
        if ".vision_tower.layers." in name:
            target = target.replace(".mlp.fc1.", ".mlp.up.").replace(".mlp.fc2.", ".mlp.down.")
        target = target.replace(
            "model.grounding.image_encoder.subpatch_location_k_mlp.down_proj.",
            "model.grounding.image_encoder.subpatch_location_k_mlp.down.",
        )
        renamed[target] = value
    return renamed


def _media(device):
    # An image with low/full resolution slots, followed by two video frames.
    ids = torch.tensor([[6, 56, 57, 53, 55, 54, 58, 55, 59, 58, 55, 59, 9]], device=device)
    values = {
        "mm_token_type_ids": torch.tensor([[0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 0]], device=device),
        "pixel_values": torch.linspace(-1, 1, 4 * 4 * 12, device=device).reshape(4, 4, 12),
        "image_token_pooling": torch.tensor([[0, -1, 1], [4, 6, 7], [0, 2, -1], [4, -1, 7]], device=device),
        "image_grids": torch.tensor([[1, 1, 1, 1], [2, 1, 0, 0]], device=device),
        "image_num_crops": torch.tensor([2, 2], device=device),
        "image_position_ids": torch.tensor([
            [time, y, x] for time in range(4) for y in range(2) for x in range(2)
        ], device=device).reshape(4, 4, 3),
    }
    return ids, values


def _tokens(oracle, prompt, media, count):
    logits = oracle(prompt, use_cache=True, **media)
    generated = []
    for _ in range(count):
        new = logits.logits[:, -1].argmax(-1, keepdim=True)
        generated.append(new.item())
        logits = oracle(new, cache=logits.cache, use_cache=True)
    return generated


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable",
))])
@pytest.mark.parametrize("fmt", ["gemm", "gptq_v2"])
@torch.inference_mode()
def test_molmo3_packed_visual_generation_and_cache(tmp_path, device, fmt):
    oracle = _reference()
    source, packed = tmp_path / "source", tmp_path / "packed"
    _write_source(source, oracle)
    quantize_checkpoint(source, packed, group_size=16, checkpoint_format=fmt)
    exported = dict(checkpoint_tensors(packed))
    assert sum(name.endswith(".qweight") for name in exported) == 14
    expected = oracle.state_dict()
    assert torch.equal(exported["model.grounding.head.pooled_patch_q_proj.weight"], expected["model.grounding.head.pooled_patch_q_proj.weight"])
    assert torch.equal(
        exported["model.language_model.token_embedding.weight"],
        expected["model.language_model.token_embedding.weight"],
    )
    projections = _to_oracle_names(unpack_weights(exported, fmt, 16, torch.float32))
    expected.update(projections)
    oracle.load_state_dict(expected, strict=True)
    oracle.to(device)
    model = load_checkpoint(packed, device=device, dtype=torch.float32)
    text = torch.tensor([[3, 4, 5, 6, 7, 62, 9]], device=device)
    media, values = _media(device)
    actual = model(media, **values, use_cache=True)
    expected = oracle(media, **values, use_cache=True)
    torch.testing.assert_close(actual.logits, expected.logits, atol=3e-6, rtol=3e-5)
    assert (actual.logits - model(media, **(values | {"mm_token_type_ids": None})).logits).abs().max() > 5e-4
    assert actual.cache.get_seq_length() == media.size(1)
    torch.testing.assert_close(model(text).logits, oracle(text).logits, atol=3e-6, rtol=3e-5)
    for token in text.split(2, dim=1):
        actual = model(token, cache=actual.cache, use_cache=True)
        expected = oracle(token, cache=expected.cache, use_cache=True)
        torch.testing.assert_close(actual.logits, expected.logits, atol=3e-6, rtol=3e-5)

    dispatch = model.continuous_dispatch(page_size=2, max_batch_size=3)
    requests = {"text": (text, {}), "media": (media, values), "other": (media, values | {"pixel_values": -values["pixel_values"]})}
    for name, (ids, inputs) in requests.items():
        dispatch.submit(name, ids.flatten().tolist(), max_new_tokens=3, processor_inputs=inputs or None)
    generated = {name: [] for name in requests}
    for _ in range(20):
        for name, token, finished in dispatch.step():
            generated[name].append(token)
            assert finished == (len(generated[name]) == 3)
        if all(len(tokens) == 3 for tokens in generated.values()):
            break
    assert generated == {name: _tokens(oracle, ids, inputs, 3) for name, (ids, inputs) in requests.items()}
    dispatch.submit("shared", text.flatten().tolist(), max_new_tokens=1)
    dispatch._admit()
    assert dispatch._active["shared"].position >= 4

    with pytest.raises(ValueError, match="corresponding visual"):
        model(media, **(values | {"image_token_pooling": values["image_token_pooling"] + 8}))
    with pytest.raises(ValueError, match="grounding feedback"):
        model(media, **values, grounding_indices=torch.zeros((*media.shape, 3), dtype=torch.long, device=device))


@torch.inference_mode()
def test_molmo3_text_calibration_preserves_vision_weights(tmp_path):
    source, packed = tmp_path / "source", tmp_path / "packed"
    oracle = _reference()
    _write_source(source, oracle)
    quantize_checkpoint(
        source, packed, checkpoint_format="gptq_v2", group_size=16, desc_act=True,
        calibration_data=[[i * 3 % 49 + 1 for i in range(32)], [i * 5 % 47 + 3 for i in range(29)]],
    )
    weights = dict(checkpoint_tensors(packed))
    assert sum(name.endswith(".g_idx") for name in weights) == 14
    torch.testing.assert_close(weights["model.vision_tower.patch_embedding.weight"], oracle.model.vision_tower.patch_embedding.weight)
    unpacked = _to_oracle_names(unpack_weights(weights, "gptq_v2", 16, torch.float32))
    oracle.load_state_dict(oracle.state_dict() | unpacked, strict=True)
    native = load_checkpoint(packed, device="cpu", dtype=torch.float32)
    ids, media = _media("cpu")
    torch.testing.assert_close(native(ids, **media).logits, oracle(ids, **media).logits, atol=3e-6, rtol=3e-5)
