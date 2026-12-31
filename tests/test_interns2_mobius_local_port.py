# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Intern-S2-Mobius fixture, processor, tokenizer and checkpoint behavior."""

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import torch
from PIL import Image
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from gptqmodel import OffloadConfig
from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.ports.interns2_mobius import (
    InternS1Tokenizer,
    InternS2MobiusConfig,
    InternS2MobiusForCausalLM,
    InternS2MobiusForConditionalGeneration,
    InternS2MobiusImageProcessor,
    InternS2MobiusModel,
    InternS2MobiusProcessor,
    InternS2MobiusTextConfig,
    InternS2MobiusVideoProcessor,
    InternS2MobiusVisionConfig,
)
from gptqmodel.models.ports.interns2_mobius.checkpoint_keys import checkpoint_key_for_load
from gptqmodel.models.ports.interns2_mobius.tokenization_interns2_mobius import (
    _DOMAIN_MARKERS,
    _DOMAIN_OFFSETS,
)
from gptqmodel.utils.load_policy import PlacementConfig
from gptqmodel_torch.tokenization.bpe import bytes_to_unicode


FIXTURES = Path(__file__).parent / "fixtures" / "cleanroom" / "interns2_mobius"


def tiny_config():
    config = InternS2MobiusConfig.from_dict(
        json.loads((FIXTURES / "tiny.json").read_text(encoding="utf-8"))
    )
    config._attn_implementation = "eager"
    config.text_config._attn_implementation = "eager"
    config.vision_config._attn_implementation = "eager"
    return config


def fixture_tensors(name):
    return load_file(FIXTURES / name)


@pytest.fixture(scope="module")
def tiny_model():
    model = InternS2MobiusForConditionalGeneration(tiny_config()).eval()
    weights = fixture_tensors("weights.safetensors")
    model.load_state_dict(
        {checkpoint_key_for_load(key): value for key, value in weights.items()},
        strict=True,
    )
    return model


@pytest.fixture(name="tokenizer_assets")
def tokenizer_assets_fixture(tmp_path):
    model = (Path(__file__).parent / "fixtures/tokenizer_engines/interns1.model").read_bytes()
    for name in ("SMILES", "protein", "nucleotide"):
        (tmp_path / f"tokenizer_{name}.model").write_bytes(model)
    vocab = {value: index for index, value in enumerate(bytes_to_unicode().values())}
    (tmp_path / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (tmp_path / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
    tokenizer = InternS1Tokenizer(
        vocab_file=str(tmp_path / "vocab.json"),
        merges_file=str(tmp_path / "merges.txt"),
    )
    tokenizer.save(tmp_path)
    tiny_config().save(tmp_path)
    return tmp_path


@pytest.mark.parametrize("use_cache", [False, True])
def test_fixture_replay_logits_states_padding_and_generation(tiny_model, use_cache):
    inputs = fixture_tensors("inputs.safetensors")
    expected = fixture_tensors("expected.safetensors")
    padding = fixture_tensors("padding.safetensors")
    model = tiny_model

    with torch.inference_mode():
        text = model(input_ids=inputs["text"], use_cache=False).logits
        torch.testing.assert_close(text, expected["text"], atol=3e-5, rtol=2e-5)

        image = model(
            input_ids=inputs["image"],
            pixel_values=inputs["pixels"],
            image_grid_thw=inputs["grid"],
            use_cache=use_cache,
        ).logits
        torch.testing.assert_close(image, expected["image"], atol=3e-5, rtol=2e-5)

        video = model(
            input_ids=inputs["video"],
            pixel_values_videos=inputs["pixels"],
            video_grid_thw=inputs["grid"],
            use_cache=use_cache,
        ).logits
        torch.testing.assert_close(video, expected["video"], atol=3e-5, rtol=2e-5)
        assert torch.isfinite(text).all() and torch.isfinite(image).all() and torch.isfinite(video).all()

        if use_cache:
            return

        prefill = model(input_ids=inputs["text"][:, :4], use_cache=True)
        torch.testing.assert_close(prefill.logits, expected["0.logits"], atol=3e-5, rtol=2e-5)
        cache = prefill.cache
        for index in (0, 1, 2, 4):
            layer = cache.layers[index]
            torch.testing.assert_close(
                layer.conv_states[0], expected[f"0.conv_states.{index}"], atol=1e-5, rtol=1e-5
            )
            torch.testing.assert_close(
                layer.recurrent_states[0], expected[f"0.recurrent_states.{index}"], atol=1e-5, rtol=1e-5
            )
        torch.testing.assert_close(cache.layers[3].keys, expected["0.key_cache.3"], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(cache.layers[3].values, expected["0.value_cache.3"], atol=1e-5, rtol=1e-5)
        assert cache.layers[0].conv_states[0].shape == (1, 32, 4)
        assert cache.layers[0].recurrent_states[0].shape == (1, 2, 8, 8)
        assert cache.layers[3].keys.shape == (1, 1, 4, 32)

        continuation = model(input_ids=inputs["text"][:, 4:5], cache=cache, use_cache=True)
        torch.testing.assert_close(continuation.logits, expected["1.logits"], atol=3e-5, rtol=2e-5)
        cache = continuation.cache
        for index in (0, 1, 2, 4):
            layer = cache.layers[index]
            torch.testing.assert_close(
                layer.conv_states[0], expected[f"1.conv_states.{index}"], atol=1e-5, rtol=1e-5
            )
            torch.testing.assert_close(
                layer.recurrent_states[0], expected[f"1.recurrent_states.{index}"], atol=1e-5, rtol=1e-5
            )
        torch.testing.assert_close(cache.layers[3].keys, expected["1.key_cache.3"], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(cache.layers[3].values, expected["1.value_cache.3"], atol=1e-5,
                                   rtol=1e-5)
        assert cache.layers[3].keys.shape == (1, 1, 5, 32)

        padded = model(
            input_ids=padding["ids"],
            attention_mask=padding["mask"],
            logits_to_keep=2,
            use_cache=False,
        ).logits
        torch.testing.assert_close(padded, padding["last_two"], atol=3e-5, rtol=2e-5)

        for enabled, key in ((False, "generateFalse"), (True, "generateTrue")):
            generated = model.generate(
                input_ids=inputs["text"],
                attention_mask=torch.ones_like(inputs["text"]),
                max_new_tokens=3,
                do_sample=False,
                use_cache=enabled,
                pad_token_id=0,
            )
            assert torch.equal(generated, expected[key])


def test_logits_to_keep_labels_and_exact_input_contract(tiny_model):
    inputs = fixture_tensors("inputs.safetensors")
    ids = inputs["text"]
    with torch.inference_mode():
        full = tiny_model(input_ids=ids, use_cache=False)
        assert tiny_model(input_ids=ids, logits_to_keep=0, use_cache=False).logits.shape == full.logits.shape
        torch.testing.assert_close(
            tiny_model(input_ids=ids, logits_to_keep=2, use_cache=False).logits,
            full.logits[:, -2:],
        )
        torch.testing.assert_close(
            tiny_model(input_ids=ids, logits_to_keep=torch.tensor([1, 3]), use_cache=False).logits,
            full.logits[:, [1, 3]],
        )
        embeddings = tiny_model.get_input_embeddings()(ids)
        torch.testing.assert_close(
            tiny_model(inputs_embeds=embeddings, use_cache=False).logits,
            full.logits,
        )
        labels = ids.clone()
        labels[:, 0] = -100
        output = tiny_model(input_ids=ids, labels=labels, use_cache=False)
        expected = F.cross_entropy(
            output.logits[:, :-1].reshape(-1, output.logits.shape[-1]),
            labels[:, 1:].reshape(-1),
            ignore_index=-100,
        )
        torch.testing.assert_close(output.loss, expected, atol=1e-6, rtol=1e-6)
        assert torch.isfinite(output.loss)

    with pytest.raises(ValueError, match="exactly one"):
        tiny_model()
    with pytest.raises(ValueError, match="exactly one"):
        tiny_model(input_ids=ids, inputs_embeds=embeddings)


def test_state_quant_input_validation_uses_explicit_attributes(tiny_model):
    from gptqmodel.utils.leapquant import LeapQuantConfig

    ids = fixture_tensors("inputs.safetensors")["text"]
    padded_mask = torch.ones_like(ids)
    padded_mask[0, 0] = 0
    language_model = tiny_model.model.language_model
    previous = language_model._gptqmodel_state_quant
    language_model._gptqmodel_state_quant = LeapQuantConfig(rank=2)
    try:
        with pytest.raises(ValueError, match="unpadded"):
            tiny_model(input_ids=ids, attention_mask=padded_mask, use_cache=False)
    finally:
        language_model._gptqmodel_state_quant = previous


def test_multimodal_positions_deltas_and_generation(tiny_model):
    inputs = fixture_tensors("inputs.safetensors")
    model = tiny_model.model
    positions, deltas = model.get_rope_index(
        inputs["image"], None, inputs["grid"], None
    )
    assert positions.tolist() == [
        [[0, 1, 2, 2, 4, 5]],
        [[0, 1, 2, 2, 4, 5]],
        [[0, 1, 2, 3, 4, 5]],
    ]
    assert deltas.tolist() == [[0]]

    padded_ids = torch.cat(
        [torch.zeros(1, 2, dtype=inputs["image"].dtype), inputs["image"]], dim=1
    )
    padded_mask = torch.tensor([[0, 0, 1, 1, 1, 1, 1, 1]])
    positions, deltas = model.get_rope_index(
        padded_ids, None, inputs["grid"], None, attention_mask=padded_mask
    )
    assert positions.tolist() == [
        [[0, 0, 0, 1, 2, 2, 4, 5]],
        [[0, 0, 0, 1, 2, 2, 4, 5]],
        [[0, 0, 0, 1, 2, 3, 4, 5]],
    ]
    assert deltas.tolist() == [[-2]]

    video_ids = torch.tensor([[4, 73, 72, 72, 72, 72, 74, 6]])
    video_grid = torch.tensor([[2, 2, 4]])
    positions, deltas = model.get_rope_index(video_ids, None, None, video_grid)
    assert positions.tolist() == [
        [[0, 1, 2, 2, 4, 4, 6, 7]],
        [[0, 1, 2, 2, 4, 4, 6, 7]],
        [[0, 1, 2, 3, 4, 5, 6, 7]],
    ]
    assert deltas.tolist() == [[0]]

    positions = model.compute_3d_position_ids(
        input_ids=inputs["image"], image_grid_thw=inputs["grid"]
    )
    assert positions.shape == (3, 1, 6)
    with torch.inference_mode():
        output = tiny_model(
            input_ids=inputs["image"],
            pixel_values=inputs["pixels"],
            image_grid_thw=inputs["grid"],
            use_cache=True,
        )
        assert output.cache.get_seq_length() == 6
        assert output.cache.multimodal_rope_delta.tolist() == [[0]]
    continuation = model.compute_3d_position_ids(
        input_ids=torch.tensor([[9]]), cache=output.cache
    )
    assert continuation.tolist() == [[[6]], [[6]], [[6]]]
    assert model.compute_3d_position_ids(input_ids=torch.tensor([[9]]), cache=None) is None

    pixels = torch.randn(16, 24, generator=torch.Generator().manual_seed(91))
    ids = torch.tensor([[5, 73, 71, 71, 71, 71]])
    grid = torch.tensor([[2, 2, 4]])
    positions, deltas = model.get_rope_index(ids, None, grid, None)
    assert positions.tolist() == [
        [[0, 1, 2, 2, 3, 3]],
        [[0, 1, 2, 2, 2, 2]],
        [[0, 1, 2, 3, 2, 3]],
    ]
    assert deltas.tolist() == [[-2]]
    with torch.inference_mode():
        cached = model(
            input_ids=ids, pixel_values=pixels, image_grid_thw=grid, use_cache=True
        )
        next_positions = model.compute_3d_position_ids(
            input_ids=torch.tensor([[9]]), cache=cached.cache
        )
        assert next_positions.tolist() == [[[4]], [[4]], [[4]]]
        generated_cached = tiny_model.generate(
            input_ids=ids,
            pixel_values=pixels,
            image_grid_thw=grid,
            max_new_tokens=3,
            do_sample=False,
            use_cache=True,
            pad_token_id=0,
        )
        generated_uncached = tiny_model.generate(
            input_ids=ids,
            pixel_values=pixels,
            image_grid_thw=grid,
            max_new_tokens=3,
            do_sample=False,
            use_cache=False,
            pad_token_id=0,
        )
        assert torch.equal(generated_cached, generated_uncached)


def test_fourth_position_plane_controls_causal_segments(tiny_model):
    inputs = fixture_tensors("inputs.safetensors")
    positions, _ = tiny_model.model.get_rope_index(
        inputs["image"], None, inputs["grid"], None
    )
    with torch.inference_mode():
        baseline = tiny_model(
            input_ids=inputs["image"],
            pixel_values=inputs["pixels"],
            image_grid_thw=inputs["grid"],
            position_ids=positions,
            use_cache=False,
        ).logits
        matching_fourth_plane = tiny_model(
            input_ids=inputs["image"],
            pixel_values=inputs["pixels"],
            image_grid_thw=inputs["grid"],
            position_ids=torch.cat([positions[:1], positions], dim=0),
            use_cache=False,
        ).logits
        plain_causal_plane = torch.arange(6).view(1, 1, 6).expand(1, 1, 6)
        independent_fourth_plane = tiny_model(
            input_ids=inputs["image"],
            pixel_values=inputs["pixels"],
            image_grid_thw=inputs["grid"],
            position_ids=torch.cat([plain_causal_plane, positions], dim=0),
            use_cache=False,
        ).logits
    torch.testing.assert_close(
        matching_fourth_plane, baseline, atol=3e-5, rtol=2e-5
    )
    assert (independent_fourth_plane[:, 3:] - baseline[:, 3:]).abs().max() > 1e-3


@pytest.mark.parametrize("use_cache", [False, True])
def test_multimodal_generation_logits_match_dense_positions(tiny_model, use_cache):
    ids = torch.tensor([[5, 73, 71, 71, 71, 71]])
    pixels = torch.randn(16, 24, generator=torch.Generator().manual_seed(91))
    grid = torch.tensor([[2, 2, 4]])
    prompt_positions = torch.tensor([
        [[0, 1, 2, 3, 4, 5]],
        [[0, 1, 2, 2, 3, 3]],
        [[0, 1, 2, 2, 2, 2]],
        [[0, 1, 2, 3, 2, 3]],
    ])
    media = {"pixel_values": pixels, "image_grid_thw": grid}
    with torch.inference_mode():
        generated = tiny_model.generate(
            input_ids=ids, max_new_tokens=3, use_cache=use_cache,
            output_logits=True, return_dict_in_generate=True,
            eos_token_id=None, pad_token_id=0, **media,
        )
        for step, logits in enumerate(generated.logits):
            suffix = torch.arange(step).view(1, 1, -1) + torch.tensor([6, 4, 4, 4]).view(4, 1, 1)
            expected = tiny_model(
                input_ids=generated.sequences[:, :ids.size(1) + step],
                position_ids=torch.cat((prompt_positions, suffix), dim=-1),
                use_cache=False, **media,
            ).logits[:, -1]
            torch.testing.assert_close(logits, expected, atol=3e-5, rtol=2e-5)


def test_multimodal_generation_with_beams_and_input_embeddings(tiny_model):
    inputs = fixture_tensors("inputs.safetensors")
    ids = inputs["image"]
    with torch.inference_mode():
        media = {"pixel_values": inputs["pixels"], "image_grid_thw": inputs["grid"]}
        options = {"num_beams": 2, "max_new_tokens": 2, "eos_token_id": None, "pad_token_id": 0}
        expected = tiny_model.generate(input_ids=ids, **media, **options)
        actual = tiny_model.generate(
            inputs_embeds=tiny_model.get_input_embeddings()(ids), **media, **options,
        )
    assert torch.equal(actual, expected[:, ids.size(1):])


def test_multimodal_cache_keeps_its_positions_across_other_requests(tiny_model):
    ids = torch.tensor([[5, 73, 71, 71, 71, 71]])
    pixels = torch.randn(16, 24, generator=torch.Generator().manual_seed(91))
    next_ids = torch.tensor([[9]])
    with torch.inference_mode():
        prefill = tiny_model(
            input_ids=ids, pixel_values=pixels, image_grid_thw=torch.tensor([[2, 2, 4]]),
            use_cache=True,
        )
        tiny_model(input_ids=torch.tensor([[1, 2, 3]]), use_cache=False)
        expected = tiny_model(
            input_ids=next_ids, position_ids=torch.full((3, 1, 1), 4),
            cache=prefill.cache, use_cache=True,
        ).logits
        fresh = tiny_model(
            input_ids=ids, pixel_values=pixels, image_grid_thw=torch.tensor([[2, 2, 4]]),
            use_cache=True,
        )
        tiny_model(input_ids=torch.tensor([[1, 2, 3]]), use_cache=False)
        actual = tiny_model(input_ids=next_ids, cache=fresh.cache, use_cache=True).logits
    torch.testing.assert_close(actual, expected, atol=3e-5, rtol=2e-5)


def test_multimodal_cache_reorders_and_resets_position_offsets(tiny_model):
    ids = torch.tensor([[5, 73, 71, 71, 71, 71], [1, 2, 3, 4, 5, 6]])
    pixels = torch.randn(16, 24, generator=torch.Generator().manual_seed(91))
    media = {"pixel_values": pixels, "image_grid_thw": torch.tensor([[2, 2, 4]])}
    next_ids = torch.tensor([[9], [10]])
    with torch.inference_mode():
        expected_cache = tiny_model(input_ids=ids, use_cache=True, **media).cache
        expected = tiny_model(
            input_ids=next_ids, position_ids=torch.tensor([[[4], [6]]]).expand(3, -1, -1),
            cache=expected_cache, use_cache=True,
        ).logits
        cache = tiny_model(input_ids=ids, use_cache=True, **media).cache
        batch_order = torch.tensor([1, 0])
        cache.reorder_cache(batch_order)
        actual = tiny_model(input_ids=next_ids[batch_order], cache=cache, use_cache=True).logits
        torch.testing.assert_close(actual, expected[batch_order], atol=3e-5, rtol=2e-5)
        cache.reset()
        assert cache.multimodal_rope_delta is None


def test_framework_cache_can_continue_mobius_text(tiny_model):
    framework = pytest.importorskip("transformers.cache_utils")
    ids = fixture_tensors("inputs.safetensors")["text"]
    cache = framework.DynamicCache(config=tiny_model.config.text_config)
    with torch.inference_mode():
        expected = tiny_model(input_ids=ids, use_cache=False).logits[:, -1:]
        prefill = tiny_model(input_ids=ids[:, :-1], cache=cache, use_cache=True)
        actual = tiny_model(input_ids=ids[:, -1:], cache=prefill.cache, use_cache=True).logits
    torch.testing.assert_close(actual, expected, atol=3e-5, rtol=2e-5)


def test_inputs_embeds_substitution_and_placeholder_errors(tiny_model):
    inputs = fixture_tensors("inputs.safetensors")
    ids = inputs["image"]
    embeddings = tiny_model.get_input_embeddings()(ids)
    with torch.inference_mode():
        expected = tiny_model(
            input_ids=ids,
            pixel_values=inputs["pixels"],
            image_grid_thw=inputs["grid"],
            use_cache=False,
        ).logits
        actual = tiny_model(
            inputs_embeds=embeddings,
            pixel_values=inputs["pixels"],
            image_grid_thw=inputs["grid"],
            use_cache=False,
        ).logits
    torch.testing.assert_close(actual, expected, atol=3e-5, rtol=2e-5)

    with pytest.raises(ValueError, match="image features"):
        tiny_model(
            input_ids=torch.tensor([[5, 73, 71, 74, 9]]),
            pixel_values=inputs["pixels"],
            image_grid_thw=inputs["grid"],
            use_cache=False,
        )
    with pytest.raises(ValueError, match="video features"):
        tiny_model(
            input_ids=torch.tensor([[4, 73, 72, 74, 6]]),
            pixel_values_videos=inputs["pixels"],
            video_grid_thw=inputs["grid"],
            use_cache=False,
        )
    with pytest.raises(ValueError, match="image placeholders present"):
        tiny_model(input_ids=inputs["image"], use_cache=False)
    with pytest.raises(ValueError, match="video placeholders present"):
        tiny_model(input_ids=inputs["video"], use_cache=False)


def test_unequal_packed_images_match_separate_processing(tiny_model):
    inputs = fixture_tensors("inputs.safetensors")
    pixels = inputs["pixels"]
    first_grid = inputs["grid"]
    second_grid = torch.tensor([[1, 2, 2]])
    packed_pixels = torch.cat([pixels, pixels[:4]], dim=0)
    packed_grid = torch.cat([first_grid, second_grid], dim=0)
    packed_ids = torch.tensor(
        [
            [4, 73, 71, 71, 74, 6],
            [4, 73, 71, 74, 6, 9],
        ]
    )
    with torch.inference_mode():
        packed = tiny_model(
            input_ids=packed_ids,
            pixel_values=packed_pixels,
            image_grid_thw=packed_grid,
            use_cache=False,
        ).logits
        separate_first = tiny_model(
            input_ids=packed_ids[:1],
            pixel_values=pixels,
            image_grid_thw=first_grid,
            use_cache=False,
        ).logits
        separate_second = tiny_model(
            input_ids=packed_ids[1:],
            pixel_values=pixels[:4],
            image_grid_thw=second_grid,
            use_cache=False,
        ).logits
    torch.testing.assert_close(
        packed,
        torch.cat([separate_first, separate_second], dim=0),
        atol=3e-5,
        rtol=2e-5,
    )


def _write_checkpoint(path, config_payload, tensors):
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps(config_payload), encoding="utf-8")
    save_file(tensors, path / "model.safetensors", {"format": "pt"})


def test_checkpoint_loading_sentinels_roundtrip_and_initialization(tmp_path):
    definition = MODEL_MAP["interns2_mobius"]
    config_payload = json.loads((FIXTURES / "tiny.json").read_text(encoding="utf-8"))
    source = tmp_path / "source"
    _write_checkpoint(source, config_payload, fixture_tensors("weights.safetensors"))
    loaded, info = definition.loader.load(
        str(source), dtype=torch.float32, output_loading_info=True
    )
    assert not info["missing_keys"] and not info["unexpected_keys"] and not info["mismatched_keys"]
    state = loaded.state_dict()
    assert len(state) == 114
    release_keys = {
        "model.language_model.embed_tokens.weight",
        "model.language_model.layers.3.self_attn.q_proj.weight",
        "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight",
        "model.language_model.meta_mlp.0.gate.weight",
        "model.language_model.meta_mlp.0.experts.down_proj",
        "model.visual.blocks.0.attn.qkv.weight",
        "model.visual.blocks.0.attn.proj.weight",
        "model.visual.blocks.0.norm1.weight",
        "model.visual.patch_embed.proj.weight",
        "model.visual.pos_embed.weight",
    }
    assert release_keys.isdisjoint(state)
    canonical_keys = {
        "model.language_model.token_embedding.weight",
        "model.language_model.layers.3.self_attn.q.weight",
        "model.language_model.layers.0.mlp.shared_expert.gate.weight",
        "model.language_model.layers.0.mlp.shared_expert_gate.weight",
        "model.language_model.meta_mlp.0.router.weight",
        "model.language_model.meta_mlp.0.experts.down",
        "model.visual.blocks.0.self_attn.fused_qkv.weight",
        "model.visual.blocks.0.self_attn.out.weight",
        "model.visual.blocks.0.input_layernorm.weight",
        "model.visual.patch_embedding.proj.weight",
        "model.visual.position_embedding.weight",
    }
    assert canonical_keys <= set(state)

    saved = tmp_path / "saved"
    loaded.save(saved)
    saved_state = load_file(saved / "model.safetensors")
    assert set(saved_state) == set(state)
    assert not any("q_proj" in key or "down_proj" in key or "patch_embed." in key for key in saved_state)
    reloaded, reload_info = definition.loader.load(
        str(saved), dtype=torch.float32, output_loading_info=True
    )
    assert not reload_info["missing_keys"] and not reload_info["unexpected_keys"]
    for key, value in state.items():
        torch.testing.assert_close(reloaded.state_dict()[key], value, atol=0, rtol=0)

    weights = fixture_tensors("weights.safetensors")
    weights = {key: value.clone() for key, value in weights.items()}
    weights["lm_head.weight"][7].fill_(12.5)
    weights["model.language_model.meta_mlp.0.gate.weight"][2].fill_(-7.25)
    weights["model.language_model.layers.0.mlp.shared_expert_gate.weight"][0].fill_(0.75)
    weights["model.language_model.meta_mlp.1.experts.gate_up_proj"][1, 0].fill_(3.5)
    weights["model.visual.blocks.0.attn.qkv.weight"][0].fill_(-2.25)
    sentinel = tmp_path / "sentinel"
    _write_checkpoint(sentinel, config_payload, weights)
    sentinel_model = definition.loader.load(str(sentinel), dtype=torch.float32)
    torch.testing.assert_close(
        sentinel_model.lm_head.weight[7], torch.full((32,), 12.5), atol=0, rtol=0
    )
    torch.testing.assert_close(
        sentinel_model.model.language_model.meta_mlp[0].router.weight[2],
        torch.full((32,), -7.25),
        atol=0,
        rtol=0,
    )
    torch.testing.assert_close(
        sentinel_model.model.language_model.layers[0].mlp.shared_expert_gate.weight[0],
        torch.full((32,), 0.75),
        atol=0,
        rtol=0,
    )
    torch.testing.assert_close(
        sentinel_model.model.language_model.meta_mlp[1].experts.gate_up_proj[1, 0],
        torch.full((32,), 3.5),
        atol=0,
        rtol=0,
    )
    torch.testing.assert_close(
        sentinel_model.model.visual.blocks[0].self_attn.fused_qkv.weight[0],
        torch.full((16,), -2.25),
        atol=0,
        rtol=0,
    )

    missing_weights = fixture_tensors("weights.safetensors")
    missing_key = "lm_head.weight"
    gate_key = "model.language_model.layers.0.mlp.shared_expert_gate.weight"
    missing_weights.pop(missing_key)
    missing_weights.pop(gate_key)
    missing = tmp_path / "missing"
    _write_checkpoint(missing, config_payload, missing_weights)
    partial, partial_info = definition.loader.load(
        str(missing), dtype=torch.float32, output_loading_info=True
    )
    assert set(partial_info["missing_keys"]) == {missing_key, gate_key}
    assert not partial_info["unexpected_keys"]
    for key, value in partial.state_dict().items():
        if key in {missing_key, gate_key}:
            assert torch.isfinite(value).all() and value.abs().max() > 0
        else:
            torch.testing.assert_close(value, state[key], atol=0, rtol=0)

    hostile = tmp_path / "hostile"
    hostile_payload = dict(config_payload)
    hostile_payload["auto_map"] = {
        "AutoConfig": "evil.Config",
        "AutoModelForCausalLM": "evil.Model",
    }
    _write_checkpoint(hostile, hostile_payload, fixture_tensors("weights.safetensors"))
    (hostile / "evil.py").write_text("raise AssertionError('checkpoint code ran')\n", encoding="utf-8")
    for trust_remote_code in (False, True):
        model = definition.loader.load(
            str(hostile), dtype=torch.float32, trust_remote_code=trust_remote_code
        )
        assert type(model) is InternS2MobiusForConditionalGeneration


def test_text_only_config_causal_lm_and_loader(tmp_path, tiny_model):
    from gptqmodel.models.definitions.interns2_mobius import InternS2MobiusQModel
    from gptqmodel.models.ports.interns2_mobius import InternS2MobiusTextModel

    definition = MODEL_MAP["interns2_mobius"]
    assert {key for key, value in MODEL_MAP.items() if value is InternS2MobiusQModel} == {
        "interns2_mobius"
    }
    composite_state = tiny_model.state_dict()
    text_state = {
        "model." + key.removeprefix("model.language_model."): value
        for key, value in composite_state.items()
        if key.startswith("model.language_model.")
    }
    text_state["lm_head.weight"] = composite_state["lm_head.weight"]
    payload = json.loads((FIXTURES / "tiny.json").read_text(encoding="utf-8"))["text_config"]
    source = tmp_path / "text_only"
    _write_checkpoint(source, payload, text_state)
    loaded, info = definition.loader.load(
        str(source), dtype=torch.float32, output_loading_info=True
    )
    assert not info["missing_keys"] and not info["unexpected_keys"]
    assert type(loaded.config) is InternS2MobiusTextConfig
    assert type(loaded.model) is InternS2MobiusTextModel
    assert not hasattr(loaded.model, "visual")
    assert set(loaded.state_dict()) == set(text_state)
    wrapper = type("Wrapper", (), {"model": loaded})()
    assert InternS2MobiusQModel.calibration_device_module_paths(wrapper) == (
        "model.token_embedding",
        "model.rotary_emb",
    )

    inputs = fixture_tensors("inputs.safetensors")
    expected = fixture_tensors("expected.safetensors")
    with torch.inference_mode():
        text_logits = loaded(input_ids=inputs["text"], use_cache=False).logits
        torch.testing.assert_close(text_logits, expected["text"], atol=3e-5, rtol=2e-5)
        with pytest.raises(ValueError, match="Text-only"):
            loaded(
                input_ids=inputs["image"],
                pixel_values=inputs["pixels"],
                image_grid_thw=inputs["grid"],
                use_cache=False,
            )
        with pytest.raises(ValueError, match="Text-only"):
            loaded.get_image_features(inputs["pixels"], inputs["grid"])

    saved = tmp_path / "text_saved"
    loaded.save(saved)
    restored, restore_info = definition.loader.load(
        str(saved), dtype=torch.float32, output_loading_info=True
    )
    assert not restore_info["missing_keys"] and not restore_info["unexpected_keys"]
    with torch.inference_mode():
        torch.testing.assert_close(
            restored(input_ids=inputs["text"], use_cache=False).logits,
            text_logits,
            atol=3e-5,
            rtol=2e-5,
        )

    causal = InternS2MobiusForCausalLM(loaded.config).eval()
    causal.load_state_dict(text_state, strict=True)
    with torch.inference_mode():
        torch.testing.assert_close(
            causal(input_ids=inputs["text"], use_cache=False).logits,
            text_logits,
            atol=3e-5,
            rtol=2e-5,
        )
        generated = causal.generate(
            input_ids=inputs["text"],
            attention_mask=torch.ones_like(inputs["text"]),
            max_new_tokens=3,
            do_sample=False,
            pad_token_id=0,
        )
        assert torch.equal(
            generated,
            fixture_tensors("expected.safetensors")["generateTrue"],
        )


def test_tied_text_checkpoint_uses_direct_embedding_owner(tmp_path):
    config = tiny_config().text_config
    config.tie_word_embeddings = True
    model = InternS2MobiusForConditionalGeneration(config).eval()
    embedding = model.get_input_embeddings().weight
    assert model.lm_head.weight is embedding
    with torch.no_grad():
        embedding[9].fill_(0.25)
    model.save(tmp_path)
    restored = MODEL_MAP["interns2_mobius"].loader.load(tmp_path, dtype=torch.float32)
    assert restored.lm_head.weight is restored.get_input_embeddings().weight
    torch.testing.assert_close(restored.lm_head.weight[9], torch.full((config.hidden_size,), 0.25))


def test_processor_image_video_fixtures_and_mm_types(tokenizer_assets, tmp_path):
    processor = InternS2MobiusProcessor.load(
        tokenizer_assets, local_files_only=True
    )
    assert type(processor.tokenizer) is InternS1Tokenizer
    assert type(processor.image_processor) is InternS2MobiusImageProcessor
    assert type(processor.video_processor) is InternS2MobiusVideoProcessor
    assert processor.image_processor.size == {
        "shortest_edge": 65536,
        "longest_edge": 16777216,
    }
    assert processor.video_processor.size == {
        "shortest_edge": 4096,
        "longest_edge": 25165824,
    }
    assert processor.image_processor.merge_size == 2
    assert processor.video_processor.merge_size == 2
    assert processor.image_processor.temporal_patch_size == 2
    assert processor.video_processor.temporal_patch_size == 2
    assert processor.video_processor.do_sample_frames is False
    assert "mm_token_type_ids" in processor.model_input_names

    tokenizer = processor.tokenizer
    image = Image.new("RGB", (256, 256), color=(255, 128, 0))
    prompt = "Hi é中 123 <|vision_start|><|image_pad|><|vision_end|>"
    batch = processor(
        text=prompt,
        images=image,
        return_tensors="pt",
        return_mm_token_type_ids=True,
    )
    expected = load_file(FIXTURES / "processor.safetensors")
    torch.testing.assert_close(batch["pixel_values"], expected["pixel_values"], atol=1e-6, rtol=0)
    assert torch.equal(batch["image_grid_thw"], expected["image_grid_thw"])
    ids = batch["input_ids"][0]
    assert torch.equal(batch["mm_token_type_ids"][0], (ids == 248056).long())
    assert int(batch["mm_token_type_ids"].sum()) == 64
    assert batch["attention_mask"].shape == batch["input_ids"].shape
    assert batch["attention_mask"].all()
    plain_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    assert len(ids) == len(plain_ids) + 63
    assert ids[ids == 248056].numel() == 64

    default_batch = processor(text=prompt, images=image, return_tensors="pt")
    assert "mm_token_type_ids" not in default_batch
    assert default_batch["attention_mask"].all()
    torch.testing.assert_close(
        default_batch["pixel_values"], expected["pixel_values"], atol=1e-6, rtol=0
    )

    video = torch.zeros(2, 3, 64, 64, dtype=torch.uint8)
    video[:, 0] = 255
    video[:, 1] = 128
    video_batch = processor(
        text="<|vision_start|><|video_pad|><|vision_end|>",
        videos=[video],
        return_tensors="pt",
        return_mm_token_type_ids=True,
    )
    expected_video = load_file(FIXTURES / "video.safetensors")
    torch.testing.assert_close(
        video_batch["pixel_values_videos"],
        expected_video["pixel_values_videos"],
        atol=1e-6,
        rtol=0,
    )
    assert torch.equal(video_batch["video_grid_thw"], expected_video["video_grid_thw"])
    assert video_batch["mm_token_type_ids"].count_nonzero() == 0
    assert video_batch["attention_mask"].all()
    video_ids = video_batch["input_ids"][0]
    assert video_ids[-6:].tolist() == [248053, 248057, 248057, 248057, 248057, 248054]
    assert tokenizer.decode(video_ids[:-6]) == "<0.0 seconds>"

    single_frame = video[:1]
    single_batch = processor(
        text="<|vision_start|><|video_pad|><|vision_end|>",
        videos=[single_frame],
        return_tensors="pt",
    )
    assert torch.equal(
        single_batch["video_grid_thw"], torch.tensor([[1, 4, 4]])
    )
    assert single_batch["pixel_values_videos"].shape == (16, 1536)

    saved = tmp_path / "processor"
    processor.save(saved)
    tiny_config().save(saved)
    restored = InternS2MobiusProcessor.load(saved, local_files_only=True)
    again = restored(
        text=prompt,
        images=image,
        return_tensors="pt",
        return_mm_token_type_ids=True,
    )
    for key in batch:
        torch.testing.assert_close(again[key], batch[key], atol=0, rtol=0)


def test_processor_load_translates_token_for_component_loaders(tokenizer_assets, monkeypatch):
    calls = {}
    for name, component in (
        ("config", InternS2MobiusConfig),
        ("tokenizer", InternS1Tokenizer),
        ("image_processor", InternS2MobiusImageProcessor),
        ("video_processor", InternS2MobiusVideoProcessor),
    ):
        original = component.load.__func__

        def spy(cls, *args, _name=name, _original=original, **kwargs):
            calls[_name] = dict(kwargs)
            return _original(cls, *args, **kwargs)

        monkeypatch.setattr(component, "load", classmethod(spy))

    processor = InternS2MobiusProcessor.load(
        tokenizer_assets, local_files_only=True, token="local-test-token"
    )
    assert type(processor.tokenizer) is InternS1Tokenizer
    assert type(processor.image_processor) is InternS2MobiusImageProcessor
    assert type(processor.video_processor) is InternS2MobiusVideoProcessor
    for name in ("config", "image_processor", "video_processor"):
        assert calls[name]["auth"] == "local-test-token"
        assert "token" not in calls[name]
    assert calls["tokenizer"]["token"] == "local-test-token"
    assert "auth" not in calls["tokenizer"]


def test_tokenizer_domain_spans_nfc_and_assets(tokenizer_assets, tmp_path):
    tokenizer = InternS1Tokenizer.load(tokenizer_assets, local_files_only=True)
    smiles_offset = _DOMAIN_OFFSETS["tokenizer_SMILES"]
    protein_offset = _DOMAIN_OFFSETS["tokenizer_protein"]
    nucleotide_offset = _DOMAIN_OFFSETS["tokenizer_nucleotide"]
    assert (smiles_offset, protein_offset, nucleotide_offset) == (248102, 249126, 250150)
    assert _DOMAIN_MARKERS == {
        "<SMILES>": 248094,
        "</SMILES>": 248095,
        "<protein>": 248096,
        "</protein>": 248097,
        "<dna>": 248098,
        "</dna>": 248099,
        "<rna>": 248100,
        "</rna>": 248101,
    }

    def ids(text):
        return tokenizer(text, add_special_tokens=False)["input_ids"]

    decomposed = ids("e\u0301")
    composed = ids("é")
    assert decomposed == composed
    assert tokenizer.decode(composed) == "é"

    explicit = [
        ("<SMILES>CCO</SMILES>", 248094, 248095, smiles_offset, 1024),
        ("<protein>ACD</protein>", 248096, 248097, protein_offset, 1024),
        ("<dna>ACGT</dna>", 248098, 248099, nucleotide_offset, 1024),
        ("<rna>ACG</rna>", 248100, 248101, nucleotide_offset, 1024),
    ]
    for text, begin, end, offset, size in explicit:
        token_ids = ids(text)
        assert token_ids[0] == begin and token_ids[-1] == end
        assert all(offset <= value < offset + size for value in token_ids[1:-1])
        assert tokenizer.decode(token_ids) == text

    smiles = ids("CCCCCCCCCC")
    protein_text = "ACDEFGHIKLMN" * 2 + "ACD"
    protein = ids(protein_text)
    nucleotide = ids("ACGTACGTACGTACGTACGTACGTACGT")
    for token_ids, offset in (
        (smiles, smiles_offset),
        (protein, protein_offset),
        (nucleotide, nucleotide_offset),
    ):
        assert all(offset <= value < offset + 1024 for value in token_ids)
        assert not any(value in _DOMAIN_MARKERS.values() for value in token_ids)
    assert tokenizer.decode(smiles) == "CCCCCCCCCC"
    assert tokenizer.decode(protein) == protein_text
    assert tokenizer.decode(nucleotide) == "ACGT" * 7

    short = ids("ACGT")
    assert all(value < 248094 for value in short)
    protected = "<MOLFORMULA>CCCCCCCCCC</MOLFORMULA>"
    protected_ids = ids(protected)
    assert all(value < 248094 for value in protected_ids)
    assert tokenizer.decode(protected_ids) == protected

    explicit_in_protected = "<MOLFORMULA><SMILES>CCCCCCCCCC</SMILES></MOLFORMULA>"
    nested_ids = ids(explicit_in_protected)
    assert 248094 in nested_ids and 248095 in nested_ids
    assert any(smiles_offset <= value < smiles_offset + 1024 for value in nested_ids)
    assert tokenizer.decode(nested_ids) == explicit_in_protected

    nested = "<protein>ACD<MOLFORMULA>H2O</MOLFORMULA>ACD</protein>"
    nested_ids = ids(nested)
    assert 248096 in nested_ids and 248097 in nested_ids
    assert any(protein_offset <= value < protein_offset + 1024 for value in nested_ids)
    assert tokenizer.decode(nested_ids) == nested

    saved = tmp_path / "tokenizer"
    tokenizer.save(saved)
    restored = InternS1Tokenizer.load(saved, local_files_only=True)
    for text in ("Hi é中 123", "<SMILES>CCO</SMILES>", protected, nested):
        assert restored(text, add_special_tokens=False)["input_ids"] == ids(text)

    missing = tmp_path / "missing"
    missing.mkdir()
    for name in ("vocab.json", "merges.txt", "tokenizer_SMILES.model", "tokenizer_nucleotide.model"):
        (missing / name).write_bytes((tokenizer_assets / name).read_bytes())
    with pytest.raises(RuntimeError, match="tokenizer_protein.model"):
        InternS1Tokenizer(
            vocab_file=str(missing / "vocab.json"),
            merges_file=str(missing / "merges.txt"),
        )

    aliases = tmp_path / "aliases"
    aliases.mkdir()
    for name in ("vocab.json", "merges.txt", "tokenizer_SMILES.model"):
        (aliases / name).write_bytes((tokenizer_assets / name).read_bytes())
    (aliases / "tokenizer_IUPAC.model").write_bytes(
        (tokenizer_assets / "tokenizer_protein.model").read_bytes()
    )
    (aliases / "tokenizer_FASTA.model").write_bytes(
        (tokenizer_assets / "tokenizer_nucleotide.model").read_bytes()
    )
    alias_tokenizer = InternS1Tokenizer.load(aliases, local_files_only=True)
    assert alias_tokenizer("<protein>ACD</protein>", add_special_tokens=False)["input_ids"][1:2] == [
        tokenizer("<protein>ACD</protein>", add_special_tokens=False)["input_ids"][1]
    ]


def test_config_defaults_validation_and_rope_normalization():
    text = InternS2MobiusTextConfig()
    assert text.vocab == 248320
    assert text.layers_hidden == 40
    assert text.attn_heads == 16
    assert text.kv_heads == 2
    assert text.head_dim == 256
    assert text.experts == 256
    assert text.experts_per_token == 8
    assert text.num_blocks == 4
    assert text.max_position_embeddings == 32768
    assert text.eos_token_id is None
    assert text.dtype is None
    assert text.rope_parameters == {
        "rope_type": "default",
        "rope_theta": 10_000_000.0,
        "partial_rotary_factor": 0.25,
        "mrope_section": [11, 11, 10],
        "mrope_interleaved": True,
    }
    assert len(text.layer_types) == 40
    assert text.layer_types == [
        "full_attention" if (index + 1) % 4 == 0 else "linear_attention"
        for index in range(40)
    ]

    vision = InternS2MobiusVisionConfig()
    assert vision.depth == 27
    assert vision.hidden_size == 1152
    assert vision.intermediate_size == 4304
    assert vision.num_heads == 16
    assert vision.num_position_embeddings == 2304
    assert vision.patch_size == 16
    assert vision.spatial_merge_size == 2
    assert vision.temporal_patch_size == 2
    assert vision.out_hidden_size == 3584
    assert vision.rope_parameters == {"rope_theta": 10000.0, "rope_type": "axial"}

    composite = InternS2MobiusConfig()
    assert composite.text_config.vocab == 248320
    assert composite.vision_config is None
    assert composite.image_token_id == 248056
    assert composite.video_token_id == 248057
    assert composite.vision_start_token_id == 248053
    assert composite.vision_end_token_id == 248054

    explicit = InternS2MobiusTextConfig(
        num_hidden_layers=4,
        full_attention_interval=1,
        layer_types=["linear_attention"] * 4,
    )
    assert explicit.layer_types == ["linear_attention"] * 4

    with pytest.raises(ValueError, match="one entry per hidden layer"):
        InternS2MobiusTextConfig(layer_types=["linear_attention"])
    with pytest.raises(ValueError, match="linear_attention"):
        InternS2MobiusTextConfig(num_hidden_layers=2, layer_types=["linear_attention", "bad"])
    with pytest.raises(ValueError, match="full_attention_interval"):
        InternS2MobiusTextConfig(full_attention_interval=0)
    with pytest.raises(ValueError, match="num_blocks"):
        InternS2MobiusTextConfig(num_blocks=0)
    with pytest.raises(ValueError, match="num_experts"):
        InternS2MobiusTextConfig(num_experts=0)
    with pytest.raises(ValueError, match="num_experts_per_tok"):
        InternS2MobiusTextConfig(num_experts=4, num_experts_per_tok=5)

    release = InternS2MobiusTextConfig(
        vocab_size=251392,
        hidden_size=2048,
        num_hidden_layers=40,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        num_experts=2560,
        num_experts_per_tok=8,
        num_blocks=4,
        max_position_embeddings=262144,
        eos_token_id=248044,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10_000_000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [11, 11, 10],
            "mrope_interleaved": True,
        },
    )
    assert release.vocab == 251392
    assert len(release.layer_types) == 40
    assert release.layer_types[3] == "full_attention"
    assert release.layer_types[4] == "linear_attention"
    assert release.experts == 2560 and release.num_blocks == 4
    assert release.eos_token_id == 248044
    assert release.rope_parameters["mrope_section"] == [11, 11, 10]
    assert release.max_position_embeddings == 262144
    release_vision = InternS2MobiusVisionConfig(out_hidden_size=2048)
    assert release_vision.out_hidden_size == 2048


def test_text_only_composite_config_and_vision_omission(tmp_path, tiny_model):
    from gptqmodel.models.definitions.interns2_mobius import InternS2MobiusQModel

    definition = MODEL_MAP["interns2_mobius"]
    payload = json.loads((FIXTURES / "tiny.json").read_text(encoding="utf-8"))
    payload.pop("vision_config")
    state = {
        key: value
        for key, value in tiny_model.state_dict().items()
        if key.startswith("model.language_model.") or key == "lm_head.weight"
    }
    source = tmp_path / "composite_text_only"
    _write_checkpoint(source, payload, state)
    loaded, info = definition.loader.load(
        str(source), dtype=torch.float32, output_loading_info=True
    )
    assert not info["missing_keys"] and not info["unexpected_keys"]
    assert type(loaded.config) is InternS2MobiusConfig
    assert type(loaded.model) is InternS2MobiusModel
    assert loaded.model.visual is None
    assert hasattr(loaded.model.language_model, "meta_mlp")
    assert set(loaded.state_dict()) == set(state)
    wrapper = type("Wrapper", (), {"model": loaded})()
    assert InternS2MobiusQModel.calibration_device_module_paths(wrapper) == (
        "model.language_model.token_embedding",
        "model.language_model.rotary_emb",
    )

    inputs = fixture_tensors("inputs.safetensors")
    expected = fixture_tensors("expected.safetensors")
    with torch.inference_mode():
        text_logits = loaded(input_ids=inputs["text"], use_cache=False).logits
        torch.testing.assert_close(text_logits, expected["text"], atol=3e-5, rtol=2e-5)
    with pytest.raises(ValueError, match="vision tower"):
        loaded.get_image_features(inputs["pixels"], inputs["grid"])
    with pytest.raises(ValueError, match="vision tower"):
        loaded(
            input_ids=inputs["image"],
            pixel_values=inputs["pixels"],
            image_grid_thw=inputs["grid"],
            use_cache=False,
        )


def test_video_inputs_embeds_ignores_processor_zero_mm_types(tiny_model):
    inputs = fixture_tensors("inputs.safetensors")
    expected = fixture_tensors("expected.safetensors")
    ids = inputs["video"]
    embeddings = tiny_model.get_input_embeddings()(ids)
    # The processor marks only image pads as 1; video pads and text are 0.
    processor_mm_types = torch.zeros_like(ids)
    with torch.inference_mode():
        actual = tiny_model(
            inputs_embeds=embeddings,
            pixel_values_videos=inputs["pixels"],
            video_grid_thw=inputs["grid"],
            mm_token_type_ids=processor_mm_types,
            use_cache=False,
        ).logits
    torch.testing.assert_close(actual, expected["video"], atol=3e-5, rtol=2e-5)


def test_cache_reorder_future_isolation_and_fresh_sequence(tiny_model):
    inputs = fixture_tensors("inputs.safetensors")
    ids = inputs["text"]
    other = torch.tensor([[2, 4, 6, 8, 10]])
    with torch.inference_mode():
        full = tiny_model(input_ids=ids, use_cache=False).logits
        prefix = tiny_model(input_ids=ids[:, :3], use_cache=False).logits
        torch.testing.assert_close(prefix, full[:, :3], atol=3e-5, rtol=2e-5)
        mutated = ids.clone()
        mutated[:, 3:] = torch.tensor([[9, 7]])
        mutated_prefix = tiny_model(input_ids=mutated, use_cache=False).logits[:, :3]
        torch.testing.assert_close(mutated_prefix, prefix, atol=3e-5, rtol=2e-5)

        prefill = tiny_model(input_ids=torch.cat([ids, other], dim=0), use_cache=True)
        first = tiny_model(input_ids=ids, use_cache=True).cache
        second = tiny_model(input_ids=other, use_cache=True).cache
        prefill.cache.reorder_cache(torch.tensor([1, 0]))
        combined = tiny_model(
            input_ids=torch.tensor([[5], [3]]), cache=prefill.cache, use_cache=True
        )
        first_next = tiny_model(
            input_ids=torch.tensor([[3]]), cache=first, use_cache=True
        )
        second_next = tiny_model(
            input_ids=torch.tensor([[5]]), cache=second, use_cache=True
        )
        torch.testing.assert_close(
            combined.logits,
            torch.cat([second_next.logits, first_next.logits], dim=0),
            atol=1e-5,
            rtol=1e-5,
        )
        for index in (0, 1, 2, 4):
            torch.testing.assert_close(
                prefill.cache.layers[index].conv_states[0],
                torch.stack(
                    [
                        second.layers[index].conv_states[0][0],
                        first.layers[index].conv_states[0][0],
                    ]
                ),
                atol=1e-5,
                rtol=1e-5,
            )
            torch.testing.assert_close(
                prefill.cache.layers[index].recurrent_states[0],
                torch.stack(
                    [
                        second.layers[index].recurrent_states[0][0],
                        first.layers[index].recurrent_states[0][0],
                    ]
                ),
                atol=1e-5,
                rtol=1e-5,
            )
        torch.testing.assert_close(
            prefill.cache.layers[3].keys,
            torch.cat([second.layers[3].keys, first.layers[3].keys], dim=0),
            atol=1e-5,
            rtol=1e-5,
        )
        torch.testing.assert_close(
            prefill.cache.layers[3].values,
            torch.cat([second.layers[3].values, first.layers[3].values], dim=0),
            atol=1e-5,
            rtol=1e-5,
        )
        fresh = tiny_model(input_ids=ids, use_cache=False).logits
        torch.testing.assert_close(fresh, full, atol=0, rtol=0)


def _write_tokenizer_assets(path):
    model = (Path(__file__).parent / "fixtures/tokenizer_engines/interns1.model").read_bytes()
    for name in ("SMILES", "protein", "nucleotide"):
        (path / f"tokenizer_{name}.model").write_bytes(model)
    vocab = {value: index for index, value in enumerate(bytes_to_unicode().values())}
    (path / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (path / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")


@pytest.mark.parametrize("subfolder", ["", "nested/assets"], ids=["root", "subfolder"])
def test_public_gptqmodel_load_owned_components(tmp_path, subfolder):
    from gptqmodel import DtypeConfig, GPTQModel, HubConfig, PlacementConfig, RemoteCodeConfig

    root = tmp_path / "public_load"
    source = root / subfolder
    payload = json.loads((FIXTURES / "tiny.json").read_text(encoding="utf-8"))
    _write_checkpoint(source, payload, fixture_tensors("weights.safetensors"))
    _write_tokenizer_assets(source)
    tokenizer = InternS1Tokenizer(
        vocab_file=str(source / "vocab.json"),
        merges_file=str(source / "merges.txt"),
    )
    tokenizer.pad_token = tokenizer.convert_ids_to_tokens(0)
    tokenizer.save(source)
    processor = InternS2MobiusProcessor.load(source, local_files_only=True)
    processor.image_processor.merge_size = 3
    processor.video_processor.merge_size = 4
    processor.chat_template = "Selected template"
    processor.save(source)
    if subfolder:
        InternS2MobiusImageProcessor().save(root)
        InternS2MobiusVideoProcessor().save(root)
        (root / "chat_template.jinja").write_text("Root template", encoding="utf-8")

    loaded = GPTQModel.load(
        str(root), placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32),
        hub=HubConfig(subfolder=subfolder, offline=True),
        auth="local-test-token", remote=RemoteCodeConfig(model=False, tokenizer=False),
    )
    assert type(loaded.model) is InternS2MobiusForConditionalGeneration
    assert type(loaded.processor) is InternS2MobiusProcessor
    assert type(loaded.processor.tokenizer) is InternS1Tokenizer
    assert type(loaded.tokenizer.tokenizer) is InternS1Tokenizer
    assert loaded.processor.image_processor.merge_size == 3
    assert loaded.processor.video_processor.merge_size == 4
    assert loaded.processor.chat_template == "Selected template"
    assert loaded.model.config.text_config.pad_token_id == 0

    inputs = fixture_tensors("inputs.safetensors")
    expected = fixture_tensors("expected.safetensors")
    with torch.inference_mode():
        logits = loaded.model(input_ids=inputs["text"], use_cache=False).logits
    torch.testing.assert_close(logits, expected["text"], atol=3e-5, rtol=2e-5)


def test_lazy_checkpoint_source_maps_released_keys(tmp_path):
    from gptqmodel import BACKEND, DtypeConfig, EagerAttn, GPTQModel
    from gptqmodel.quantization.config import AWQConfig
    from gptqmodel.weight_loader.source import materialize_all_meta_from_source

    source = tmp_path / "lazy_source"
    payload = json.loads((FIXTURES / "tiny.json").read_text(encoding="utf-8"))
    _write_checkpoint(source, payload, fixture_tensors("weights.safetensors"))
    _write_tokenizer_assets(source)
    tokenizer = InternS1Tokenizer(
        vocab_file=str(source / "vocab.json"),
        merges_file=str(source / "merges.txt"),
    )
    tokenizer.pad_token = tokenizer.convert_ids_to_tokens(0)
    tokenizer.save(source)
    processor = InternS2MobiusProcessor.load(source, local_files_only=True)
    processor.save(source)

    loaded = GPTQModel.load(
        str(source),
        quantization=AWQConfig(
            placement=PlacementConfig(device="cpu"),
            group_size=4,
            fallback=None,
            offload=OffloadConfig(enabled=True, path=str(tmp_path / 'offload')),
        ),
        backend=BACKEND.TORCH,
        dtypes=DtypeConfig(compute=torch.float16),
        attn=EagerAttn(),
    )
    assert loaded.checkpoint_source is not None
    materialize_all_meta_from_source(loaded.model, loaded.checkpoint_source)

    reference = InternS2MobiusForConditionalGeneration(tiny_config()).eval()
    reference.load_state_dict(
        {
            checkpoint_key_for_load(key): value
            for key, value in fixture_tensors("weights.safetensors").items()
        },
        strict=True,
    )
    loaded_state = loaded.model.state_dict()
    reference_state = reference.state_dict()
    assert set(loaded_state) == set(reference_state)
    for key, value in reference_state.items():
        actual = loaded_state[key]
        torch.testing.assert_close(actual, value.to(actual.dtype), atol=0, rtol=0)


def test_gptq_tiny_calibration_pack_save_reload_and_generate(tmp_path, monkeypatch):
    from gptqmodel import BACKEND, DtypeConfig, EagerAttn, GPTQModel, PlacementConfig
    from gptqmodel.models.ports.interns2_mobius.modeling_interns2_mobius import InternS2MobiusDecoderLayer
    from gptqmodel.nn_modules.qlinear import BaseQuantLinear
    from gptqmodel.quantization.config import CalibrationConfig, GPTQConfig

    source = tmp_path / "gptq_source"
    payload = json.loads((FIXTURES / "tiny.json").read_text(encoding="utf-8"))
    _write_checkpoint(source, payload, fixture_tensors("weights.safetensors"))
    _write_tokenizer_assets(source)
    tokenizer = InternS1Tokenizer(
        vocab_file=str(source / "vocab.json"),
        merges_file=str(source / "merges.txt"),
    )
    tokenizer.pad_token = tokenizer.convert_ids_to_tokens(0)
    tokenizer.save(source)
    processor = InternS2MobiusProcessor.load(source, local_files_only=True)
    processor.save(source)

    wrapper = GPTQModel.load(
        str(source),
        quantization=GPTQConfig(
            bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=False)
        ),
        backend=BACKEND.TORCH,
        dtypes=DtypeConfig(compute=torch.float16),
        attn=EagerAttn(),
    )
    ids = torch.tensor([[4, 6, 8, 10, 12]])
    calibration = [
        {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
        for _ in range(2)
    ]
    banks = wrapper.model.model.language_model.meta_mlp
    visited = set()
    forward = InternS2MobiusDecoderLayer.forward

    def check_bank(layer, *args, bank=None, **kwargs):
        assert bank is banks[layer.layer_idx % len(banks)]
        assert not bank.router.weight.is_meta
        visited.add(layer.layer_idx)
        return forward(layer, *args, bank=bank, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(InternS2MobiusDecoderLayer, "forward", check_bank)
        wrapper.quantize(
            CalibrationConfig(dataset=calibration, batch_size=1, min_length=1),
            backend=BACKEND.TORCH,
        )
    assert {0, 1, 2, 3}.issubset(visited)
    with torch.inference_mode():
        before = wrapper.model(input_ids=ids, use_cache=False).logits
        generated_before = wrapper.model.generate(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=3,
            do_sample=False,
            pad_token_id=0,
        )
    assert torch.isfinite(before).all()
    quantized = {
        name
        for name, module in wrapper.model.named_modules()
        if isinstance(module, BaseQuantLinear)
    }
    assert quantized
    assert not any(
        name.startswith("model.visual.") or ".meta_mlp." in name
        for name in quantized
    )

    packed = tmp_path / "packed"
    wrapper.save(str(packed))
    restored = GPTQModel.load(
        str(packed),
        placement=PlacementConfig(device="cpu"),
        backend=BACKEND.TORCH,
        dtypes=DtypeConfig(compute=torch.float16),
        attn=EagerAttn(),
    )
    with torch.inference_mode():
        after = restored.model(input_ids=ids, use_cache=False).logits
        generated_after = restored.model.generate(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=3,
            do_sample=False,
            pad_token_id=0,
        )
    torch.testing.assert_close(after, before, atol=0, rtol=0)
    assert torch.equal(generated_after, generated_before)


def test_external_bank_reuse_and_distinct_bank_routers(tiny_model):
    language_model = tiny_model.model.language_model
    banks = language_model.meta_mlp
    assert len(banks) == tiny_model.config.text_config.num_blocks == 2
    assert banks[0] is not banks[1]
    assert banks[0].router is not banks[1].router
    assert banks[0].experts is not banks[1].experts
    assert not any(hasattr(layer, "meta_mlp") for layer in language_model.layers)

    visits = []
    handles = [
        bank.register_forward_pre_hook(
            lambda module, args, index=index: visits.append(index)
        )
        for index, bank in enumerate(banks)
    ]
    try:
        ids = fixture_tensors("inputs.safetensors")["text"]
        with torch.inference_mode():
            tiny_model(input_ids=ids, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    # Layers 0..4 are routed and read bank index modulo num_blocks.
    assert visits == [0, 1, 0, 1, 0]


def test_port_runs_without_transformers():
    program = """
        import importlib.abc
        import json
        import sys
        from pathlib import Path

        class BlockTransformers(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "transformers" or fullname.startswith("transformers."):
                    raise ImportError(f"blocked {fullname}")
                return None

        sys.meta_path.insert(0, BlockTransformers())
        import torch
        from gptqmodel.models.ports.interns2_mobius import (
            InternS2MobiusConfig,
            InternS2MobiusForConditionalGeneration,
        )

        config_path = Path(sys.argv[1])
        config = InternS2MobiusConfig.from_dict(json.loads(config_path.read_text()))
        config._attn_implementation = "eager"
        config.text_config._attn_implementation = "eager"
        config.vision_config._attn_implementation = "eager"
        model = InternS2MobiusForConditionalGeneration(config).eval()
        with torch.inference_mode():
            logits = model(input_ids=torch.tensor([[4, 6, 8, 10, 12]]), use_cache=False).logits
        assert logits.shape == (1, 5, 80)
        assert torch.isfinite(logits).all()
        assert not any(
            name == "transformers" or name.startswith("transformers.")
            for name in sys.modules
        )
        print("INTERNS2_WITHOUT_TRANSFORMERS_OK")
    """
    repo = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(repo), env.get("PYTHONPATH")])
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent(program),
            str(FIXTURES / "tiny.json"),
        ],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0 and "INTERNS2_WITHOUT_TRANSFORMERS_OK" in result.stdout, (
        f"stdout:\n{result.stdout[-4000:]}\nstderr:\n{result.stderr[-4000:]}"
    )


def test_tokenizer_auto_detection_priority(tokenizer_assets):
    tokenizer = InternS1Tokenizer.load(tokenizer_assets, local_files_only=True)
    smiles_offset = _DOMAIN_OFFSETS["tokenizer_SMILES"]
    protein_offset = _DOMAIN_OFFSETS["tokenizer_protein"]
    nucleotide_offset = _DOMAIN_OFFSETS["tokenizer_nucleotide"]

    def ids(text):
        return tokenizer(text, add_special_tokens=False)["input_ids"]

    # A long pure-carbon SMILES is valid at length >= 10 and must stay SMILES
    # rather than being re-detected as a 27+ nucleotide/protein run.
    long_smiles = "C" * 30
    long_ids = ids(long_smiles)
    assert all(smiles_offset <= value < smiles_offset + 1024 for value in long_ids)
    assert not any(nucleotide_offset <= value < nucleotide_offset + 1024 for value in long_ids)
    assert tokenizer.decode(long_ids) == long_smiles

    # A 27+ pure ATCGU run is excluded from protein and routed to nucleotides.
    nucleotide = "ACGT" * 7
    nucleotide_ids = ids(nucleotide)
    assert all(
        nucleotide_offset <= value < nucleotide_offset + 1024
        for value in nucleotide_ids
    )
    assert not any(protein_offset <= value < protein_offset + 1024 for value in nucleotide_ids)

    protein = "ACDEFGHIKLMNPQ" * 2
    protein_ids = ids(protein)
    assert all(protein_offset <= value < protein_offset + 1024 for value in protein_ids)
    assert tokenizer.decode(protein_ids) == protein


def test_cached_second_image_matches_full_prompt(tiny_model):
    ids = torch.tensor([[5, 73, 71, 71, 71, 71]])
    grid = torch.tensor([[2, 2, 4]])
    pixels = torch.randn(32, 24, generator=torch.Generator().manual_seed(91))
    with torch.inference_mode():
        expected = tiny_model(
            attention_mask=torch.ones(1, 12, dtype=torch.long),
            input_ids=ids.repeat(1, 2), pixel_values=pixels, image_grid_thw=grid.repeat(2, 1), use_cache=False,
        ).logits[:, ids.size(1):]
        first = tiny_model(
            input_ids=ids, attention_mask=torch.ones_like(ids), pixel_values=pixels[:16], image_grid_thw=grid, use_cache=True,
        )
        second = tiny_model(
            attention_mask=torch.ones(1, 12, dtype=torch.long),
            input_ids=ids, pixel_values=pixels[16:], image_grid_thw=grid, cache=first.cache, use_cache=True,
        )
        torch.testing.assert_close(second.logits, expected, atol=3e-5, rtol=2e-5)
        assert second.cache.multimodal_rope_delta.item() == -4
        token = torch.tensor([[9]])
        continued = tiny_model(input_ids=token, cache=second.cache, use_cache=True)
        full_ids = torch.cat([ids, ids, token], dim=1)
        full = tiny_model(
            input_ids=full_ids, attention_mask=torch.ones_like(full_ids),
            pixel_values=pixels, image_grid_thw=grid.repeat(2, 1), use_cache=False,
        )
    torch.testing.assert_close(continued.logits, full.logits[:, -1:], atol=3e-5, rtol=2e-5)
