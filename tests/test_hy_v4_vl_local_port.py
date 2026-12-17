# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import HYV4VLConfig as ReferenceConfig
from transformers import HYV4VLForConditionalGeneration as ReferenceModel
from transformers import HYV4VLImageProcessor as ReferenceImageProcessor
from transformers import HYV4VLVideoProcessor as ReferenceVideoProcessor

from gptqmodel.models.definitions.hy_v4_vl import HYV4VLQModel
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.models.ports.hy_v4_vl import HYV4VLConfig
from gptqmodel.models.ports.hy_v4_vl.processing import HYV4VLImageProcessor, HYV4VLVideoProcessor
from gptqmodel_torch.checkpoint_keys import native_checkpoint_key_mapping


def _runtime_state(model, reference):
    reference_state = reference.state_dict()
    mapping = native_checkpoint_key_mapping(set(model.state_dict()), reference_state.keys())
    return {mapping.get(name, name): value for name, value in reference_state.items()}


def tiny_config():
    return {
        "text_config": {
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "qk_nope_head_dim": 8,
            "qk_rope_head_dim": 8,
            "v_head_dim": 8,
            "q_lora_rank": 16,
            "kv_lora_rank": 8,
            "index_n_heads": 2,
            "index_head_dim": 16,
            "index_topk": 3,
            "indexer_types": ["full", "shared"],
            "mlp_layer_types": ["dense", "sparse"],
            "intermediate_size": 48,
            "moe_intermediate_size": 16,
            "n_routed_experts": 4,
            "num_experts_per_tok": 2,
            "n_group": 1,
            "topk_group": 1,
            "hc_mult": 2,
            "vocab_size": 48,
            "pad_token_id": 0,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [2, 1, 1]},
        },
        "vision_config": {
            "hidden_size": 32,
            "out_hidden_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "patch_size": 4,
            "spatial_merge_size": 2,
            "max_image_size": 16,
            "intermediate_size": 48,
        },
        "image_token_id": 46,
        "video_token_id": 47,
        "attn_implementation": "eager",
    }


@pytest.mark.parametrize("original", ["canonical", "hf_original", "tencent"])
def test_native_weight_formats_real_checkpoint_paths_and_defused_experts(tmp_path, original):
    with torch.random.fork_rng(), torch.inference_mode():
        torch.manual_seed(156)
        reference = ReferenceModel(ReferenceConfig(**tiny_config())).eval()
        reference.save_pretrained(tmp_path, save_original_format=original != "canonical")
        if original == "tencent":
            file = tmp_path / "model.safetensors"
            raw = {
                name.replace(".hc_pre.hc_attn_layer.", ".hc_attn_layer.hc_pre.")
                .replace(".hc_pre.hc_mlp_layer.", ".hc_mlp_layer.hc_pre.")
                .replace(".hc_head.hc_pre.", ".hc_head."): value
                for name, value in load_file(file).items()
            }
            assert "model.layers.0.hc_attn_layer.hc_pre.hc_fn" in raw
            assert "model.hc_head.hc_head_scale" in raw
            save_file(raw, file)
        model, info = HYV4VLQModel.loader.from_pretrained(
            tmp_path, attn_implementation="eager", output_loading_info=True
        )
        assert not any(info.values())
        expected_state = _runtime_state(model, reference)
        assert set(model.state_dict()) == set(expected_state)
        for name, value in expected_state.items():
            torch.testing.assert_close(model.state_dict()[name], value, rtol=0, atol=0)
        model.eval()
        ids = torch.tensor([[1, 3, 7, 9, 8, 12]])
        expected = reference(ids).logits
        torch.testing.assert_close(model(ids).logits, expected, atol=2e-6, rtol=2e-5)
        assert _convert_model_with_defuser(HYV4VLQModel, model, False)
        assert isinstance(
            model.model.language_model.layers[1].mlp.experts.get_submodule("3.gate"), torch.nn.Linear
        )
        torch.testing.assert_close(model(ids).logits, expected, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("modality", ["text", "image", "video"])
def test_image_video_text_oracle_prefill_decode_and_generation(modality):
    with torch.random.fork_rng(), torch.inference_mode():
        torch.manual_seed(52)
        reference = ReferenceModel(ReferenceConfig(**tiny_config())).eval()
        model = HYV4VLQModel.loader.from_config(HYV4VLConfig(**tiny_config()), attn_implementation="eager").eval()
        model.load_state_dict(_runtime_state(model, reference), strict=True)
        inputs = {"input_ids": torch.tensor([[1, 4, 7, 9, 8]])}
        if modality != "text":
            still = modality == "image"
            grid = torch.tensor([[1, 4, 4] if still else [2, 2, 2]])
            pixels = torch.randn(int(grid.prod()), 48)
            token = 46 if still else 47
            ids = torch.tensor([[1] + [token] * (6 if still else 4) + [3, 8]])
            inputs = {
                "input_ids": ids,
                "mm_token_type_ids": ids.eq(token).long() * (1 if still else 2),
                "pixel_values" if still else "pixel_values_videos": pixels,
                modality + "_grid_thw": grid,
            }
            features = model.model.vision_tower(pixels, grid)
            expected = reference.model.vision_tower(pixels, grid)
            torch.testing.assert_close(features.pooler_output, expected.pooler_output, atol=1e-6, rtol=2e-5)
            public_features = getattr(model.model, f"get_{modality}_features")(pixels, grid)
            cached_inputs = {key: value for key, value in inputs.items() if not key.startswith("pixel_values")}
            reused = model(**cached_inputs, mm_encoder_outputs={modality: public_features})
            torch.testing.assert_close(reused.logits, reference(**inputs).logits, atol=2e-6, rtol=2e-5)
        x = model(**inputs, use_cache=True)
        y = reference(**inputs, use_cache=True)
        torch.testing.assert_close(x.logits, y.logits, atol=2e-6, rtol=2e-5)
        next_token = y.logits[:, -1].argmax(-1, keepdim=True)
        torch.testing.assert_close(
            model(next_token, cache=x.cache).logits, reference(next_token, cache=y.cache).logits, atol=2e-6, rtol=2e-5
        )
        torch.testing.assert_close(
            model.generate(**inputs, max_new_tokens=3), reference.generate(**inputs, max_new_tokens=3)
        )


@pytest.mark.parametrize("video", [False, True])
def test_raster_processor_matches_public_oracle(video):
    options = (
        {"patch_size": 2, "merge_size": 2, "do_resize": False, "do_sample_frames": False}
        if video
        else {"patch_size": 2, "merge_size": 2, "do_resize": False}
    )
    frames = torch.arange(3 * 8 * 8).view(3, 8, 8).byte()
    sample = torch.stack([frames, frames + 1]) if video else frames
    actual = (HYV4VLVideoProcessor if video else HYV4VLImageProcessor)(**options)(sample, return_tensors="pt")
    expected = (ReferenceVideoProcessor if video else ReferenceImageProcessor)(**options)(sample, return_tensors="pt")
    for key, value in expected.items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(actual[key], value, atol=0, rtol=0)


@pytest.mark.parametrize("shape", [(2, 48, 64), (5, 49, 96), (2, 64, 224)])
def test_video_resizes_each_frame_under_a_shared_pixel_budget(shape):
    t, h, w = shape
    pixels = torch.arange(t * 3 * h * w).view(t, 3, h, w).byte()
    options = {
        "size": {"shortest_edge": 1024, "longest_edge": 16384},
        "patch_size": 16,
        "merge_size": 2,
        "resample": 1,
        "video_max_image_size": 128,
    }
    expected = ReferenceVideoProcessor(**options)(pixels, return_tensors="pt")
    actual = HYV4VLVideoProcessor(**options)(pixels, return_tensors="pt")
    torch.testing.assert_close(actual.video_grid_thw, expected.video_grid_thw)
    torch.testing.assert_close(actual.pixel_values_videos, expected.pixel_values_videos, atol=0, rtol=0)


def test_bfloat16_checkpoint_preserves_fp32_controls_and_head(tmp_path):
    with torch.random.fork_rng(), torch.inference_mode():
        torch.manual_seed(156)
        ReferenceModel(ReferenceConfig(**tiny_config())).save_pretrained(tmp_path)
        options = {"dtype": torch.bfloat16, "attn_implementation": "eager"}
        model = HYV4VLQModel.loader.from_pretrained(tmp_path, **options)
        reference = ReferenceModel.from_pretrained(tmp_path, **options)
        reference_params = dict(reference.named_parameters())
        mapping = native_checkpoint_key_mapping(
            {name for name, _ in model.named_parameters()}, reference_params
        )
        assert {k: v.dtype for k, v in model.named_parameters()} == {
            mapping.get(k, k): v.dtype for k, v in reference_params.items()
        }
        ids = torch.tensor([[3, 15, 7, 6, 2, 14]])
        torch.testing.assert_close(model(ids).logits, reference(ids).logits, atol=1.5e-3, rtol=1e-2)


@pytest.mark.parametrize("original", ["canonical", "hf_original", "tencent"])
def test_loaded_checkpoint_saves_and_reloads_without_anchor_leaks(tmp_path, original):
    with torch.random.fork_rng(), torch.inference_mode():
        torch.manual_seed(156)
        reference = ReferenceModel(ReferenceConfig(**tiny_config())).eval()
        source = tmp_path / "source"
        reference.save_pretrained(source, save_original_format=original != "canonical")
        if original == "tencent":
            file = source / "model.safetensors"
            raw = {
                name.replace(".hc_pre.hc_attn_layer.", ".hc_attn_layer.hc_pre.")
                .replace(".hc_pre.hc_mlp_layer.", ".hc_mlp_layer.hc_pre.")
                .replace(".hc_head.hc_pre.", ".hc_head."): value
                for name, value in load_file(file).items()
            }
            save_file(raw, file)
        model = HYV4VLQModel.loader.from_pretrained(source, attn_implementation="eager").eval()
        saved = tmp_path / "saved"
        model.save_pretrained(saved)
        assert not any(name.endswith("$") for name in load_file(saved / "model.safetensors"))
        reloaded, info = HYV4VLQModel.loader.from_pretrained(
            saved, output_loading_info=True, attn_implementation="eager"
        )
        assert not any(info.values())
        ids = torch.tensor([[1, 3, 7, 9, 8, 12]])
        torch.testing.assert_close(reloaded(ids).logits, model(ids).logits, atol=0, rtol=0)
