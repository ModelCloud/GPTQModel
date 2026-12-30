# SPDX-License-Identifier: Apache-2.0
import math

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import HYV4VLConfig as ReferenceConfig
from transformers import HYV4VLForConditionalGeneration as ReferenceModel
from transformers import HYV4VLImageProcessor as ReferenceImageProcessor
from transformers import HYV4VLTextConfig as ReferenceTextConfig
from transformers import HYV4VLVideoProcessor as ReferenceVideoProcessor
from transformers import HYV4VLVisionConfig as ReferenceVisionConfig
from transformers.models.hy_v4_vl.modeling_hy_v4_vl import HYV4VLAttention as ReferenceAttention
from transformers.models.hy_v4_vl.modeling_hy_v4_vl import HYV4VLVisionModel as ReferenceVisionModel

from gptqmodel.models.definitions.hy_v4_vl import HYV4VLQModel
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.models.ports.hy_v4_vl import HYV4VLConfig, HYV4VLTextConfig, HYV4VLVisionConfig
from gptqmodel.models.ports.hy_v4_vl.modeling import HYV4VLVisionModel, _IndexedAttn
from gptqmodel.models.ports.hy_v4_vl.processing import HYV4VLImageProcessor, HYV4VLVideoProcessor
from gptqmodel.models.ports.runtime import create_causal_mask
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
        model, info = HYV4VLQModel.loader.load(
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
        model = HYV4VLQModel.loader.build(HYV4VLConfig(**tiny_config()), attn_implementation="eager").eval()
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
        model = HYV4VLQModel.loader.load(tmp_path, **options)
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
        model = HYV4VLQModel.loader.load(source, attn_implementation="eager").eval()
        saved = tmp_path / "saved"
        model.save(saved)
        assert not any(name.endswith("$") for name in load_file(saved / "model.safetensors"))
        reloaded, info = HYV4VLQModel.loader.load(
            saved, output_loading_info=True, attn_implementation="eager"
        )
        assert not any(info.values())
        ids = torch.tensor([[1, 3, 7, 9, 8, 12]])
        torch.testing.assert_close(reloaded(ids).logits, model(ids).logits, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_indexed_attention_matches_reference_with_yarn_and_fp32_sinks(dtype):
    config = {
        "vocab_size": 48,
        "hidden_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "qk_nope_head_dim": 8,
        "qk_rope_head_dim": 8,
        "v_head_dim": 8,
        "q_lora_rank": 16,
        "kv_lora_rank": 8,
        "intermediate_size": 48,
        "moe_intermediate_size": 16,
        "n_routed_experts": 4,
        "num_experts_per_tok": 2,
        "n_group": 1,
        "topk_group": 1,
        "hc_mult": 2,
        "mlp_layer_types": ["dense", "dense"],
        "index_n_heads": 2,
        "index_head_dim": 16,
        "index_topk": 3,
        "indexer_types": ["full", "shared"],
        "rope_parameters": {
            "rope_type": "yarn",
            "rope_theta": 10000.0,
            "mrope_section": [2, 1, 1],
            "factor": 4.0,
            "mscale_all_dim": 1.0,
        },
        "learnable_sink_init": 0.25,
        "attention_bias": False,
        "attention_dropout": 0.0,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }
    local_config = HYV4VLTextConfig(**config, attn_implementation="eager")
    reference_config = ReferenceTextConfig(**config, attn_implementation="eager")
    local = _IndexedAttn(local_config, 1).eval()
    reference = ReferenceAttention(reference_config, 1).eval()

    reference_state = reference.state_dict()
    state = {}
    for name, value in reference_state.items():
        if name.startswith("o_proj."):
            name = "out." + name[len("o_proj.") :]
        elif name.startswith("gate_proj."):
            name = "gate." + name[len("gate_proj.") :]
        state[name] = value
    assert set(state) == set(local.state_dict())
    local.load_state_dict(state)

    expected_scaling = (16**-0.5) * (1 + 0.1 * math.log(4.0)) ** 2
    assert local.scaling == pytest.approx(expected_scaling)

    local.to(dtype)
    reference.to(dtype)
    local.sinks.data = local.sinks.data.float()
    reference.sinks.data = reference.sinks.data.float()

    torch.manual_seed(17)
    batch, length = 2, 7
    hidden = torch.randn(batch, length, 32, dtype=dtype)
    cos = torch.randn(batch, length, 4, dtype=dtype)
    sin = torch.randn(batch, length, 4, dtype=dtype)
    embedding = (torch.cat((cos, cos), -1), torch.cat((sin, sin), -1))
    mask = create_causal_mask(
        config=local_config,
        inputs_embeds=hidden,
        attention_mask=None,
        cache=None,
        allow_is_causal_skip=False,
    )
    indices = torch.full((batch, length, 3), -1, dtype=torch.int64)
    for query in range(length):
        count = min(3, query + 1)
        indices[:, query, :count] = torch.arange(query - count + 1, query + 1)

    with torch.inference_mode():
        actual, actual_indices = local(hidden, mask, embedding, None, None, indices)
        expected, _, expected_indices = reference(
            hidden,
            embedding,
            None,
            cache=None,
            position_ids=None,
            prev_topk_indices=indices,
        )
    torch.testing.assert_close(actual_indices, expected_indices)
    torch.testing.assert_close(actual.float(), expected.float(), atol=1e-5, rtol=0)


@pytest.mark.parametrize("mask_kind", ["boolean", "negative_inf", "dtype_min"])
def test_indexed_attention_preserves_bias_and_visibility(mask_kind):
    from gptqmodel.models.ports.hy_v4_vl.modeling import apply_rotary_pos_emb_interleave

    config = {
        **tiny_config()["text_config"],
        "learnable_sink_init": 0.25,
    }
    local_config = HYV4VLTextConfig(**config, attn_implementation="eager")
    local = _IndexedAttn(local_config, 1).eval()

    torch.manual_seed(17)
    batch, length = 2, 7
    hidden = torch.randn(batch, length, 32)
    cos = torch.randn(batch, length, 4)
    sin = torch.randn(batch, length, 4)
    embedding = (torch.cat((cos, cos), -1), torch.cat((sin, sin), -1))
    causal = torch.ones(length, length, dtype=torch.bool).tril()
    bias = (torch.arange(length, dtype=torch.float32) - 2) / 7
    if mask_kind == "boolean":
        bias = torch.zeros_like(bias)
        mask = causal[None, None]
    else:
        disallowed = float("-inf") if mask_kind == "negative_inf" else torch.finfo(bias.dtype).min
        mask = bias.expand_as(causal).masked_fill(~causal, disallowed)[None, None]
    indices = torch.full((batch, length, 3), -1, dtype=torch.long)
    for query in range(length):
        if query == 0:
            indices[:, query, 0] = 0
            indices[:, query, 1] = 1  # Disallowed for this query.
        else:
            count = min(3, query + 1)
            indices[:, query, :count] = torch.arange(query - count + 1, query + 1)

    def expected_attn():
        q_latent = local.q_a_layernorm(local.q_a_proj(hidden))
        q = local.q_b_proj(q_latent).view(batch, length, local.attn_heads, local.qk_head_dim).transpose(1, 2)
        q0, qr = q.split([local.qk_nope_head_dim, local.qk_rope_head_dim], -1)
        kv, kr = local.kv_a_proj_with_mqa(hidden).split([local.kv_lora_rank, local.qk_rope_head_dim], -1)
        qr, kr = apply_rotary_pos_emb_interleave(qr, kr.unsqueeze(1), *embedding)
        kv = local.kv_a_layernorm(kv).unsqueeze(1)
        keys, values = local.expand_kv(kv, kr)
        attn_bias = hidden.new_full((batch, 1, length, length), -torch.inf)
        for row in range(batch):
            for query in range(length):
                valid = indices[row, query]
                valid = valid[(valid >= 0) & (valid <= query)]
                attn_bias[row, 0, query, valid] = bias[valid]
        attn_bias = attn_bias.expand(-1, local.attn_heads, -1, -1)
        sink_bias = local.sinks.view(1, -1, 1, 1).expand(batch, -1, length, 1)
        # The sink is a key with zero dot product and a zero value vector.
        keys = torch.cat((keys, torch.zeros_like(keys[..., :1, :])), dim=-2)
        values = torch.cat((values, torch.zeros_like(values[..., :1, :])), dim=-2)
        context = torch.nn.functional.scaled_dot_product_attention(
            torch.cat((q0, qr), -1), keys, values, torch.cat((attn_bias, sink_bias), -1), scale=local.scaling,
        ).transpose(1, 2).reshape(batch, length, -1)
        return local.out(context * local.gate(hidden).sigmoid())

    with torch.inference_mode():
        actual, actual_indices = local(hidden, mask, embedding, None, None, indices)
        expected = expected_attn()
    torch.testing.assert_close(actual_indices, indices)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
])
@torch.inference_mode()
def test_full_indexer_ranks_visible_keys_by_additive_bias(device):
    config = HYV4VLTextConfig(**{**tiny_config()["text_config"], "index_topk": 2}, attn_implementation="eager")
    attn = _IndexedAttn(config, 0).eval().to(device)
    attn.indexer.wq_b.weight.zero_()
    hidden = torch.eye(5, config.hidden_size, device=device)[None]
    cos = hidden.new_ones(1, 5, config.qk_rope_head_dim)
    embedding = (cos, torch.zeros_like(cos))
    mask = hidden.new_tensor([-torch.inf, -2.0, 0.25, -0.5, -1.0]).expand(1, 1, 5, 5)
    actual, indices = attn(hidden, mask, embedding, None, None, None)
    # Keep only the two highest biases so the control cannot select another key.
    control = mask.clone()
    control[..., [1, 4]] = -torch.inf
    expected, _ = attn(hidden, control, embedding, None, None, None)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(indices, indices.new_tensor([2, 3]).expand_as(indices))


@pytest.mark.parametrize("mask_kind", ["boolean", "dtype_min"])
def test_full_indexer_excludes_masked_high_score_key(mask_kind):
    config = HYV4VLTextConfig(**{**tiny_config()["text_config"], "index_topk": 1}, attn_implementation="eager")
    attn = _IndexedAttn(config, 0).eval()
    hidden = torch.eye(3, config.hidden_size)[None]
    embedding = (torch.ones(1, 3, config.qk_rope_head_dim), torch.zeros(1, 3, config.qk_rope_head_dim))
    visible = torch.tensor([True, False, False]).expand(1, 1, 3, 3)
    # Key 1 produces the only positive dot product and can outrank key 0 even
    # after adding the FP16 mask minimum to its FP32 index score.
    with torch.no_grad():
        attn.q_a_proj.weight.zero_()
        attn.q_a_proj.weight[0].fill_(1)
        attn.indexer.wq_b.weight.zero_()
        attn.indexer.wq_b.weight[0, 0] = 1
        attn.indexer.wk.weight.zero_()
        attn.indexer.wk.weight[0, 1] = 1
        attn.indexer.weights_proj.weight[0].fill_(128)

    unmasked = torch.zeros(visible.shape)
    if mask_kind == "boolean":
        mask = visible
    else:
        mask = torch.full(visible.shape, -65472, dtype=torch.float16)
        mask = mask.masked_fill(~visible, torch.finfo(mask.dtype).min)
    with torch.inference_mode():
        _, unmasked_indices = attn(hidden, unmasked, embedding, None, None, None)
        _, masked_indices = attn(hidden, mask, embedding, None, None, None)
    torch.testing.assert_close(unmasked_indices, torch.ones(1, 3, 1, dtype=torch.long))
    torch.testing.assert_close(masked_indices, torch.zeros_like(masked_indices))


@pytest.mark.parametrize("attn_implementation", ["eager", "sdpa"])
def test_vision_tower_matches_reference_and_supports_sdpa(attn_implementation):
    config = {
        "hidden_size": 32,
        "out_hidden_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "patch_size": 4,
        "spatial_merge_size": 2,
        "max_image_size": 16,
        "intermediate_size": 48,
        "attn_implementation": attn_implementation,
    }
    local = HYV4VLVisionModel(HYV4VLVisionConfig(**config)).eval()
    reference = ReferenceVisionModel(ReferenceVisionConfig(**config)).eval()

    def to_local(name):
        for source, target in (
            ("layer_norm1", "input_layernorm"),
            ("layer_norm2", "post_attn_layernorm"),
            ("q_proj", "q"),
            ("k_proj", "k"),
            ("v_proj", "v"),
            ("o_proj", "out"),
            ("fc1", "up"),
            ("fc2", "down"),
        ):
            name = name.replace(source, target)
        return name

    state = {to_local(name): value for name, value in reference.state_dict().items()}
    assert set(state) == set(local.state_dict())
    local.load_state_dict(state)

    torch.manual_seed(23)
    pixels = torch.randn(16, 48)
    grid = torch.tensor([[1, 4, 4]])
    with torch.inference_mode():
        actual = local(pixels, grid)
        expected = reference(pixels, grid)
    torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state, atol=1e-5, rtol=0)
    torch.testing.assert_close(actual.pooler_output, expected.pooler_output, atol=1e-5, rtol=0)


@pytest.mark.parametrize(
    "dtype",
    [
        torch.float32,
        pytest.param(torch.float16, marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
        pytest.param(torch.bfloat16, marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
    ],
)
def test_hyper_connection_and_head_match_reference(dtype):
    from types import SimpleNamespace

    from transformers.models.hy_v4_vl.modeling_hy_v4_vl import HYV4VLHyperConnection, HYV4VLHyperHead

    from gptqmodel.models.ports.hy_v4_vl.modeling import _HyperConnection, _HyperHead

    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = SimpleNamespace(hc_mult=4, hc_eps=0.001, hc_magnitude=0.01, rms_norm_eps=1e-5, hidden_size=8)
    torch.manual_seed(31)
    reference_connection = HYV4VLHyperConnection(config).to(device)
    local_connection = _HyperConnection(config).to(device)
    fn = torch.randn(8, 32, device=device) * 0.1
    base = torch.randn(8, device=device) * 0.1
    scale = torch.tensor([0.01, 0.01], device=device)
    for module in (reference_connection, local_connection):
        module.fn.data.copy_(fn)
        module.base.data.copy_(base)
        module.scale.data.copy_(scale)

    streams = (torch.randn(2, 3, 4, 8, device=device) * 2).to(dtype)
    with torch.no_grad():
        expected_post, expected_output = reference_connection(streams)
        actual_post, actual_output = local_connection(streams)

    assert actual_post.dtype == expected_post.dtype == torch.float32
    torch.testing.assert_close(actual_post, expected_post, atol=0, rtol=0)
    torch.testing.assert_close(actual_output, expected_output, atol=0, rtol=0)

    reference_head = HYV4VLHyperHead(config).to(device)
    local_head = _HyperHead(config).to(device)
    hc_fn = torch.randn(4, 32, device=device) * 0.1
    hc_base = torch.randn(4, device=device) * 0.1
    hc_scale = torch.tensor([0.01], device=device)
    for module in (reference_head, local_head):
        module.hc_fn.data.copy_(hc_fn)
        module.hc_base.data.copy_(hc_base)
        module.hc_scale.data.copy_(hc_scale)

    with torch.no_grad():
        expected_head = reference_head(streams)
        actual_head = local_head(streams)
    torch.testing.assert_close(actual_head, expected_head, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA autocast required")
def test_hyper_connection_and_head_match_reference_under_autocast():
    from types import SimpleNamespace

    from transformers.models.hy_v4_vl.modeling_hy_v4_vl import HYV4VLHyperConnection, HYV4VLHyperHead

    from gptqmodel.models.ports.hy_v4_vl.modeling import _HyperConnection, _HyperHead

    config = SimpleNamespace(hc_mult=4, hc_eps=0.001, hc_magnitude=0.01, rms_norm_eps=1e-5, hidden_size=8)
    torch.manual_seed(32)
    reference_connection = HYV4VLHyperConnection(config).cuda()
    local_connection = _HyperConnection(config).cuda()
    fn = torch.randn(8, 32, device="cuda") * 0.1
    base = torch.randn(8, device="cuda") * 0.1
    scale = torch.tensor([0.01, 0.01], device="cuda")
    for module in (reference_connection, local_connection):
        module.fn.data.copy_(fn)
        module.base.data.copy_(base)
        module.scale.data.copy_(scale)

    streams = torch.randn(2, 3, 4, 8, device="cuda") * 2
    with torch.autocast("cuda", dtype=torch.bfloat16), torch.no_grad():
        expected_post, expected_output = reference_connection(streams)
        actual_post, actual_output = local_connection(streams)
    assert actual_post.dtype == expected_post.dtype == torch.float32
    torch.testing.assert_close(actual_post, expected_post, atol=0, rtol=0)
    torch.testing.assert_close(actual_output, expected_output, atol=0, rtol=0)

    reference_head = HYV4VLHyperHead(config).cuda()
    local_head = _HyperHead(config).cuda()
    hc_fn = torch.randn(4, 32, device="cuda") * 0.1
    hc_base = torch.randn(4, device="cuda") * 0.1
    hc_scale = torch.tensor([0.01], device="cuda")
    for module in (reference_head, local_head):
        module.hc_fn.data.copy_(hc_fn)
        module.hc_base.data.copy_(hc_base)
        module.hc_scale.data.copy_(hc_scale)
    with torch.autocast("cuda", dtype=torch.bfloat16), torch.no_grad():
        expected_head = reference_head(streams)
        actual_head = local_head(streams)
    torch.testing.assert_close(actual_head, expected_head, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_half_precision_logits_match_reference(tmp_path, dtype):
    with torch.random.fork_rng(), torch.inference_mode():
        torch.manual_seed(156)
        ReferenceModel(ReferenceConfig(**tiny_config())).save_pretrained(tmp_path)
        options = {"dtype": dtype, "attn_implementation": "eager"}
        model = HYV4VLQModel.loader.load(tmp_path, **options)
        reference = ReferenceModel.from_pretrained(tmp_path, **options)
        ids = torch.tensor([[1, 3, 7, 9, 8, 12]])
        torch.testing.assert_close(model(ids).logits, reference(ids).logits, atol=1e-5, rtol=1e-5)
