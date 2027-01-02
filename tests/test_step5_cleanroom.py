# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Behavioral checks for the Step-5 Preview clean-room port."""

from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.ports.step5 import (
    Step5Cache,
    Step5Config,
    Step5ForCausalLM,
    Step5SparseConfig,
    Step5TextConfig,
    Step5VisionConfig,
)
from gptqmodel.models.ports.step5.checkpoint import (
    step5_checkpoint_key_for_load,
    step5_checkpoint_key_for_save,
)


ROOT = Path(__file__).parent / "fixtures" / "cleanroom" / "step5"
ARTIFACT_ROOT = Path(__file__).resolve().parents[1] / ".step5-test-artifacts"
TOLERANCE_FACTOR = 3 * 2**-7
CASES = ("window", "dense", "sparse", "vision", "vision_rect")


@pytest.fixture(scope="module", autouse=True)
def _single_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@pytest.fixture
def artifact_dir():
    ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)
    directory = ARTIFACT_ROOT / uuid.uuid4().hex
    directory.mkdir()
    yield directory
    shutil.rmtree(directory, ignore_errors=True)
    try:
        ARTIFACT_ROOT.rmdir()
    except OSError:
        pass


def _close_fixture(actual, expected, label):
    assert isinstance(actual, torch.Tensor), label
    assert actual.shape == expected.shape, f"{label}: {actual.shape} vs {expected.shape}"
    assert actual.dtype == expected.dtype, f"{label}: {actual.dtype} vs {expected.dtype}"
    assert torch.isfinite(actual).all(), f"{label}: non-finite output"
    limit = TOLERANCE_FACTOR * torch.maximum(
        torch.ones_like(expected, dtype=torch.float32),
        expected.float().abs(),
    )
    error = (actual.float() - expected.float()).abs()
    assert (error <= limit).all(), (
        f"{label}: max error {error.max().item()} exceeds {limit.max().item()}"
    )


def _assert_exact(actual, expected, label):
    assert isinstance(actual, torch.Tensor), label
    assert actual.shape == expected.shape, f"{label}: {actual.shape} vs {expected.shape}"
    assert torch.equal(actual, expected), f"{label}: discrete output differs"


def _write_released_checkpoint(case, directory, config=None):
    directory.mkdir(parents=True, exist_ok=True)
    if config is None:
        config = json.loads((ROOT / case / "config.json").read_text())
    (directory / "config.json").write_text(json.dumps(config))
    layout = json.loads((ROOT / case / "layout.json").read_text())
    weights = load_file(str(ROOT / case / "weights.safetensors"))
    released = {}
    for source_name, meta in layout.items():
        released[source_name] = weights[meta["canonical"]]
    save_file(released, str(directory / "model.safetensors"))
    return directory


def _load_case(case, directory):
    config = json.loads((ROOT / case / "config.json").read_text())
    _write_released_checkpoint(case, directory, config)
    model_type = config["model_type"]
    loader = MODEL_MAP[model_type].loader
    model = loader.load(
        directory,
        dtype=torch.bfloat16,
        attn_implementation="eager",
    )
    return model.eval()


def _inputs(case):
    return load_file(str(ROOT / case / "inputs.safetensors"))


def _expected(case):
    return load_file(str(ROOT / case / "expected.safetensors"))


def _generated_tokens(model, input_ids, max_new_tokens, *, use_cache, **kwargs):
    output = model.generate(
        input_ids=input_ids,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        use_cache=use_cache,
        eos_token_id=9999,
        pad_token_id=0,
        **kwargs,
    )
    return output[:, input_ids.shape[1] :]


def test_config_defaults_and_roundtrip(artifact_dir):
    config = Step5TextConfig()
    assert config.model_type == "step5"
    assert config.vocab_size == 128896
    assert config.hidden_size == 4096
    assert config.intermediate_size == 13824
    assert config.num_hidden_layers == 92
    assert config.num_nextn_predict_layers == 1
    assert config.num_attention_heads == 64
    assert config.num_attention_groups == 4
    assert config.head_dim == 192
    assert config.max_position_embeddings == 524288
    assert config.sliding_window == 512
    assert config.moe_num_experts == 352
    assert config.moe_top_k == 8
    assert config.moe_layer_list == []
    assert config.tie_word_embeddings is False
    assert config.bos_token_id == 0
    assert config.eos_token_id == [1, 2]
    assert config.experts == 352
    assert config.num_key_value_heads == 4

    sparse = Step5SparseConfig()
    assert sparse.enabled is True
    assert sparse.proxy_dim == 256
    assert sparse.sparse_indexer_rope_dim == 32
    assert sparse.sparse_indexer_num_heads == 16
    assert sparse.topk == 512
    assert sparse.region_block_size == 8
    assert sparse.apply_to_layer_types == ["full_attention"]
    assert config.sparse_config.enabled is False

    released = json.loads((ROOT / "dense" / "config.json").read_text())
    restored = Step5TextConfig(**released)
    serialized = restored.to_dict()
    assert serialized["rope_scaling"]["rope_type"] == "llama3"
    assert serialized["rope_scaling"]["rope_theta"] == [10000.0]
    assert "rope_parameters" not in serialized
    reloaded = Step5TextConfig.from_dict(serialized)
    assert reloaded.to_dict() == serialized

    directory = artifact_dir / "saved_config"
    restored.save(directory)
    loaded = MODEL_MAP["step5"].loader.load_config(directory)
    assert loaded.layer_types == restored.layer_types
    assert loaded.rope_theta == restored.rope_theta
    assert loaded.partial_rotary_factors == restored.partial_rotary_factors
    assert loaded.rope_parameters == restored.rope_parameters


def test_config_validation_aliases_booleans_and_schedules():
    config = Step5TextConfig(
        num_hidden_layers=2,
        num_nextn_predict_layers=1,
        layer_types=["sliding_attention", "full_attention", "sliding_attention"],
        max_seq_len=4096,
        rope_theta=[10000.0, 10000000.0, 10000.0],
        partial_rotary_factors=[1.0, 1 / 3, 1.0],
        moe_layer_list=[0],
        moe_layers_enum="0",
        num_experts_per_tok=2,
        moe_top_k=2,
        fp32_residual_connection="yes",
        use_head_wise_attn_gate="0",
        use_moe="true",
        tie_word_embeddings="false",
    )
    assert config.max_position_embeddings == config.max_seq_len == 4096
    assert config.fp32_residual_connection is True
    assert config.use_head_wise_attn_gate is False
    assert config.use_moe is True
    assert config.tie_word_embeddings is False
    assert config.rope_parameters["sliding_attention"]["rope_theta"] == 10000.0
    assert config.rope_parameters["full_attention"]["rope_theta"] == 10000000.0
    assert config.rope_parameters["full_attention"]["partial_rotary_factor"] == pytest.approx(
        1 / 3
    )

    for kwargs in (
        {"fp32_residual_connection": "maybe"},
        {"fp32_residual_connection": 2},
        {"moe_top_k": 2, "num_experts_per_tok": 3},
        {"moe_layer_list": [0, 1], "moe_layers_enum": "0"},
        {"layer_types": ["full_attention"]},
        {"rope_theta": [10000.0, 20000.0]},
        {"num_attention_heads": 7, "num_attention_groups": 2},
        {"head_dim": 0},
        {"sliding_window": 0},
        {"swiglu_limits": [-1.0, 7.0, 7.0]},
        {"sparse_config": {"proxy_dim": 7}},
        {"sparse_config": {"sparse_indexer_rope_dim": 258}},
        {"sparse_config": {"num_provider_groups": 3}},
        {"sparse_config": {"sparse_indexer_num_heads": 3}},
        {"sparse_config": {"sparse_indexer_num_k_heads": 2}},
        {"sparse_config": {"topk": 0}},
        {"sparse_config": {"region_block_size": 0}},
    ):
        with pytest.raises((TypeError, ValueError)):
            Step5TextConfig(**kwargs)


def test_sparse_provider_groups_match_the_active_attention_geometry():
    settings = {
        "num_hidden_layers": 1,
        "num_nextn_predict_layers": 0,
        "layer_types": ["full_attention"],
        "num_attention_groups": 4,
        "num_attention_groups_full_attention": 2,
    }
    with pytest.raises(ValueError, match="num_provider_groups.*full_attention"):
        Step5TextConfig(**settings, sparse_config={"enabled": True, "num_provider_groups": 4})
    config = Step5TextConfig(
        **settings, sparse_config={"enabled": True, "num_provider_groups": 2}
    )
    assert config.attn_geometry(0)["num_attention_groups"] == 2
    assert Step5TextConfig(**config.to_dict()).sparse_config.num_provider_groups == 2


def test_config_rope_parameters_per_layer_type_and_legacy_normalization():
    config = Step5TextConfig(
        num_hidden_layers=2,
        num_nextn_predict_layers=0,
        layer_types=["full_attention", "sliding_attention"],
        rope_parameters={
            "full_attention": {
                "rope_type": "llama3",
                "rope_theta": [10000000.0],
                "partial_rotary_factor": 1 / 3,
                "factor": 2.0,
                "original_max_position_embeddings": 64,
                "low_freq_factor": 1.0,
                "high_freq_factor": 8.0,
            },
            "sliding_attention": {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 1.0,
            },
        },
        yarn_only_types=["full_attention"],
    )
    assert config.rope_parameters["full_attention"]["rope_type"] == "llama3"
    assert config.rope_parameters["full_attention"]["partial_rotary_factor"] == pytest.approx(
        1 / 3
    )
    assert config.rope_parameters["sliding_attention"]["rope_type"] == "default"
    assert config.to_dict()["rope_scaling"]["rope_type"] == "llama3"

    legacy = Step5TextConfig.from_dict(
        {
            "model_type": "step4",
            "architectures": ["Step4ForCausalLM"],
            "num_hidden_layers": 1,
            "num_nextn_predict_layers": 0,
            "layer_types": ["full_attention"],
            "rope_scaling": {
                "rope_type": "llama3",
                "factor": 2.0,
                "original_max_position_embeddings": 64,
                "low_freq_factor": 1.0,
                "high_freq_factor": 8.0,
                "rope_theta": [10000.0],
            },
        }
    )
    assert legacy.model_type == "step5"
    assert legacy.architectures == ["Step5ForCausalLM"]

    with pytest.raises(ValueError):
        Step5TextConfig(
            num_hidden_layers=2,
            num_nextn_predict_layers=0,
            layer_types=["full_attention", "sliding_attention"],
            rope_parameters={
                "full_attention": {"rope_type": "default", "rope_theta": 10000.0}
            },
        )
    with pytest.raises(ValueError):
        Step5TextConfig(
            num_hidden_layers=1,
            num_nextn_predict_layers=0,
            layer_types=["full_attention"],
            rope_parameters={
                "full_attention": {
                    "rope_type": "unsupported",
                    "rope_theta": 10000.0,
                }
            },
        )


def test_partial_rotary_width_rounds_to_even_prefix():
    config = Step5TextConfig(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=32,
        num_hidden_layers=1,
        num_nextn_predict_layers=0,
        num_attention_heads=2,
        num_attention_groups=2,
        head_dim=16,
        max_position_embeddings=16,
        sliding_window=4,
        layer_types=["full_attention"],
        partial_rotary_factors=1 / 3,
        rope_theta=10000.0,
    )
    model = Step5ForCausalLM(config)
    inv_freq = model.model.rotary_emb.get_buffer("full_attention_inv_freq")
    # round(16 / 3) == 5, then floor(5 / 2) * 2 == 4 rotary channels.
    assert inv_freq.numel() == 2
    serialized = config.to_dict()
    assert Step5TextConfig.from_dict(serialized).to_dict() == serialized

    with pytest.raises(ValueError):
        Step5TextConfig(
            vocab_size=32,
            hidden_size=32,
            intermediate_size=32,
            num_hidden_layers=1,
            num_nextn_predict_layers=0,
            num_attention_heads=2,
            num_attention_groups=2,
            head_dim=16,
            max_position_embeddings=16,
            layer_types=["full_attention"],
            partial_rotary_factors=0.01,
        )


def test_vision_and_vl_config_contract():
    vision = Step5VisionConfig()
    assert vision.model_type == "perception_encoder"
    assert vision.width == 1536
    assert vision.layers == 47
    assert vision.heads == 16
    assert vision.image_size == 728
    assert vision.patch_size == 14
    assert vision.hidden_act == "quick_gelu"
    assert vision.use_ln_pre is True
    assert vision.use_ln_post is False
    assert vision.use_abs_posemb is True
    assert vision.use_rope2d is True
    assert vision.pool_type == "none"
    assert vision.output_dim is None

    legacy = Step5VisionConfig(ues_cls_token="yes", use_ln_post="1")
    assert legacy.use_cls_token is True
    assert legacy.use_ln_post is True

    for kwargs in (
        {"hidden_act": "silu"},
        {"rope_freqs_for": "english"},
        {"width": 10, "heads": 4, "use_rope2d": True},
        {"mlp_ratio": 0},
        {"layer_norm_eps": 0},
        {"ues_cls_token": "yes", "use_cls_token": "no"},
    ):
        with pytest.raises((TypeError, ValueError)):
            Step5VisionConfig(**kwargs)

    config = Step5Config(
        projector_bias=False,
        image_token_id=70,
        image_token_len=4,
        patch_token_len=1,
        understand_projector_stride=2,
        use_im_start_end="true",
        vision_select_layer=-1,
    )
    assert config.model_type == "step5_vl"
    assert config.use_im_start_end is True
    assert config.text_config.model_type == "step5"
    assert config.vision_config.model_type == "perception_encoder"
    serialized = config.to_dict()
    assert serialized["text_config"]["model_type"] == "step5"
    assert serialized["vision_config"]["model_type"] == "perception_encoder"
    assert serialized["use_im_start_end"] is True
    assert Step5Config.from_dict(serialized).to_dict() == serialized
    legacy = Step5Config.from_dict(
        {
            "model_type": "step4_vl",
            "architectures": ["Step4ForConditionalGeneration"],
            "text_config": {"num_hidden_layers": 1, "num_nextn_predict_layers": 0},
            "vision_config": {"layers": 1, "width": 16, "heads": 2},
        }
    )
    assert legacy.model_type == "step5_vl"
    assert legacy.architectures == ["Step5ForConditionalGeneration"]
    with pytest.raises(ValueError):
        Step5Config(vision_select_layer=0)
    with pytest.raises(ValueError):
        Step5Config(use_im_start_end="perhaps")


def _fixture_runtime_key(key):
    # Frozen fixture labels predate the abbreviated runtime norm name.
    return key.replace(".post_attention_layernorm.", ".post_attn_layernorm.")


def test_checkpoint_mapping_is_bijection_for_fixtures():
    seen_load = {}
    for case in CASES:
        layout = json.loads((ROOT / case / "layout.json").read_text())
        for released_name, meta in layout.items():
            canonical = step5_checkpoint_key_for_load(released_name)
            assert canonical == _fixture_runtime_key(meta["canonical"]), (
                case,
                released_name,
                canonical,
                meta["canonical"],
            )
            assert step5_checkpoint_key_for_save(canonical) == released_name
            previous = seen_load.get(released_name)
            assert previous is None or previous == canonical
            seen_load[released_name] = canonical
    assert (
        step5_checkpoint_key_for_load("model.layers.0.mlp.experts.gate")
        == "model.layers.0.mlp.experts.gate"
    )
    assert (
        step5_checkpoint_key_for_save("model.layers.0.mlp.experts.gate")
        == "model.layers.0.moe.gate_proj.weight"
    )
    assert (
        step5_checkpoint_key_for_load("model.layers.1.self_attn.q.weight")
        == "model.layers.1.self_attn.q.weight"
    )


def test_strict_load_preserves_canonical_names_and_dtypes(artifact_dir):
    for case in ("window", "sparse", "vision_rect"):
        model = _load_case(case, artifact_dir / case)
        frozen = load_file(str(ROOT / case / "weights.safetensors"))
        expected = {_fixture_runtime_key(name): value for name, value in frozen.items()}
        assert len(expected) == len(frozen)
        state = model.state_dict()
        assert set(state) == set(expected), case
        for name, tensor in expected.items():
            actual = state[name]
            assert actual.dtype == tensor.dtype, (case, name, actual.dtype, tensor.dtype)
            assert torch.equal(actual, tensor), (case, name)


def test_fixture_replay_window_and_dense(artifact_dir):
    model = _load_case("window", artifact_dir / "window")
    inputs = _inputs("window")
    expected = _expected("window")
    ids = inputs["input_ids"]
    mask = inputs["attention_mask"]
    with torch.inference_mode():
        logits = model(input_ids=ids, use_cache=False).logits
        _close_fixture(logits, expected["logits"], "window logits")
        masked = model(input_ids=inputs["masked_valid_ids"], use_cache=False).logits
        _close_fixture(masked, expected["masked_valid_logits"], "window masked logits")

        padded = model(
            input_ids=ids, attention_mask=mask, use_cache=False
        ).logits
        valid_mask = mask.bool()
        for row in range(valid_mask.shape[0]):
            _close_fixture(
                padded[row, valid_mask[row]],
                expected["masked_valid_logits"][row],
                f"window padded row {row}",
            )

        cached = _generated_tokens(model, ids, 3, use_cache=True)
        uncached = _generated_tokens(model, ids, 3, use_cache=False)
        _assert_exact(cached, expected["cached_tokens"], "window cached tokens")
        _assert_exact(uncached, expected["uncached_tokens"], "window uncached tokens")

        cache = Step5Cache(model.config)
        model(input_ids=ids, cache=cache, use_cache=True)
        normal = model(
            input_ids=inputs["next_ids"], cache=cache, use_cache=True
        ).logits[:, -1]
        _close_fixture(normal, expected["normal_next_logits"], "window normal next")

        reordered_cache = Step5Cache(model.config)
        model(input_ids=ids, cache=reordered_cache, use_cache=True)
        reordered_cache.reorder_cache(torch.tensor([1, 0]))
        reordered = model(
            input_ids=inputs["next_ids"], cache=reordered_cache, use_cache=True
        ).logits[:, -1]
        _close_fixture(reordered, expected["reorder_next_logits"], "window reorder next")

        sampling = json.loads((ROOT / "window" / "sampling.json").read_text())
        torch.manual_seed(sampling["seed"])
        sampled = model.generate(
            input_ids=ids,
            max_new_tokens=sampling["max_new_tokens"],
            do_sample=True,
            temperature=sampling["temperature"],
            top_k=sampling["top_k"],
            use_cache=sampling["use_cache"],
            eos_token_id=sampling["eos_token_id"],
        )[:, ids.shape[1] :]
        _assert_exact(
            sampled,
            load_file(str(ROOT / "window" / "sampling.safetensors"))["sampled_tokens"],
            "window sampled tokens",
        )

    dense = _load_case("dense", artifact_dir / "dense")
    dense_inputs = _inputs("dense")
    dense_expected = _expected("dense")
    with torch.inference_mode():
        dense_logits = dense(input_ids=dense_inputs["input_ids"], use_cache=False).logits
        _close_fixture(dense_logits, dense_expected["logits"], "dense logits")
        for use_cache, key in ((True, "cached_tokens"), (False, "uncached_tokens")):
            tokens = _generated_tokens(
                dense, dense_inputs["input_ids"], 2, use_cache=use_cache
            )
            _assert_exact(tokens, dense_expected[key], f"dense {key}")


def test_fixture_replay_sparse(artifact_dir):
    model = _load_case("sparse", artifact_dir / "sparse")
    inputs = _inputs("sparse")
    expected = _expected("sparse")
    with torch.inference_mode():
        logits = model(input_ids=inputs["input_ids"], use_cache=False).logits
        _close_fixture(logits, expected["logits"], "sparse logits")
        for use_cache, key in ((True, "cached_tokens"), (False, "uncached_tokens")):
            tokens = _generated_tokens(model, inputs["input_ids"], 2, use_cache=use_cache)
            _assert_exact(tokens, expected[key], f"sparse {key}")

        cache = Step5Cache(model.config)
        cached_logits = model(
            input_ids=inputs["input_ids"], cache=cache, use_cache=True
        ).logits
        cache.crop(-2)
        replay = model(
            input_ids=inputs["input_ids"][:, -2:], cache=cache, use_cache=True
        ).logits
        _close_fixture(replay, cached_logits[:, -2:], "sparse crop replay")


def test_sparse_attention_only_reads_selected_history(artifact_dir, monkeypatch):
    model = _load_case("sparse", artifact_dir / "sparse")
    attn = model.model.layers[0].self_attn
    sparse = model.config.sparse_config
    block_size = sparse.region_block_size
    length = 8 * block_size + 1
    ids = torch.ones((1, length), dtype=torch.long)
    key_widths = []
    matmul = torch.matmul

    def record_matmul(left, right, *args, **kwargs):
        if left.ndim >= 4 and left.shape[-1] == attn.head_dim:
            key_widths.append(right.shape[-1])
        return matmul(left, right, *args, **kwargs)

    monkeypatch.setattr(torch, "matmul", record_matmul)
    with torch.inference_mode():
        attn.indexer.w.weight.zero_()
        output = model(input_ids=ids, output_attentions=True, use_cache=False)

    # Tied scores select the oldest two complete blocks and the current token.
    visible = output.attentions[0][0, :, -1] > 0
    expected = torch.zeros_like(visible)
    expected[:, :2 * block_size] = True
    expected[:, -1] = True
    assert torch.equal(visible, expected)
    assert key_widths
    assert max(key_widths) <= (sparse.topk + 1) * block_size


def test_fixture_replay_vision_and_rect(artifact_dir):
    model = _load_case("vision", artifact_dir / "vision")
    inputs = _inputs("vision")
    expected = _expected("vision")
    with torch.inference_mode():
        features = model.get_multimodal_embeddings(
            pixel_values=inputs["pixel_values"],
            patch_pixel_values=inputs["patch_pixel_values"],
            num_patches=inputs["num_patches"],
        )
        _close_fixture(features, expected["features"], "vision features")
        overview_features = model.get_multimodal_embeddings(
            pixel_values=inputs["pixel_values"],
        )
        _close_fixture(
            overview_features,
            expected["features_overview_only"],
            "vision overview features",
        )
        logits = model(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            patch_pixel_values=inputs["patch_pixel_values"],
            num_patches=inputs["num_patches"],
        ).logits
        _close_fixture(logits, expected["logits"], "vision logits")
        overview_logits = model(
            input_ids=inputs["overview_input_ids"],
            pixel_values=inputs["pixel_values"],
        ).logits
        _close_fixture(overview_logits, expected["overview_logits"], "vision overview logits")
        image_embed_logits = model(
            input_ids=inputs["image_embed_ids"],
            image_embeds=inputs["image_embeds"],
        ).logits
        _close_fixture(
            image_embed_logits,
            expected["image_embed_logits"],
            "vision image embed logits",
        )

        for use_cache, key in ((True, "cached_tokens"), (False, "uncached_tokens")):
            tokens = _generated_tokens(
                model,
                inputs["input_ids"],
                2,
                use_cache=use_cache,
                pixel_values=inputs["pixel_values"],
                patch_pixel_values=inputs["patch_pixel_values"],
                num_patches=inputs["num_patches"],
            )
            _assert_exact(tokens, expected[key], f"vision {key}")
            overview_tokens = _generated_tokens(
                model,
                inputs["overview_input_ids"],
                2,
                use_cache=use_cache,
                pixel_values=inputs["pixel_values"],
            )
            _assert_exact(
                overview_tokens,
                expected[f"overview_{key}"],
                f"vision overview {key}",
            )

    rect = _load_case("vision_rect", artifact_dir / "vision_rect")
    rect_inputs = _inputs("vision_rect")
    rect_expected = _expected("vision_rect")
    with torch.inference_mode():
        features = rect.get_multimodal_embeddings(pixel_values=rect_inputs["pixel_values"])
        _close_fixture(features, rect_expected["features"], "vision_rect features")
        logits = rect(
            input_ids=rect_inputs["input_ids"],
            pixel_values=rect_inputs["pixel_values"],
        ).logits
        _close_fixture(logits, rect_expected["logits"], "vision_rect logits")


def test_cache_operations_and_chunked_continuation(artifact_dir):
    model = _load_case("window", artifact_dir / "window")
    inputs = _inputs("window")
    expected = _expected("window")
    ids = inputs["input_ids"]
    mask = inputs["attention_mask"]
    with torch.inference_mode():
        full = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        cache = Step5Cache(model.config)
        model(
            input_ids=ids[:, :5],
            attention_mask=mask[:, :5],
            cache=cache,
            use_cache=True,
        )
        assert cache.get_seq_length() == 5
        chunk = model(
            input_ids=ids[:, 5:],
            attention_mask=mask,
            cache=cache,
            use_cache=True,
        )
        assert cache.get_seq_length() == 9
        _close_fixture(chunk.logits, full[:, 5:], "chunked continuation")

        fresh = Step5Cache(model.config)
        model(
            input_ids=ids[:, :5],
            attention_mask=mask[:, :5],
            cache=fresh,
            use_cache=True,
        )
        suffix_mask = model(
            input_ids=ids[:, 5:],
            attention_mask=mask[:, 5:],
            cache=fresh,
            use_cache=True,
        )
        _close_fixture(suffix_mask.logits, full[:, 5:], "suffix-only mask continuation")

        cropped = Step5Cache(model.config)
        full_cached = model(
            input_ids=ids,
            attention_mask=mask,
            cache=cropped,
            use_cache=True,
        ).logits
        assert cropped.get_seq_length() == 9
        cropped.crop(-2)
        assert cropped.get_seq_length() == 7
        replay = model(
            input_ids=ids[:, 7:],
            attention_mask=mask[:, 7:],
            cache=cropped,
            use_cache=True,
        ).logits
        _close_fixture(replay, full_cached[:, 7:], "crop replay")
        with pytest.raises(ValueError):
            cropped.crop(-99)

        reset = Step5Cache(model.config)
        model(input_ids=ids, cache=reset, use_cache=True)
        reset.reset()
        assert reset.get_seq_length() == 0

        repeated = Step5Cache(model.config)
        model(input_ids=ids, cache=repeated, use_cache=True)
        repeated.batch_repeat_interleave(2)
        assert repeated.get_seq_length() == 9
        repeated.batch_select_indices(torch.tensor([0, 2]))
        repeated_next = model(
            input_ids=inputs["next_ids"],
            cache=repeated,
            use_cache=True,
        ).logits[:, -1]
        _close_fixture(
            repeated_next,
            expected["normal_next_logits"],
            "repeat and select next logits",
        )

        reordered = Step5Cache(model.config)
        model(input_ids=ids, cache=reordered, use_cache=True)
        reordered.reorder_cache(torch.tensor([1, 0]))
        reordered_next = model(
            input_ids=inputs["next_ids"],
            cache=reordered,
            use_cache=True,
        ).logits[:, -1]
        _close_fixture(
            reordered_next,
            expected["reorder_next_logits"],
            "reorder next logits",
        )




def test_multimodal_api_and_error_contracts(artifact_dir):
    model = _load_case("vision", artifact_dir / "vision")
    inputs = _inputs("vision")
    ids = inputs["input_ids"]
    pixel = inputs["pixel_values"]
    patch = inputs["patch_pixel_values"]
    with torch.inference_mode():
        assert model.get_multimodal_embeddings() is None
        image_embeds = model.get_multimodal_embeddings(
            image_embeds=inputs["image_embeds"]
        )
        assert image_embeds.shape == (3, 32)
        assert image_embeds.dtype == torch.bfloat16
        assert torch.equal(image_embeds, inputs["image_embeds"])

        with pytest.raises(ValueError):
            model.get_multimodal_embeddings(
                image_embeds=inputs["image_embeds"], pixel_values=pixel
            )
        with pytest.raises(ValueError):
            model.get_multimodal_embeddings(patch_pixel_values=patch)
        with pytest.raises(ValueError):
            model.get_multimodal_embeddings(
                pixel_values=pixel, patch_pixel_values=patch, num_patches=[2, 2]
            )
        with pytest.raises(ValueError):
            model.get_multimodal_embeddings(
                pixel_values=pixel, patch_pixel_values=patch, num_patches=[True, False]
            )
        with pytest.raises(ValueError):
            model.get_multimodal_embeddings(
                pixel_values=torch.zeros((2, 4, 32, 32), dtype=torch.bfloat16)
            )
        with pytest.raises(ValueError):
            model.get_multimodal_embeddings(
                pixel_values=torch.zeros((2, 3, 30, 32), dtype=torch.bfloat16)
            )
        with pytest.raises(ValueError):
            model.get_multimodal_embeddings(
                pixel_values=torch.zeros((0, 3, 32, 32), dtype=torch.bfloat16)
            )

        with pytest.raises(ValueError):
            model(input_ids=ids)
        with pytest.raises(ValueError):
            model(input_ids=ids, image_embeds=inputs["image_embeds"][:2])
        with pytest.raises(ValueError):
            model(
                inputs_embeds=model.model.token_embedding(torch.zeros_like(ids)),
                pixel_values=pixel,
            )
        decode_cache = Step5Cache(model.config)
        model(
            input_ids=inputs["overview_input_ids"],
            pixel_values=pixel,
            cache=decode_cache,
            use_cache=True,
        )
        with pytest.raises(ValueError):
            model(
                input_ids=torch.tensor([[2]]),
                pixel_values=pixel,
                cache=decode_cache,
                use_cache=True,
            )
        assert decode_cache.get_seq_length() == 11


def test_beam_expansion_repeats_image_groups_per_prompt(artifact_dir):
    model = _load_case("vision", artifact_dir / "vision")
    inputs = _inputs("vision")
    image_token = model.config.image_token_id
    ids = torch.tensor(
        [
            [1, image_token, image_token, image_token, image_token, image_token, image_token],
            [2, image_token, image_token, image_token, image_token, image_token, 2],
        ],
        dtype=torch.long,
    )
    attention_mask = torch.ones_like(ids)
    pixel = inputs["pixel_values"]
    patch = inputs["patch_pixel_values"]
    num_patches = inputs["num_patches"]

    expanded_ids, kwargs = model._expand_inputs_for_generation(
        expand_size=2,
        input_ids=ids,
        attention_mask=attention_mask,
        pixel_values=pixel,
        patch_pixel_values=patch,
        num_patches=num_patches,
    )
    assert torch.equal(expanded_ids, ids.repeat_interleave(2, dim=0))
    assert torch.equal(
        kwargs["attention_mask"], attention_mask.repeat_interleave(2, dim=0)
    )
    assert torch.equal(
        kwargs["pixel_values"],
        torch.stack([pixel[0], pixel[0], pixel[1], pixel[1]]),
    )
    assert torch.equal(
        kwargs["patch_pixel_values"],
        torch.stack([patch[0], patch[1], patch[0], patch[1], patch[2], patch[2]]),
    )
    assert kwargs["num_patches"].tolist() == [2, 2, 1, 1]

    with torch.inference_mode():
        inputs_embeds = model.get_input_embeddings()(ids)
        media = {
            "pixel_values": pixel,
            "patch_pixel_values": patch,
            "num_patches": num_patches,
        }
        from_ids = model(input_ids=ids, use_cache=False, **media).logits
        from_embeds = model(inputs_embeds=inputs_embeds, use_cache=False, **media).logits
        torch.testing.assert_close(from_embeds, from_ids, rtol=0, atol=0)

        generation = {
            "attention_mask": attention_mask,
            "num_beams": 2,
            "max_new_tokens": 2,
            "eos_token_id": 9999,
            "pad_token_id": 0,
        }
        generated_from_ids = model.generate(input_ids=ids, **generation, **media)
        generated_from_embeds = model.generate(inputs_embeds=inputs_embeds, **generation, **media)
        assert torch.equal(generated_from_embeds, generated_from_ids[:, ids.shape[1]:])

    _, batched_kwargs = model._expand_inputs_for_generation(
        expand_size=2,
        input_ids=ids,
        attention_mask=attention_mask,
        pixel_values=pixel.reshape(1, *pixel.shape),
        patch_pixel_values=patch.reshape(1, *patch.shape),
        num_patches=num_patches,
    )
    assert torch.equal(
        batched_kwargs["pixel_values"],
        torch.stack([pixel[0], pixel[0], pixel[1], pixel[1]]),
    )
    assert torch.equal(
        batched_kwargs["patch_pixel_values"],
        torch.stack([patch[0], patch[1], patch[0], patch[1], patch[2], patch[2]]),
    )

    embed_ids = torch.tensor(
        [
            [1, image_token, image_token, image_token, image_token],
            [2, image_token, image_token, image_token, image_token],
        ],
        dtype=torch.long,
    )
    image_embeds = torch.arange(8 * 32, dtype=torch.bfloat16).reshape(8, 32)
    expanded_ids, embeds_kwargs = model._expand_inputs_for_generation(
        expand_size=2,
        input_ids=embed_ids,
        image_embeds=image_embeds,
    )
    assert torch.equal(expanded_ids, embed_ids.repeat_interleave(2, dim=0))
    expected = torch.cat(
        [
            image_embeds[:4],
            image_embeds[:4],
            image_embeds[4:],
            image_embeds[4:],
        ],
        dim=0,
    )
    assert torch.equal(embeds_kwargs["image_embeds"], expected)

    with torch.inference_mode():
        beam_output = model.generate(
            input_ids=ids,
            pixel_values=pixel,
            patch_pixel_values=patch,
            num_patches=num_patches,
            max_new_tokens=2,
            do_sample=False,
            num_beams=2,
            use_cache=True,
        )
    assert beam_output.shape == (2, ids.shape[1] + 2)


def test_forward_options_loss_logits_attention_and_hidden_states(artifact_dir):
    model = _load_case("window", artifact_dir / "window")
    ids = _inputs("window")["input_ids"]
    with torch.inference_mode():
        full = model(input_ids=ids, use_cache=False).logits
        shared_positions = torch.arange(ids.shape[1])
        positioned = model(input_ids=ids, position_ids=shared_positions, use_cache=False).logits
        torch.testing.assert_close(positioned, full, rtol=0, atol=0)
        outputs = model(
            input_ids=ids,
            labels=ids,
            logits_to_keep=2,
            output_attentions=True,
            output_hidden_states=True,
            use_cache=False,
        )
        assert outputs.logits.shape == (2, 2, 32)
        assert torch.equal(outputs.logits, full[:, -2:])
        shifted = full[:, :-1].reshape(-1, full.shape[-1])
        labels = ids[:, 1:].reshape(-1)
        expected_loss = torch.nn.functional.cross_entropy(shifted, labels)
        assert torch.allclose(outputs.loss, expected_loss, atol=1e-6, rtol=1e-6)

        assert len(outputs.attentions) == 2
        for attn in outputs.attentions:
            assert attn.shape == (2, 4, 9, 9)
            assert torch.isfinite(attn).all()
            assert attn[0, :, 0, 1:].abs().max() == 0
            assert torch.allclose(
                attn[0].sum(dim=-1), torch.ones((4, 9)), atol=1e-5
            )
        assert len(outputs.hidden_states) == 3
        for hidden in outputs.hidden_states:
            assert hidden.shape == (2, 9, 16)
            assert torch.isfinite(hidden).all()

        projected_lengths = []
        handle = model.lm_head.register_forward_pre_hook(
            lambda _, args: projected_lengths.append(args[0].shape[1])
        )
        try:
            only_last = model(input_ids=ids, logits_to_keep=1, use_cache=False).logits
        finally:
            handle.remove()
        assert projected_lengths == [1]
        assert only_last.shape == (2, 1, 32)
        assert torch.equal(only_last[:, 0], full[:, -1])


@pytest.mark.parametrize("case", ["dense", "window", "sparse"])
def test_repeated_positions_cannot_expose_future_tokens(case, artifact_dir):
    model = _load_case(case, artifact_dir / case)
    ids = _inputs(case)["input_ids"][:1, :4]
    with torch.inference_mode():
        output = model(
            input_ids=ids, position_ids=torch.zeros_like(ids), output_attentions=True, use_cache=False,
        )
    for weights in output.attentions:
        assert not weights.triu(1).any()


def test_sparse_future_region_is_excluded_before_ranking(artifact_dir):
    model = _load_case("sparse", artifact_dir / "sparse")
    width = model.config.sparse_config.region_block_size
    positions = torch.arange(width + 1).roll(1).unsqueeze(0)
    with torch.inference_mode():
        output = model(
            input_ids=torch.ones_like(positions), position_ids=positions, output_attentions=True, use_cache=False,
        )
    assert not output.attentions[0][..., 0, 1:].any()


@torch.inference_mode()
def test_window_norm_save_reload_replays_fixture(artifact_dir):
    model = _load_case("window", artifact_dir / "source")
    target = artifact_dir / "saved"
    model.save(target, save_original_format=False)
    loaded = type(model).load(target, dtype=torch.bfloat16, attn_implementation="eager").eval()
    ids = _inputs("window")["input_ids"]
    logits = loaded(input_ids=ids, use_cache=False).logits
    _close_fixture(logits, _expected("window")["logits"], "reloaded logits")
    for original, restored in zip(model.model.layers, loaded.model.layers, strict=True):
        weight = restored.post_attn_layernorm.weight
        assert weight.dtype == original.post_attn_layernorm.weight.dtype
        assert torch.equal(weight, original.post_attn_layernorm.weight)
        # Check the reloaded module directly so the logits tolerance cannot hide
        # rounding before the gain or a changed zero-centered policy.
        norm = original.post_attn_layernorm
        x = torch.linspace(-5.3, 4.7, weight.numel(), dtype=torch.bfloat16).reshape(1, 1, -1)
        values = x.float()
        gain = 1.0 + norm.weight.float() if norm.zero_centered else norm.weight.float()
        expected = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + norm.eps) * gain
        torch.testing.assert_close(restored.post_attn_layernorm(x), expected.to(x.dtype), rtol=0, atol=0)


@torch.inference_mode()
def test_complete_image_groups_per_prompt(artifact_dir):
    model = _load_case("vision", artifact_dir / "vision")
    inp, token = _inputs("vision"), model.config.image_token_id
    pixels, crops = torch.stack((inp["pixel_values"][0], inp["pixel_values"][1] + 0.5)), inp["patch_pixel_values"][:2]
    media, captured = {"pixel_values": pixels, "patch_pixel_values": crops, "num_patches": [0, 2]}, []
    handle = model.model.register_forward_pre_hook(
        lambda _m, _a, kw: captured.append(kw["inputs_embeds"].detach().clone()), with_kwargs=True)
    try:
        ids = torch.ones((2, 11), dtype=torch.long)
        ids[0, 1:5], ids[1, 1:7] = token, token
        assert model(input_ids=ids, use_cache=False, **media).logits.isfinite().all()
        feat_0 = model.get_multimodal_embeddings(pixel_values=pixels[:1])
        feat_1 = model.get_multimodal_embeddings(pixel_values=pixels[1:], patch_pixel_values=crops, num_patches=[2])
        torch.testing.assert_close(captured[-1][0, 1:5], feat_0.to(captured[-1]))
        torch.testing.assert_close(captured[-1][1, 1:7], feat_1.to(captured[-1]))
        assert model.generate(input_ids=ids, max_new_tokens=1, num_beams=2, **media).shape[0] == 2
        grouped, split = torch.ones((2, 11), dtype=torch.long), torch.ones((2, 11), dtype=torch.long)
        grouped[1, 1:11], split[0, 1:6], split[1, 1:6] = token, token, token
        assert model(input_ids=grouped, use_cache=False, **media).logits.isfinite().all()
        torch.testing.assert_close(captured[-1][1, 1:11], torch.cat((feat_0, feat_1), dim=0).to(captured[-1]))
        assert model.generate(input_ids=grouped, max_new_tokens=1, num_beams=2, **media).shape[0] == 2
        captured.clear()
        with pytest.raises(ValueError, match="complete image groups"):
            model(input_ids=split, use_cache=False, **media)
        with pytest.raises(ValueError, match="complete image groups"):
            model.generate(input_ids=split, max_new_tokens=1, num_beams=2, **media)
        assert not captured
    finally:
        handle.remove()
