# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Public black-box tests for the Mistral Large 4 port."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, pre_tokenizers

from gptqmodel import BACKEND, DtypeConfig, GPTQModel, HubConfig, OffloadConfig, PlacementConfig
from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.definitions.mistral_large4 import MistralLarge4QModel
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.models.ports.mistral_large4 import (
    MistralLarge4Config,
    MistralLarge4ForConditionalGeneration,
    MistralLarge4ImageProcessor,
    MistralLarge4Processor,
    MistralLarge4TextConfig,
    MistralLarge4VisionConfig,
)
from gptqmodel.models.ports.mistral_large4.checkpoint import (
    decode_checkpoint_state_dict,
    from_external_state_dict,
    mistral_large4_checkpoint_key_for_load,
    to_external_state_dict,
)
from gptqmodel.models.ports.runtime import ALL_ATTN_FUNCTIONS, TokenizersBackend
from gptqmodel.quantization import (
    AWQConfig,
    CalibrationConfig,
    GPTQConfig,
)
from gptqmodel.weight_loader import safe_open


FIXTURE = Path(__file__).parent / "fixtures/cleanroom/mistral_large4"
HAS_FIXTURE = FIXTURE.is_dir()


def _load(name: str) -> dict[str, torch.Tensor]:
    result = {}
    with safe_open(str(FIXTURE / name), framework="pt", device="cpu") as handle:
        for key in handle.keys():
            result[key] = handle.get_tensor(key)
    return result


def _load_state_dict(path: Path) -> dict[str, torch.Tensor]:
    result = {}
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        for key in handle.keys():
            result[key] = handle.get_tensor(key)
    return result


def _assert_close(actual: torch.Tensor, expected: torch.Tensor, label: str):
    assert actual.shape == expected.shape, label
    assert actual.dtype == expected.dtype, label
    assert torch.isfinite(actual).all(), label
    if actual.numel() == 0:
        return
    error = (actual.float() - expected.float()).abs()
    bound = 1e-5 + 1e-5 * expected.float().abs()
    assert bool((error <= bound).all()), (
        label,
        error.max().item(),
        (error - bound).max().item(),
    )


def _tokenizer():
    vocab = {"<unk>": 0, "[IMG]": 1, "[IMG_BREAK]": 2, "[IMG_END]": 3}
    vocab.update({str(index): index for index in range(4, 48)})
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    return TokenizersBackend(
        tokenizer_object=backend,
        unk_token="<unk>",
        pad_token="<unk>",
        additional_special_tokens=["[IMG]", "[IMG_BREAK]", "[IMG_END]"],
        chat_template="{% for message in messages %}{{ message['content'] }}{% endfor %}",
    )


def _fixture_model():
    config = MistralLarge4Config.load(str(FIXTURE))
    model = MistralLarge4ForConditionalGeneration(config)
    model.load_state_dict(from_external_state_dict(_load("weights.safetensors")), strict=True)
    model.eval()
    return model


def _make_fixture_dir(
    root: Path, weights_name: str, *, with_model_type: bool = True
) -> Path:
    directory = root / f"load-{weights_name.replace('.', '-')}"
    directory.mkdir()
    config = json.loads((FIXTURE / "config.json").read_text())
    if with_model_type:
        config["model_type"] = "mistral_large4"
    (directory / "config.json").write_text(json.dumps(config))
    shutil.copy(FIXTURE / weights_name, directory / "model.safetensors")
    return directory


def test_config_defaults_validation_and_roundtrip():
    text = MistralLarge4TextConfig()
    assert text.vocab == 204800
    assert text.layers_hidden == 72
    assert text.head_dim == 64
    assert text.qk_head_dim == 128
    assert len(text.no_rope_layers) == 72
    assert text.no_rope_layers[:5] == [1, 1, 1, 0, 1]
    assert text.kv_source_layers == list(range(72))
    assert text.indexer_types == ["full"] * 72
    assert text.mlp_layer_types[:2] == ["dense", "sparse"]
    vision = MistralLarge4VisionConfig()
    assert (vision.hidden_size, vision.layers_hidden, vision.patch_size) == (
        2048,
        30,
        14,
    )

    raw = json.loads((FIXTURE / "config.json").read_text())
    config = MistralLarge4Config.from_dict(raw)
    assert config.image_token_index == 10
    assert config.image_token_id == 10
    config2 = MistralLarge4Config(**config.to_dict())
    assert config2.text_config.vocab == 48
    assert config2.vision_config.patch_size == 4
    assert config2.image_token_index == 10
    assert config2.to_dict()["text_config"]["num_hidden_layers"] == 4

    alias = MistralLarge4Config.from_dict({**raw, "image_token_id": 7})
    assert alias.image_token_index == 7

    invalid = [
        {"hidden_size": 0},
        {"num_attention_heads": 4, "num_key_value_heads": 2},
        {"qk_rope_head_dim": 7, "head_dim": 7},
        {"qk_rope_head_dim": 130, "qk_head_dim": 130},
        {"index_head_dim": 4, "qk_rope_head_dim": 8, "head_dim": 8},
        {"n_group": 2},
        {"n_routed_experts": 1},
        {"num_experts_per_tok": 5, "n_routed_experts": 4},
        {"rope_parameters": {"rope_type": "linear"}},
    ]
    for overrides in invalid:
        with pytest.raises(ValueError):
            MistralLarge4TextConfig(**overrides)
    for overrides in (
        {"vision_feature_layer": []},
        {"image_token_index": "ten"},
        {"spatial_merge_size": 0},
    ):
        with pytest.raises(ValueError):
            MistralLarge4Config(**overrides)


@pytest.mark.parametrize("tower", ["language_model", "vision_tower"])
def test_legacy_post_attn_layernorm_keys(tower):
    legacy = f"model.{tower}.layers.0.post_attention_layernorm.weight"
    canonical = f"model.{tower}.layers.0.post_attn_layernorm.weight"
    weight = torch.ones(2)
    assert mistral_large4_checkpoint_key_for_load(legacy) == canonical
    assert mistral_large4_checkpoint_key_for_load(canonical) == canonical
    assert from_external_state_dict({legacy: weight})[canonical] is weight
    with pytest.raises(ValueError, match="Duplicate checkpoint key"):
        from_external_state_dict({legacy: weight, canonical: weight.clone()})


@pytest.mark.skipif(not HAS_FIXTURE, reason="frozen cleanroom fixture is not present")
def test_checkpoint_conversion_and_loader_roundtrip(tmp_path):
    original = _load("original.safetensors")
    canonical = from_external_state_dict(_load("weights.safetensors"))
    converted = from_external_state_dict(original)
    assert set(converted) == set(canonical)
    for key, expected in canonical.items():
        actual = converted[key]
        assert actual.shape == expected.shape
        assert actual.dtype == expected.dtype
        assert torch.equal(actual, expected)
    external = to_external_state_dict(canonical)
    assert set(external) == set(original)
    for key, expected in original.items():
        assert external[key].shape == expected.shape
        assert external[key].dtype == expected.dtype
        assert torch.equal(external[key], expected)

    loader = MODEL_MAP["mistral_large4"].loader
    for weights_name in ("weights.safetensors", "original.safetensors"):
        directory = _make_fixture_dir(tmp_path, weights_name)
        model = loader.load(directory)
        assert set(model.state_dict()) == set(canonical)
        for key, expected in canonical.items():
            assert torch.equal(model.state_dict()[key], expected), key
        saved = tmp_path / f"saved-{weights_name}"
        model.save(str(saved))
        saved_state = _load_state_dict(saved / "model.safetensors")
        assert set(saved_state) == set(canonical)
        for key, expected in canonical.items():
            assert torch.equal(saved_state[key], expected), key
        reloaded = loader.load(saved)
        for key, expected in canonical.items():
            assert torch.equal(reloaded.state_dict()[key], expected), key

        publisher = tmp_path / f"publisher-{weights_name}"
        model.save(str(publisher), save_original_format=True)
        saved_state = _load_state_dict(publisher / "model.safetensors")
        assert set(saved_state) == set(original)
        for key, expected in original.items():
            assert torch.equal(saved_state[key], expected), key


def test_bfloat16_checkpoint_load_preserves_router_and_rotary_weights(tmp_path):
    source = _make_fixture_dir(tmp_path, "original.safetensors")
    model = MistralLarge4ForConditionalGeneration.load(source, dtype=torch.bfloat16)
    original = _load("original.safetensors")
    weights = model.state_dict()
    for name, released in (
        ("model.language_model.layers.1.mlp.router.weight", "layers.1.gate.weight"),
        ("model.language_model.rotary_emb.alpha", "lerope.alpha"),
    ):
        assert weights[name].dtype == torch.float32
        torch.testing.assert_close(weights[name], original[released], rtol=0, atol=0)


def test_indexed_attention_runs_sdpa_for_prefill_and_decode(monkeypatch):
    model = _fixture_model()
    inputs = _load("inputs.safetensors")
    prompt = inputs["text"]
    new_token = prompt[:, :1]
    mask = torch.ones_like(prompt)
    mask[:, 0] = 0
    model.set_attn_implementation("eager")
    with torch.no_grad():
        reference = model(input_ids=prompt, attention_mask=mask, use_cache=True)
        expected_decode = model(input_ids=new_token, cache=reference.cache, use_cache=True)

    calls = []
    sdpa = ALL_ATTN_FUNCTIONS["sdpa"]

    def record(module, q, k, v, attention_mask, **kwargs):
        calls.append((q.shape[2], k.shape[2], attention_mask.shape))
        return sdpa(module, q, k, v, attention_mask, **kwargs)

    monkeypatch.setitem(ALL_ATTN_FUNCTIONS, "sdpa", record)
    model.set_attn_implementation("sdpa")
    with torch.no_grad():
        actual = model(input_ids=prompt, attention_mask=mask, use_cache=True)
        actual_decode = model(input_ids=new_token, cache=actual.cache, use_cache=True)
    assert calls == (
        [(7, 7, (1, 1, 7, 7))] * 4 + [(1, 8, (1, 1, 1, 8))] * 4
    )
    _assert_close(actual.logits, reference.logits, "prefill with padding")
    _assert_close(actual_decode.logits, expected_decode.logits, "decode after padding")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA or ROCm accelerator")
def test_cumulative_attention_mask_matches_padding_mask_on_accelerator():
    model = _fixture_model().to("cuda:0")
    prompt = _load("inputs.safetensors")["text"].to("cuda:0")
    padding_mask = torch.ones_like(prompt)
    padding_mask[:, 0] = 0
    count_mask = padding_mask.cumsum(dim=-1)
    with torch.no_grad():
        padded = model(input_ids=prompt, attention_mask=padding_mask, use_cache=True)
        counted = model(input_ids=prompt, attention_mask=count_mask, use_cache=True)
        padded_step = model(input_ids=prompt[:, :1], cache=padded.cache, use_cache=True)
        counted_step = model(
            input_ids=prompt[:, :1],
            attention_mask=count_mask[:, -1:] + 1,
            cache=counted.cache,
            use_cache=True,
        )
    _assert_close(counted.logits, padded.logits, "prefill with cumulative mask")
    _assert_close(counted_step.logits, padded_step.logits, "decode with cumulative mask")


@pytest.mark.skipif(not HAS_FIXTURE, reason="frozen cleanroom fixture is not present")
@torch.no_grad()
def test_frozen_forward_cache_and_generation_parity():
    inputs = _load("inputs.safetensors")
    expected = _load("expected.safetensors")
    extra = _load("extra.safetensors")
    model = _fixture_model()
    text = inputs["text"]
    next_token = inputs["next"]
    image = inputs["image"]
    pixels = inputs["pixels"]
    sizes = inputs["sizes"]

    cached = model(input_ids=text, use_cache=True)
    _assert_close(cached.logits, expected["text.cached"], "text.cached")
    for layer, suffix in ((0, "keys"), (0, "values"), (0, "indexer"), (1, "keys"), (1, "values"), (2, "indexer")):
        state = getattr(cached.cache.layers[layer], suffix)
        _assert_close(state, expected[f"text.cached.{layer}.{suffix}"], f"text.cached.{layer}.{suffix}")
    assert getattr(cached.cache.layers[1], "values").shape[-1] == 0
    assert getattr(cached.cache.layers[3], "keys") is None

    plain = model(input_ids=text, use_cache=False)
    _assert_close(plain.logits, expected["text.plain"], "text.plain")
    stepped = model(input_ids=next_token, cache=cached.cache, use_cache=True)
    _assert_close(stepped.logits, expected["text.cached.step"], "text.cached.step")
    for layer, suffix in ((0, "keys"), (0, "values"), (0, "indexer"), (1, "keys"), (1, "values"), (2, "indexer")):
        state = getattr(cached.cache.layers[layer], suffix)
        _assert_close(state, expected[f"text.cached.step.{layer}.{suffix}"], f"text.cached.step.{layer}.{suffix}")
    plain_step = model(input_ids=torch.cat([text, next_token], dim=1), use_cache=False)
    _assert_close(plain_step.logits, expected["text.plain.step"], "text.plain.step")

    offset = model(
        input_ids=text,
        position_ids=torch.arange(4, 11).unsqueeze(0),
        use_cache=False,
    )
    _assert_close(offset.logits, expected["offset"], "offset")

    padded = inputs["padded"]
    mask = (padded != 0).long()
    padded_out = model(input_ids=padded, attention_mask=mask, use_cache=False)
    _assert_close(padded_out.logits, expected["padding"], "padding")
    assert bool((padded_out.logits[mask == 0] == 0).all())
    shared = model(
        input_ids=padded,
        attention_mask=torch.ones((1, padded.shape[1]), dtype=torch.long),
        use_cache=False,
    )
    _assert_close(shared.logits, extra["shared_mask"], "shared_mask")

    chunk_cache = model(input_ids=text[:, :4], use_cache=True).cache
    chunk = model(input_ids=text[:, 4:], cache=chunk_cache, use_cache=True)
    _assert_close(chunk.logits, extra["chunk"], "chunk")

    features = model.get_image_features(pixel_values=pixels, image_sizes=sizes)
    assert len(features.pooler_output) == 2
    for index, feature in enumerate(features.pooler_output):
        _assert_close(feature, expected[f"feature{index}"], f"feature{index}")

    image_cached = model(
        input_ids=image, pixel_values=pixels, image_sizes=sizes, use_cache=True
    )
    _assert_close(image_cached.logits, expected["image.cached"], "image.cached")
    for layer, suffix in ((0, "keys"), (0, "values"), (0, "indexer"), (1, "keys"), (1, "values"), (2, "indexer")):
        state = getattr(image_cached.cache.layers[layer], suffix)
        _assert_close(state, expected[f"image.cached.{layer}.{suffix}"], f"image.cached.{layer}.{suffix}")
    image_plain = model(
        input_ids=image, pixel_values=pixels, image_sizes=sizes, use_cache=False
    )
    _assert_close(image_plain.logits, expected["image.plain"], "image.plain")
    image_step = model(input_ids=next_token, cache=image_cached.cache, use_cache=True)
    _assert_close(image_step.logits, expected["image.cached.step"], "image.cached.step")
    image_plain_step = model(
        input_ids=torch.cat([image, next_token], dim=1),
        pixel_values=pixels,
        image_sizes=sizes,
        use_cache=False,
    )
    _assert_close(image_plain_step.logits, expected["image.plain.step"], "image.plain.step")

    reused = model(
        input_ids=image,
        mm_encoder_outputs={"image": features},
        use_cache=False,
    )
    _assert_close(reused.logits, expected["image.plain"], "mm reuse")
    with pytest.raises(ValueError):
        model(input_ids=text, pixel_values=pixels, image_sizes=sizes)
    with pytest.raises(ValueError):
        model(
            input_ids=image,
            pixel_values=pixels,
            image_sizes=sizes,
            mm_encoder_outputs={"image": features},
        )

    greedy_text = model.generate(
        input_ids=text,
        attention_mask=torch.ones_like(text),
        max_new_tokens=3,
        do_sample=False,
        suppress_tokens=[10],
    )
    assert greedy_text.tolist() == expected["text.cached.tokens"].tolist()
    greedy_image = model.generate(
        input_ids=image,
        attention_mask=torch.ones_like(image),
        pixel_values=pixels,
        image_sizes=sizes,
        max_new_tokens=3,
        do_sample=False,
        suppress_tokens=[10],
    )
    assert greedy_image.tolist() == expected["image.cached.tokens"].tolist()
    torch.manual_seed(723)
    sampled = model.generate(
        input_ids=text,
        attention_mask=torch.ones_like(text),
        max_new_tokens=4,
        do_sample=True,
        temperature=0.8,
        top_k=5,
        suppress_tokens=[10],
    )
    assert sampled.tolist() == extra["sample"].tolist()


@pytest.mark.skipif(not HAS_FIXTURE, reason="frozen cleanroom fixture is not present")
def test_processor_counts_pixels_and_save_reload(tmp_path):
    processor_spec = json.loads((FIXTURE / "processor.json").read_text())
    inputs = _load("inputs.safetensors")
    expected = _load("expected.safetensors")
    tokenizer = _tokenizer()
    processor = MistralLarge4Processor(
        image_processor=MistralLarge4ImageProcessor(),
        tokenizer=tokenizer,
    )
    assert processor.patch_size == 14
    assert processor.spatial_merge_size == 2
    assert (processor.image_token_id, processor.image_break_token_id, processor.image_end_token_id) == (
        1,
        2,
        3,
    )
    for size, string, count in zip(
        processor_spec["sizes"],
        processor_spec["strings"],
        processor_spec["counts"],
    ):
        assert processor.replace_image_token({"image_sizes": [size]}, 0) == string
        tokens = processor._get_num_multimodal_tokens(image_sizes=[size])
        assert tokens.num_image_tokens[0] == count
    processed = processor.image_processor(images=[inputs["rgb"]], return_tensors="pt")
    assert torch.equal(processed["pixel_values"], expected["processed"])
    assert processed["image_sizes"].tolist() == [[28, 56]]

    save_dir = tmp_path / "processor"
    processor.save(str(save_dir))
    reloaded = MistralLarge4Processor.load(str(save_dir))
    assert reloaded.chat_template == tokenizer.chat_template
    assert reloaded.image_token_id == 1
    for size, string, count in zip(
        processor_spec["sizes"],
        processor_spec["strings"],
        processor_spec["counts"],
    ):
        assert reloaded.replace_image_token({"image_sizes": [size]}, 0) == string
        assert reloaded._get_num_multimodal_tokens(image_sizes=[size]).num_image_tokens[0] == count


def _make_fixture_source(directory: Path) -> tuple[Path, TokenizersBackend]:
    source = directory / "source"
    source.mkdir()
    config = json.loads((FIXTURE / "config.json").read_text())
    config["model_type"] = "mistral_large4"
    (source / "config.json").write_text(json.dumps(config))
    shutil.copy(FIXTURE / "weights.safetensors", source / "model.safetensors")
    tokenizer = _tokenizer()
    processor = MistralLarge4Processor(
        image_processor=MistralLarge4ImageProcessor(), tokenizer=tokenizer
    )
    processor.save(str(source))
    return source, tokenizer


def _configure_offload_path(
    directory: Path, offload_dir: Path, *, create: bool = False
) -> None:
    offload_dir.mkdir(parents=True, exist_ok=True)
    for name in ("quantize_config.json", "quant_config.json", "config.json"):
        path = directory / name
        if not path.is_file():
            continue
        payload = json.loads(path.read_text())
        if name == "config.json":
            target = payload.get("quantization_config")
            if not isinstance(target, dict):
                if not create:
                    continue
                target = {}
                payload["quantization_config"] = target
        else:
            target = payload
        target["offload_to_disk"] = True
        target["offload_to_disk_path"] = str(offload_dir)
        path.write_text(json.dumps(payload))


@pytest.mark.skipif(not HAS_FIXTURE, reason="frozen cleanroom fixture is not present")
def test_fp8_inventory_decode_and_publisher_loads(tmp_path):
    original = _load("original.safetensors")
    fp8_keys = sorted(
        key
        for key in original
        if key.endswith(".weight")
        and (
            (
                key.startswith("layers.")
                and any(
                    marker in key
                    for marker in (
                        ".attention.wq.",
                        ".attention.wo.",
                        ".indexer.wq_b.",
                        ".feed_forward.",
                        ".shared_experts.",
                        ".experts.",
                    )
                )
            )
            or key
            in {
                "vision_encoder.transformer.layers.0.attention.wq.weight",
                "vision_encoder.transformer.layers.0.attention.wk.weight",
                "vision_encoder.transformer.layers.0.feed_forward.w1.weight",
            }
        )
    )
    assert len(fp8_keys) > 10
    raw: dict[str, torch.Tensor] = {}
    dequantized: dict[str, torch.Tensor] = {}
    for key, value in original.items():
        if key in fp8_keys:
            scale = max(float(value.abs().max()), 1e-6) / 448.0
            quantized = (value / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
            raw[key] = quantized
            raw[key[: -len(".weight")] + ".qscale_weight"] = torch.tensor(
                [[scale]], dtype=torch.float32
            )
            dequantized[key] = (quantized.float() * scale).to(value.dtype)
        else:
            raw[key] = value
            dequantized[key] = value
    reference = from_external_state_dict(dequantized)

    # Multi-tile grid with ceiling at both edges.
    edge_weight = torch.ones((129, 130), dtype=torch.float8_e4m3fn)
    edge_scale = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
    edge = decode_checkpoint_state_dict(
        {
            "layers.0.attention.wq.weight": edge_weight,
            "layers.0.attention.wq.qscale_weight": edge_scale,
        },
        target_dtype=torch.float32,
    )["model.language_model.layers.0.self_attn.q.weight"]
    assert edge.shape == (129, 130)
    assert edge[0, 0].item() == 1.0 and edge[0, 128].item() == 2.0
    assert edge[128, 0].item() == 3.0 and edge[128, 129].item() == 4.0

    fused_weight = torch.ones((2, 129, 130), dtype=torch.float8_e4m3fn)
    fused_scale = torch.full((2, 2, 2), 2.0, dtype=torch.float32)
    fused = decode_checkpoint_state_dict(
        {
            "model.language_model.layers.1.mlp.experts.gate_up_proj": fused_weight,
            "model.language_model.layers.1.mlp.experts.gate_up_proj.qscale_weight": fused_scale,
        },
        target_dtype=torch.float32,
    )["model.language_model.layers.1.mlp.experts.gate_up_proj"]
    assert fused.shape == (2, 129, 130)
    assert fused[1, 128, 129].item() == 2.0

    bad_cases = [
        ({"layers.0.attention.wq.weight": edge_weight}, ValueError),
        (
            {
                "layers.0.attention.wq.weight": torch.ones((2, 2)),
                "layers.0.attention.wq.qscale_weight": torch.ones((1, 1)),
            },
            ValueError,
        ),
        (
            {
                "layers.0.attention.wq.weight": edge_weight,
                "layers.0.attention.wq.qscale_weight": torch.ones(
                    (1, 1), dtype=torch.float16
                ),
            },
            ValueError,
        ),
        (
            {
                "layers.0.attention.wx.weight": torch.ones((2, 2)),
                "layers.0.attention.wo.qscale_weight": torch.ones((1, 1)),
            },
            ValueError,
        ),
    ]
    for payload, error in bad_cases:
        with pytest.raises(error):
            decode_checkpoint_state_dict(payload, target_dtype=torch.float32)

    raw["mtp_dspark.ignored.weight"] = torch.zeros(4, 4)
    raw["mtp_dspark.ignored.qscale_weight"] = torch.ones(1, 1)
    keys = sorted(raw)
    midpoint = len(keys) // 2
    first = {key: raw[key] for key in keys[:midpoint]}
    second = {key: raw[key] for key in keys[midpoint:]}
    publisher = tmp_path / "publisher"
    publisher.mkdir()
    config = json.loads((FIXTURE / "config.json").read_text())
    config["model_type"] = "mistral_large4"
    (publisher / "config.json").write_text(json.dumps(config))
    _configure_offload_path(
        publisher, tmp_path / "loaded-offload", create=True
    )
    save_file(first, str(publisher / "model-00001-of-00002.safetensors"))
    save_file(second, str(publisher / "model-00002-of-00002.safetensors"))
    weight_map = dict.fromkeys(first, "model-00001-of-00002.safetensors")
    weight_map.update(dict.fromkeys(second, "model-00002-of-00002.safetensors"))
    (publisher / "consolidated.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map})
    )
    tokenizer = _tokenizer()
    MistralLarge4Processor(
        image_processor=MistralLarge4ImageProcessor(), tokenizer=tokenizer
    ).save(str(publisher))

    inputs = _load("inputs.safetensors")
    fp8_config, unused = MistralLarge4Config.load(
        publisher, return_unused_kwargs=True
    )
    assert fp8_config.quantization_config["quant_method"] == "fp8"
    assert unused == {}
    before = sorted(tmp_path.iterdir())
    eager, loading_info = MistralLarge4ForConditionalGeneration.load(
        tmp_path, subfolder="publisher", dtype=torch.float32, output_loading_info=True
    )
    assert sorted(tmp_path.iterdir()) == before
    assert not loading_info["missing_keys"]
    assert not loading_info["unexpected_keys"]
    assert "quantization_config" not in eager.config.__dict__
    state = eager.state_dict()
    assert set(state) == set(reference)
    for key, expected in reference.items():
        assert torch.equal(state[key], expected), key
    with torch.no_grad():
        eager_text = eager(input_ids=inputs["text"]).logits
        eager_image = eager(
            input_ids=inputs["image"],
            pixel_values=inputs["pixels"],
            image_sizes=inputs["sizes"],
        ).logits
        reference_model = MistralLarge4ForConditionalGeneration(
            MistralLarge4Config.load(str(FIXTURE))
        ).eval()
        reference_model.load_state_dict(reference, strict=True)
        expected_text = reference_model(input_ids=inputs["text"]).logits
        expected_image = reference_model(
            input_ids=inputs["image"],
            pixel_values=inputs["pixels"],
            image_sizes=inputs["sizes"],
        ).logits
    _assert_close(eager_text, expected_text, "fp8 eager text")
    _assert_close(eager_image, expected_image, "fp8 eager image")

    loaded = GPTQModel.load(
        str(tmp_path),
        hub=HubConfig(subfolder="publisher"),
        tokenizer=tokenizer,
        dtypes=DtypeConfig(compute=torch.float32),
        placement=PlacementConfig(device="cpu"),
    )
    assert Path(loaded.model_local_path) == publisher
    fp8_modules = [
        (name, module)
        for name, module in loaded.model.named_modules()
        if type(module).__name__ == "TorchFP8Linear"
    ]
    assert len(fp8_modules) == len(fp8_keys)
    vision_q = dict(fp8_modules)["model.vision_tower.layers.0.self_attn.q"]
    assert torch.equal(
        vision_q.weight,
        raw["vision_encoder.transformer.layers.0.attention.wq.weight"],
    )
    assert torch.equal(
        vision_q.weight_scale_inv,
        raw["vision_encoder.transformer.layers.0.attention.wq.qscale_weight"],
    )
    assert not any(key.startswith("mtp_dspark.") for key in loaded.model.state_dict())
    with torch.no_grad():
        loaded_text = loaded.model(input_ids=inputs["text"]).logits
        loaded_image = loaded.model(
            input_ids=inputs["image"],
            pixel_values=inputs["pixels"],
            image_sizes=inputs["sizes"],
        ).logits
    _assert_close(loaded_text, expected_text, "fp8 loaded text")
    _assert_close(loaded_image, expected_image, "fp8 loaded image")

    lazy_config = GPTQConfig(
        bits=4,
        group_size=32,
        placement=PlacementConfig(device="cpu"),
        offload=OffloadConfig(enabled=True, path=str(tmp_path / 'lazy-offload')),
        fallback=None,
    )
    lazy = GPTQModel.load(
        str(publisher),
        quantization=lazy_config,
        tokenizer=tokenizer,
        dtypes=DtypeConfig(compute=torch.bfloat16),
    )
    assert lazy.checkpoint_source is not None
    calibration = CalibrationConfig(
        dataset=[
            {
                "input_ids": inputs["text"][0].tolist(),
                "attention_mask": [1] * inputs["text"].shape[1],
            }
        ],
        batch_size=1,
        min_length=1,
    )
    result = lazy.quantize(calibration)
    assert len(result["gptq"]) == 56
    destination = tmp_path / "lazy-quantized"
    lazy.save(str(destination))
    saved = _load_state_dict(destination / "model.safetensors")
    for key in ("mtp_dspark.ignored.weight", "mtp_dspark.ignored.qscale_weight"):
        assert torch.equal(saved[key], raw[key])
    _configure_offload_path(destination, tmp_path / "lazy-reload-offload")
    reloaded = GPTQModel.load(
        str(destination),
        tokenizer=tokenizer,
        dtypes=DtypeConfig(compute=torch.bfloat16),
        backend=BACKEND.GPTQ_TORCH,
        placement=PlacementConfig(device="cpu"),
    )
    assert reloaded.quantized
    with torch.no_grad():
        logits = reloaded.model(input_ids=inputs["text"]).logits
    assert torch.isfinite(logits).all()
    assert logits.shape == (1, inputs["text"].shape[1], 48)


@pytest.mark.skipif(not HAS_FIXTURE, reason="frozen cleanroom fixture is not present")
def test_gptq_quantization_roundtrip_and_awq_rejection(tmp_path):
    source, tokenizer = _make_fixture_source(tmp_path)
    inputs = _load("inputs.safetensors")
    quantize_config = GPTQConfig(
        bits=4,
        group_size=32,
        placement=PlacementConfig(device="cpu"),
        offload=OffloadConfig(enabled=False),
        fallback=None,
    )
    wrapper = GPTQModel.load(
        str(source),
        quantization=quantize_config,
        tokenizer=tokenizer,
        dtypes=DtypeConfig(compute=torch.float32),
    )
    calibration = CalibrationConfig(
        dataset=[
            {
                "input_ids": inputs["text"][0].tolist(),
                "attention_mask": [1] * inputs["text"].shape[1],
            }
        ]
        * 2,
        batch_size=1,
        min_length=1,
    )
    result = wrapper.quantize(calibration)
    records = result["gptq"]
    assert len(records) == 56
    packed = {
        name
        for name, module in wrapper.model.named_modules()
        if hasattr(module, "qweight")
    }
    expected = set()
    for layer in range(4):
        expected.update(
            {
                f"model.language_model.layers.{layer}.self_attn.q",
                f"model.language_model.layers.{layer}.self_attn.out",
            }
        )
    expected.update(
        {
            f"model.language_model.layers.0.mlp.{projection}"
            for projection in ("gate", "up", "down")
        }
    )
    for layer in (1, 2, 3):
        for expert in range(4):
            expected.update(
                {
                    f"model.language_model.layers.{layer}.mlp.experts.{expert}.{projection}"
                    for projection in ("gate", "up", "down")
                }
            )
        expected.update(
            {
                f"model.language_model.layers.{layer}.mlp.shared_experts.{projection}"
                for projection in ("gate", "up", "down")
            }
        )
    assert packed == expected
    assert not any("vision_tower" in name for name in packed)
    assert not any("kv_" in name or "indexer" in name or "router" in name for name in packed)

    destination = tmp_path / "quantized"
    wrapper.save(str(destination))
    _configure_offload_path(destination, tmp_path / "reload-offload")
    saved_keys = set(_load_state_dict(destination / "model.safetensors"))
    assert "model.language_model.layers.0.self_attn.out.qweight" in saved_keys
    assert "model.language_model.layers.1.mlp.experts.0.gate.qweight" in saved_keys
    assert "lm_head.weight" in saved_keys

    reloaded = GPTQModel.load(
        str(destination),
        tokenizer=tokenizer,
        dtypes=DtypeConfig(compute=torch.float16),
        backend=BACKEND.GPTQ_TORCH,
        placement=PlacementConfig(device="cpu"),
    )
    assert reloaded.quantized
    ids = torch.tensor([inputs["text"][0].tolist()])
    with torch.no_grad():
        generated = reloaded.model.generate(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=2,
            do_sample=False,
        )
    assert generated.shape == (1, ids.shape[1] + 2)

    legacy = tmp_path / "legacy-quantized"
    shutil.copytree(destination, legacy)
    _configure_offload_path(legacy, tmp_path / "legacy-reload-offload")
    packed_state = _load_state_dict(destination / "model.safetensors")
    for current, released in (
        ("model.language_model.layers.0.self_attn.out.", "layers.0.attention.wo."),
        ("model.language_model.layers.1.mlp.experts.0.gate.", "layers.1.experts.0.w1."),
    ):
        for key in list(packed_state):
            if key.startswith(current):
                packed_state[released + key[len(current):]] = packed_state.pop(key)
    save_file(packed_state, str(legacy / "model.safetensors"))
    legacy_model = GPTQModel.load(
        str(legacy), tokenizer=tokenizer, dtypes=DtypeConfig(compute=torch.float16),
        backend=BACKEND.GPTQ_TORCH, placement=PlacementConfig(device="cpu"),
    )
    with torch.no_grad():
        torch.testing.assert_close(
            legacy_model.model(input_ids=ids).logits, reloaded.model(input_ids=ids).logits, rtol=0, atol=0
        )
    resaved = tmp_path / "resaved"
    legacy_model.save(str(resaved))
    canonical_state = _load_state_dict(destination / "model.safetensors")
    resaved_state = _load_state_dict(resaved / "model.safetensors")
    assert set(resaved_state) == set(canonical_state)
    for key in saved_keys:
        if key.endswith(".qweight"):
            assert torch.equal(resaved_state[key], canonical_state[key]), key

    awq_config = AWQConfig(
        bits=4, group_size=32, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=False), fallback=None
    )
    with pytest.raises(NotImplementedError):
        GPTQModel.load(str(source), quantization=awq_config)


def test_saved_awq_checkpoint_is_rejected_before_tensor_loading(tmp_path):
    source = tmp_path / "awq"
    source.mkdir()
    config = json.loads((FIXTURE / "config.json").read_text())
    config["model_type"] = "mistral_large4"
    config["quantization_config"] = AWQConfig(
        bits=4, group_size=32, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=False), fallback=None
    ).to_dict()
    (source / "config.json").write_text(json.dumps(config))
    with pytest.raises(NotImplementedError, match="Mistral Large 4 AWQ"):
        GPTQModel.load(str(source), tokenizer=_tokenizer(), placement=PlacementConfig(device="cpu"))


@pytest.mark.skipif(not HAS_FIXTURE, reason="frozen cleanroom fixture is not present")
def test_defusion_and_outputs_and_embeddings_parity():
    inputs = _load("inputs.safetensors")
    expected = _load("expected.safetensors")
    model = _fixture_model()
    model.set_attn_implementation("eager")

    with torch.no_grad():
        base = model(input_ids=inputs["text"], use_cache=False)
        rich = model(
            input_ids=inputs["text"],
            output_hidden_states=True,
            output_attentions=True,
            output_router_logits=True,
            use_cache=False,
        )
        suffix = model(input_ids=inputs["text"], logits_to_keep=3, use_cache=False)
        selected = model(
            input_ids=inputs["text"],
            logits_to_keep=torch.tensor([[0, 2, 4]]),
            use_cache=False,
        )
        losses = model(input_ids=inputs["text"], labels=inputs["text"], use_cache=False)
        image_ids = inputs["image"]
        image_logits = model(
            input_ids=image_ids,
            pixel_values=inputs["pixels"],
            image_sizes=inputs["sizes"],
            use_cache=False,
        ).logits
        embeddings = model.get_input_embeddings()(image_ids)
        embedded_logits = model(
            inputs_embeds=embeddings,
            pixel_values=inputs["pixels"],
            image_sizes=inputs["sizes"],
            use_cache=False,
        ).logits
    assert len(rich.hidden_states) == 5
    assert len(rich.attentions) == 4
    assert len(rich.router_logits) == 3
    assert rich.attentions[0].shape == (1, 4, 7, 7)
    assert rich.router_logits[0].shape == (7, 4)
    assert torch.equal(rich.logits, base.logits)
    _assert_close(suffix.logits, base.logits[:, -3:], "logits_to_keep suffix")
    _assert_close(
        selected.logits, base.logits[:, [0, 2, 4]], "logits_to_keep tensor"
    )
    assert torch.isfinite(losses.loss)
    assert torch.equal(image_logits, embedded_logits)
    _assert_close(image_logits, expected["image.plain"], "image plain")

    defused = MistralLarge4ForConditionalGeneration(model.config)
    defused.load_state_dict(model.state_dict(), strict=True)
    _convert_model_with_defuser(MistralLarge4QModel, defused, cleanup_original=True)
    fused = model.model.language_model.layers[1].mlp.experts
    split = defused.model.language_model.layers[1].mlp.experts
    inner = fused.gate_up_proj.shape[1] // 2
    for expert in range(fused.num_experts):
        assert torch.equal(
            split[expert].gate.weight, fused.gate_up_proj[expert, :inner]
        )
        assert torch.equal(
            split[expert].up.weight, fused.gate_up_proj[expert, inner:]
        )
        assert torch.equal(split[expert].down.weight, fused.down_proj[expert])
    with torch.no_grad():
        defused_logits = defused(input_ids=inputs["text"], use_cache=False).logits
    assert torch.equal(defused_logits, base.logits)


@torch.no_grad()
def test_image_token_with_no_image_payload_can_continue_text_generation():
    model = _fixture_model()
    text = _load("inputs.safetensors")["text"]
    marker = torch.full_like(text[:, :1], model.config.image_token_index)
    prefill = model(input_ids=text, use_cache=True)
    step = model(input_ids=marker, cache=prefill.cache, use_cache=True)
    full = model(input_ids=torch.cat((text, marker), dim=1), use_cache=False)
    _assert_close(step.logits, full.logits[:, -1:], "image token in text-only continuation")


@torch.no_grad()
def test_image_feature_output_keeps_vision_activations_and_attention():
    inputs = _load("inputs.safetensors")
    model = _fixture_model()
    features = model.get_image_features(
        inputs["pixels"], image_sizes=inputs["sizes"], output_attentions=True, output_hidden_states=True
    )
    vision = model.model.vision_tower(
        inputs["pixels"], image_sizes=inputs["sizes"], output_attentions=True, output_hidden_states=True
    )
    assert features.last_hidden_state is not None
    torch.testing.assert_close(features.last_hidden_state, vision.last_hidden_state)
    assert len(features.hidden_states) == len(vision.hidden_states)
    assert len(features.attentions) == len(vision.attentions)
    for actual, expected in zip(features.attentions, vision.attentions, strict=True):
        torch.testing.assert_close(actual, expected)


def test_activation_checkpointing_recomputes_with_the_original_shared_attention():
    text = _load("inputs.safetensors")["text"]
    full = _fixture_model().train()
    checkpointed = _fixture_model().train()
    full.set_attn_implementation("eager")
    checkpointed.set_attn_implementation("eager")
    checkpointed.gradient_checkpointing_enable()
    expected = full(input_ids=text, labels=text, use_cache=False)
    observed = checkpointed(input_ids=text, labels=text)
    torch.testing.assert_close(observed.logits, expected.logits)
    expected.loss.backward()
    observed.loss.backward()
    expected_parameters = dict(full.named_parameters())
    for name in (
        "model.language_model.layers.1.self_attn.q.weight",
        "model.language_model.layers.1.self_attn.kv_a_proj_with_mqa.weight",
        "model.language_model.layers.2.self_attn.q.weight",
        "model.language_model.layers.3.self_attn.q.weight",
    ):
        actual = checkpointed.get_parameter(name).grad
        target = expected_parameters[name].grad
        assert target.abs().max() > 0
        torch.testing.assert_close(actual, target, rtol=1e-5, atol=1e-7)
    assert observed.cache is None


@pytest.mark.parametrize("implementation", ["eager", "batched_mm", "grouped_mm"])
@torch.no_grad()
def test_routed_experts_skip_padding_and_preserve_slot_weights(implementation):
    model = _fixture_model()
    model.set_experts_implementation(implementation)
    experts = model.model.language_model.layers[1].mlp.experts
    rows = torch.linspace(-1, 1, steps=96).reshape(3, 32)
    routes = torch.tensor([[3, 0], [2, 4], [0, 3]])
    weights = torch.tensor([[0.25, 0.75], [1, 0], [0.6, 0.4]])
    expected = torch.zeros_like(rows)
    for expert in (0, 2, 3):
        gate_weight, up_weight = experts.gate_up_proj[expert].chunk(2)
        for row, slot in torch.nonzero(routes == expert).tolist():
            gate = torch.nn.functional.silu(gate_weight @ rows[row])
            expected[row] += weights[row, slot] * (experts.down_proj[expert] @ (gate * (up_weight @ rows[row])))
    torch.testing.assert_close(experts(rows, routes, weights), expected)

    # Expert 0 serves only the would-be padding slot on row 1.
    # A zero routing weight cannot mask a nonfinite expert output.
    experts.down_proj[0, 0].fill_(float("nan"))
    weights[1, 1] = float("nan")
    torch.testing.assert_close(experts(rows[1:2], routes[1:2], weights[1:2]), expected[1:2])

    for invalid in (-1, 5):
        invalid_routes = routes.clone()
        invalid_routes[1, 1] = invalid
        with pytest.raises(ValueError, match="Invalid expert route"):
            experts(rows, invalid_routes, weights)


@pytest.mark.skipif(not HAS_FIXTURE, reason="frozen cleanroom fixture is not present")
def test_conversation_calibration(tmp_path):
    source, tokenizer = _make_fixture_source(tmp_path)
    rows = [
        {"messages": [{"role": "user", "content": "5 8 11 12 17 6"}]},
        {"messages": [{"role": "user", "content": "1 5 8 11 12 17 6"}]},
    ]
    wrapper = GPTQModel.load(
        str(source),
        quantization=GPTQConfig(
            bits=4,
            group_size=32,
            placement=PlacementConfig(device="cpu"),
            offload=OffloadConfig(enabled=False),
            fallback=None,
        ),
        tokenizer=tokenizer,
        dtypes=DtypeConfig(compute=torch.float32),
    )
    result = wrapper.quantize(
        CalibrationConfig(dataset=rows, batch_size=1, min_length=1)
    )
    assert len(result["gptq"]) == 56
    with torch.no_grad():
        logits = wrapper.model(
            input_ids=torch.tensor([[5, 8, 11, 12, 17, 6]]), use_cache=False
        ).logits
    assert torch.isfinite(logits).all()
    assert logits.shape == (1, 6, 48)


@pytest.mark.skipif(not HAS_FIXTURE, reason="frozen cleanroom fixture is not present")
@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="requires a CUDA or ROCm accelerator"
    ))],
)
@torch.no_grad()
def test_cumulative_mask_after_cache_crop(device):
    model = _fixture_model().to(device)
    prompt = _load("inputs.safetensors")["text"].to(device)
    counts = torch.tensor([[1, 2, 5, 6, 6, 7, 8]], device=device)
    reference = model(input_ids=prompt, attention_mask=counts, use_cache=False)
    # A one-token prefix is indistinguishable from a binary padding mask.
    cache = model(input_ids=prompt[:, :1], attention_mask=counts[:, :1], use_cache=True).cache
    chunk = model(input_ids=prompt[:, 1:], attention_mask=counts[:, 1:], cache=cache, use_cache=True)
    _assert_close(chunk.logits, reference.logits[:, 1:], "decode after a single token")
    # Keep the count jump at the segment boundary, then replay across padding.
    cache.crop(-4)
    replay = model(input_ids=prompt[:, 3:], attention_mask=counts[:, 3:], cache=cache, use_cache=True)
    _assert_close(replay.logits, reference.logits[:, 3:], "decode after cache crop")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@torch.no_grad()
def test_softmax_scaling_matches_reference(dtype):
    pytest.importorskip("transformers", minversion="5.26.0")
    from transformers.models.mistral_large4.modeling_mistral_large4 import (
        MistralLarge4TextSoftmaxScaling as ReferenceScaling,
    )

    from gptqmodel.models.ports.mistral_large4.modeling_mistral_large4 import (
        MistralLarge4SoftmaxScaling,
    )

    heads = 4
    batch = 2
    sequence = 129
    positions = torch.arange(sequence).unsqueeze(0).expand(batch, -1).contiguous()
    query = torch.randn(batch, heads, sequence, 8, dtype=dtype)
    scale = torch.tensor(
        [
            -0.054455213248729706,
            -0.029255608096718788,
            -0.051968276500701904,
            0.01080994587391615,
        ],
        dtype=dtype,
    )
    bias = torch.ones(heads, dtype=dtype)

    local = MistralLarge4SoftmaxScaling(heads).to(dtype)
    reference = ReferenceScaling(heads).to(dtype)
    local.scale.copy_(scale)
    local.bias.copy_(bias)
    reference.scale.copy_(scale)
    reference.bias.copy_(bias)

    factor = local.multiplier(positions)
    torch.testing.assert_close(
        query * factor.to(dtype),
        reference(query, positions, head_dim_first=True),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        (query * factor.to(dtype)).transpose(1, 2),
        reference(query.transpose(1, 2), positions, head_dim_first=False),
        rtol=0,
        atol=0,
    )
