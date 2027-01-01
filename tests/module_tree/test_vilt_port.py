# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest
import torch

from gptqmodel import (
    BACKEND,
    AWQConfig,
    CalibrationConfig,
    DtypeConfig,
    EagerAttn,
    GPTQConfig,
    GPTQModel,
    HubConfig,
    OffloadConfig,
    PlacementConfig,
)
from gptqmodel.models.definitions.vilt import ViltQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.vilt.configuration import ViltConfig
from gptqmodel.models.ports.vilt.modeling import (
    ViltForImageAndTextRetrieval,
    ViltForImagesAndTextClassification,
    ViltForQuestionAnswering,
    ViltModel,
)
from gptqmodel.models.ports.vilt.processing import ViltImageProcessor
from gptqmodel.nn_modules.qlinear import BaseQuantLinear

from .owl_fixtures import TARGETS, TINY, write_clip_tokenizer


def test_vilt_release():
    config = ViltConfig.load(Path(__file__).parents[1] / "fixtures/ports/vilt")
    with torch.device("meta"):
        model = ViltForQuestionAnswering(config)
    plan = ModulePlan.from_tree(ViltQModel.module_tree)
    assert len(model.vilt.encoder.layers) == 12
    for layer in model.vilt.encoder.layers:
        owners = {k.rpartition(".")[0] for k in layer.state_dict()}
        assert {k for k in owners if plan.find(k).quantize} == TARGETS
        assert owners - TARGETS == {"input_layernorm", "post_attn_layernorm"}


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
@pytest.mark.parametrize("cls", [ViltForQuestionAnswering, ViltForImagesAndTextClassification, ViltForImageAndTextRetrieval])
def test_vilt_reload(tmp_path, recipe, cls):
    paired = cls is ViltForImagesAndTextClassification
    config = ViltConfig(**TINY["vision_config"], vocab_size=64, num_labels=5)
    if paired:
        config.num_images = 2
        config.modality_type_vocab_size = 3
    native = cls(config).eval()
    state = native.state_dict()
    state["vilt.encoder.layer.0.attention.attention.query.weight"] = state.pop(
        "vilt.encoder.layers.0.self_attn.q.weight"
    )
    native.save(tmp_path, state_dict=state)
    ViltImageProcessor(size={"shortest_edge": 64}, size_divisor=8).save(tmp_path)
    write_clip_tokenizer(tmp_path)
    options = {
        "dtypes": DtypeConfig(compute=torch.bfloat16),
        "attn": EagerAttn(),
        "backend": BACKEND.TORCH,
        "hub": HubConfig(offline=True),
    }
    quant = recipe(bits=4, group_size=32, placement=PlacementConfig(device="cpu"), fallback=None, offload=OffloadConfig(enabled=recipe is GPTQConfig))
    loaded = GPTQModel.load(tmp_path, quantization=quant, **options)
    images = torch.randint(0, 256, (3, 3, 72, 80), dtype=torch.uint8, generator=torch.Generator().manual_seed(9))
    if paired:
        with pytest.raises(ValueError, match="two consecutive"):
            loaded.processor(images[0], text="a")
        images = torch.stack([images, images.roll(1, 0)], dim=1)
    rows = [dict(loaded.processor(image, text="a", return_tensors="pt")) for image in images]
    loaded.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dst = tmp_path / "packed"
    loaded.save(dst)
    packed = GPTQModel.load(dst, placement=PlacementConfig(device="cpu"), **options)
    assert {name for name, module in packed.model.named_modules() if isinstance(module, BaseQuantLinear)} == {
        f"vilt.encoder.layers.{i}.{path}" for i in range(2) for path in TARGETS
    }
    with torch.inference_mode():
        args = packed.processor(images.flatten(0, 1) if paired else images, text=["a", "a b", "b"], return_tensors="pt")
        args["pixel_values"] = args["pixel_values"].bfloat16()
        result = packed.model(**args).logits
        assert result.shape == (3, 1 if cls is ViltForImageAndTextRetrieval else 5) and result.isfinite().all()
        torch.testing.assert_close(result, loaded.model(**args).logits, rtol=0, atol=0)
        if cls is ViltForImageAndTextRetrieval:
            for key, value in native.rank_output.state_dict().items():
                torch.testing.assert_close(packed.model.rank_output.state_dict()[key], value.bfloat16(), atol=0, rtol=0)
        else:
            torch.testing.assert_close(packed.model.classifier[3].weight, native.classifier[3].weight.bfloat16())


def test_vilt_question_mask_and_image_contract():
    config = ViltConfig(**TINY["vision_config"], vocab_size=64, num_labels=5, max_position_embeddings=4)
    model = ViltForQuestionAnswering(config).eval()
    pixels = torch.randn(1, 3, 64, 96)
    ids = torch.tensor([[1, 2, 3]])
    with torch.inference_mode():
        scores = model(ids, pixels).logits
        padded = model(torch.tensor([[1, 2, 3, 4]]), pixels, attention_mask=torch.tensor([[1, 1, 1, 0]]))
        torch.testing.assert_close(scores, padded.logits, atol=1e-5, rtol=1e-5)
        with pytest.raises(ValueError, match="unpadded"):
            model(ids, pixels, pixel_mask=torch.zeros(1, 64, 96))
        with pytest.raises(ValueError, match="token limit"):
            model(ids.repeat(1, 2), pixels)


def test_vilt_pair_order_and_batch_isolation():
    config = ViltConfig(**TINY["vision_config"], vocab_size=64, num_labels=2, num_images=2, modality_type_vocab_size=3)
    model = ViltForImagesAndTextClassification(config).eval()
    pixels = torch.randn(2, 2, 3, 64, 64)
    ids = torch.tensor([[1, 2], [3, 4]])
    with torch.inference_mode():
        logits = model(ids, pixels).logits
        expected = torch.cat([model(ids[i:i+1], pixels[i:i+1]).logits for i in range(2)])
        torch.testing.assert_close(logits, expected)
        with pytest.raises(ValueError, match="two images"):
            model(ids, pixels[:, :1])
        features = model.vilt.embedder(ids[:1].expand(2, -1), pixels[0, :1].expand(2, -1, -1, -1), torch.zeros_like(ids), 2)
        torch.testing.assert_close(features[0, :2], features[1, :2])
        embeddings = model.vilt.embedder.token_type_embeddings.weight
        torch.testing.assert_close(features[1, 2] - features[0, 2], embeddings[2] - embeddings[1])


def test_vilt_retrieval_matches_reference():
    reference = pytest.importorskip("transformers")
    config = dict(**TINY["vision_config"], vocab_size=64, layer_norm_eps=1e-12)
    oracle = reference.ViltForImageAndTextRetrieval(reference.ViltConfig(**config)).eval()
    native = ViltForImageAndTextRetrieval(ViltConfig(**config)).eval()
    state = native._normalize_checkpoint_state_dict(oracle.state_dict())
    # The release persists this buffer, while the reference constructs it at runtime.
    state["vilt.embedder.text_embeddings.position_ids"] = torch.arange(40)[None]
    native.load_state_dict(state, strict=True)
    pixels = torch.randn(2, 3, 64, 80)
    ids = torch.tensor([[1, 2, 0], [1, 4, 2]])
    with torch.inference_mode():
        inputs = {"input_ids": ids, "pixel_values": pixels, "attention_mask": ids.ne(0).long()}
        expected = oracle(**inputs).logits
        torch.testing.assert_close(native(**inputs).logits, expected)
        with pytest.raises(ValueError, match="one image"):
            native(ids, pixels[:1])


def test_vilt_defaults_to_eager_and_rejects_sdpa():
    config = dict(**TINY["vision_config"], vocab_size=64)
    model = ViltForImageAndTextRetrieval(ViltConfig(**config))
    assert model.config._attn_implementation == "eager"
    with pytest.raises(ValueError, match="does not support"):
        ViltForImageAndTextRetrieval(ViltConfig(**config, attn_implementation="sdpa"))


def test_vilt_training_dropout_matches_reference(monkeypatch):
    reference = pytest.importorskip("transformers")
    base = dict(**TINY["vision_config"], vocab_size=64, layer_norm_eps=1e-12)
    oracle = reference.ViltForImageAndTextRetrieval(
        reference.ViltConfig(**base, hidden_dropout_prob=0.5, attention_probs_dropout_prob=0.5)
    )
    native = ViltForImageAndTextRetrieval(ViltConfig(**base, hidden_dropout_prob=0.5, attention_dropout=0.5))
    state = native._normalize_checkpoint_state_dict(oracle.state_dict())
    state["vilt.embedder.text_embeddings.position_ids"] = torch.arange(40)[None]
    native.load_state_dict(state, strict=True)
    oracle.train()
    native.train()
    pixels = torch.randn(2, 3, 64, 80, generator=torch.Generator().manual_seed(4))
    ids = torch.tensor([[1, 2, 0], [1, 4, 2]])
    mask = ids.ne(0).long()
    # The reference visual embedder samples an arbitrary patch order through
    # multinomial, consuming RNG before dropout. Keep patch order fixed so the
    # dropout call sequence can be compared deterministically.
    monkeypatch.setattr(
        torch, "multinomial",
        lambda input, num_samples, replacement=False, **kwargs: torch.arange(num_samples, device=input.device),
    )
    torch.manual_seed(55)
    expected = oracle(input_ids=ids, pixel_values=pixels, attention_mask=mask).logits
    torch.manual_seed(55)
    actual = native(ids, pixels, attention_mask=mask).logits
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("recipe,prefix", [(GPTQConfig, ""), (AWQConfig, "vilt.")])
def test_vilt_features_without_tokenizer(tmp_path, recipe, prefix):
    config = ViltConfig(**TINY["vision_config"], vocab_size=64)
    model = ViltModel(config).eval().bfloat16()
    state = {prefix + key: value for key, value in model.state_dict().items()}
    state[prefix + "encoder.layer.0.attention.attention.query.weight"] = state.pop(
        prefix + "encoder.layers.0.self_attn.q.weight"
    )
    model.save(tmp_path, state_dict=state)
    opts = {
        "dtypes": DtypeConfig(compute=torch.bfloat16),
        "attn": EagerAttn(),
        "backend": BACKEND.TORCH,
        "hub": HubConfig(offline=True),
    }
    cpu = PlacementConfig(device="cpu")
    quant = recipe(bits=4, group_size=32, placement=cpu, fallback=None, offload=OffloadConfig(enabled=not prefix))
    loaded = GPTQModel.load(tmp_path, quantization=quant, **opts)
    assert isinstance(loaded.model, ViltModel)
    rows = [
        {
            "input_ids": torch.tensor([[1, i, 0]]),
            "attention_mask": torch.tensor([[1, 1, 0]]),
            "pixel_values": torch.randn(1, 3, 32, 48, dtype=torch.bfloat16),
        }
        for i in range(3, 6)
    ]
    with torch.inference_mode():
        reference = model(**rows[0])
        dense = GPTQModel.load(tmp_path, placement=cpu, **opts)
        actual = dense.model(**rows[0])
        assert actual.last_hidden_state.shape == (1, 4 + 32 * 48 // config.patch_size**2, config.hidden_size)
        torch.testing.assert_close(actual.last_hidden_state, reference.last_hidden_state, atol=0, rtol=0)
        torch.testing.assert_close(actual.pooler_output, reference.pooler_output, atol=0, rtol=0)
    loaded.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    loaded.save(tmp_path / "packed")
    packed = GPTQModel.load(tmp_path / "packed", placement=cpu, **opts)
    assert {k for k, m in packed.model.named_modules() if isinstance(m, BaseQuantLinear)} == {
        f"encoder.layers.{i}.{path}" for i in range(2) for path in TARGETS
    }
    with torch.inference_mode():
        result = packed.model(**rows[0])
        expected = loaded.model(**rows[0])
        torch.testing.assert_close(result.last_hidden_state, expected.last_hidden_state, atol=0, rtol=0)
        torch.testing.assert_close(result.pooler_output, expected.pooler_output, atol=0, rtol=0)


def test_vilt_features_match_raster_order(monkeypatch):
    reference = pytest.importorskip("transformers")
    options = dict(**TINY["vision_config"], vocab_size=64, layer_norm_eps=1e-12)
    oracle = reference.ViltModel(reference.ViltConfig(**options)).eval()
    native = ViltModel(ViltConfig(**options)).eval()
    state = native._normalize_checkpoint_state_dict(oracle.state_dict())
    state["embedder.text_embeddings.position_ids"] = torch.arange(40)[None]
    native.load_state_dict(state, strict=True)
    pixels = torch.randn(2, 3, 64, 80)
    ids = torch.tensor([[1, 2, 0], [1, 4, 2]])
    # Fix the reference sampler's permutation so patch positions compare directly.
    with torch.inference_mode():
        actual = native(ids, pixels, attention_mask=ids.ne(0).long())
        monkeypatch.setattr(
            torch, "multinomial",
            lambda input, num_samples, replacement=False, **kwargs: torch.arange(num_samples, device=input.device),
        )
        expected = oracle(input_ids=ids, pixel_values=pixels, attention_mask=ids.ne(0).long())
        torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state)
        torch.testing.assert_close(actual.pooler_output, expected.pooler_output)
