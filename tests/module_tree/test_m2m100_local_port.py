# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json

import pytest
import torch

from gptqmodel import (
    BACKEND,
    AWQConfig,
    CalibrationConfig,
    DtypeConfig,
    GPTQConfig,
    GPTQModel,
    ModelConfig,
    OffloadConfig,
    PlacementConfig,
)
from gptqmodel.models.definitions.m2m100 import M2M100QModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.m2m100.checkpoint import checkpoint_key
from gptqmodel.models.ports.m2m100.configuration import M2M100Config
from gptqmodel.models.ports.m2m100.modeling import M2M100ForConditionalGeneration
from gptqmodel_torch.tokenization.legacy_translation import M2M100Tokenizer
from tests.test_tokenization_legacy_batch5 import _write_checkpoint


@pytest.mark.parametrize(("vocab", "digest"), [
    (128112, "6755994f448f0e4ca9cea6cbb30ec607d8f2d4d4db56c709e21f3021d72415ee"),
    (256206, "eb5186babd60745cffa1ee6e16d7945445987389156c390a384978ce3d55d445"),
])
def test_m2m100_released_inventory_and_decoder_plan(vocab, digest):
    config = ModelConfig.build("m2m_100", vocab_size=vocab, encoder_layerdrop=0, decoder_layerdrop=0)
    with torch.device("meta"):
        model = M2M100ForConditionalGeneration(config)
    shapes = {name: list(value.shape) for name, value in model.state_dict().items()}
    assert shapes.pop("model.decoder.token_embedding.weight") == shapes["model.encoder.token_embedding.weight"]
    assert len(shapes) == 510
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest() == digest
    plan = ModulePlan.from_tree(M2M100QModel.module_tree)
    expected = {"mlp.up", "mlp.down"} | {
        f"{attn}.{leaf}" for attn in ("self_attn", "cross_attn") for leaf in ("q", "k", "v", "out")
    }
    for parameter in model.get_decoder().layers[0].state_dict():
        owner = parameter.rsplit(".", 1)[0]
        spec = plan.find(owner)
        assert spec is not None and spec.quantize == (owner in expected)
    blocks = M2M100QModel.build_layer_modules(M2M100QModel.module_tree)
    assert {name for group in blocks for name in group if not name.endswith(":!")} == expected


def settings(**overrides):
    return {
        "vocab_size": 128, "d_model": 32, "max_position_embeddings": 8, "encoder_layers": 2, "decoder_layers": 2,
        "encoder_attention_heads": 4, "decoder_attention_heads": 2, "encoder_ffn_dim": 48, "decoder_ffn_dim": 64,
        "encoder_layerdrop": 0, "decoder_layerdrop": 0, "dropout": 0.0, **overrides,
    }


def batch():
    ids = torch.tensor([[1, 5, 1, 7, 8, 2], [4, 8, 2, 1, 1, 1]])
    return {"input_ids": ids, "attention_mask": ids.ne(1).long()}


@pytest.fixture
def checkpoint(tmp_path):
    _write_checkpoint(tmp_path, model_type="m2m_100", tokenizer_class="M2M100Tokenizer")
    with torch.random.fork_rng():
        torch.manual_seed(41)
        model = M2M100ForConditionalGeneration(M2M100Config(**settings())).eval()
    weights = model.state_dict()
    for native, released in (
        ("model.encoder.token_embedding.weight", "model.shared.weight"),
        ("model.decoder.token_embedding.weight", "model.decoder.embed_tokens.weight"),
        ("model.decoder.layers.0.cross_attn_layer_norm.weight", "model.decoder.layers.0.encoder_attn_layer_norm.weight"),
        ("model.decoder.layers.0.mlp.up.weight", "model.decoder.layers.0.fc1.weight"),
    ):
        weights[released] = weights.pop(native).clone()
    weights["model.encoder.embed_tokens.weight"] = weights["model.shared.weight"].clone()
    weights["lm_head.weight"] = weights["lm_head.weight"].clone()
    model.save(tmp_path, state_dict=weights)
    return model


@torch.no_grad()
def test_independent_m2m100_reference_and_padded_positions():
    transformers = pytest.importorskip("transformers")
    options = settings(attn_implementation="eager")
    reference = transformers.M2M100ForConditionalGeneration(transformers.M2M100Config(**options)).eval()
    model = M2M100ForConditionalGeneration(M2M100Config(**options)).eval()
    weights = {checkpoint_key(name): value for name, value in reference.state_dict().items()}
    weights["model.decoder.token_embedding.weight"] = weights["model.encoder.token_embedding.weight"]
    model.load_state_dict(weights, strict=True)
    inputs = batch()
    decoder_ids = torch.tensor([[2, 11, 14, 5], [2, 11, 15, 7]])
    args = {**inputs, "decoder_input_ids": decoder_ids, "output_attentions": True, "use_cache": False}
    ours = model(**args)
    expected = reference(**args)
    torch.testing.assert_close(ours.logits, expected.logits, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(ours.encoder_last_hidden_state, expected.encoder_last_hidden_state)
    torch.testing.assert_close(ours.cross_attentions[-1], expected.cross_attentions[-1])
    embeds = model.get_input_embeddings()(inputs["input_ids"])
    embedded = {"inputs_embeds": embeds, "attention_mask": inputs["attention_mask"], "decoder_input_ids": decoder_ids}
    torch.testing.assert_close(model(**embedded).logits, reference(**embedded).logits, atol=1e-6, rtol=1e-5)

    encoded = model.get_encoder()(**inputs)
    prefill = model(encoder_outputs=encoded, attention_mask=inputs["attention_mask"],
                    decoder_input_ids=decoder_ids[:, :-1], use_cache=True)
    reused = prefill.cache.cross_attention_cache.layers[0].keys
    step = model(encoder_outputs=encoded, attention_mask=inputs["attention_mask"],
                 decoder_input_ids=decoder_ids[:, -1:], cache=prefill.cache, use_cache=True)
    torch.testing.assert_close(step.logits, ours.logits[:, -1:])
    assert step.cache.cross_attention_cache.layers[0].keys is reused
    params = {"max_new_tokens": 4, "num_beams": 2, "forced_bos_token_id": 11}
    generated = model.generate(**inputs, **params)
    assert generated[:, 1].tolist() == [11, 11]
    torch.testing.assert_close(generated, reference.generate(**inputs, **params))


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_m2m100_translation_round_trip(tmp_path, checkpoint, method):
    quant = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=method is GPTQConfig))
    if method is AWQConfig:
        quant.fallback = None
    wrapped = GPTQModel.load(tmp_path, quantization=quant, dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    if method is GPTQConfig:
        assert wrapped.checkpoint_source is not None
        source, *_ = wrapped.checkpoint_source.resolve_tensor_source("model.encoder.token_embedding", "weight")
        assert source == "model.shared.weight"
    pieces = wrapped.tokenizer.tokenizer
    assert isinstance(pieces, M2M100Tokenizer)
    pieces.src_lang, pieces.tgt_lang = "en", "fr"
    example = wrapped.tokenizer("hello world", text_target="hello!", return_tensors="pt")
    wrapped.quantize(CalibrationConfig(dataset=[example], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    saved = tmp_path / "packed"
    wrapped.save(saved)
    loaded = GPTQModel.load(saved, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    model = loaded.model
    assert model.get_input_embeddings() is model.get_decoder().token_embedding
    assert model.get_input_embeddings().weight is model.get_output_embeddings().weight
    for key, weight in model.get_encoder().state_dict().items():
        torch.testing.assert_close(weight, checkpoint.get_encoder().state_dict()[key].to(weight))
    for layer in model.get_decoder().layers:
        assert sum(hasattr(module, "qweight") for module in layer.modules()) == 10
    loaded.tokenizer.tokenizer.src_lang = "en"
    inputs = loaded.tokenizer("hello world", return_tensors="pt")
    assert torch.equal(inputs.input_ids, example.input_ids)
    tokens = loaded.generate(**inputs, forced_bos_token_id=pieces.get_lang_id("fr"), max_new_tokens=4)
    assert tokens[0, 1].item() == pieces.get_lang_id("fr")
