# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path

import pytest
import torch

from gptqmodel import (
    BACKEND,
    AWQConfig,
    CalibrationConfig,
    DtypeConfig,
    GPTQConfig,
    GPTQModel,
    OffloadConfig,
    PlacementConfig,
)
from gptqmodel.models.auto import select_model_definition
from gptqmodel.models.definitions.marian import MarianTranslationQModel
from gptqmodel.models.definitions.seq_decoders import MarianQModel
from gptqmodel.models.local import local_model_loader_for_config
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.marian.checkpoint import checkpoint_key
from gptqmodel.models.ports.marian.modeling import MarianMTModel
from gptqmodel.models.ports.seq_decoders.configuration import MarianConfig
from gptqmodel_torch.tokenization.legacy_translation import MarianTokenizer
from tests.test_tokenization_legacy_batch5 import _write_sentencepiece


def _settings(**overrides):
    return {
        "architectures": ["MarianMTModel"], "vocab_size": 64, "d_model": 32, "encoder_layers": 1,
        "decoder_layers": 2, "encoder_attention_heads": 4, "decoder_attention_heads": 2, "encoder_ffn_dim": 48,
        "decoder_ffn_dim": 64, "max_position_embeddings": 32, "pad_token_id": 1, "eos_token_id": 0,
        "decoder_start_token_id": 1, "scale_embedding": True, "dropout": 0.0, **overrides,
    }


@pytest.mark.parametrize(("width", "vocab", "positions", "digest"), [
    (512, 59514, 512, "48119ff21b5399bdefa0606e1c5b0a3e84b2627439d82d9ae8da148c0707888d"),
    (1024, 53017, None, "2cbff00086a38565afd3e96845429f47aaacbf192a9d8506872d8561a4573b6a"),
])
def test_marian_release_inventory_and_decoder_plan(width, vocab, positions, digest):
    config = MarianConfig(**_settings(
        vocab_size=vocab, d_model=width, encoder_layers=6, decoder_layers=6, encoder_attention_heads=width // 64,
        decoder_attention_heads=width // 64, encoder_ffn_dim=4 * width, decoder_ffn_dim=4 * width,
        max_position_embeddings=positions or 1024,
    ))
    with torch.device("meta"):
        model = MarianMTModel(config)
    shapes = {name: list(weight.shape) for name, weight in model.state_dict().items()}
    for owner in ("model.encoder.token_embedding", "model.decoder.token_embedding", "lm_head"):
        assert shapes.pop(f"{owner}.weight") == shapes["model.shared.weight"]
    if positions is None:
        for side in ("encoder", "decoder"):
            assert shapes.pop(f"model.{side}.position_embedding.weight") == [1024, width]
    assert len(shapes) == (256 if positions else 254)
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest() == digest

    definition = select_model_definition("marian", config)
    assert definition is MarianTranslationQModel
    tree = definition.module_tree
    plan = ModulePlan.from_tree(tree)
    inventory_path = Path(__file__).parent / "fixtures" / "registered_module_plans.json"
    inventory = json.loads(inventory_path.read_text())["cases"]["MarianTranslationQModel/gptq"]
    assert definition.extract_layers_node() == inventory["layers"]
    assert definition.build_layer_modules(tree, include_capture_only=True) == inventory["blocks"]
    for layer in model.get_decoder().layers:
        assert definition.awq_fold_declarations(None, layer) == []
        for key in layer.state_dict():
            spec = plan.find(key.rsplit(".", 1)[0])
            assert spec is not None and (spec.quantize or "!" in spec.flags)


def test_marian_parallel_vocabulary_dispatch():
    payload = {"model_type": "marian", "architectures": ["MarianForCausalLM"], "is_encoder_decoder": False}
    config = MarianConfig.from_dict(payload)
    assert select_model_definition("marian", config) is MarianQModel
    assert local_model_loader_for_config(payload) is MarianQModel.loader
    config = MarianConfig(**_settings(share_encoder_decoder_embeddings=False, decoder_vocab_size=80))
    model = MarianMTModel(config)
    assert model.get_input_embeddings().num_embeddings == 64
    assert model.get_decoder().token_embedding.num_embeddings == 80
    assert model.get_input_embeddings().weight is not model.get_decoder().token_embedding.weight
    assert model.get_output_embeddings().weight is model.get_decoder().token_embedding.weight
    assert MarianTranslationQModel.get_lazy_checkpoint_aliases(config) == ()


@pytest.mark.parametrize(("shared", "tied"), [(True, True), (True, False), (False, True), (False, False)])
@torch.no_grad()
def test_marian_independent_reference(shared, tied):
    transformers = pytest.importorskip("transformers")
    config = _settings(share_encoder_decoder_embeddings=shared, tie_word_embeddings=tied,
                       decoder_vocab_size=64 if shared else 80, attn_implementation="eager")
    reference = transformers.MarianMTModel(transformers.MarianConfig(**config)).eval()
    model = MarianMTModel(MarianConfig(**config)).eval()
    reference.final_logits_bias.copy_(torch.linspace(-0.03, 0.03, config["decoder_vocab_size"]))
    model.load_state_dict({checkpoint_key(key): weight for key, weight in reference.state_dict().items()}, strict=True)
    assert (model.get_encoder().token_embedding.weight is model.get_decoder().token_embedding.weight) == (shared and tied)
    assert (model.get_output_embeddings().weight is model.get_decoder().token_embedding.weight) == tied
    ids = torch.tensor([[4, 5, 6, 0], [7, 8, 0, 1]])
    mask = ids.ne(1).long()
    target = torch.tensor([[1, 9, 10, 11], [1, 12, 13, 14]])
    inputs = {"input_ids": ids, "attention_mask": mask}
    args = {**inputs, "decoder_input_ids": target, "output_attentions": True, "use_cache": False}
    expected = reference(**args)
    actual = model(**args)
    torch.testing.assert_close(actual.logits, expected.logits, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(actual.cross_attentions[-1], expected.cross_attentions[-1])
    embedded = {**inputs, "decoder_inputs_embeds": model.get_decoder().token_embedding(target)}
    torch.testing.assert_close(model(**embedded).logits, reference(**embedded).logits, atol=1e-6, rtol=1e-5)

    memory = model.get_encoder()(**inputs)
    cache_inputs = {"encoder_outputs": memory, "attention_mask": mask, "use_cache": True}
    prefix = model(decoder_input_ids=target[:, :-1], **cache_inputs)
    cross_keys = prefix.cache.cross_attention_cache.layers[0].keys
    step = model(decoder_input_ids=target[:, -1:], cache=prefix.cache, **cache_inputs)
    assert step.cache.cross_attention_cache.layers[0].keys is cross_keys
    torch.testing.assert_close(step.logits, actual.logits[:, -1:])
    beam = {"max_new_tokens": 4, "num_beams": 2}
    torch.testing.assert_close(model.generate(**inputs, **beam), reference.generate(**inputs, **beam))


@pytest.fixture
def checkpoint(tmp_path):
    _write_sentencepiece(tmp_path / "source.spm")
    _write_sentencepiece(tmp_path / "target.spm")
    pieces = ["</s>", "<pad>", "<unk>", "▁", "h", "e", "l", "o", "w", "r", "d", "!", "▁hello", ">>fr<<"]
    (tmp_path / "vocab.json").write_text(json.dumps({piece: index for index, piece in enumerate(pieces)}))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "MarianTokenizer"}))
    with torch.random.fork_rng():
        torch.manual_seed(91)
        model = MarianMTModel(MarianConfig(**_settings())).eval()
    with torch.no_grad():
        model.model.encoder.position_embedding.weight[2, 3] = 0.65
        model.final_logits_bias[0, 12] = 0.25
    weights = model.state_dict()
    frozen_encoder = {name: weight.clone() for name, weight in model.get_encoder().state_dict().items()}
    frozen_bias = model.final_logits_bias.clone()
    for name in ("model.shared.weight", "model.encoder.token_embedding.weight", "lm_head.weight",
                 "model.decoder.position_embedding.weight"):
        del weights[name]
    for owned, released in (
        ("model.decoder.token_embedding.weight", "model.decoder.embed_tokens.weight"),
        ("model.encoder.position_embedding.weight", "model.encoder.embed_positions.weight"),
        ("model.decoder.layers.0.mlp.up.weight", "model.decoder.layers.0.fc1.weight"),
    ):
        weights[released] = weights.pop(owned)
    model.save(tmp_path, state_dict=weights)
    return frozen_encoder, frozen_bias


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_marian_translation_round_trip(tmp_path, checkpoint, method):
    quant = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=method is GPTQConfig))
    if method is AWQConfig:
        quant.fallback = None
    wrapped = GPTQModel.load(tmp_path, quantization=quant, dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    assert isinstance(wrapped, MarianTranslationQModel)
    assert isinstance(wrapped.tokenizer.tokenizer, MarianTokenizer)
    if method is GPTQConfig:
        for owner in ("model.shared", "model.encoder.token_embedding", "lm_head"):
            assert wrapped.checkpoint_source.resolve_tensor_source(owner, "weight")[0] == "model.decoder.embed_tokens.weight"
    rows = [wrapped.tokenizer(">>fr<< hello world", text_target="hello!", return_tensors="pt")]
    wrapped.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    saved = tmp_path / "packed"
    wrapped.save(saved)
    packed = GPTQModel.load(saved, dtypes=DtypeConfig(compute=torch.bfloat16), placement=PlacementConfig(device="cpu"), backend=BACKEND.TORCH)
    model = packed.model
    assert model.get_decoder().token_embedding.weight is model.get_input_embeddings().weight
    assert model.get_output_embeddings().weight is model.get_input_embeddings().weight
    frozen_encoder, frozen_bias = checkpoint
    for name, weight in model.get_encoder().state_dict().items():
        torch.testing.assert_close(weight, frozen_encoder[name].to(weight))
    torch.testing.assert_close(model.final_logits_bias, frozen_bias.to(model.final_logits_bias))
    for layer in model.get_decoder().layers:
        assert sum(hasattr(module, "qweight") for module in layer.modules()) == 10
    inputs = packed.tokenizer(">>fr<< hello world", return_tensors="pt")
    assert torch.equal(inputs.input_ids, rows[0].input_ids)
    assert packed.generate(**inputs, max_new_tokens=4).shape[0] == 1


@pytest.mark.parametrize("shared", [True, False])
@pytest.mark.parametrize("tied", [True, False])
@torch.no_grad()
def test_marian_resize_keeps_source_and_target_vocabularies_consistent(shared, tied):
    target = 64 if shared else 80
    config = MarianConfig(**_settings(
        share_encoder_decoder_embeddings=shared, decoder_vocab_size=target, tie_word_embeddings=tied,
    ))
    model = MarianMTModel(config).eval()
    model.final_logits_bias.copy_(torch.linspace(-0.1, 0.1, target))
    ids = torch.tensor([[2, 5, 7, 6]])
    expected = model(ids, decoder_input_ids=ids).logits
    original_head = model.lm_head
    original_bias = model.final_logits_bias.clone()
    source = model.resize_token_embeddings(69, pad_to_multiple_of=8, mean_resizing=False)
    assert source.num_embeddings == config.vocab == model.get_encoder().token_embedding.num_embeddings == 72
    if shared:
        with pytest.raises(ValueError, match="resize_token_embeddings"):
            model.resize_decoder_token_embeddings(88)
    else:
        assert model.lm_head is original_head
        assert model.lm_head.out_features == config.decoder_vocab_size == target
        torch.testing.assert_close(model(ids, decoder_input_ids=ids).logits, expected)
        model.resize_decoder_token_embeddings(88)
    size = 72 if shared else 88
    decoder = model.get_decoder().token_embedding
    assert decoder.num_embeddings == config.decoder_vocab_size == model.lm_head.out_features == size
    assert (model.lm_head.weight is decoder.weight) == tied
    assert model.final_logits_bias.shape == (1, size)
    torch.testing.assert_close(model.final_logits_bias[:, :target], original_bias)
    assert not model.final_logits_bias[:, target:].any()
    torch.testing.assert_close(model(ids, decoder_input_ids=ids).logits[..., :target], expected)
    resize = model.resize_token_embeddings if shared else model.resize_decoder_token_embeddings
    resize(56)
    assert config.vocab == (56 if shared else 72)
    assert config.decoder_vocab_size == model.lm_head.out_features == 56
    torch.testing.assert_close(model.final_logits_bias, original_bias[:, :56])
    torch.testing.assert_close(model(ids, decoder_input_ids=ids).logits, expected[..., :56])
