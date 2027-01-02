# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path

import pytest
import torch
from torch import nn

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
from gptqmodel.models.definitions.mbart import (
    MBartClassificationQModel,
    MBartQuestionAnsweringQModel,
    MBartTranslationQModel,
)
from gptqmodel.models.definitions.seq_decoders import MBartQModel
from gptqmodel.models.local import local_model_loader_for_config
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.mbart.checkpoint import checkpoint_key
from gptqmodel.models.ports.mbart.modeling import (
    MBartForConditionalGeneration,
    MBartForQuestionAnswering,
    MBartForSequenceClassification,
)
from gptqmodel.models.ports.seq_decoders.configuration import MBartConfig
from gptqmodel_torch.tokenization.legacy_mbart import MBartTokenizer
from gptqmodel_torch.tokenization.legacy_mbart50 import MBart50Tokenizer
from tests.test_tokenization_legacy_batch5 import _write_checkpoint


def _settings(**overrides):
    return {
        "architectures": ["MBartForConditionalGeneration"], "vocab_size": 96, "d_model": 32,
        "encoder_layers": 1, "decoder_layers": 2, "encoder_attention_heads": 4, "decoder_attention_heads": 2,
        "encoder_ffn_dim": 48, "decoder_ffn_dim": 64, "max_position_embeddings": 32, "scale_embedding": True,
        "decoder_start_token_id": 2, "dropout": 0.0, **overrides,
    }


@pytest.mark.parametrize(("vocab", "digest"), [
    (250027, "817077cf406e8dae8863ad0f458e898d8c3dc2ad55b7970f6a06716672010657"),
    (250054, "798393a05c32279c67dcfe20e0cf6a88fd725506ada2e97dbcb1fe2125f04c95"),
])
def test_mbart_release_inventory_and_decoder_plan(vocab, digest):
    config = MBartConfig(vocab_size=vocab, scale_embedding=True, architectures=["MBartForConditionalGeneration"])
    with torch.device("meta"):
        model = MBartForConditionalGeneration(config)
    shapes = {name: list(weight.shape) for name, weight in model.state_dict().items()}
    for owner in ("model.encoder.token_embedding", "model.decoder.token_embedding", "lm_head"):
        assert shapes.pop(f"{owner}.weight") == shapes["model.shared.weight"]
    assert len(shapes) == 516
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest() == digest

    definition = select_model_definition("mbart", config)
    assert definition is MBartTranslationQModel
    tree = definition.module_tree
    plan = ModulePlan.from_tree(tree)
    inventory_path = Path(__file__).parent / "fixtures" / "registered_module_plans.json"
    inventory = json.loads(inventory_path.read_text())["cases"]["MBartTranslationQModel/gptq"]
    assert definition.extract_layers_node() == inventory["layers"]
    assert definition.build_layer_modules(tree, include_capture_only=True) == inventory["blocks"]
    for layer in model.get_decoder().layers:
        assert definition.awq_fold_declarations(None, layer) == []
        for key in layer.state_dict():
            spec = plan.find(key.rsplit(".", 1)[0])
            assert spec is not None and (spec.quantize or "!" in spec.flags)


@pytest.mark.parametrize(("options", "definition"), [
    ({}, MBartTranslationQModel),
    ({"architectures": ["MBartForQuestionAnswering"]}, MBartQuestionAnsweringQModel),
    ({"architectures": ["MBartForSequenceClassification"]}, MBartClassificationQModel),
    ({"architectures": ["MBartForCausalLM"]}, MBartQModel),
    ({"is_encoder_decoder": False, "is_decoder": True}, MBartQModel),
])
def test_mbart_architecture_dispatch(options, definition):
    payload = {"model_type": "mbart", **options}
    assert local_model_loader_for_config(payload) is definition.loader
    assert select_model_definition("mbart", MBartConfig.from_dict(payload)) is definition


@pytest.mark.parametrize("tied", [True, False])
@torch.no_grad()
def test_mbart_independent_reference_and_generation(tied):
    transformers = pytest.importorskip("transformers")
    config = _settings(attn_implementation="eager", tie_word_embeddings=tied)
    reference = transformers.MBartForConditionalGeneration(transformers.MBartConfig(**config)).eval()
    model = MBartForConditionalGeneration(MBartConfig(**config)).eval()
    reference.final_logits_bias.copy_(torch.linspace(-0.03, 0.03, config["vocab_size"]))
    model.load_state_dict({checkpoint_key(key): weight for key, weight in reference.state_dict().items()}, strict=True)
    assert (model.get_output_embeddings().weight is model.get_input_embeddings().weight) == tied
    assert (model.get_decoder().token_embedding.weight is model.get_input_embeddings().weight) == tied

    ids = torch.tensor([[4, 5, 6, 2, 54], [7, 8, 2, 54, 1]])
    labels = torch.tensor([[10, 11, 12, 2, 55], [12, 13, 2, 55, -100]])
    mask = ids.ne(1).long()
    inputs = {"input_ids": ids, "attention_mask": mask}
    targets = model.prepare_decoder_input_ids_from_labels(labels)
    assert torch.equal(targets, reference.prepare_decoder_input_ids_from_labels(labels))
    assert targets[:, 0].tolist() == [55, 55]
    expected = reference(**inputs, labels=labels, output_attentions=True)
    actual = model(**inputs, labels=labels, output_attentions=True)
    torch.testing.assert_close(actual.logits, expected.logits, atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(actual.loss, expected.loss)
    torch.testing.assert_close(actual.cross_attentions[-1], expected.cross_attentions[-1])
    torch.testing.assert_close(model(**inputs).logits, reference(**inputs).logits, atol=2e-6, rtol=1e-5)
    embedded = {**inputs, "decoder_inputs_embeds": reference.get_decoder().embed_tokens(targets)}
    torch.testing.assert_close(model(**embedded).logits, reference(**embedded).logits, atol=2e-6, rtol=1e-5)

    memory = model.get_encoder()(**inputs)
    cache_inputs = {"encoder_outputs": memory, "attention_mask": mask, "use_cache": True}
    prefix = model(decoder_input_ids=targets[:, :-1], **cache_inputs)
    cross_keys = prefix.cache.cross_attention_cache.layers[0].keys
    step = model(decoder_input_ids=targets[:, -1:], cache=prefix.cache, **cache_inputs)
    assert step.cache.cross_attention_cache.layers[0].keys is cross_keys
    torch.testing.assert_close(step.logits, actual.logits[:, -1:], atol=2e-6, rtol=1e-5)
    opts = {"max_new_tokens": 4, "num_beams": 2, "forced_bos_token_id": 55}
    generated = model.generate(**inputs, **opts)
    assert generated[:, 1].tolist() == [55, 55]
    torch.testing.assert_close(generated, reference.generate(**inputs, **opts))


def test_mbart_replacing_input_embeddings_keeps_scaling():
    model = MBartForConditionalGeneration(MBartConfig(**_settings())).eval()
    original = model.get_input_embeddings()
    replacement = nn.Embedding(original.num_embeddings, original.embedding_dim, original.padding_idx)
    with torch.no_grad():
        replacement.weight.copy_(original.weight)
        ids = torch.tensor([[4, 5, 2]])
        expected = model.get_encoder()(ids).last_hidden_state
        model.set_input_embeddings(replacement)
        assert model.get_encoder().token_embedding is replacement
        assert model.get_decoder().token_embedding is replacement
        torch.testing.assert_close(model.get_encoder()(ids).last_hidden_state, expected)
        model.final_logits_bias[0, 12] = 0.25
        vocab = original.num_embeddings + 8
        embeddings = model.resize_token_embeddings(vocab, mean_resizing=False)
        assert model.config.vocab == model.config.decoder_vocab_size == vocab
        assert model.get_output_embeddings().weight is embeddings.weight
        assert model.final_logits_bias[0, 12].item() == 0.25
        assert torch.count_nonzero(model.final_logits_bias[:, -8:]).item() == 0
        assert model(ids).logits.size(-1) == vocab


@pytest.mark.parametrize(("method", "tokenizer_class"), [(GPTQConfig, MBartTokenizer), (AWQConfig, MBart50Tokenizer)])
def test_mbart_paired_translation_round_trip(tmp_path, method, tokenizer_class):
    _write_checkpoint(tmp_path, model_type="mbart", tokenizer_class=tokenizer_class.__name__)
    with torch.random.fork_rng():
        torch.manual_seed(91)
        original = MBartForConditionalGeneration(MBartConfig(**_settings())).eval()
    with torch.no_grad():
        original.get_decoder().position_embedding.weight[2, 3] = 0.625
        original.final_logits_bias[0, 12] = 0.25
    weights = original.state_dict()
    for owner in ("model.encoder.token_embedding", "model.decoder.token_embedding", "lm_head"):
        del weights[f"{owner}.weight"]
    for owned, released in (
        ("model.decoder.position_embedding.weight", "model.decoder.embed_positions.weight"),
        ("model.encoder.token_embedding_layernorm.weight", "model.encoder.layernorm_embedding.weight"),
        ("model.decoder.layers.0.mlp.up.weight", "model.decoder.layers.0.fc1.weight"),
    ):
        weights[released] = weights.pop(owned)
    original.save(tmp_path, state_dict=weights)

    quant = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=method is GPTQConfig))
    if method is AWQConfig:
        quant.fallback = None
    wrapped = GPTQModel.load(tmp_path, quantization=quant, dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    provider = wrapped.tokenizer.tokenizer
    assert isinstance(provider, tokenizer_class)
    if method is GPTQConfig:
        for owner in ("model.encoder.token_embedding", "model.decoder.token_embedding", "lm_head"):
            assert wrapped.checkpoint_source.resolve_tensor_source(owner, "weight")[0] == "model.shared.weight"
    provider.src_lang, provider.tgt_lang = "en_XX", "fr_XX"
    target = provider.convert_tokens_to_ids("fr_XX")
    rows = [wrapped.tokenizer("hello world", text_target="hello!", return_tensors="pt")]
    is_mbart50 = tokenizer_class is MBart50Tokenizer
    assert rows[0].labels[0, 0 if is_mbart50 else -1].item() == target
    wrapped.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    saved = tmp_path / "packed"
    wrapped.save(saved)
    packed = GPTQModel.load(saved, dtypes=DtypeConfig(compute=torch.bfloat16), placement=PlacementConfig(device="cpu"), backend=BACKEND.TORCH)
    model = packed.model
    assert model.get_decoder().token_embedding.weight is model.get_input_embeddings().weight
    assert model.get_output_embeddings().weight is model.get_input_embeddings().weight
    for name, weight in model.get_encoder().state_dict().items():
        torch.testing.assert_close(weight, original.get_encoder().state_dict()[name].to(weight))
    torch.testing.assert_close(model.final_logits_bias, original.final_logits_bias.to(model.final_logits_bias))
    pos = model.get_decoder().position_embedding.weight
    torch.testing.assert_close(pos, original.get_decoder().position_embedding.weight.to(pos))
    for layer in model.get_decoder().layers:
        assert sum(hasattr(module, "qweight") for module in layer.modules()) == 10
    packed.tokenizer.tokenizer.src_lang = "en_XX"
    inputs = packed.tokenizer("hello world", return_tensors="pt")
    assert torch.equal(inputs.input_ids, rows[0].input_ids)
    options = {"forced_bos_token_id": target} if is_mbart50 else {"decoder_start_token_id": target}
    result = packed.generate(**inputs, max_new_tokens=4, **options)
    assert result[0, 1 if is_mbart50 else 0].item() == target


@torch.inference_mode()
def test_mbart_classifier_final_eos():
    reference = pytest.importorskip("transformers", minversion="5.26.0")
    options = _settings(architectures=["MBartForSequenceClassification"], num_labels=3, attn_implementation="eager")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(43)
        oracle = reference.MBartForSequenceClassification(reference.MBartConfig(**options)).eval()
        model = MBartForSequenceClassification(MBartConfig(**options)).eval()
    model.load_state_dict({checkpoint_key(k): v for k, v in oracle.state_dict().items()}, strict=True)
    ids = torch.tensor([[4, 2, 6, 2, 54], [7, 2, 2, 54, 1]])
    batch = {"input_ids": ids, "attention_mask": ids.ne(1).long(), "labels": torch.tensor([0, 2])}
    expected = oracle(**batch)
    actual = model(**batch)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.loss, expected.loss)
    torch.testing.assert_close(actual.encoder_last_hidden_state, expected.encoder_last_hidden_state)
    for invalid in (ids[:, :1], ids[:, :3]):
        with pytest.raises(ValueError, match="EOS"):
            model(invalid)


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
@pytest.mark.parametrize("tied", [True, False])
@pytest.mark.parametrize("task, definition, head", [
    (MBartForSequenceClassification, MBartClassificationQModel, "classification_head"),
    (MBartForQuestionAnswering, MBartQuestionAnsweringQModel, "qa_outputs"),
])
def test_mbart_task_reload(tmp_path, method, tied, task, definition, head):
    _write_checkpoint(tmp_path, model_type="mbart", tokenizer_class="MBartTokenizer")
    config = MBartConfig(**_settings(architectures=[task.__name__], num_labels=3, tie_word_embeddings=tied))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(43)
        original = task(config).eval()
    original.save(tmp_path)
    cpu = PlacementConfig(device="cpu")
    recipe = method(bits=4, group_size=16, placement=cpu, fallback=None)
    options = {"dtypes": DtypeConfig(compute=torch.bfloat16), "backend": BACKEND.TORCH}
    wrapped = GPTQModel.load(tmp_path, quantization=recipe, **options)
    assert type(wrapped) is definition
    assert definition.module_tree == MBartTranslationQModel.module_tree
    wrapped.tokenizer.tokenizer.src_lang = "en_XX"
    rows = [wrapped.tokenizer(text, return_tensors="pt") for text in ("hello world", "hello!", "world!")]
    wrapped.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    wrapped.save(tmp_path / "packed")
    exported = json.loads((tmp_path / "packed" / "config.json").read_text())
    assert exported["tie_word_embeddings"] is tied
    model = GPTQModel.load(tmp_path / "packed", placement=cpu, **options).model
    assert isinstance(model, task)
    assert model.get_input_embeddings() is model.model.shared
    assert (model.get_decoder().token_embedding.weight is model.get_encoder().token_embedding.weight) == tied
    assert sum(hasattr(module, "qweight") for module in model.modules()) == 20
    for layer in model.get_decoder().layers:
        assert sum(hasattr(module, "qweight") for module in layer.modules()) == 10
    for name, weight in model.get_submodule(head).state_dict().items():
        torch.testing.assert_close(weight, original.get_submodule(head).state_dict()[name].to(weight), atol=0, rtol=0)
    with torch.inference_mode():
        before, after = wrapped.model(**rows[0]), model(**rows[0])
        if task is MBartForQuestionAnswering:
            for name in ("start_logits", "end_logits"):
                assert after[name].shape == rows[0].input_ids.shape
                torch.testing.assert_close(after[name], before[name], atol=0, rtol=0)
        else:
            assert after.logits.shape == (1, 3)
            torch.testing.assert_close(after.logits, before.logits, atol=0, rtol=0)


@torch.inference_mode()
def test_mbart_span_reference():
    reference = pytest.importorskip("transformers", minversion="5.26.0")
    options = _settings(architectures=["MBartForQuestionAnswering"], attn_implementation="eager")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(44)
        oracle = reference.MBartForQuestionAnswering(reference.MBartConfig(**options)).eval()
        model = MBartForQuestionAnswering(MBartConfig(**options)).eval()
    model.load_state_dict({checkpoint_key(k): v for k, v in oracle.state_dict().items()}, strict=True)
    ids = torch.tensor([[4, 5, 6, 2, 54], [7, 8, 2, 54, 1]])
    batch = {"input_ids": ids, "attention_mask": ids.ne(1).long(),
             "start_positions": torch.tensor([1, 0]), "end_positions": torch.tensor([2, 1])}
    for extra in ({}, {"decoder_input_ids": ids.flip(1)}):
        expected = oracle(**batch, **extra)
        actual = model(**batch, **extra)
        for name in ("start_logits", "end_logits", "loss", "encoder_last_hidden_state"):
            torch.testing.assert_close(actual[name], expected[name])
