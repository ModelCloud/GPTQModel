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
    EagerAttn,
    GPTQConfig,
    GPTQModel,
    HubConfig,
    OffloadConfig,
    PlacementConfig,
)
from gptqmodel.models.definitions.fsmt import FSMTQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.fsmt.checkpoint import TIED_EMBEDDING_KEYS, checkpoint_key
from gptqmodel.models.ports.fsmt.configuration import FSMTConfig
from gptqmodel.models.ports.fsmt.modeling import FSMTForConditionalGeneration
from gptqmodel.models.ports.native.auto import NativeTokenizer


_RELEASE = Path(__file__).parents[1] / "fixtures" / "ports" / "fsmt" / "config.json"
_TINY = {
    "architectures": ["FSMTForConditionalGeneration"],
    "src_vocab_size": 48,
    "tgt_vocab_size": 48,
    "d_model": 32,
    "encoder_attention_heads": 4,
    "decoder_attention_heads": 4,
    "encoder_layers": 2,
    "decoder_layers": 1,
    "encoder_ffn_dim": 48,
    "decoder_ffn_dim": 64,
    "max_position_embeddings": 32,
    "dropout": 0.0,
    "attn_implementation": "eager",
}


def test_released_checkpoint_owners_and_projection_plan():
    config = FSMTConfig.from_dict(json.loads(_RELEASE.read_text()))
    with torch.device("meta"):
        model = FSMTForConditionalGeneration(config)
    shape_aliases = {
        "token_embedding": "embed_tokens", "position_embedding": "embed_positions", "cross_attn": "encoder_attn",
        "cross_attn_layer_norm": "encoder_attn_layer_norm", "final_layernorm": "final_layer_norm",
        "q": "q_proj", "k": "k_proj", "v": "v_proj", "out": "out_proj",
    }
    mapped = {}
    for name, weight in model.state_dict().items():
        if name in TIED_EMBEDDING_KEYS:
            continue
        name = name.replace(".mlp.up.", ".fc1.").replace(".mlp.down.", ".fc2.")
        published = ".".join(shape_aliases.get(piece, piece) for piece in name.split("."))
        mapped[published] = list(weight.shape)
    digest = hashlib.sha256(json.dumps(mapped, sort_keys=True).encode()).hexdigest()
    assert len(mapped) == 255
    assert digest == "e3bed1e5b8b48add800ae65a9e7d1db80d77389e63ffbb2eaab48fcbaf27cb27"
    assert model.get_input_embeddings().weight is model.get_output_embeddings().weight
    assert model.get_input_embeddings().weight is model.get_decoder().token_embedding.weight

    plan = ModulePlan.from_tree(FSMTQModel.module_tree)
    for layer in model.get_decoder().layers:
        owners = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
        assert len({owner for owner in owners if plan.find(owner).quantize}) == 10
        assert all(plan.find(owner).quantize or "!" in plan.find(owner).flags for owner in owners)
        assert FSMTQModel.awq_fold_declarations(None, layer) == []
    assert plan.find("lm_head") is None


@pytest.mark.parametrize("tied", [True, False])
@torch.inference_mode()
def test_padded_logits_cross_attention_cache_and_beams(tied):
    reference = pytest.importorskip("transformers", minversion="5.26.0")
    settings = {**_TINY, "tie_word_embeddings": tied, "tgt_vocab_size": 48 if tied else 64}
    with torch.random.fork_rng():
        torch.manual_seed(11)
        oracle = reference.FSMTForConditionalGeneration(reference.FSMTConfig(**settings)).eval()
        actual = FSMTForConditionalGeneration(FSMTConfig(**settings)).eval()
    actual.load_state_dict({checkpoint_key(name): weight for name, weight in oracle.state_dict().items()}, strict=True)
    assert (actual.get_output_embeddings().weight is actual.get_input_embeddings().weight) == tied
    ids = torch.tensor([[4, 5, 6, 2], [7, 8, 2, 1]])
    inputs = {"input_ids": ids, "attention_mask": ids.ne(1)}
    target = torch.tensor([[2, 9, 10], [2, 12, 13]])
    opts = {**inputs, "decoder_input_ids": target, "output_attentions": True, "use_cache": False}
    expected = oracle(**opts)
    observed = actual(**opts)
    torch.testing.assert_close(observed.logits, expected.logits, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(observed.cross_attentions[-1], expected.cross_attentions[-1])

    encoded = actual.get_encoder()(**inputs)
    cached = {"encoder_outputs": encoded, "attention_mask": inputs["attention_mask"], "use_cache": True}
    prefill = actual(decoder_input_ids=target[:, :-1], **cached)
    stored = prefill.cache.cross_attention_cache.layers[0].keys
    step = actual(decoder_input_ids=target[:, -1:], cache=prefill.cache, **cached)
    assert step.cache.cross_attention_cache.layers[0].keys is stored
    torch.testing.assert_close(step.logits, observed.logits[:, -1:])
    decode_opts = {"max_new_tokens": 5, "num_beams": 2}
    assert torch.equal(actual.generate(**inputs, **decode_opts), oracle.generate(**inputs, **decode_opts))

    labels = torch.tensor([[9, 10, 2], [12, 2, -100]])
    prepared = actual.prepare_decoder_input_ids_from_labels(labels)
    assert prepared.tolist() == [[2, 9, 10], [2, 12, 2]]
    assert labels[-1, -1] == -100
    scored = actual(**inputs, decoder_input_ids=prepared, labels=labels)
    torch.testing.assert_close(scored.loss, oracle(**inputs, decoder_input_ids=prepared, labels=labels).loss)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("scale", [1.0, 3.0])
@torch.no_grad()
def test_attention_scaling_matches_reference(dtype, scale):
    from transformers.models.fsmt.modeling_fsmt import Attention as ReferenceAttention

    torch.manual_seed(11)
    reference = ReferenceAttention(
        embed_dim=32, num_heads=4, dropout=0.0, bias=True, encoder_decoder_attention=False,
    ).to(dtype).eval()
    actual = FSMTForConditionalGeneration(FSMTConfig(**_TINY)).to(dtype).eval()
    attn = actual.get_encoder().layers[0].self_attn
    attn.load_state_dict(
        {
            "q.weight": reference.q_proj.weight,
            "q.bias": reference.q_proj.bias,
            "k.weight": reference.k_proj.weight,
            "k.bias": reference.k_proj.bias,
            "v.weight": reference.v_proj.weight,
            "v.bias": reference.v_proj.bias,
            "out.weight": reference.out_proj.weight,
            "out.bias": reference.out_proj.bias,
        },
        strict=True,
    )

    hidden = torch.randn(2, 9, 32, dtype=dtype) * scale
    expected, expected_weights = reference(hidden.transpose(0, 1).contiguous(), None, output_attentions=True)
    observed, observed_weights = attn(hidden)
    tolerance = {torch.float32: 2e-6, torch.float16: 5e-5, torch.bfloat16: 2e-4}[dtype]
    torch.testing.assert_close(observed, expected.transpose(0, 1), atol=tolerance, rtol=tolerance)
    torch.testing.assert_close(observed_weights, expected_weights, atol=tolerance, rtol=tolerance)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("tied", [True, False])
@torch.no_grad()
def test_half_precision_logits_match_reference(dtype, tied):
    reference = pytest.importorskip("transformers", minversion="5.26.0")
    settings = {**_TINY, "tie_word_embeddings": tied, "tgt_vocab_size": 48 if tied else 64}
    with torch.random.fork_rng():
        torch.manual_seed(11)
        oracle = reference.FSMTForConditionalGeneration(reference.FSMTConfig(**settings)).eval()
        actual = FSMTForConditionalGeneration(FSMTConfig(**settings)).eval()
    actual.load_state_dict({checkpoint_key(name): weight for name, weight in oracle.state_dict().items()}, strict=True)
    oracle = oracle.to(dtype)
    actual = actual.to(dtype)
    ids = torch.tensor([[4, 5, 6, 2], [7, 8, 2, 1]])
    target = torch.tensor([[2, 9, 10], [2, 12, 13]])
    options = {
        "input_ids": ids,
        "attention_mask": ids.ne(1),
        "decoder_input_ids": target,
        "use_cache": False,
    }
    torch.testing.assert_close(actual(**options).logits, oracle(**options).logits, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("tied", [True, False])
def test_resizing_preserves_target_vocabulary_ownership(tied):
    target_vocab = 48 if tied else 64
    model = FSMTForConditionalGeneration(FSMTConfig(**{**_TINY, "tgt_vocab_size": target_vocab},
                                                    tie_word_embeddings=tied))
    original = model.get_input_embeddings().weight.detach().clone()
    target = model.get_decoder().token_embedding.weight.detach().clone()
    head = model.get_output_embeddings().weight.detach().clone()
    resized = model.resize_token_embeddings(54, pad_to_multiple_of=8, mean_resizing=False)
    assert resized.num_embeddings == 56
    torch.testing.assert_close(resized.weight[:original.shape[0]], original)
    if tied:
        assert model.get_decoder().token_embedding.num_embeddings == 56
        assert model.get_decoder().token_embedding.weight is model.get_output_embeddings().weight is resized.weight
        assert model.get_output_embeddings().out_features == 56
    else:
        torch.testing.assert_close(model.get_decoder().token_embedding.weight, target)
        torch.testing.assert_close(model.get_output_embeddings().weight, head)
    serialized = FSMTConfig.from_dict(model.config.to_dict())
    assert (serialized.vocab, serialized.tgt_vocab_size) == (56, 56 if tied else target_vocab)


@pytest.fixture
def legacy_checkpoint(tmp_path):
    pytest.importorskip("sacremoses")
    source = tmp_path / "nested" / "translation"
    source.mkdir(parents=True)
    vocab = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3, "a</w>": 4, "b</w>": 5, "c</w>": 6}
    for side in ("src", "tgt"):
        (source / f"vocab-{side}.json").write_text(json.dumps(vocab), encoding="utf-8")
    (source / "merges.txt").write_text("a b</w>\n", encoding="utf-8")
    (source / "tokenizer_config.json").write_text(json.dumps({"langs": ["en", "de"]}), encoding="utf-8")
    with torch.random.fork_rng():
        torch.manual_seed(33)
        model = FSMTForConditionalGeneration(FSMTConfig(**_TINY, tie_word_embeddings=True)).eval()
    with torch.no_grad():
        model.get_encoder().position_embedding.weight[2, 3] = 0.125
        model.get_decoder().position_embedding.weight[2, 3] = 0.625
    weights = model.state_dict()
    for name in TIED_EMBEDDING_KEYS:
        del weights[name]
    for owner, published in (
        ("model.encoder.token_embedding", "model.encoder.embed_tokens"),
        ("model.encoder.position_embedding", "model.encoder.embed_positions"),
        ("model.decoder.position_embedding", "model.decoder.embed_positions"),
    ):
        weights[published + ".weight"] = weights.pop(owner + ".weight")
    model.save(source, state_dict=weights)
    return source, model


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_nested_checkpoint_tokenizer_and_packed_reload(tmp_path, legacy_checkpoint, method):
    source, dense = legacy_checkpoint
    subfolder = source.relative_to(tmp_path).as_posix()
    native_tokenizer = NativeTokenizer.load(tmp_path, subfolder=subfolder, local_files_only=True)
    assert type(native_tokenizer).__module__ == "tokenicer.compat.tokenization.legacy_fsmt"
    assert native_tokenizer.encode("a b") == [4, 5, 2]

    options = {'backend': BACKEND.TORCH, 'dtypes': DtypeConfig(compute=torch.bfloat16), 'attn': EagerAttn()}
    quant = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=method is GPTQConfig), fallback=None)
    model = GPTQModel.load(tmp_path, quantization=quant, hub=HubConfig(subfolder=subfolder, offline=True), **options)
    training = [
        model.tokenizer(text, text_target=target, return_tensors="pt")
        for text, target in (("a b a c", "b c a c"), ("b c a a", "c a b b"), ("a c c b", "a c b a"))
    ]
    model.quantize(CalibrationConfig(dataset=training, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    saved = tmp_path / "packed"
    model.save(saved)
    reloaded = GPTQModel.load(saved, placement=PlacementConfig(device="cpu"), hub=HubConfig(offline=True), **options)
    assert reloaded.tokenizer.encode("a b") == [4, 5, 2]
    assert len([module for module in reloaded.model.get_decoder().modules() if hasattr(module, "qweight")]) == 10
    assert reloaded.model.get_input_embeddings().weight is reloaded.model.get_output_embeddings().weight
    assert reloaded.model.get_input_embeddings().weight is reloaded.model.get_decoder().token_embedding.weight
    for side in ("encoder", "decoder"):
        expected = getattr(dense.model, side).position_embedding.weight
        loaded = getattr(reloaded.model.model, side).position_embedding.weight
        torch.testing.assert_close(loaded, expected.to(loaded), rtol=0, atol=0)
    input_ids = reloaded.tokenizer("a c b", return_tensors="pt")
    with torch.inference_mode():
        prefix = torch.tensor([[2, 4, 6]])
        before = model(**input_ids, decoder_input_ids=prefix).logits
        after = reloaded(**input_ids, decoder_input_ids=prefix).logits
    torch.testing.assert_close(before, after, rtol=0, atol=0)


@torch.no_grad()
def test_left_padded_cached_decode_matches_full():
    torch.manual_seed(37)
    model = FSMTForConditionalGeneration(FSMTConfig(**_TINY)).eval()
    src = torch.tensor([[7, 8], [9, 10]])
    ids = torch.tensor([[1, 2, 5, 7], [2, 4, 6, 8]])
    mask = ids.ne(1).long()
    full = model(input_ids=src, decoder_input_ids=ids, decoder_attention_mask=mask, use_cache=False)
    pre = model(input_ids=src, decoder_input_ids=ids[:, :3], decoder_attention_mask=mask[:, :3], use_cache=True)
    step = model(input_ids=src, decoder_input_ids=ids[:, 3:], decoder_attention_mask=mask, cache=pre.cache, use_cache=True)
    torch.testing.assert_close(step.logits, full.logits[:, 3:], atol=1e-6, rtol=1e-5)
