# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Check registered causal BERT heads against the production Torch kernel."""

import pytest
import torch

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig
from tests.test_standalone_llama import compare_decoding, convert_sharded


@pytest.fixture(
    scope="module",
    params=["bert", "bert-generation", "ernie", "roformer", "roformer-value", "roberta", "camembert",
            "xlm-roberta", "xlm-roberta-xl", "data2vec-text", "roberta-prelayernorm", "electra", "megatron-bert",
            "rembert", "roc_bert", "roc_bert-average", "big_bird", "big_bird-scaled"],
)
def packed_bert(request, tmp_path_factory):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedTokenizerFast

    root = tmp_path_factory.mktemp(request.param)
    roberta = request.param in {"roberta", "camembert", "xlm-roberta", "xlm-roberta-xl", "data2vec-text", "roberta-prelayernorm"}
    pad_id, bos_id = (1, 0) if roberta else (0, 1)
    roformer = request.param.startswith("roformer")
    options = {}
    activation = "relu" if request.param in {"data2vec-text", "electra"} else "gelu"
    if roformer:
        rotary_value = request.param == "roformer-value"
        options.update(embedding_size=32 if rotary_value else 64, rotary_value=rotary_value)
    elif request.param.startswith("roc_bert"):
        concat = request.param == "roc_bert"
        options.update(concat_input=concat, shape_embed_dim=24 if concat else 64,
                       pronunciation_embed_dim=16 if concat else 64,
                       shape_vocab_size=73, pronunciation_vocab_size=65)
    elif request.param.startswith("big_bird"):
        scaled = request.param == "big_bird-scaled"
        options.update(attention_type="original_full", use_bias=not scaled, rescale_embeddings=scaled, sep_token_id=2)
        activation = "gelu_new"
    elif request.param == "rembert":
        options.update(input_embedding_size=32, output_embedding_size=48)
    elif request.param == "electra":
        options["embedding_size"] = 32
    elif request.param == "ernie":
        options["use_task_id"] = True
    config = AutoConfig.for_model(
        "roformer" if roformer else request.param.removesuffix("-average").removesuffix("-scaled"),
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_hidden_layers=2,
        vocab_size=96,
        max_position_embeddings=128,
        is_decoder=True,
        add_cross_attention=True,
        type_vocab_size=2,
        hidden_act=activation,
        tie_word_embeddings=request.param not in {"data2vec-text", "rembert"},
        bos_token_id=bos_id,
        eos_token_id=2,
        pad_token_id=pad_id,
        **options,
    )
    torch.manual_seed(654)
    model = AutoModelForCausalLM.from_config(config)
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, (torch.nn.Linear, torch.nn.LayerNorm)) and module.bias is not None:
                module.bias.uniform_(-0.02, 0.02)
    model.half().save_pretrained(root / "src", max_shard_size="40KB")
    vocab = {"[PAD]": pad_id, "[CLS]": bos_id, "[SEP]": 2, "[UNK]": 3}
    vocab.update({chr(32 + i): i for i in range(4, 96)})
    backend = Tokenizer(models.WordPiece(vocab=vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]", bos_token="[CLS]", eos_token="[SEP]"
    )
    tokenizer.save_pretrained(root / "src")
    mode = "convert_gptq_v2" if request.param in {
        "roformer-value", "electra", "rembert", "roc_bert-average", "big_bird-scaled",
    } else "convert"
    return convert_sharded(root / "src", root / "packed", mode)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device unavailable")
        ),
    ],
)
def test_bert_packed_logits_and_interleaved_generation(packed_bert, device, tmp_path):
    compare_decoding(packed_bert, tmp_path, device)


def conditioned_rocbert_probe(model, mode, device):
    ids = torch.tensor([[1, 11, 9, 22, 7]], device=device)
    result, actual = {}, {}
    if mode == "standalone":
        dispatch = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=2))
    for index, key in enumerate(("left", "right")):
        shape = (ids + 11 * index) % 73
        sounds = (ids.flip(-1) + 7 * index) % 65
        features = {"input_shape_ids": shape, "input_pronunciation_ids": sounds}
        result[key + "_logits"] = model(input_ids=ids, **features).logits.float().cpu().contiguous()
        if mode == "reference":
            generated = model.generate(input_ids=ids, **features, do_sample=False, eos_token_id=None, max_new_tokens=3)
            result[key + "_tokens"] = generated[:, -3:].cpu().contiguous()
        else:
            dispatch.submit(key, ids[0].tolist(), max_new_tokens=3, processor_inputs=features)
            actual[key] = []
    if mode == "standalone":
        while events := dispatch.step():
            for key, token, done in events:
                actual[key].append(token)
        for key, tokens in actual.items():
            assert len(tokens) == 3
            result[key + "_tokens"] = torch.tensor([tokens])
    return result


@torch.inference_mode()
def test_source_cross_attention_and_type_embeddings(packed_bert):
    from gptqmodel import BACKEND, DtypeConfig, EagerAttn, GPTQModel, PlacementConfig
    from gptqmodel_torch import load_checkpoint

    packed = load_checkpoint(packed_bert, dtype=torch.float16)
    reference = GPTQModel.load(
        str(packed_bert), backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.float16), placement=PlacementConfig(device="cpu"), attn=EagerAttn()
    ).model.eval()
    torch.manual_seed(32)
    ids = torch.tensor([[1, 5, 11, 9]])
    source = torch.randn(1, 6, 64).half()
    args = {"encoder_hidden_states": source, "encoder_attention_mask": torch.tensor([[1, 1, 0, 1, 0, 1]])}
    if packed.family != "bert-generation":
        args["token_type_ids"] = torch.tensor([[0, 1, 1, 0]])
    if packed.family == "ernie":
        args["task_type_ids"] = torch.tensor([[1, 2, 2, 0]])
    if packed.family == "roc_bert":
        shape = torch.tensor([[6, 5, 4, 3]])
        sound = torch.tensor([[7, 10, 11, 13]])
        for features in ({"input_shape_ids": shape}, {"input_pronunciation_ids": sound},
                         {"input_shape_ids": shape, "input_pronunciation_ids": sound}):
            torch.testing.assert_close(packed(input_ids=ids, **features, **args).logits,
                                       reference(input_ids=ids, **features, **args).logits, atol=1e-3, rtol=2e-3)
        scheduler = packed.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=2))
        expected = {}
        for key, aux in (("shape", shape), ("other", shape.flip(-1))):
            features = {"input_shape_ids": aux, "input_pronunciation_ids": sound}
            processor_inputs = {**features, **args}
            scheduler.submit(key, ids[0].tolist(), max_new_tokens=3, processor_inputs=processor_inputs)
            current, history, tokens = ids, None, []
            for _ in range(3):
                result = reference(input_ids=current, cache=history, use_cache=True, **processor_inputs)
                current = result.logits[:, -1].argmax(-1, keepdim=True)
                tokens.append(current.item())
                history = result.cache
                processor_inputs = {
                    name: val[:, -1:] if name in {*features, "token_type_ids"} else val
                    for name, val in processor_inputs.items()
                }
            expected[key] = tokens
        actual = {key: [] for key in expected}
        while events := scheduler.step():
            for key, token, done in events:
                actual[key].append(token)
        assert actual == expected
    if packed.family == "big_bird":
        torch.testing.assert_close(packed.bert.pooler.weight, reference.bert.pooler.weight, atol=0, rtol=0)
        torch.testing.assert_close(packed.bert.pooler.bias, reference.bert.pooler.bias, atol=0, rtol=0)
        embeds = packed.bert.embeddings.token_embedding(ids)
        torch.testing.assert_close(
            packed(inputs_embeds=embeds, **args).logits, reference(inputs_embeds=embeds, **args).logits,
            atol=1e-3, rtol=2e-3,
        )
    if packed.family == "roformer":
        # The serialized rotary table uses absolute positions, including
        # padding slots, and is independent of the token embedding width.
        position_ids = torch.tensor([[0, 31, 64, 127]])
        actual = packed(input_ids=ids, position_ids=position_ids, **args)
        expected = reference(input_ids=ids, position_ids=position_ids, **args)
        torch.testing.assert_close(actual.logits, expected.logits, atol=1e-3, rtol=2e-3)
    if packed.relative_to_pad:
        from tokenizers import Tokenizer

        # Feed actual saved tokenizer IDs, including left and interior padding.
        packed_tokenizer = Tokenizer.from_file(str(packed_bert / "tokenizer.json"))
        dense_tokenizer = Tokenizer.from_file(str(packed_bert.parent / "src" / "tokenizer.json"))
        encoded = packed_tokenizer.encode("A B", add_special_tokens=False).ids
        assert encoded == dense_tokenizer.encode("A B", add_special_tokens=False).ids and len(encoded) == 2
        ids = torch.tensor([[packed.pad_id, encoded[0], packed.pad_id, encoded[1]]])
        positions = torch.tensor([[3, 7, 2, 9]])
        for kwargs in (
            {"input_ids": ids},
            {"input_ids": ids, "position_ids": positions},
            {"inputs_embeds": packed.backbone.embeddings.token_embedding(ids)},
        ):
            torch.testing.assert_close(
                packed(**kwargs, **args).logits, reference(**kwargs, **args).logits, atol=1e-3, rtol=2e-3
            )
        # A padded prefill uses nonpadding counts. Each cached continuation
        # starts at the source checkpoint's physical cache length.
        scheduler = packed.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()))
        scheduler.submit("padded", ids[0].tolist(), max_new_tokens=3)
        current, history = ids, None
        for step in range(3):
            native = reference(input_ids=current, cache=history, use_cache=True)
            token = native.logits[:, -1].argmax(-1, keepdim=True)
            assert scheduler.step() == [("padded", token.item(), step == 2)]
            current, history = token, native.cache

    cache, reference_cache = None, None
    calls = []
    for layer in packed.backbone.encoder.layer:
        layer.cross_attn.self.k.register_forward_hook(lambda *args: calls.append(1))
    for start, end in [(0, 2), (2, 3), (3, 4)]:
        step = {k: v[:, start:end] if k.endswith("type_ids") else v for k, v in args.items()}
        out = packed(input_ids=ids[:, start:end], cache=cache, use_cache=True, **step)
        native = reference(input_ids=ids[:, start:end], cache=reference_cache, use_cache=True, **step)
        torch.testing.assert_close(out.logits, native.logits, atol=1e-3, rtol=2e-3)
        cache, reference_cache = out.cache, native.cache
    assert len(calls) == 2


@pytest.mark.parametrize(("family", "architecture"), [
    ("bert", "BertForMaskedLM"),
    ("big_bird", "BigBirdForMaskedLM"),
    ("electra", "ElectraForPreTraining"),
    ("rembert", "RemBertForMaskedLM"),
    ("megatron-bert", "MegatronBertForPreTraining"),
    ("roberta-prelayernorm", "RobertaPreLayerNormForMaskedLM"),
])
def test_reject_masked_lm(family, architecture):
    from gptqmodel_torch.bert import StandaloneBert

    with pytest.raises(ValueError, match="is_decoder"):
        StandaloneBert({"model_type": family, "architectures": [architecture], "is_decoder": True})

@pytest.mark.parametrize("options", [{}, {"attention_type": "block_sparse"}])
def test_big_bird_rejects_sparse_attention(options):
    from gptqmodel_torch.bert import StandaloneBert

    with pytest.raises(ValueError, match="original_full"):
        StandaloneBert({"model_type": "big_bird", "is_decoder": True, **options})


@pytest.mark.parametrize(
    ("family", "tied", "bias_keys"),
    [
        ("data2vec-text", False, "both"),
        ("roberta", False, "both"),
        ("roberta", True, "both"),
        ("roberta", True, "head"),
        ("roberta", True, "decoder"),
    ],
)
@torch.inference_mode()
def test_roberta_checkpoint_uses_projection_bias(tmp_path, family, tied, bias_keys):
    from safetensors.torch import save_file
    from transformers import AutoConfig, AutoModelForCausalLM

    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.checkpoint import quantize_checkpoint

    vocab = 16
    config = AutoConfig.for_model(
        family, is_decoder=True, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, vocab_size=vocab, max_position_embeddings=8, tie_word_embeddings=tied,
    )
    source = AutoModelForCausalLM.from_config(config)
    source.lm_head.decoder.weight.zero_()
    weights = {name: value.clone() for name, value in source.state_dict().items()}
    expected = torch.arange(vocab, dtype=torch.float32) / vocab
    weights["lm_head.bias"] = -expected
    weights["lm_head.decoder.bias"] = expected
    if bias_keys == "head":
        weights["lm_head.bias"] = weights.pop("lm_head.decoder.bias")
    elif bias_keys == "decoder":
        del weights["lm_head.bias"]

    dense = tmp_path / "dense"
    dense.mkdir()
    config.to_json_file(dense / "config.json")
    save_file(weights, dense / "model.safetensors")
    packed = quantize_checkpoint(dense, tmp_path / "packed", group_size=16)

    model = load_checkpoint(packed)
    embedding = model.backbone.embeddings.token_embedding
    assert (model.lm_head.decoder.weight is embedding.weight) == tied
    if bias_keys == "both":
        torch.testing.assert_close(model.lm_head.bias, -expected, atol=0, rtol=0)
    else:
        assert model.lm_head.decoder.bias is None
    logits = model(input_ids=torch.tensor([[3, 4]])).logits
    torch.testing.assert_close(logits, expected.expand(1, 2, vocab), atol=0, rtol=0)
