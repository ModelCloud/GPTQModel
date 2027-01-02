# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import pickle
from copy import copy
from pathlib import Path

import pytest
import torch
from datashoal import SafeTensors
from tokenizers import AddedToken, Tokenizer, decoders
from tokenizers.models import BPE, WordLevel
from tokenizers.pre_tokenizers import ByteLevel, Whitespace

from gptqmodel import DtypeConfig, EagerAttn, GPTQModel, OffloadConfig, PlacementConfig
from gptqmodel.models.auto import check_and_get_model_definition
from gptqmodel.models.definitions.qwen4 import Qwen4MoeQModel, Qwen4QModel
from gptqmodel.models.ports.qwen4 import Qwen4Config, Qwen4ForCausalLM, Qwen4ForConditionalGeneration, Qwen4TextConfig
from gptqmodel.models.ports.qwen4_moe import (
    Qwen4MoeConfig,
    Qwen4MoeForCausalLM,
    Qwen4MoeForConditionalGeneration,
    Qwen4MoeTextConfig,
)
from gptqmodel.models.ports.runtime import TokenizersBackend
from gptqmodel.utils.loading import load_tokenizer
from gptqmodel.weight_loader.source import CheckpointSource


_REFERENCE = json.loads((Path(__file__).parent / "fixtures/ports/qwen4/upstream_parity.json").read_text())
_RELEASE_INVENTORY = Path(__file__).parent / "fixtures/ports/qwen4/moe_35b_inventory.json"
_TEXT = {
    "vocab_size": 40, "hidden_size": 32, "num_hidden_layers": 3, "num_attention_heads": 4,
    "num_key_value_heads": 2, "head_dim": 8, "linear_num_key_heads": 2, "linear_num_value_heads": 4,
    "linear_key_head_dim": 8, "linear_value_head_dim": 8, "linear_conv_kernel_dim": 2,
    "hc_count": 2, "hc_lowrank": 8, "layer_types": ["linear_attention", "linear_attention", "indexed_attention"],
    "indexer_n_heads": 2, "indexer_kv_heads": 1, "indexer_head_dim": 8, "indexer_budget": 4,
    "indexer_compress_ratio": 2, "eos_token_id": 2, "pad_token_id": 0,
    "rope_parameters": {
        "rope_type": "default", "rope_theta": 10000., "partial_rotary_factor": .5, "mrope_section": [1, 1, 0],
    },
}
_VISION = {
    "depth": 1, "hidden_size": 32, "intermediate_size": 64, "num_heads": 4, "in_channels": 3,
    "patch_size": 2, "spatial_merge_size": 1, "temporal_patch_size": 1, "out_hidden_size": 32, "num_position_embeddings": 16,
}

# The native port uses canonical runtime names. The pinned oracle and checkpoint
# manifests were produced from the released Transformers spelling, so map back
# before seeding parameters or hashing a manifest.
_UPSTREAM_RENAMES = (
    (".self_attn.fused_qkv.", ".attn.qkv."),
    (".self_attn.proj.", ".attn.proj."),
    (".input_layernorm.", ".norm1."),
    (".post_attn_layernorm.", ".norm2."),
    (".token_embedding.", ".embed_tokens."),
    (".mlp.gate.", ".mlp.gate_proj."),
    (".mlp.up.", ".mlp.up_proj."),
    (".mlp.down.", ".mlp.down_proj."),
    (".self_attn.q.", ".self_attn.q_proj."),
    (".self_attn.k.", ".self_attn.k_proj."),
    (".self_attn.v.", ".self_attn.v_proj."),
    (".self_attn.out.", ".self_attn.o_proj."),
    (".indexer.q_norm.", ".indexer.q_layernorm."),
    (".indexer.k_norm.", ".indexer.k_layernorm."),
    (".mlp.router.", ".mlp.gate."),
    (".experts.down", ".experts.down_proj"),
    (".shared_expert.gate.", ".shared_expert.gate_proj."),
    (".shared_expert.up.", ".shared_expert.up_proj."),
    (".shared_expert.down.", ".shared_expert.down_proj."),
)


def upstream_name(name):
    for runtime, released in _UPSTREAM_RENAMES:
        name = name.replace(runtime, released)
    return name


def text_config(moe, **overrides):
    options = dict(_TEXT)
    if moe:
        options.update(
            moe_intermediate_size=24, shared_expert_intermediate_size=24, num_experts=4, num_experts_per_tok=2,
            ple_layer_ids=[2], ple_embed_dim=16, ple_conv_kernel_size=2, heads_per_ngram=2, ngram_vocab_size_base=48,
            ngram_size=3, make_ngram_vocab_size_divisible_by=8, split_ngram_parts=1,
        )
    else:
        options["intermediate_size"] = 48
    options.update(overrides)
    config_cls = Qwen4MoeTextConfig if moe else Qwen4TextConfig
    return config_cls(**options)


def multimodal_config(moe, **overrides):
    config_cls = Qwen4MoeConfig if moe else Qwen4Config
    return config_cls(
        text_config=text_config(moe, **overrides), vision_config=_VISION.copy(),
        image_token_id=36, video_token_id=37, vision_start_token_id=38, vision_end_token_id=39,
    )


@pytest.mark.parametrize("moe", [False, True], ids=["dense", "moe"])
@torch.inference_mode()
def test_upstream_text_inventory_and_logits_with_cached_decode(moe):
    model_cls = Qwen4MoeForCausalLM if moe else Qwen4ForCausalLM
    model = model_cls.build(text_config(moe), attn_implementation="eager").eval()
    generator = torch.Generator().manual_seed(91)
    for _, param in sorted(model.named_parameters(), key=lambda item: upstream_name(item[0])):
        param.copy_(torch.rand(param.shape, generator=generator) * .2 - .1)
    expected = _REFERENCE["cases"]["moe" if moe else "dense"]
    manifest = {upstream_name(k): list(v.shape) for k, v in model.state_dict().items()}
    assert hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest() == expected["manifest_sha256"]

    ids = torch.tensor([[0, 0, 6, 7, 13, 9], [0, 14, 4, 22, 5, 11]])
    mask = (ids != 0).long()
    whole = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
    torch.testing.assert_close(whole[..., :8], torch.tensor(expected["logits"]), atol=2e-6, rtol=1e-5)
    prompt = model(input_ids=ids[:, :4], attention_mask=mask[:, :4], use_cache=True)
    decode = model(input_ids=ids[:, 4:], attention_mask=mask, cache=prompt.cache, use_cache=True).logits
    torch.testing.assert_close(decode, whole[:, 4:], atol=2e-6, rtol=1e-5)
    assert model.generate(ids, attention_mask=mask, max_new_tokens=3, do_sample=False).tolist() == expected["generated"]


@pytest.mark.parametrize("operation", ["reorder", "repeat", "select"])
@pytest.mark.parametrize("moe", [False, True], ids=["dense", "moe"])
@torch.inference_mode()
def test_qwen4_cache_batch_operations_match_fresh_decode(operation, moe):
    torch.manual_seed(9352)
    model_cls = Qwen4MoeForCausalLM if moe else Qwen4ForCausalLM
    model = model_cls.build(text_config(moe, indexer_budget=2), attn_implementation="eager").eval()
    prompt = torch.tensor([[0, 4, 5, 6], [7, 8, 9, 10]])
    cache = model(input_ids=prompt, attention_mask=prompt.ne(0), use_cache=True).cache
    tails = cache.get_compression_tail(2)
    indices = {
        "reorder": torch.tensor([1, 0]),
        "repeat": torch.tensor([0, 0, 1, 1]),
        "select": torch.tensor([1]),
    }[operation]
    if operation == "reorder":
        cache.reorder_cache(indices)
    elif operation == "repeat":
        cache.batch_repeat_interleave(2)
    else:
        cache.batch_select_indices(indices)

    prompt = prompt[indices]
    suffix = torch.arange(14, 14 + len(indices))[:, None]
    mask = torch.cat((prompt, suffix), dim=1).ne(0)
    fresh = model(input_ids=prompt, attention_mask=prompt.ne(0), use_cache=True).cache
    torch.testing.assert_close(cache.get_compression_tail(2), tails[indices], atol=0, rtol=0)
    torch.testing.assert_close(
        cache.layers[2].compressed_states["indexer"], fresh.layers[2].compressed_states["indexer"],
        atol=2e-6, rtol=1e-5,
    )
    continued = model(input_ids=suffix, attention_mask=mask, cache=cache, use_cache=True)
    expected = model(input_ids=suffix, attention_mask=mask, cache=fresh, use_cache=True)
    torch.testing.assert_close(continued.logits, expected.logits, atol=2e-6, rtol=1e-5)


@pytest.mark.parametrize("prefix_length", [4, 5], ids=["completed-group", "partial-group"])
@torch.inference_mode()
def test_qwen4_cache_rejects_crop_before_mutation_and_continues(prefix_length):
    torch.manual_seed(9352)
    # Put indexed attention first so a failed rollback of the following
    # recurrent layer cannot leave the preceding KV tensors shorter.
    config = text_config(False, layer_types=["indexed_attention", "linear_attention", "linear_attention"])
    model = Qwen4ForCausalLM.build(config, attn_implementation="eager").eval()
    tokens = torch.tensor([[4, 5, 6, 7, 8, 9], [10, 11, 12, 13, 14, 15]])
    prefix, suffix = tokens[:, :prefix_length], tokens[:, prefix_length:]
    cache = model(input_ids=prefix, use_cache=True).cache
    fresh = model(input_ids=prefix, use_cache=True).cache
    with pytest.raises(ValueError, match="Qwen4 cache cannot roll back"):
        cache.crop(-1)
    with pytest.raises(ValueError, match="Qwen4 cache cannot roll back"):
        cache.activate_past_recording()
    cache.crop(0)

    assert not cache.is_croppable
    assert cache.get_seq_length() == prefix_length
    torch.testing.assert_close(cache.layers[0].keys, fresh.layers[0].keys, atol=0, rtol=0)
    torch.testing.assert_close(cache.get_compression_tail(0), fresh.get_compression_tail(0), atol=0, rtol=0)
    torch.testing.assert_close(
        cache.layers[0].compressed_states["indexer"], fresh.layers[0].compressed_states["indexer"], atol=0, rtol=0,
    )
    continued = model(input_ids=suffix, cache=cache, use_cache=True)
    expected = model(input_ids=suffix, cache=fresh, use_cache=True)
    torch.testing.assert_close(continued.logits, expected.logits, atol=2e-6, rtol=1e-5)


@pytest.mark.parametrize("retained", [4, 5], ids=["even-length", "odd-length"])
@pytest.mark.parametrize("moe", [False, True])
@torch.inference_mode()
def test_qwen4_indexed_cache_restores_group_after_row_selection_and_crop(retained, moe):
    torch.manual_seed(9352)
    # Keep both completed groups for the MoE fixture. Its tied zero indexer
    # scores otherwise select different groups at prefix and speculative widths.
    config = text_config(moe, num_hidden_layers=2, layer_types=["indexed_attention"] * 2,
                         indexer_budget=4 if moe else 2, ple_layer_ids=[])
    model_cls = Qwen4MoeForCausalLM if moe else Qwen4ForCausalLM
    model = model_cls.build(config, attn_implementation="eager").eval()
    tokens = torch.tensor([[0, 4, 5, 6, 7, 8, 9], [10, 11, 12, 13, 14, 15, 16]])
    prompt = tokens[:, :3]
    cache = model(input_ids=prompt, attention_mask=prompt.ne(0), use_cache=True).cache
    assert cache.is_croppable
    cache.activate_past_recording()
    model(input_ids=tokens[:, 3:], attention_mask=tokens.ne(0), cache=cache, use_cache=True)
    with pytest.raises(ValueError, match="beyond the recorded compression history"):
        cache.crop(-5)
    assert cache.get_seq_length() == tokens.size(1)

    indices = torch.tensor([1, 0, 1])
    cache.batch_select_indices(indices)
    cache.crop(retained - tokens.size(1))
    prefix = tokens[indices, :retained]
    fresh = model(input_ids=prefix, attention_mask=prefix.ne(0), use_cache=True).cache
    for layer_idx in range(config.layers_hidden):
        torch.testing.assert_close(cache.get_compression_tail(layer_idx), fresh.get_compression_tail(layer_idx))
    suffix = torch.tensor([[25], [26], [27]])
    mask = torch.cat((prefix, suffix), dim=1).ne(0)
    continued = model(input_ids=suffix, attention_mask=mask, cache=cache, use_cache=True)
    expected = model(input_ids=suffix, attention_mask=mask, cache=fresh, use_cache=True)
    torch.testing.assert_close(continued.logits, expected.logits, atol=2e-6, rtol=1e-5)


@torch.inference_mode()
def test_qwen4_cache_reset_releases_compression_state():
    torch.manual_seed(9352)
    model = Qwen4ForCausalLM.build(text_config(False), attn_implementation="eager").eval()
    cache = model(input_ids=torch.tensor([[4, 5, 6, 7, 8]]), use_cache=True).cache
    cache.reset()
    assert not cache.layers[2].compressed_states
    assert cache.get_compression_tail(2) is None

    continued = model(input_ids=torch.tensor([[14, 15, 16]]), cache=cache, use_cache=True)
    expected = model(input_ids=torch.tensor([[14, 15, 16]]), use_cache=True)
    torch.testing.assert_close(continued.logits, expected.logits, atol=2e-6, rtol=1e-5)


@torch.inference_mode()
def test_qwen4_indexed_cache_can_prefill_a_new_batch_after_full_crop():
    from gptqmodel.models.ports.qwen4.modeling_qwen4 import Qwen4Cache

    config = text_config(False, num_hidden_layers=1, layer_types=["indexed_attention"])
    model = Qwen4ForCausalLM.build(config, attn_implementation="eager").eval()
    cache = Qwen4Cache(config=config)
    cache.activate_past_recording()
    model(input_ids=torch.tensor([[4, 5, 6]]), cache=cache, use_cache=True)
    cache.crop(-3)
    assert cache.get_seq_length() == 0
    cache.batch_repeat_interleave(2)

    tokens = torch.tensor([[10, 11], [12, 13]])
    continued = model(input_ids=tokens, cache=cache, use_cache=True)
    expected = model(input_ids=tokens, use_cache=True)
    torch.testing.assert_close(continued.logits, expected.logits, atol=2e-6, rtol=1e-5)


@torch.inference_mode()
def test_qwen4_assisted_generation_rejects_cache_rollback_before_forward():
    model = Qwen4ForCausalLM.build(text_config(False), attn_implementation="eager").eval()
    prompt = torch.tensor([[4, 5, 6, 7]])

    def forbid_forward(*_):
        pytest.fail("Assisted generation reached the model forward")

    handle = model.register_forward_pre_hook(forbid_forward)
    try:
        with pytest.raises(ValueError, match="Qwen4 does not support assisted generation"):
            model.generate(prompt, attention_mask=prompt.ne(0), assistant_model=model, max_new_tokens=3)
    finally:
        handle.remove()


@pytest.mark.parametrize("moe", [False, True], ids=["dense", "moe"])
@torch.inference_mode()
def test_upstream_vision_logits_and_generation(moe):
    cls = Qwen4MoeForConditionalGeneration if moe else Qwen4ForConditionalGeneration
    model = cls.build(multimodal_config(moe), attn_implementation="eager").eval()
    generator = torch.Generator().manual_seed(91)
    for _, param in sorted(model.named_parameters(), key=lambda item: upstream_name(item[0])):
        param.copy_(torch.rand(param.shape, generator=generator) * .2 - .1)
    ids = torch.tensor([[9, 38, 36, 36, 36, 36, 39, 6, 7]])
    inputs = {
        "input_ids": ids,
        "attention_mask": torch.ones_like(ids),
        "mm_token_type_ids": (ids == 36).int(),
        "image_grid_thw": torch.tensor([[1, 2, 2]]),
        "pixel_values": torch.linspace(-1, 1, 48).reshape(4, 12),
    }
    expected = _REFERENCE["vision_cases"]["moe" if moe else "dense"]
    logits = model(**inputs, use_cache=False).logits[:, -3:, :8]
    torch.testing.assert_close(logits, torch.tensor(expected["logits"]), atol=2e-6, rtol=1e-5)
    assert model.generate(**inputs, max_new_tokens=3, do_sample=False).tolist() == expected["generated"]


@pytest.mark.parametrize("moe,definition", [(False, Qwen4QModel), (True, Qwen4MoeQModel)])
def test_released_composite_dispatch_ignores_checkpoint_python(moe, definition, tmp_path):
    config = multimodal_config(moe)
    payload = config.to_dict()
    payload["auto_map"] = {"AutoModelForImageTextToText": "must_not_import.Model"}
    (tmp_path / "config.json").write_text(json.dumps(payload))
    assert check_and_get_model_definition(str(tmp_path)) is definition
    with torch.device("meta"):
        model = definition.loader.build(config)
    keys = model.state_dict()
    assert "model.visual.patch_embed.proj.weight" in keys
    assert "model.language_model.layers.2.self_attn.indexer.index_qk_proj.weight" in keys
    assert ("model.language_model.layers.0.mlp.experts.gate_up_proj" in keys) is moe


def test_public_35b_checkpoint_manifest(tmp_path):
    release = json.loads(_RELEASE_INVENTORY.read_text())
    (tmp_path / "config.json").write_text(json.dumps(release["config"]))
    definition = check_and_get_model_definition(str(tmp_path))
    assert definition is Qwen4MoeQModel
    config = definition.loader.load_config(tmp_path)
    with torch.device("meta"):
        model = definition.loader.build(config)
    shapes = {upstream_name(name): list(tensor.shape) for name, tensor in model.state_dict().items()}
    assert len(shapes) == 1308
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest() == release["runtime_shapes_sha256"]


def test_qwen4_owned_decode_releases_snapshot_on_mutation_and_preserves_metadata(tmp_path, monkeypatch):
    from gptqmodel.models.ports.qwen4 import tokenization_qwen4

    config = multimodal_config(True)
    config.save(tmp_path)
    serialized = tmp_path / "tokenizer-compat"
    model = BPE({"[UNK]": 0, "a": 1, "b": 2, "Ġ": 3, "e": 4, "h": 5, "l": 6, "o": 7}, [], unk_token="[UNK]")
    backend = Tokenizer(model)
    backend.pre_tokenizer = ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.add_special_tokens([AddedToken("<extra>", special=True, normalized=False)])
    TokenizersBackend(tokenizer_object=backend, unk_token="[UNK]", pad_token="[UNK]").save(serialized)
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "Qwen4Tokenizer"}))

    calls = []

    class NativeDecoder:
        def __init__(self, pieces):
            self.pieces = dict(pieces.items())

        def _try_decode_compact(self, ids):
            calls.append(tuple(ids))
            if all(token_id in self.pieces for token_id in ids):
                return decoders.ByteLevel().decode([self.pieces[token_id] for token_id in ids])
            return None

    monkeypatch.setattr(tokenization_qwen4, "_native_decoder_builder", lambda: NativeDecoder, raising=False)
    baseline = TokenizersBackend.load(serialized)
    tokenizer = load_tokenizer(tmp_path, model_config=config, return_tokenicer=True)
    owned = tokenizer.tokenizer
    encode_options = {"return_offsets_mapping": True, "return_special_tokens_mask": True, "return_token_type_ids": True}
    encoded = tokenizer("a b<extra>", **encode_options)
    reference = baseline("a b<extra>", **encode_options)
    assert encoded.data == reference.data
    assert encoded.tokens() == reference.tokens()
    assert encoded.word_ids() == reference.word_ids()
    assert encoded.sequence_ids() == reference.sequence_ids()

    ids = encoded.input_ids
    long_ids = ids * 128
    assert owned.decode(long_ids) == baseline.decode(long_ids)
    assert tokenizer.decode(long_ids, skip_special_tokens=True) == baseline.decode(long_ids, skip_special_tokens=True)
    assert owned.decode(ids) == baseline.decode(ids) == "a b<extra>"
    assert tokenizer.decode(ids, skip_special_tokens=True) == baseline.decode(ids, skip_special_tokens=True) == "a b"
    assert calls == [tuple(long_ids), tuple(long_ids), tuple(ids), tuple(ids)]

    restored = pickle.loads(pickle.dumps(owned))
    assert restored.decode(ids) == baseline.decode(ids)
    tokenizer.save(tmp_path / "saved")
    saved = TokenizersBackend.load(tmp_path / "saved")
    assert saved("a b<extra>", **encode_options).data == reference.data
    assert saved.decode(ids) == baseline.decode(ids)
    assert calls == [tuple(long_ids), tuple(long_ids), tuple(ids), tuple(ids)]

    for export_backend in (
        lambda provider: provider.backend_tokenizer,
        lambda provider: copy(provider).backend_tokenizer,
        lambda provider: provider.__getstate__()["_tokenizer"],
    ):
        tokenizer = load_tokenizer(tmp_path, model_config=config)
        assert tokenizer.decode(long_ids) == baseline.decode(long_ids)
        alias = export_backend(tokenizer)
        alias.decoder = decoders.WordPiece()
        assert tokenizer.decode(ids) == alias.decode(ids, skip_special_tokens=False)
        assert tokenizer.decode(ids) != baseline.decode(ids)
    expected_calls = [tuple(long_ids), tuple(long_ids), tuple(ids), tuple(ids), *([tuple(long_ids)] * 3)]
    assert calls == expected_calls

    tokenizer = load_tokenizer(tmp_path, model_config=config)
    tokenizer.add_special_tokens({"additional_special_tokens": ["<more>"]})
    assert tokenizer.decode(tokenizer.encode("<more>a"), skip_special_tokens=True) == "a"
    assert calls == expected_calls

    tokenizer = load_tokenizer(tmp_path, model_config=config)
    assert isinstance(tokenizer.decoder, decoders.ByteLevel)
    assert tokenizer.decode(ids) == baseline.decode(ids)
    assert calls == expected_calls

    supplied = load_tokenizer(tmp_path, model_config=config, tokenizer_object=backend)
    assert type(supplied) is TokenizersBackend
    assert supplied.decode(ids) == baseline.decode(ids)

    extra_id = baseline.convert_tokens_to_ids("<extra>")
    override = {extra_id: AddedToken("<extra>", special=False, normalized=True)}
    tokenizer = load_tokenizer(tmp_path, model_config=config, added_tokens_decoder=override)
    assert tokenizer.added_tokens_decoder[extra_id].special is False
    assert tokenizer._tokenizer.decode(ids, skip_special_tokens=True) == "a b"
    assert tokenizer.decode(long_ids, skip_special_tokens=True) == "a b" * 128
    assert tokenizer.decode(ids, skip_special_tokens=True) == "a b"
    assert calls == [*expected_calls, tuple(long_ids), tuple(ids)]


def test_qwen4_public_moe_load_assembles_ple_shards(tmp_path):
    pytest.importorskip("torchvision")
    from gptqmodel.models.ports.native.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
    from gptqmodel.models.ports.native.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor

    config = multimodal_config(True, split_ngram_parts=2, ple_embed_dim=128)
    model = Qwen4MoeForConditionalGeneration(config).eval()
    config.save(tmp_path)
    serialized = tmp_path / "tokenizer-compat"
    serialized.mkdir()
    backend = Tokenizer(WordLevel({"[UNK]": 0, "hello": 5}, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    template = "{{ messages[0]['content'][0]['text'] }}"
    TokenizersBackend(
        tokenizer_object=backend, unk_token="[UNK]", pad_token="[UNK]", chat_template=template,
    ).save(serialized)
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "Qwen4Tokenizer",
        "auto_map": {"AutoTokenizer": ["must_not_import.Qwen4Tokenizer", None]},
    }))
    tokenizer = load_tokenizer(str(tmp_path), model_config=config)
    assert tokenizer("hello").input_ids == [5]
    Qwen2VLImageProcessor().save(tmp_path)
    Qwen3VLVideoProcessor().save(tmp_path)

    key = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight"
    state = dict(model.state_dict())
    expected = state.pop(key)
    for index, shard in enumerate(expected.chunk(2, dim=0)):
        state[key.removesuffix(".weight") + f".shard_{index}.weight"] = shard.contiguous()
    SafeTensors.save(tmp_path / "model.safetensors", state, metadata={"format": "pt"})
    loaded = GPTQModel.load(str(tmp_path), placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32))
    assert isinstance(loaded, Qwen4MoeQModel)
    torch.testing.assert_close(loaded.model.get_parameter(key), expected, atol=0, rtol=0)
    messages = [{"role": "user", "content": [{"type": "text", "text": "hello"}]}]
    assert loaded.processor.apply_chat_template(messages, tokenize=False) == "hello"

    with torch.device("meta"):
        shell = Qwen4MoeForConditionalGeneration(config).eval()
    source = CheckpointSource.load(
        src=str(tmp_path), config=config, target_model=shell,
        module_tree=Qwen4MoeQModel.module_tree,
        checkpoint_map=Qwen4MoeQModel.resolve_checkpoint_map(shell),
    )
    layer_name = "model.language_model.layers.1"
    source.materialize_submodule(
        target_model=shell, target_submodule=shell.get_submodule(layer_name),
        module_path=layer_name, device=torch.device("cpu"), show_progress=False,
    )
    torch.testing.assert_close(shell.get_parameter(key), expected, atol=0, rtol=0)

    from types import SimpleNamespace

    from gptqmodel import EngramConfig
    from gptqmodel.utils.engram import quantize_engrams

    options = EngramConfig(bits=3, chunk_rows=7)
    compressed = GPTQModel.load(str(tmp_path), placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32), engram=options)
    name = key.removesuffix(".weight")
    packed = compressed.model.get_submodule(name)
    ids = torch.tensor([[1, len(expected) - 1]])
    assert (packed(ids) - expected[ids]).norm() < 0.4 * expected[ids].norm()

    with torch.device("meta"):
        lazy_model = Qwen4MoeForConditionalGeneration(config)
    quantize_engrams(SimpleNamespace(
        model=lazy_model, checkpoint_source=source, engram_modules=Qwen4MoeQModel.engram_modules,
    ), options)
    torch.testing.assert_close(lazy_model.get_submodule(name)(ids), packed(ids), atol=0, rtol=0)


@pytest.mark.parametrize("moe,expected_count", [(False, 19), (True, 55)])
def test_qwen4_awq_plain_quantization_packs_the_decoder(moe, expected_count, tmp_path):
    from gptqmodel import BACKEND, CalibrationConfig
    from gptqmodel.nn_modules.qlinear import BaseQuantLinear
    from gptqmodel.quantization import AWQConfig

    config = text_config(moe)
    model_cls = Qwen4MoeForCausalLM if moe else Qwen4ForCausalLM
    model_cls(config).half().save(tmp_path)
    backend = Tokenizer(WordLevel({str(i): i for i in range(40)}, unk_token="0"))
    TokenizersBackend(tokenizer_object=backend, unk_token="0", pad_token="0").save(tmp_path)
    quantize_config = AWQConfig(bits=4, group_size=-1, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=False), fallback=None)
    model = GPTQModel.load(
        str(tmp_path), quantization=quantize_config, dtypes=DtypeConfig(compute=torch.float16), backend=BACKEND.AWQ_TORCH, attn=EagerAttn(),
    )
    planned = {name for block in model.simple_layer_modules(config, quantize_config) for name in block}
    expected = {
        name for name, module in model.model.named_modules()
        if name.split(".", 3)[-1] in planned and isinstance(module, torch.nn.Linear)
    }
    assert len(expected) == expected_count
    ids = torch.randint(3, 40, (5, 48), generator=torch.Generator().manual_seed(55))
    dataset = [{"input_ids": row.tolist(), "attention_mask": [1] * 48} for row in ids]
    model.quantize(CalibrationConfig(dataset=dataset, min_length=1), backend=BACKEND.AWQ_TORCH)
    assert {name for name, module in model.model.named_modules() if isinstance(module, BaseQuantLinear)} == expected
    with torch.inference_mode():
        assert torch.isfinite(model.model(input_ids=ids[:1, :8], use_cache=False).logits).all()


@pytest.mark.parametrize("bits", [2, 3, 4])
def test_engram_row_lookup_and_checkpoint_roundtrip(bits, tmp_path):
    from types import SimpleNamespace

    from gptqmodel import EngramConfig
    from gptqmodel.models.definitions.qwen4 import Qwen4MoeTextQModel
    from gptqmodel.utils.engram import quantize_engrams

    config = text_config(True, ple_embed_dim=128)
    model = Qwen4MoeForCausalLM(config).bfloat16().eval()
    name = "model.layers.1.ple.ple_embedding.ngram_embedding"
    dense = model.get_submodule(name)
    token_embedding = model.get_input_embeddings()
    ids = torch.tensor([[0, 7, 7], [5, 0, 3]])
    with torch.no_grad():
        dense.weight[0].zero_()
    expected = dense(ids).float()
    wrapper = SimpleNamespace(model=model, engram_modules=Qwen4MoeTextQModel.engram_modules)
    quantize_engrams(wrapper, EngramConfig(bits=bits, chunk_rows=17))
    packed = model.get_submodule(name)
    actual = packed(ids)
    assert model.get_input_embeddings() is token_embedding
    assert packed.codes.numel() == dense.weight.numel() * bits // 8
    assert actual.dtype == torch.bfloat16
    assert torch.equal(actual[0, 0], expected[0, 0])
    assert (actual.float() - expected).norm() / expected.norm() < 0.5
    model.save(tmp_path)
    restored = Qwen4MoeForCausalLM.load(tmp_path, dtype=torch.bfloat16)
    torch.testing.assert_close(restored.get_submodule(name)(ids), actual, atol=0, rtol=0)


@pytest.mark.parametrize("bits", [2, 3, 4])
@torch.inference_mode()
def test_public_engram_cached_generation(bits, tmp_path):
    from gptqmodel import EngramConfig

    torch.manual_seed(941)
    model = Qwen4MoeForCausalLM(text_config(True, ple_embed_dim=128)).bfloat16().eval()
    model.save(tmp_path)
    backend = Tokenizer(WordLevel({str(i): i for i in range(40)}, unk_token="0"))
    TokenizersBackend(tokenizer_object=backend, unk_token="0", pad_token="0").save(tmp_path)
    prompt = torch.tensor([[5, 11, 19, 22, 7, 8]])
    attn = torch.ones_like(prompt)
    dense_logits = model(input_ids=prompt, attention_mask=attn).logits.float()

    loaded = GPTQModel.load(str(tmp_path), dtypes=DtypeConfig(compute=torch.bfloat16), placement=PlacementConfig(device="cpu"), engram=EngramConfig(bits=bits))
    generated = loaded.model.generate(
        prompt, attention_mask=attn, min_new_tokens=4, max_new_tokens=4, do_sample=False, use_cache=True,
    )
    assert generated.shape == (1, 10)
    logits = loaded.model(input_ids=generated, attention_mask=torch.ones_like(generated), use_cache=False).logits.float()
    assert torch.isfinite(logits).all()
    assert torch.nn.functional.cosine_similarity(logits[:, :6], dense_logits, dim=-1).min() > 0.95
    # Full-sequence predictions must reproduce greedy decisions from the generation cache.
    assert torch.equal(logits[:, 5:-1].argmax(-1), generated[:, 6:])
