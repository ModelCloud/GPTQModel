# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Every definition's tokenizer class is selected by the package.

``load_hf_tokenizer`` resolves the class through ``NativeTokenizer`` for
definitions whose loader names none, so a checkpoint's ``tokenizer_class`` can
select only a vendored or framework class. Token ids must stay what
Transformers 5.23 ``AutoTokenizer`` produces (the oracle).
"""

import glob
import json
import os
from copy import copy

import pytest
from tokenizers import AddedToken, Tokenizer, decoders, models, normalizers, pre_tokenizers


TEXTS = [
    "Hello world",
    "  leading spaces and\ttabs\n\nnewlines",
    "def f(x):\n    return x**2  # code",
    "数字 12345 和中文",
    "emoji 😀👍 ok",
    "a",
    "",
    "The quick brown fox jumps over the lazy dog. " * 3,
]

# Released tokenizers that may be present in the local HF cache, chosen to
# cover the AutoTokenizer selection branches: declared vendored class
# (GPT2Tokenizer), byte-level LlamaTokenizer -> backend, PreTrainedTokenizerFast,
# known-wrong hub class (openvla) and an unvendored framework fallback (xverse).
CACHED = (
    "HuggingFaceTB--SmolLM2-135M",
    "FlameF0X--TinyMoE-100m-2x8-retrained",
    "sliuau--llama3.2-1b-4bit-group128",
    "openvla--openvla-7b",
    "xverse--XVERSE-MoE-A4.2B",
    "marin-community--marin-32b-base",
    "sshleifer--tiny-gpt2",
)


def _snapshot(name):
    hub = os.environ.get("HF_HUB_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")
    found = sorted(glob.glob(os.path.join(hub, f"models--{name}", "snapshots", "*", "tokenizer_config.json")))
    if not found:
        found = sorted(glob.glob(os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub",
                                              f"models--{name}", "snapshots", "*", "tokenizer_config.json")))
    return os.path.dirname(found[0]) if found else None


def _write(directory, model_type, tokenizer_config, *, byte_level=False):
    directory.mkdir(parents=True)
    (directory / "config.json").write_text(json.dumps({
        "model_type": model_type, "vocab_size": 16, "hidden_size": 16, "intermediate_size": 32,
        "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 2, "pad_token_id": 0,
    }))
    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "[UNK]": 3, "a": 4, "b": 5, "Ġa": 6, "Ġb": 7}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    if byte_level:
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        backend.decoder = decoders.ByteLevel()
    else:
        backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.save(str(directory / "tokenizer.json"))
    (directory / "tokenizer_config.json").write_text(json.dumps(tokenizer_config))
    return str(directory)


def _assert_matches_oracle(path):
    from transformers import AutoTokenizer

    from gptqmodel.utils.hf import load_hf_tokenizer, load_model_config
    from gptqmodel_torch.tokenization import Tokenicer

    config = load_model_config(path)
    tokenizer = load_hf_tokenizer(path, model_config=config)
    assert not type(tokenizer).__module__.startswith("transformers.models."), type(tokenizer)
    # Same serialized-file preparation Tokenicer applies (legacy Metaspace data);
    # class selection is Transformers' own.
    oracle = AutoTokenizer.from_pretrained(path, **Tokenicer.prepare_load_kwargs(path))
    for text in TEXTS:
        assert tokenizer(text)["input_ids"] == oracle(text)["input_ids"], (path, text, type(tokenizer), type(oracle))
    return tokenizer, oracle


@pytest.mark.parametrize("name", CACHED)
def test_released_tokenizers_match_auto_tokenizer(name):
    path = _snapshot(name)
    if path is None:
        pytest.skip(f"{name} is not in the local HF cache")
    _assert_matches_oracle(path)


@pytest.mark.parametrize(
    ("model_type", "tokenizer_config", "byte_level"),
    [
        ("llama", {"tokenizer_class": "PreTrainedTokenizerFast"}, False),
        ("llama", {"tokenizer_class": "LlamaTokenizerFast"}, True),
        ("mixtral", {"tokenizer_class": "GPT2Tokenizer"}, True),
        ("qwen2", {"tokenizer_class": "Qwen2Tokenizer"}, True),
        ("falcon", {}, False),
        # Transformers 5.23 resolves the ``PreTrainedTokenizer`` alias to the
        # abstract PythonBackend and then to TokenizersBackend.
        ("bailing_moe", {"tokenizer_class": "PreTrainedTokenizer"}, False),
    ],
)
def test_synthetic_tokenizers_match_auto_tokenizer(tmp_path, model_type, tokenizer_config, byte_level):
    path = _write(tmp_path / "ckpt", model_type, dict(tokenizer_config, pad_token="<pad>"), byte_level=byte_level)
    _assert_matches_oracle(path)


def _write_qwen_bpe(directory, model_type, tokenizer_class, *, prefix=False):
    path = _write(directory, model_type, {
        "tokenizer_class": tokenizer_class,
        "unk_token": "<|endoftext|>",
        "eos_token": "<|endoftext|>",
        "pad_token": "<|endoftext|>",
    })
    vocab = {"<|endoftext|>": 0, "a": 1, "b": 2, "ab": 3, "Ġ": 4, "Ġa": 5}
    backend = Tokenizer(models.BPE(vocab, [("a", "b"), ("Ġ", "a")]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=prefix)
    backend.decoder = decoders.ByteLevel()
    backend.save(os.path.join(path, "tokenizer.json"))
    return path


@pytest.mark.parametrize(("model_type", "class_name"), [("gpt2", "GPT2Tokenizer"), ("gpt_neox", "GPTNeoXTokenizer")])
def test_owned_gpt_bytelevel_decode_preserves_vendored_provider(tmp_path, monkeypatch, model_type, class_name):
    from gptqmodel.models.ports import gpt_bytelevel
    from gptqmodel.models.ports.native.auto import NativeTokenizer
    from gptqmodel.utils.hf import load_hf_tokenizer, load_model_config

    path = _write_qwen_bpe(tmp_path / "ckpt", model_type, class_name)
    config = load_model_config(path)
    vendored = NativeTokenizer.tokenizer_class(path, config=config)
    reference = vendored.from_pretrained(path, clean_up_tokenization_spaces=True)
    native_calls = []

    class Decoder:
        def __init__(self, pieces):
            self.pieces = dict(pieces.items())

        def _try_decode_compact(self, ids):
            native_calls.append(tuple(ids))
            return decoders.ByteLevel().decode([self.pieces[token_id] for token_id in ids])

    monkeypatch.setattr(gpt_bytelevel, "_native_decoder_builder", lambda: Decoder)
    actual = load_hf_tokenizer(path, model_config=config, return_tokenicer=True, clean_up_tokenization_spaces=True)
    assert type(actual.tokenizer) is getattr(gpt_bytelevel, class_name)
    assert isinstance(actual.tokenizer, vendored)
    options = {"text_pair": "a ab", "return_offsets_mapping": True, "return_special_tokens_mask": True}
    assert actual("a b", **options).data == reference("a b", **options).data

    short_ids = [1, 5, reference.eos_token_id]
    long_ids = short_ids * 48
    for skip in (False, True):
        assert actual.decode(short_ids, skip_special_tokens=skip) == reference.decode(short_ids, skip_special_tokens=skip)
    assert native_calls == []
    for skip in (False, True):
        assert actual.decode(long_ids, skip_special_tokens=skip) == reference.decode(long_ids, skip_special_tokens=skip)
    assert native_calls == [tuple(long_ids)] * 2

    saved = tmp_path / "saved"
    actual.save_pretrained(saved)
    assert json.loads((saved / "tokenizer_config.json").read_text())["tokenizer_class"] == class_name
    restored = load_hf_tokenizer(saved, model_config=config)
    assert type(restored) is type(actual.tokenizer)
    assert restored.decode(long_ids) == reference.decode(long_ids)
    assert native_calls == [tuple(long_ids)] * 3

    raw = restored.backend_tokenizer
    raw.decoder = decoders.WordPiece()
    assert restored.decode(long_ids) == raw.decode(long_ids, skip_special_tokens=False)
    assert native_calls == [tuple(long_ids)] * 3

    explicit = load_hf_tokenizer(path, model_config=config, tokenizer_object=raw)
    assert type(explicit) is vendored
    assert explicit.decode(long_ids) == raw.decode(long_ids, skip_special_tokens=False)
    assert native_calls == [tuple(long_ids)] * 3

    direct = NativeTokenizer.from_pretrained(path, config=config)
    assert type(direct) is getattr(gpt_bytelevel, class_name)


@pytest.mark.parametrize(("model_type", "class_name"), [("gpt2", "GPT2Tokenizer"), ("gpt_neox", "GPTNeoXTokenizer")])
def test_owned_gpt_bytelevel_preserves_authoritative_serialized_provider(tmp_path, monkeypatch, model_type, class_name):
    from transformers.tokenization_utils_tokenizers import TokenizersBackend

    from gptqmodel.models.ports import gpt_bytelevel
    from gptqmodel.utils.hf import load_hf_tokenizer, load_model_config

    path = tmp_path / "ckpt"
    _write_qwen_bpe(path, model_type, class_name + "Fast")
    tokenizer_file = path / "tokenizer.json"
    backend = Tokenizer.from_file(str(tokenizer_file))
    backend.normalizer = normalizers.Replace("a", "b")
    backend.save(str(tokenizer_file))

    def unexpected_build(_pieces):
        pytest.fail("the original class's native decoder should not attach to the serialized replacement")

    monkeypatch.setattr(gpt_bytelevel, "_native_decoder_builder", lambda: unexpected_build)
    actual = load_hf_tokenizer(path, model_config=load_model_config(path))
    assert type(actual) is TokenizersBackend
    assert actual.encode("a", add_special_tokens=False) == backend.encode("a", add_special_tokens=False).ids
    assert actual.decode([2] * 128) == backend.decode([2] * 128, skip_special_tokens=False)


def test_owned_whisper_decode_preserves_timestamp_processing(tmp_path, monkeypatch):
    from gptqmodel.models.ports import gpt_bytelevel
    from gptqmodel.models.ports.native.whisper.tokenization_whisper import WhisperTokenizer
    from gptqmodel.utils.hf import load_hf_tokenizer, load_model_config

    special = ["<|startoftranscript|>", "<|startofprev|>", "<|notimestamps|>"]
    path = _write(tmp_path / "ckpt", "whisper", {
        "tokenizer_class": "WhisperTokenizer",
        "bos_token": "<|endoftext|>",
        "eos_token": "<|endoftext|>",
        "unk_token": "<|endoftext|>",
        "pad_token": "<|endoftext|>",
        "additional_special_tokens": special,
    })
    pieces = ["a", "b", "Ġ", "Ġa", "Ġb", "<|endoftext|>", *special, "<|0.00|>", "<|0.02|>"]
    vocab = {piece: token_id for token_id, piece in enumerate(pieces)}
    (tmp_path / "ckpt" / "config.json").write_text(json.dumps({
        "model_type": "whisper",
        "architectures": ["WhisperForConditionalGeneration"],
        "vocab_size": len(vocab),
        "bos_token_id": 5,
        "eos_token_id": 5,
        "pad_token_id": 5,
        "decoder_start_token_id": 6,
    }))
    backend = Tokenizer(models.BPE(vocab, [("Ġ", "a"), ("Ġ", "b")]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.save(os.path.join(path, "tokenizer.json"))
    config = load_model_config(path)
    reference = WhisperTokenizer.from_pretrained(path)
    native_calls = []

    class Decoder:
        def __init__(self, pieces):
            self.pieces = dict(pieces.items())

        def _try_decode_compact(self, ids):
            native_calls.append(tuple(ids))
            return decoders.ByteLevel().decode([self.pieces[token_id] for token_id in ids])

    monkeypatch.setattr(gpt_bytelevel, "_native_decoder_builder", lambda: Decoder)
    tokenizer = load_hf_tokenizer(path, model_config=config)
    assert isinstance(tokenizer, WhisperTokenizer)
    text_ids = [0, 4, 3, 1]
    assert tokenizer.decode(text_ids) == reference.decode(text_ids)
    assert native_calls == []

    long_ids = text_ids * 48
    timestamp = reference.all_special_ids[-1] + 1
    stamped = [timestamp, *long_ids, timestamp + 1]
    for row, options in [
        (long_ids, {}),
        (stamped, {"decode_with_timestamps": True}),
        (stamped, {"output_offsets": True}),
        ([7, 1, 6, *stamped], {"skip_special_tokens": True, "basic_normalize": True}),
    ]:
        previous_calls = len(native_calls)
        assert tokenizer.decode(row, **options) == reference.decode(row, **options)
        assert len(native_calls) > previous_calls

    saved = tmp_path / "saved"
    tokenizer.save_pretrained(saved)
    restored = load_hf_tokenizer(saved, model_config=config)
    assert restored.decode(stamped, decode_with_timestamps=True) == reference.decode(stamped, decode_with_timestamps=True)
    previous_calls = len(native_calls)
    raw = restored.backend_tokenizer
    raw.decoder = decoders.WordPiece()
    assert restored.decode(long_ids) == raw.decode(long_ids, skip_special_tokens=False)
    assert len(native_calls) == previous_calls


@pytest.mark.parametrize("model_type", ["codegen", "phi"])
def test_owned_codegen_decode_preserves_truncation_and_cleanup(tmp_path, monkeypatch, model_type):
    from transformers import AutoTokenizer

    from gptqmodel.models.ports import gpt_bytelevel
    from gptqmodel.utils.hf import load_hf_tokenizer, load_model_config

    path = tmp_path / "ckpt"
    _write(path, model_type, {"tokenizer_class": "CodeGenTokenizer", "pad_token": "<|endoftext|>"})
    config_file = path / "config.json"
    config_data = json.loads(config_file.read_text())
    config_data.update(num_attention_heads=4, rotary_dim=4, bos_token_id=0, eos_token_id=0)
    config_file.write_text(json.dumps(config_data))
    vocab = {"<|endoftext|>": 0, "a": 1, "#": 2, "Ċ": 3, "Ġ": 4, ".": 5}
    backend = Tokenizer(models.BPE(vocab, []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.save(str(path / "tokenizer.json"))
    cleanup = {
        "clean_up_tokenization_spaces": True,
        "clean_up_tokenization_spaces_for_bpe_even_though_it_will_corrupt_output": True,
    }
    reference = AutoTokenizer.from_pretrained(path, **cleanup)
    calls = []

    class Decoder:
        def __init__(self, pieces):
            self.pieces = dict(pieces.items())

        def _try_decode_compact(self, ids):
            calls.append(tuple(ids))
            return decoders.ByteLevel().decode([self.pieces[token_id] for token_id in ids])

    monkeypatch.setattr(gpt_bytelevel, "_native_decoder_builder", lambda: Decoder)
    config = load_model_config(path)
    actual = load_hf_tokenizer(path, model_config=config, **cleanup)
    ids = [1, 4, 5] * 48 + [3, 2, 1, 0]
    options = {
        "truncate_before_pattern": ["^#"],
        "skip_special_tokens": True,
        "clean_up_tokenization_spaces": False,
    }
    assert actual.decode(ids, **options) == reference.decode(ids, **options) == "a ." * 48 + "\n"
    assert calls == [tuple(ids)]
    cleanup_options = dict(options, clean_up_tokenization_spaces=True)
    assert actual.decode(ids, **cleanup_options) == reference.decode(ids, **cleanup_options) == "a." * 48 + "\n"
    assert calls == [tuple(ids)]
    assert actual.decode(ids, clean_up_tokenization_spaces=False) == reference.decode(
        ids, clean_up_tokenization_spaces=False
    )
    assert calls == [tuple(ids)] * 2

    saved = tmp_path / "saved"
    actual.save_pretrained(saved)
    assert json.loads((saved / "tokenizer_config.json").read_text())["tokenizer_class"] == "CodeGenTokenizer"
    restored = load_hf_tokenizer(saved, model_config=config)
    assert restored.decode(ids, **options) == reference.decode(ids, **options)
    assert calls == [tuple(ids)] * 3

    explicit = load_hf_tokenizer(path, model_config=config, tokenizer_object=backend, **cleanup)
    assert explicit.decode(ids, **options) == reference.decode(ids, **options)
    monkeypatch.setattr(gpt_bytelevel, "_native_decoder_builder", lambda: None)
    fallback = load_hf_tokenizer(path, model_config=config, **cleanup)
    assert fallback.decode(ids, **options) == reference.decode(ids, **options)
    assert calls == [tuple(ids)] * 3


def test_owned_bytelevel_keeps_native_cache_with_transformers_cleanup(monkeypatch):
    from transformers.tokenization_utils_tokenizers import TokenizersBackend

    from gptqmodel_torch.tokenization import owned_bytelevel
    from gptqmodel_torch.tokenization.owned_bytelevel import OwnedByteLevelDecode

    class OwnedTokenizer(OwnedByteLevelDecode, TokenizersBackend):
        pass

    raw = Tokenizer(models.BPE({"a": 0, "Ġ": 1, ".": 2}, []))
    raw.decoder = decoders.ByteLevel()
    tokenizer = OwnedTokenizer(tokenizer_object=raw, clean_up_tokenization_spaces=True)
    native_calls = []
    warnings = []
    monkeypatch.setattr(owned_bytelevel, "_warn_bpe_cleanup_once", warnings.append)

    class Decoder:
        def __init__(self, pieces):
            self.pieces = dict(pieces.items())

        def _try_decode_compact(self, ids):
            native_calls.append(tuple(ids))
            return decoders.ByteLevel().decode([self.pieces[token_id] for token_id in ids])

    tokenizer._enable_owned_decode(Decoder)
    short = [0, 1, 2]
    long = short * 48
    assert tokenizer.decode(short) == "a ."
    assert native_calls == []
    assert tokenizer.decode(long) == "a ." * 48
    assert native_calls == [tuple(long)]
    assert any(
        "Ignoring clean_up_tokenization_spaces=True for BPE tokenizer OwnedTokenizer" in warning
        for warning in warnings
    )
    tokenizer.clean_up_tokenization_spaces_for_bpe_even_though_it_will_corrupt_output = True
    assert tokenizer.decode(short) == "a."
    assert native_calls == [tuple(long)]
    assert tokenizer.decode(short, clean_up_tokenization_spaces=False) == "a ."
    assert native_calls == [tuple(long), tuple(short)]


@pytest.mark.parametrize("model_type", ["qwen2", "qwen3", "qwen2_vl", "qwen3_vl", "qwen2_audio"])
def test_owned_qwen_decode_preserves_standard_provider(tmp_path, monkeypatch, model_type):
    from gptqmodel.models.ports.native.qwen2.tokenization_qwen2 import Qwen2Tokenizer as VendoredQwen2Tokenizer
    from gptqmodel.models.ports.qwen import tokenization_qwen2
    from gptqmodel.utils.hf import load_hf_tokenizer, load_model_config

    path = _write_qwen_bpe(tmp_path / "ckpt", model_type, "Qwen2Tokenizer")
    probes = []

    class NativeDecoder:
        def __init__(self, pieces):
            self.pieces = dict(pieces.items())

        def _try_decode_compact(self, ids):
            probes.append(tuple(ids))
            if all(token_id in self.pieces for token_id in ids):
                return decoders.ByteLevel().decode([self.pieces[token_id] for token_id in ids])
            return None

    monkeypatch.setattr(tokenization_qwen2, "_native_decoder_builder", lambda: NativeDecoder)
    actual = load_hf_tokenizer(path, model_config=load_model_config(path), return_tokenicer=True)
    reference = VendoredQwen2Tokenizer.from_pretrained(path)
    expected_encoding = reference("ab a", return_offsets_mapping=True)
    assert actual("ab a", return_offsets_mapping=True).data == expected_encoding.data
    ids = [*expected_encoding.input_ids, reference.eos_token_id]
    long_ids = (ids * (128 // len(ids) + 1))[:128]
    for skip in (False, True):
        assert actual.decode(long_ids[:-1], skip_special_tokens=skip) == reference.decode(long_ids[:-1], skip_special_tokens=skip)
    assert probes == []
    assert actual.decode(long_ids, skip_special_tokens=True) == reference.decode(long_ids, skip_special_tokens=True)
    assert actual.decode(ids, skip_special_tokens=False) == reference.decode(ids, skip_special_tokens=False)
    assert actual.decode(ids, skip_special_tokens=True) == reference.decode(ids, skip_special_tokens=True) == "ab a"
    assert probes == [tuple(long_ids), tuple(ids)]
    assert isinstance(actual.tokenizer, VendoredQwen2Tokenizer)

    raw = copy(actual.tokenizer).backend_tokenizer
    raw.decoder = decoders.WordPiece()
    assert actual.decode(ids) == raw.decode(ids, skip_special_tokens=False)
    assert probes == [tuple(long_ids), tuple(ids)]

    explicit = load_hf_tokenizer(path, model_config=load_model_config(path), tokenizer_file=os.path.join(path, "tokenizer.json"))
    assert type(explicit) is VendoredQwen2Tokenizer
    assert explicit.decode(ids) == reference.decode(ids)

    monkeypatch.setattr(tokenization_qwen2, "_native_decoder_builder", lambda: None)
    # Without either capability the vendored provider keeps the path.
    monkeypatch.setattr(tokenization_qwen2, "saved_graph_supported", lambda: False)
    fallback = load_hf_tokenizer(path, model_config=load_model_config(path))
    assert type(fallback) is VendoredQwen2Tokenizer
    assert fallback.decode(ids) == reference.decode(ids)


@pytest.mark.parametrize("model_type", ["qwen2_vl_text", "qwen2_5_vl_text"])
def test_unqualified_qwen_multimodal_alias_preserves_vendored_provider(tmp_path, monkeypatch, model_type):
    from gptqmodel.models.ports.native.qwen2.tokenization_qwen2 import Qwen2Tokenizer as VendoredQwen2Tokenizer
    from gptqmodel.models.ports.qwen import tokenization_qwen2
    from gptqmodel.utils.hf import load_hf_tokenizer, load_model_config

    path = _write_qwen_bpe(tmp_path / "ckpt", model_type, "Qwen2Tokenizer")
    monkeypatch.setattr(tokenization_qwen2, "_native_decoder_builder", lambda: pytest.fail("unqualified provider"))
    tokenizer = load_hf_tokenizer(path, model_config=load_model_config(path))
    assert type(tokenizer) is VendoredQwen2Tokenizer


@pytest.mark.parametrize("model_type", ["qwen2_audio", "qwen3_vl"])
def test_owned_qwen_multimodal_preserves_serialized_provider(tmp_path, monkeypatch, model_type):
    from transformers.tokenization_utils_tokenizers import TokenizersBackend

    from gptqmodel.models.ports.qwen import tokenization_qwen2
    from gptqmodel.utils.hf import load_hf_tokenizer, load_model_config
    from gptqmodel_torch.tokenization.owned_serialized import TokenizersBackend as OwnedSerializedBackend

    path = _write_qwen_bpe(tmp_path / "ckpt", model_type, "PreTrainedTokenizerFast", prefix=True)
    monkeypatch.setattr(tokenization_qwen2, "_native_decoder_builder", lambda: pytest.fail("serialized provider"))
    tokenizer = load_hf_tokenizer(path, model_config=load_model_config(path))
    expected = TokenizersBackend.from_pretrained(path)
    assert type(tokenizer) in (TokenizersBackend, OwnedSerializedBackend)
    assert tokenizer("ab a", return_offsets_mapping=True).data == expected("ab a", return_offsets_mapping=True).data


def test_owned_qwen_convert_tokens_to_string_preserves_native_decode_cache(tmp_path):
    from gptqmodel.models.ports.qwen.tokenization_qwen2 import Qwen2Tokenizer

    path = _write_qwen_bpe(tmp_path / "ckpt", "qwen2", "Qwen2Tokenizer")
    tokenizer = Qwen2Tokenizer.from_pretrained(path)
    probes = []

    class NativeDecoder:
        def __init__(self, pieces):
            self.pieces = dict(pieces.items())

        def _try_decode_compact(self, ids):
            probes.append(tuple(ids))
            if all(token_id in self.pieces for token_id in ids):
                return decoders.ByteLevel().decode([self.pieces[token_id] for token_id in ids])
            return None

    tokenizer._enable_owned_decode(NativeDecoder)
    ids = [1, 5, 0]
    long_ids = (ids * (128 // len(ids) + 1))[:128]

    assert tokenizer.decode(long_ids, skip_special_tokens=True) == "a a" * (len(long_ids) // 3) + "a a"[: (len(long_ids) % 3) * 2]
    assert len(probes) == 1

    # Read-only token-to-string conversion must return the exact string without
    # invalidating the warmed native decode cache.
    assert tokenizer.convert_tokens_to_string(["a", "Ġa"]) == "a a"
    assert tokenizer._owned_decode is not None
    assert tokenizer.decode(ids, skip_special_tokens=True) == "a a"
    assert len(probes) == 2

    # Explicit backend access and added-token mutation still invalidate.
    assert tokenizer.add_tokens(["<extra>"]) == 1
    assert tokenizer._owned_decode is None
    assert tokenizer.decode(ids, skip_special_tokens=True) == "a a"
    assert len(probes) == 2


def test_owned_qwen_table_build_does_not_stall_warm_or_short_requests(tmp_path):
    import threading

    from gptqmodel.models.ports.qwen.tokenization_qwen2 import Qwen2Tokenizer

    path = _write_qwen_bpe(tmp_path / "ckpt", "qwen2", "Qwen2Tokenizer")
    short_ids = [1, 5]
    long_ids = ([1, 5, 0] * 43)[:128]

    # Case 1: While keep-special table build is blocked, both (a) a cold short request
    # on either skip profile and (b) a warm skip-special request complete without waiting.
    tok = Qwen2Tokenizer.from_pretrained(path)
    build_entered = threading.Event()
    release_build = threading.Event()
    build_calls = []
    warm_probes = []

    class GatedDecoder:
        def __init__(self, pieces):
            items = dict(pieces.items())
            is_skip = items.get(0) == ""
            build_calls.append(is_skip)
            if not is_skip:
                build_entered.set()
                assert release_build.wait(timeout=5.0)
            self.pieces = items
            self.is_skip = is_skip

        def _try_decode_compact(self, ids):
            warm_probes.append((self.is_skip, tuple(ids)))
            if all(token_id in self.pieces for token_id in ids):
                return decoders.ByteLevel().decode([self.pieces[token_id] for token_id in ids])
            return None

    tok._enable_owned_decode(GatedDecoder)
    expected_skip = tok._tokenizer.decode(long_ids, skip_special_tokens=True)
    expected_keep = tok._tokenizer.decode(long_ids, skip_special_tokens=False)

    # First check cold short fallback while keep-special is building.
    tok_cold = Qwen2Tokenizer.from_pretrained(path)
    tok_cold._enable_owned_decode(GatedDecoder)
    build_result = {}

    def run_keep_build(target_tok, out_key):
        build_result[out_key] = target_tok.decode(long_ids, skip_special_tokens=False)

    t_cold = threading.Thread(target=run_keep_build, args=(tok_cold, "cold_keep"))
    t_cold.start()
    assert build_entered.wait(timeout=5.0)
    # Neither short skip-special nor short keep-special may block on the in-flight build.
    assert tok_cold.decode(short_ids, skip_special_tokens=True) == "a a"
    assert tok_cold.decode(short_ids, skip_special_tokens=False) == "a a"
    release_build.set()
    t_cold.join(timeout=5.0)
    assert not t_cold.is_alive()
    assert build_result["cold_keep"] == expected_keep

    # Next warm skip-special first, then block keep-special build and verify warm skip-special
    # and concurrent duplicate keep-special publication both behave cleanly.
    build_entered.clear()
    release_build.clear()
    build_calls.clear()
    warm_probes.clear()
    assert tok.decode(long_ids, skip_special_tokens=True) == expected_skip
    assert build_calls == [True]

    t1 = threading.Thread(target=run_keep_build, args=(tok, "keep_1"))
    t2 = threading.Thread(target=run_keep_build, args=(tok, "keep_2"))
    t1.start()
    assert build_entered.wait(timeout=5.0)
    t2.start()

    # Warm skip-special request must hit the cached native decoder immediately without waiting.
    assert tok.decode([1, 5, 0], skip_special_tokens=True) == "a a"
    assert (True, (1, 5, 0)) in warm_probes

    release_build.set()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)
    assert not t1.is_alive() and not t2.is_alive()
    assert build_result["keep_1"] == expected_keep
    assert build_result["keep_2"] == expected_keep
    # Concurrent callers for the same profile must only build once.
    assert build_calls.count(False) == 1

    # Case 2: Invalidation while a build is in flight does not block and discards the stale table.
    build_entered.clear()
    release_build.clear()
    tok_inv = Qwen2Tokenizer.from_pretrained(path)
    tok_inv._enable_owned_decode(GatedDecoder)
    t_inv = threading.Thread(target=run_keep_build, args=(tok_inv, "inv_keep"))
    t_inv.start()
    assert build_entered.wait(timeout=5.0)

    raw = tok_inv.backend_tokenizer
    assert tok_inv._owned_decode is None
    raw.decoder = decoders.WordPiece()
    expected_mutated = raw.decode(long_ids, skip_special_tokens=False)
    release_build.set()
    t_inv.join(timeout=5.0)
    assert not t_inv.is_alive()
    assert tok_inv._owned_decode is None
    assert build_result["inv_keep"] == expected_mutated
    assert tok_inv.decode(long_ids, skip_special_tokens=False) == expected_mutated


def test_owned_qwen_skip_probe_keeps_live_decoder_private_until_metadata_is_read(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from transformers.tokenization_utils_tokenizers import TokenizersBackend

    from gptqmodel_torch.tokenization import owned_bytelevel

    class OwnedTokenizer(owned_bytelevel.OwnedByteLevelDecode, TokenizersBackend):
        pass

    class CustomDecoder:
        def decode_chain(self, tokens):
            if not tokens:
                raise ValueError("custom decoder requires input tokens")
            return ["".join(tokens).upper()]

    raw = Tokenizer(models.BPE({"a": 0}, []))
    raw.decoder = decoders.ByteLevel()
    raw.add_special_tokens([AddedToken("<s>", special=True)])
    tokenizer = OwnedTokenizer(tokenizer_object=raw, clean_up_tokenization_spaces=False)
    probe_entered = Event()
    alias_attempted = Event()
    decoder_replaced = Event()

    class StaleDecoder:
        def __init__(self, _pieces):
            assert decoder_replaced.wait(timeout=5)

        def _try_decode_compact(self, _ids):
            pytest.fail("a table built across decoder replacement must be discarded")

    tokenizer._enable_owned_decode(StaleDecoder)
    publish_lock = tokenizer._owned_decode.publish_lock
    read_vocabulary = owned_bytelevel._DecodeVocabulary

    def pause_before_probe(*args):
        # The exporter cannot start until this point, so only the probe can
        # hold the lock. Force mutation before probing when there is no guard.
        probe_is_guarded = publish_lock.locked()
        probe_entered.set()
        assert alias_attempted.wait(timeout=5)
        if not probe_is_guarded:
            assert decoder_replaced.wait(timeout=5)
        return read_vocabulary(*args)

    def replace_decoder():
        alias_attempted.set()
        backend = tokenizer.backend_tokenizer
        backend.decoder = decoders.Decoder.custom(CustomDecoder())
        decoder_replaced.set()
        return backend.decode(ids, skip_special_tokens=True)

    monkeypatch.setattr(owned_bytelevel, "_DecodeVocabulary", pause_before_probe)
    ids = [0] * 128
    with ThreadPoolExecutor(max_workers=2) as pool:
        decoding = pool.submit(tokenizer.decode, ids, skip_special_tokens=True)
        assert probe_entered.wait(timeout=5)
        replacement = pool.submit(replace_decoder)
        assert replacement.result(timeout=5) == "A" * len(ids)
        assert decoding.result(timeout=5) == "A" * len(ids)


def test_owned_qwen_does_not_override_an_authoritative_serialized_graph(tmp_path, monkeypatch):
    from transformers.tokenization_utils_tokenizers import TokenizersBackend

    from gptqmodel.models.ports.qwen import tokenization_qwen2
    from gptqmodel.utils.hf import load_hf_tokenizer, load_model_config

    path = _write_qwen_bpe(tmp_path / "ckpt", "qwen2", "Qwen2TokenizerFast", prefix=True)

    def reject_native_binding(_pieces):
        pytest.fail("the selected serialized provider must own its decoding")

    monkeypatch.setattr(tokenization_qwen2, "_native_decoder_builder", lambda: reject_native_binding)
    tokenizer = load_hf_tokenizer(path, model_config=load_model_config(path))
    assert type(tokenizer) is TokenizersBackend
    reference = TokenizersBackend.from_pretrained(path)
    assert tokenizer("a", return_offsets_mapping=True).data == reference("a", return_offsets_mapping=True).data
    assert tokenizer.decode([1, 5]) == reference.decode([1, 5])


def test_package_owned_serialized_bytelevel_decode(tmp_path, monkeypatch):
    from transformers.tokenization_utils_tokenizers import TokenizersBackend

    from gptqmodel.models.ports.native.auto import NativeTokenizer
    from gptqmodel.utils.hf import load_hf_tokenizer, load_model_config
    from gptqmodel_torch.tokenization import owned_serialized

    path = _write_qwen_bpe(tmp_path / "ckpt", "llama", "TokenizersBackend")
    reference = TokenizersBackend.from_pretrained(path)
    calls = []

    class NativeDecoder:
        def __init__(self, pieces):
            self.pieces = dict(pieces.items())

        def _try_decode_compact(self, ids):
            calls.append(tuple(ids))
            return decoders.ByteLevel().decode([self.pieces[token_id] for token_id in ids])

    monkeypatch.setattr(owned_serialized, "_native_decoder_builder", lambda: NativeDecoder)
    wrapper = load_hf_tokenizer(path, model_config=load_model_config(path), return_tokenicer=True)
    assert type(wrapper.tokenizer) is owned_serialized.TokenizersBackend
    ids = [1, 5, 0] * 64
    for skip in (False, True):
        assert wrapper.decode(ids, skip_special_tokens=skip) == reference.decode(ids, skip_special_tokens=skip)
    assert calls == [tuple(ids), tuple(ids)]
    options = {"return_offsets_mapping": True, "return_special_tokens_mask": True}
    encoding = wrapper("ab a", text_pair="a", **options)
    expected = reference("ab a", text_pair="a", **options)
    assert encoding.data == expected.data
    assert encoding.sequence_ids() == expected.sequence_ids()

    wrapper.save_pretrained(tmp_path / "saved")
    saved = json.loads((tmp_path / "saved" / "tokenizer_config.json").read_text())
    assert saved["tokenizer_class"] == "TokenizersBackend"
    assert TokenizersBackend.from_pretrained(tmp_path / "saved").decode(ids) == reference.decode(ids)

    fresh = load_hf_tokenizer(path, model_config=load_model_config(path))
    backend = fresh.backend_tokenizer
    backend.decoder = decoders.WordPiece()
    assert fresh.decode(ids) == backend.decode(ids, skip_special_tokens=False)
    assert len(calls) == 2

    explicit = load_hf_tokenizer(path, model_config=load_model_config(path), tokenizer_file=os.path.join(path, "tokenizer.json"))
    assert type(explicit) is TokenizersBackend
    assert load_hf_tokenizer(reference, model_config=load_model_config(path)) is reference
    other = _write(tmp_path / "other", "llama", {"tokenizer_class": "TokenizersBackend", "pad_token": "<pad>"}, byte_level=True)
    assert type(load_hf_tokenizer(other, model_config=load_model_config(other))) is TokenizersBackend
    from_factory = NativeTokenizer.from_pretrained(path)
    assert type(from_factory) is owned_serialized.TokenizersBackend
    assert from_factory.decode(ids) == reference.decode(ids)
    assert calls[-1] == tuple(ids) and len(calls) == 3

    monkeypatch.setattr(owned_serialized, "_native_decoder_builder", lambda: None)
    assert type(load_hf_tokenizer(path, model_config=load_model_config(path))) is TokenizersBackend


def test_owned_qwen_skip_uses_rust_token_history():
    from gptqmodel_torch.tokenization.owned_bytelevel import _DecodeVocabulary

    backend = Tokenizer(models.BPE({"a": 0, "b": 1}, []))
    backend.decoder = decoders.ByteLevel()
    backend.add_special_tokens([AddedToken("<mark>", special=True, normalized=False)])
    backend.add_tokens([AddedToken("<mark>", special=False, normalized=True)])
    marker_id = backend.token_to_id("<mark>")

    assert backend.get_added_tokens_decoder()[marker_id].special is False
    assert backend.decode([marker_id, 1], skip_special_tokens=True) == "b"
    assert dict(_DecodeVocabulary(backend, skip_special_tokens=True).items())[marker_id] == ""
    assert dict(_DecodeVocabulary(backend, skip_special_tokens=False).items())[marker_id] == "<mark>"


def test_checkpoint_cannot_select_a_transformers_model_family_tokenizer(tmp_path):
    """Transformers would build BertTokenizer; the package falls back to the backend."""

    from transformers import AutoTokenizer

    from gptqmodel.utils.hf import load_hf_tokenizer, load_model_config

    path = _write(tmp_path / "ckpt", "llama", {"tokenizer_class": "BertTokenizer", "pad_token": "<pad>"})
    assert type(AutoTokenizer.from_pretrained(path)).__module__.startswith("transformers.models.bert.")
    tokenizer = load_hf_tokenizer(path, model_config=load_model_config(path))
    assert type(tokenizer).__name__ == "TokenizersBackend"
    assert tokenizer("a b")["input_ids"] == [4, 5]


def test_checkpoint_python_tokenizer_is_refused_without_the_remote_path(tmp_path):
    from gptqmodel.utils.hf import load_hf_tokenizer, load_model_config

    path = _write(tmp_path / "ckpt", "llama", {
        "tokenizer_class": "EvilTok", "auto_map": {"AutoTokenizer": [None, "tok_evil.EvilTok"]},
    })
    (tmp_path / "ckpt" / "tok_evil.py").write_text("raise SystemExit('checkpoint python ran')\n")
    with pytest.raises(ValueError, match="checkpoint Python"):
        load_hf_tokenizer(path, model_config=load_model_config(path), trust_remote_code=True)


def test_legacy_decoder_uses_tokenicer_without_checkpoint_code(tmp_path):
    from gptqmodel.models.ports.prophetnet import ProphetNetConfig
    from gptqmodel.utils.hf import _load_package_tokenizer

    (tmp_path / "config.json").write_text('{"model_type": "prophetnet"}')
    (tmp_path / "prophetnet.tokenizer").write_text("[PAD]\n[SEP]\n[UNK]\n[MASK]\n[X_SEP]\nhi\n!\n")
    tokenizer = _load_package_tokenizer(str(tmp_path), ProphetNetConfig(), local_files_only=True)
    assert type(tokenizer).__module__.startswith("gptqmodel_torch.tokenization.")
    assert tokenizer("Hi", "!")["input_ids"] == [5, 1, 6, 1]

    (tmp_path / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "PrivateTokenizer", "auto_map": {"AutoTokenizer": ["custom.PrivateTokenizer", None]},
    }))
    marker = tmp_path / "ran"
    (tmp_path / "custom.py").write_text(f"from pathlib import Path\nPath({str(marker)!r}).touch()")
    with pytest.raises(ValueError, match="PrivateTokenizer"):
        _load_package_tokenizer(str(tmp_path), ProphetNetConfig(), local_files_only=True)
    assert not marker.exists()
