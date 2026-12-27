# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from gptqmodel_torch import load_tokenizer, tokenization


@pytest.mark.parametrize("filename, asset_format, factory, options", [
    ("tokenizer.json", None, "load_serialized", {}),
    ("spiece.model", "sentencepiece", "load_sentencepiece", {"add_bos": True}),
    ("tokenizer.model", "tiktoken", "load_tiktoken", {"pattern": r"\p{L}+", "special_tokens": {"<eos>": 32}}),
    ("vocab.json", "qwen_bpe", "load_qwen_bpe", {
        "merges": "merges.txt", "config": "tokenizer_config.json",
    }),
])
def test_explicit_tokenizer_asset_uses_matching_factory(tmp_path, monkeypatch, filename, asset_format, factory, options):
    asset = tmp_path / filename
    loaded = object()

    def load(src, **kwargs):
        assert src == asset
        assert kwargs == options
        return loaded

    monkeypatch.setattr(tokenization, factory, load)
    keywords = {} if asset_format is None else {"format": asset_format}
    assert load_tokenizer(src=asset, **keywords, **options) is loaded


def test_unknown_tokenizer_asset_format_is_rejected():
    with pytest.raises(ValueError, match="Unsupported tokenizer asset format"):
        load_tokenizer("tokenizer.model", format="unknown")


def test_local_chat_template_renders_messages(tmp_path):
    template = tmp_path / "chat_template.jinja"
    template.write_text("{% for m in messages %}{{ m.role }}: {{ m.content }}{% endfor %}", encoding="utf-8")
    chat = tokenization.load_chat_template(src=template)
    assert chat.render([{"role": "user", "content": "Hello"}]) == "user: Hello"


def _write_qwen_graph(path):
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers

    from gptqmodel_torch.tokenization.local_asset import _QWEN_PRETOKENIZE

    tokenizer = Tokenizer(models.BPE({"hello": 0, **dict(zip("helo", range(1, 5)))}, [], ignore_merges=True))
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(_QWEN_PRETOKENIZE), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.save(str(path))


def test_serialized_tokenizer_delegates_to_native_loader(tmp_path, monkeypatch):
    from tokenicer import local_asset

    path = tmp_path / "tokenizer.json"
    _write_qwen_graph(path)
    called = []

    class NativeGraph:
        def encode(self, text, *, special_tokens):
            assert text == "hello"
            return [int(special_tokens)]

        def decode(self, ids, *, skip_special_tokens):
            return "removed" if skip_special_tokens else str(ids[0])

    def native_loader(filename, *, require_native_bpe=False):
        assert filename == path
        assert require_native_bpe is True
        called.append(filename)
        return NativeGraph()

    monkeypatch.setattr(local_asset, "load_serialized", native_loader)
    tokenizer = load_tokenizer(path)
    assert tokenizer.encode("hello", add_special_tokens=False) == [0]
    assert tokenizer.encode("hello") == [1]
    assert tokenizer.decode([0]) == "0"
    assert tokenizer.decode([0], skip_special_tokens=True) == "removed"
    assert called == [path]


@pytest.mark.parametrize("has_capability", [False, True], ids=["older-tokenicer", "unsupported-graph"])
def test_serialized_tokenizer_keeps_rust_graph_coverage(tmp_path, monkeypatch, has_capability):
    from tokenicer import local_asset

    path = tmp_path / "tokenizer.json"
    _write_qwen_graph(path)

    def older_loader(filename):
        pytest.fail("native eligibility is unavailable in older TokeNicer versions")

    def unsupported_loader(filename, *, require_native_bpe=False):
        assert require_native_bpe is True
        raise NotImplementedError

    monkeypatch.setattr(local_asset, "load_serialized", unsupported_loader if has_capability else older_loader)
    tokenizer = load_tokenizer(path)
    assert tokenizer.encode("hello", add_special_tokens=False) == [0]
    assert tokenizer.decode([0]) == "hello"


def test_serialized_tokenizer_keeps_unqualified_bytelevel_in_rust(tmp_path, monkeypatch):
    from tokenicer import local_asset
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    def native_loader(filename, *, require_native_bpe=False, require_native_pretokenization=False):
        pytest.fail("unqualified profiles must use the Rust graph")

    monkeypatch.setattr(local_asset, "load_serialized", native_loader)
    path = tmp_path / "tokenizer.json"
    tokenizer = Tokenizer(models.BPE({"h": 0}, []))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.save(str(path))
    loaded = load_tokenizer(path)
    assert loaded.encode("h") == [0]
    assert loaded.decode([0]) == "h"


@pytest.mark.parametrize("route", ["native", "older-tokenicer", "unsupported", "normalized-added-token"])
def test_explicit_dream_bpe_prefers_qualified_native_loader(tmp_path, monkeypatch, route):
    from tokenicer import local_asset

    vocab = tmp_path / "vocab.json"
    vocab.write_text(json.dumps({"a": 0, "b": 1, "ab": 2}))
    merges = tmp_path / "merges.txt"
    merges.write_text("#version: 0.2\na b\n")
    config = tmp_path / "tokenizer_config.json"
    config.write_text(json.dumps({
        "tokenizer_class": "DreamTokenizer",
        "eos_token": "<eos>",
        "added_tokens_decoder": {
            "3": {"content": "<eos>", "normalized": route == "normalized-added-token", "special": True},
        },
    }))
    calls = []

    class NativeBPE:
        def encode(self, text, *, special_tokens):
            assert text == "ab"
            assert special_tokens is False
            return [2]

        def decode(self, ids, *, skip_special_tokens):
            assert ids == [2, 3]
            assert skip_special_tokens is True
            return "ab"

    def native_loader(vocab_file, *, merges_file, tokenizer_config_file, require_native_bpe=False):
        assert (vocab_file, merges_file, tokenizer_config_file) == (vocab, merges, config)
        assert require_native_bpe is True
        calls.append(vocab_file)
        if route == "unsupported":
            raise NotImplementedError
        assert route == "native"
        return NativeBPE()

    def older_loader(vocab_file, *, merges_file, tokenizer_config_file):
        pytest.fail("an older TokeNicer loader cannot qualify native BPE")

    monkeypatch.setattr(local_asset, "load_qwen_bpe", older_loader if route == "older-tokenicer" else native_loader)
    tokenizer = load_tokenizer(src=vocab, format="qwen_bpe", merges=merges, config=config)
    assert tokenizer.encode("ab", add_special_tokens=False) == [2]
    assert tokenizer.decode([2, 3], skip_special_tokens=True) == "ab"
    assert calls == ([vocab] if route in ("native", "unsupported") else [])


@pytest.mark.parametrize("roberta", (False, True))
@pytest.mark.parametrize("has_native_pretokenization", (False, True))
def test_classic_bytelevel_explicit_graph_matches_reference(
    tmp_path, monkeypatch, roberta, has_native_pretokenization
):
    from inspect import signature

    import tokenicer.local_asset
    from tokenicer.engines import EngineConfig
    from tokenicer.engines._jit import native
    from tokenicer.lean import _bytes_to_unicode
    from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers, processors

    from gptqmodel_torch.tokenization.local_asset import _NativeSerializedTokenizer, load_serialized

    if has_native_pretokenization:
        if "require_native_pretokenization" not in signature(tokenicer.local_asset.load_serialized).parameters:
            pytest.skip("requires native saved pre-tokenization")
        if native(EngineConfig()) is None:
            pytest.skip("requires the native tokenizer engine")
    else:
        def older_loader(filename, *, require_native_bpe=False):
            pytest.fail("per-piece native BPE does not qualify for classic ByteLevel routing")

        monkeypatch.setattr(tokenicer.local_asset, "load_serialized", older_loader)

    vocab = {char: byte for byte, char in _bytes_to_unicode().items()}
    vocab.update({"ab": 256, "<s>": 257, "</s>": 258, "<mask>": 259})
    reference = Tokenizer(models.BPE(vocab, [("a", "b")]))
    bytelevel = pre_tokenizers.ByteLevel(add_prefix_space=False)
    reference.decoder = decoders.ByteLevel()
    if roberta:
        reference.pre_tokenizer = bytelevel
        reference.post_processor = processors.RobertaProcessing(("</s>", 258), ("<s>", 257))
        reference.add_special_tokens([AddedToken("<mask>", lstrip=True, normalized=True)])
    else:
        reference.pre_tokenizer = pre_tokenizers.Sequence(
            [pre_tokenizers.Digits(individual_digits=True), bytelevel]
        )
        reference.add_special_tokens([AddedToken("<mask>", normalized=False)])
    path = tmp_path / "tokenizer.json"
    reference.save(str(path))

    actual = load_serialized(src=path)
    assert isinstance(actual, _NativeSerializedTokenizer) is has_native_pretokenization
    for text in ("ab12", "a  <mask> b", "中文🌞", "<mask>", "ab\n <mask>12", ""):
        for specials in (False, True):
            ids = reference.encode(text, add_special_tokens=specials).ids
            assert actual.encode(text, add_special_tokens=specials) == ids
            for skip in (False, True):
                assert actual.decode(ids, skip_special_tokens=skip) == reference.decode(
                    ids, skip_special_tokens=skip
                )
