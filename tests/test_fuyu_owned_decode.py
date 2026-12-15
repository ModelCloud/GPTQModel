# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from concurrent.futures import ThreadPoolExecutor

import pytest
from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers
from transformers.tokenization_utils_tokenizers import TokenizersBackend as RustTokenizer

from gptqmodel.models.ports.ernie4_5_vl_moe.configuration_ernie_vl import ErnieVLConfig
from gptqmodel.models.ports.fuyu import FuyuConfig, tokenization_fuyu
from gptqmodel.models.ports.native.phi3.configuration_phi3 import Phi3Config
from gptqmodel.models.ports.persimmon import PersimmonConfig
from gptqmodel.utils.hf import load_hf_tokenizer
from gptqmodel_torch.tokenization import owned_byte_fallback, owned_serialized, saved_graph_encode


def _checkpoint(path, config_cls, *, duplicate_special=False, extra_pieces=0):
    config = config_cls()
    config.save_pretrained(path)
    vocab = [(piece, -1.0) for piece in ("<unk>", "▁a", "b", "<0xC3>", "<0xA9>", "<0xFF>")]
    if config_cls is Phi3Config:
        pieces = [piece for piece, _ in vocab] + ["▁", "a"]
        pieces.extend(f"extra-{index}" for index in range(extra_pieces))
        model = models.BPE(
            {piece: index for index, piece in enumerate(pieces)},
            [("▁", "a")],
            unk_token="<unk>",
            byte_fallback=True,
        )
    else:
        if duplicate_special:
            vocab.append(("b", -1.0))
        model = models.Unigram(vocab, unk_id=0, byte_fallback=True)
    backend = Tokenizer(model)
    backend.pre_tokenizer = pre_tokenizers.Metaspace(split=False)
    backend.decoder = decoders.Sequence([
        decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse(), decoders.Strip(" ", 1, 0),
    ])
    backend.add_special_tokens([AddedToken("<extra>", special=True, normalized=False)])
    backend.add_tokens([AddedToken("▁", special=False, normalized=False)])
    if duplicate_special:
        backend.add_special_tokens([AddedToken("b", special=True, normalized=False)])
    RustTokenizer(
        tokenizer_object=backend,
        unk_token="<unk>",
        pad_token="<unk>",
        clean_up_tokenization_spaces=False,
    ).save_pretrained(path)
    return config


def _test_builders(monkeypatch, calls):
    def native_table(pieces, descriptor):
        decoder = decoders.Sequence([
            decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse(),
        ])
        table = dict(pieces.items())
        calls.append(("build", len(table), descriptor["type"]))

        class NativeTable:
            def _try_decode_compact_strict(self, ids):
                calls.append(("decode", False))
                if any(type(i) is not int or i not in table for i in ids):
                    return None
                if "<0xFF>" in (table[i] for i in ids):
                    raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid byte")
                return decoder.decode([table[i] for i in ids])

            def _try_decode_compact_filtered(self, ids, mask, strict):
                assert strict is True
                calls.append(("decode", True))
                return self._try_decode_compact_strict([
                    i for i in ids if not (i // 8 < len(mask) and mask[i // 8] & (1 << (i % 8)))
                ])

        return NativeTable(), True

    def skip_mask(ids, _size):
        mask = bytearray((max(ids, default=-1) + 8) // 8)
        for token_id in ids:
            mask[token_id // 8] |= 1 << (token_id % 8)
        return bytes(mask)

    original = owned_byte_fallback._tokenicer_owned_byte_fallback_decode

    def with_builders(backend):
        return original(
            backend,
            builders=(native_table, skip_mask),
            max_bpe_vocab_size=owned_byte_fallback._MAX_BPE_VOCAB_SIZE,
            max_amortized_bpe_vocab_size=owned_byte_fallback._MAX_AMORTIZED_BPE_VOCAB_SIZE,
        )

    monkeypatch.setattr(owned_byte_fallback, "owned_byte_fallback_decode", with_builders)


@pytest.mark.parametrize(
    "config_cls",
    [FuyuConfig, PersimmonConfig, Phi3Config],
    ids=["fuyu", "persimmon", "phi3"],
)
def test_owned_byte_fallback_shares_table_and_preserves_tokenizer_contract(tmp_path, monkeypatch, config_cls):
    config = _checkpoint(tmp_path, config_cls)
    baseline = RustTokenizer.from_pretrained(tmp_path)
    calls = []
    _test_builders(monkeypatch, calls)
    tokenizer = load_hf_tokenizer(tmp_path, model_config=config, local_files_only=True)

    options = {
        "padding": True,
        "return_offsets_mapping": True,
        "return_special_tokens_mask": True,
        "return_attention_mask": True,
    }
    actual = tokenizer(["ab", "a"], text_pair=["ab", "ab"], **options)
    expected = baseline(["ab", "a"], text_pair=["ab", "ab"], **options)
    assert actual.data == expected.data
    for index in range(2):
        assert actual.tokens(index) == expected.tokens(index)
        assert actual.word_ids(index) == expected.word_ids(index)
        assert actual.sequence_ids(index) == expected.sequence_ids(index)

    extra = baseline.convert_tokens_to_ids("<extra>")
    normal, lead, trail, bad = map(baseline.convert_tokens_to_ids, ("▁a", "<0xC3>", "<0xA9>", "<0xFF>"))
    ids = [normal, lead, extra, trail]
    assert tokenizer.decode(ids, skip_special_tokens=True) == baseline.decode(ids, skip_special_tokens=True)
    assert calls == []
    long_ids = ids[:2] + [trail, extra] * 64
    with ThreadPoolExecutor(4) as pool:
        for skip, value in zip(
            [False, True] * 8,
            pool.map(lambda skip: tokenizer.decode(long_ids, skip_special_tokens=skip), [False, True] * 8),
        ):
            assert value == baseline.decode(long_ids, skip_special_tokens=skip)
    assert [call[0] for call in calls].count("build") == 1
    assert ("decode", True) in calls and ("decode", False) in calls
    # A standalone metaspace decodes to an empty string because the decoder
    # strips one leading space. Inside the row it is an ordinary space.
    whitespace = baseline.convert_tokens_to_ids("▁")
    space_row = [normal, whitespace, normal]
    assert tokenizer.decode(space_row, skip_special_tokens=True) == baseline.decode(
        space_row, skip_special_tokens=True
    ) == "a  a"

    for row in ([normal, bad], [normal, 999_999]):
        assert tokenizer.decode(row) == baseline.decode(row)

    backend = tokenizer.backend_tokenizer
    assert tokenizer._owned_decode is None
    backend.decoder = decoders.Fuse()
    assert tokenizer.decode(long_ids) == backend.decode(long_ids, skip_special_tokens=False)

    edited = load_hf_tokenizer(tmp_path, model_config=config, local_files_only=True)
    assert edited.decode(long_ids) == baseline.decode(long_ids)
    assert edited._owned_decode is not None
    assert edited.add_tokens(["<new-fuyu-token>"], special_tokens=True) == 1
    assert edited._owned_decode is None
    assert edited.decode([edited.convert_tokens_to_ids("<new-fuyu-token>")]) == "<new-fuyu-token>"


@pytest.mark.parametrize(
    "config_cls",
    [FuyuConfig, PersimmonConfig, Phi3Config],
    ids=["fuyu", "persimmon", "phi3"],
)
def test_explicit_and_unavailable_native_paths_preserve_the_provider(tmp_path, monkeypatch, config_cls):
    config = _checkpoint(tmp_path, config_cls)
    baseline = RustTokenizer.from_pretrained(tmp_path)
    calls = []
    _test_builders(monkeypatch, calls)
    explicit = load_hf_tokenizer(
        tmp_path, model_config=config, local_files_only=True, tokenizer_file=str(tmp_path / "tokenizer.json"),
    )
    assert type(explicit) is RustTokenizer
    ids = baseline.encode("ab", add_special_tokens=False)
    assert explicit.decode(ids) == baseline.decode(ids)
    slow = load_hf_tokenizer(tmp_path, model_config=config, local_files_only=True, use_fast=False)
    assert type(slow) is RustTokenizer
    assert slow.decode(ids) == baseline.decode(ids)
    monkeypatch.setattr(owned_byte_fallback, "owned_byte_fallback_decode", lambda _backend: None)
    if config_cls is FuyuConfig:
        # Fuyu also owns a saved-graph encoder; disable both capabilities.
        monkeypatch.setattr(tokenization_fuyu, "_supports_compact_decode", lambda: False)
        monkeypatch.setattr(tokenization_fuyu, "saved_graph_supported", lambda: False)
    if config_cls is PersimmonConfig:
        monkeypatch.setattr(owned_serialized, "saved_graph_supported", lambda: False)
    fallback = load_hf_tokenizer(tmp_path, model_config=config, local_files_only=True)
    assert type(fallback) is RustTokenizer
    assert fallback.decode(ids) == baseline.decode(ids)
    assert calls == []


def test_fuyu_keeps_the_owned_class_for_saved_graph_without_native_decode(tmp_path, monkeypatch):
    config = _checkpoint(tmp_path, FuyuConfig)
    reference = RustTokenizer.from_pretrained(tmp_path)
    monkeypatch.setattr(owned_byte_fallback, "owned_byte_fallback_decode", lambda _backend: None)
    monkeypatch.setattr(tokenization_fuyu, "saved_graph_supported", lambda: True)

    tokenizer = load_hf_tokenizer(tmp_path, model_config=config, local_files_only=True)

    assert type(tokenizer) is tokenization_fuyu.TokenizersBackend
    assert tokenizer._owned_decode is None
    assert tokenizer.encode("ab") == reference.encode("ab")
    assert tokenizer.decode([1, 2]) == reference.decode([1, 2])


def test_persimmon_uses_the_saved_graph_encoder_without_native_decode(tmp_path, monkeypatch):
    config = _checkpoint(tmp_path, PersimmonConfig)
    reference = RustTokenizer.from_pretrained(tmp_path)
    monkeypatch.setattr(owned_byte_fallback, "owned_byte_fallback_decode", lambda _backend: None)
    monkeypatch.setattr(owned_serialized, "saved_graph_supported", lambda: True)
    monkeypatch.setattr(saved_graph_encode, "_BUILD_AFTER_ROW_SECONDS", 0.0)

    tokenizer = load_hf_tokenizer(tmp_path, model_config=config, local_files_only=True)

    assert type(tokenizer) is owned_serialized.TokenizersBackend
    assert tokenizer._owned_decode is None
    assert tokenizer.encode("ab") == reference.encode("ab")
    assert saved_graph_encode._cache[tokenizer].graph is not None
    assert tokenizer.decode([1, 2]) == reference.decode([1, 2])


def test_fuyu_tokenizer_uses_owned_provider_for_declared_gpt2_provider(tmp_path, monkeypatch):
    from gptqmodel.models.ports import gpt_bytelevel
    from gptqmodel.models.ports.fuyu.tokenization_fuyu import FuyuTokenizer
    from tests.test_package_tokenizer_selection import _write_qwen_bpe

    monkeypatch.setattr(gpt_bytelevel, "_native_decoder_builder", lambda: None)
    monkeypatch.setattr(gpt_bytelevel, "saved_graph_supported", lambda: True)
    path = _write_qwen_bpe(tmp_path / "ckpt", "fuyu", "GPT2Tokenizer")
    tokenizer = FuyuTokenizer.from_pretrained(path)
    assert type(tokenizer) is gpt_bytelevel.GPT2Tokenizer


def test_large_bpe_byte_fallback_keeps_the_existing_provider(tmp_path, monkeypatch):
    config = _checkpoint(tmp_path, Phi3Config)
    calls = []
    _test_builders(monkeypatch, calls)
    monkeypatch.setattr(owned_byte_fallback, "_MAX_AMORTIZED_BPE_VOCAB_SIZE", 1)

    tokenizer = load_hf_tokenizer(tmp_path, model_config=config, local_files_only=True)

    assert type(tokenizer) is RustTokenizer
    assert calls == []


def test_large_bpe_byte_fallback_waits_for_decode_volume(tmp_path, monkeypatch):
    config = _checkpoint(tmp_path, Phi3Config, extra_pieces=200)
    reference = RustTokenizer.from_pretrained(tmp_path)
    calls = []
    _test_builders(monkeypatch, calls)
    monkeypatch.setattr(owned_byte_fallback, "_MAX_BPE_VOCAB_SIZE", 128)
    tokenizer = load_hf_tokenizer(tmp_path, model_config=config, local_files_only=True)
    row = [1, 2] * 64

    for _ in range(5):
        assert tokenizer.decode(row[:-1]) == reference.decode(row[:-1])
    for skip in (False, True, False):
        assert tokenizer.decode(row, skip_special_tokens=skip) == reference.decode(row, skip_special_tokens=skip)
    assert calls == []

    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(tokenizer.decode, [row] * 8))
    assert rows == [reference.decode(row)] * 8
    assert tokenizer.decode(row, skip_special_tokens=True) == reference.decode(row, skip_special_tokens=True)
    assert tokenizer.decode(row[:-1], skip_special_tokens=True) == reference.decode(row[:-1], skip_special_tokens=True)
    assert [call[0] for call in calls].count("build") == 1
    assert ("decode", True) in calls


def test_ernie_byte_fallback_attaches_after_media_token_normalization(tmp_path, monkeypatch):
    _checkpoint(tmp_path, Phi3Config)
    config = ErnieVLConfig()
    calls = []
    _test_builders(monkeypatch, calls)
    tokenizer = load_hf_tokenizer(tmp_path, model_config=config, local_files_only=True)
    explicit = load_hf_tokenizer(
        tmp_path, model_config=config, local_files_only=True, tokenizer_file=str(tmp_path / "tokenizer.json"),
    )
    assert type(explicit) is RustTokenizer
    assert tokenizer.image_token_id == explicit.image_token_id
    assert tokenizer.video_token_id == explicit.video_token_id

    row = [1, tokenizer.image_token_id, 2, tokenizer.video_token_id] * 40
    for skip in (True, False):
        assert tokenizer.decode(row, skip_special_tokens=skip) == explicit.decode(row, skip_special_tokens=skip)
    assert [call[0] for call in calls].count("build") == 1
    assert ("decode", True) in calls


@pytest.mark.parametrize(
    "config_cls", [FuyuConfig, PersimmonConfig],
    ids=["fuyu", "persimmon"],
)
def test_owned_byte_fallback_filters_every_id_for_a_special_spelling(tmp_path, monkeypatch, config_cls):
    config = _checkpoint(tmp_path, config_cls, duplicate_special=True)
    reference = RustTokenizer.from_pretrained(tmp_path)
    calls = []
    _test_builders(monkeypatch, calls)
    tokenizer = load_hf_tokenizer(tmp_path, model_config=config, local_files_only=True)
    row = [1, 2, 6] * 64
    assert reference.decode(row, skip_special_tokens=True) == " ".join(["a"] * 64)
    assert tokenizer.decode(row, skip_special_tokens=True) == reference.decode(row, skip_special_tokens=True)
    assert tokenizer.decode(row) == reference.decode(row)
    assert ("decode", True) in calls
