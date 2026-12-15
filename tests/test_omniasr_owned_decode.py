# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from concurrent.futures import ThreadPoolExecutor

from tokenizers import AddedToken, Tokenizer, decoders, models
from transformers.tokenization_utils_tokenizers import TokenizersBackend as RustTokenizer

from gptqmodel.models.ports.omniasr import OmniASRConfig, tokenization_omniasr
from gptqmodel.utils.hf import load_hf_tokenizer


def _checkpoint(path, decoder=None, *, duplicate_special=False):
    config = OmniASRConfig()
    config.save_pretrained(path)
    vocab = [(piece, -1.0) for piece in ("<unk>", "a", "b", "é", "🐾", "<0xC3>")]
    if duplicate_special:
        vocab.append(("b", -1.0))
    backend = Tokenizer(models.Unigram(vocab, unk_id=0))
    backend.decoder = decoders.Fuse() if decoder is None else decoder
    backend.add_special_tokens([AddedToken("<extra>", special=True, normalized=False)])
    if duplicate_special:
        backend.add_special_tokens([AddedToken("b", special=True, normalized=False)])
    backend.add_tokens([AddedToken("<ordinary>", special=False, normalized=False)])
    RustTokenizer(
        tokenizer_object=backend, unk_token="<unk>", pad_token="<unk>", clean_up_tokenization_spaces=False,
    ).save_pretrained(path)
    return config


def _track_native_table(monkeypatch, calls):
    def build(pieces, piece_bytes):
        table = {token_id: piece_bytes(piece) for token_id, piece in pieces}
        calls.append("build")

        class NativeTable:
            def _try_decode_compact(self, ids):
                return self._try_decode_compact_filtered(ids, b"")

            def _try_decode_compact_filtered(self, ids, mask):
                calls.append("filtered" if mask else "decode")
                if any(type(token_id) is not int or token_id not in table for token_id in ids):
                    return None
                return b"".join(
                    table[token_id]
                    for token_id in ids
                    if token_id // 8 >= len(mask) or not mask[token_id // 8] & (1 << (token_id % 8))
                ).decode()

        return NativeTable()

    def mask_for(ids, size):
        mask = bytearray((size + 7) // 8)
        for token_id in ids:
            mask[token_id // 8] |= 1 << (token_id % 8)
        return bytes(mask)

    original = tokenization_omniasr.owned_fuse_decode

    def with_builders(backend):
        return original(backend, builders=(build, mask_for))

    monkeypatch.setattr(tokenization_omniasr, "owned_fuse_decode", with_builders)


def test_omniasr_fuse_dispatch_and_backend_escape(tmp_path, monkeypatch):
    config = _checkpoint(tmp_path)
    baseline = RustTokenizer.from_pretrained(tmp_path)
    calls = []
    _track_native_table(monkeypatch, calls)
    tokenizer = load_hf_tokenizer(tmp_path, model_config=config, local_files_only=True)
    assert type(tokenizer) is tokenization_omniasr.TokenizersBackend

    text = "a🐾<extra>é<0xC3><ordinary>b"
    options = {"return_offsets_mapping": True, "return_special_tokens_mask": True}
    actual, expected = tokenizer(text, **options), baseline(text, **options)
    assert actual.data == expected.data
    assert actual.tokens() == expected.tokens()
    assert tokenizer.decode(actual.input_ids, skip_special_tokens=True) == baseline.decode(
        expected.input_ids, skip_special_tokens=True,
    ) == "a🐾é<0xC3><ordinary>b"
    assert calls == []

    row = actual.input_ids * 32
    skip_values = [False, True] * 8
    with ThreadPoolExecutor(4) as pool:
        values = list(pool.map(lambda skip: tokenizer.decode(row, skip_special_tokens=skip), skip_values))
    assert values == [baseline.decode(row, skip_special_tokens=skip) for skip in skip_values]
    assert calls.count("build") == 1
    assert "decode" in calls and "filtered" in calls
    ids = [*actual.input_ids, 999_999]
    assert tokenizer.decode(ids) == baseline.decode(ids)

    backend = tokenizer.backend_tokenizer
    assert tokenizer._owned_decode is None
    backend.decoder = decoders.WordPiece()
    assert tokenizer.decode(row) == backend.decode(row, skip_special_tokens=False)
    assert tokenizer.decode(row) != baseline.decode(row)


def test_omniasr_fuse_skips_duplicate_special_spellings(tmp_path, monkeypatch):
    config = _checkpoint(tmp_path, duplicate_special=True)
    baseline = RustTokenizer.from_pretrained(tmp_path)
    calls = []
    _track_native_table(monkeypatch, calls)
    tokenizer = load_hf_tokenizer(tmp_path, model_config=config, local_files_only=True)

    duplicate_ids = [token_id for token_id in range(len(baseline)) if baseline.convert_ids_to_tokens(token_id) == "b"]
    assert len(duplicate_ids) == 2
    assert set(duplicate_ids).intersection(baseline.added_tokens_decoder) == {duplicate_ids[-1]}
    row = [baseline.convert_tokens_to_ids("a"), *duplicate_ids] * 64
    assert tokenizer.decode(row) == baseline.decode(row) == "abb" * 64
    assert tokenizer.decode(row, skip_special_tokens=True) == baseline.decode(row, skip_special_tokens=True) == "a" * 64
    assert calls == ["build", "decode", "filtered"]


def test_omniasr_uses_existing_provider_for_explicit_or_unavailable_native_decode(tmp_path, monkeypatch):
    config = _checkpoint(tmp_path, decoders.WordPiece())
    baseline = RustTokenizer.from_pretrained(tmp_path)
    calls = []
    _track_native_table(monkeypatch, calls)
    ids = baseline.encode("ab", add_special_tokens=False) * 128
    explicit = load_hf_tokenizer(
        tmp_path, model_config=config, local_files_only=True, tokenizer_file=str(tmp_path / "tokenizer.json"),
    )
    assert type(explicit) is RustTokenizer
    assert explicit.decode(ids) == baseline.decode(ids)

    incompatible = load_hf_tokenizer(tmp_path, model_config=config, local_files_only=True)
    assert incompatible.decode(ids) == baseline.decode(ids)
    assert calls == []

    monkeypatch.setattr(tokenization_omniasr, "owned_fuse_decode", lambda _backend: None)
    saved = load_hf_tokenizer(tmp_path, model_config=config, local_files_only=True)
    assert type(saved) is tokenization_omniasr.TokenizersBackend
    assert saved.decode(ids) == baseline.decode(ids)

    monkeypatch.setattr(tokenization_omniasr, "saved_graph_supported", lambda: False)
    fallback = load_hf_tokenizer(tmp_path, model_config=config, local_files_only=True)
    assert type(fallback) is RustTokenizer
    assert fallback.decode(ids) == baseline.decode(ids)


def test_native_tokenizer_selects_owned_omniasr_provider(tmp_path, monkeypatch):
    from gptqmodel.models.ports.native.auto import NativeTokenizer

    config = _checkpoint(tmp_path)
    monkeypatch.setattr(tokenization_omniasr, "owned_fuse_decode", lambda _backend: None)
    monkeypatch.setattr(tokenization_omniasr, "saved_graph_supported", lambda: True)
    tokenizer = NativeTokenizer.from_pretrained(tmp_path, config=config)
    assert type(tokenizer) is tokenization_omniasr.TokenizersBackend


def test_omniasr_processor_tokenizer_enables_native_decode(tmp_path, monkeypatch):
    from gptqmodel.models.ports.omniasr import OmniASRProcessor

    config = _checkpoint(tmp_path)
    baseline = RustTokenizer.from_pretrained(tmp_path)
    calls = []
    _track_native_table(monkeypatch, calls)

    processor = OmniASRProcessor.from_pretrained(tmp_path, config=config, local_files_only=True)
    tokenizer = processor.tokenizer

    assert type(tokenizer) is tokenization_omniasr.TokenizersBackend
    assert tokenizer._owned_decode is not None
    ids = baseline.encode("ab", add_special_tokens=False) * 128
    assert tokenizer.decode(ids) == baseline.decode(ids)
    assert calls.count("build") == 1
    assert "decode" in calls
