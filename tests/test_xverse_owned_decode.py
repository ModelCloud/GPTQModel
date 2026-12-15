# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json

from tokenicer.runtime import owned_byte_fallback_decode as tokenicer_owned_byte_fallback_decode
from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers
from transformers.tokenization_utils_tokenizers import TokenizersBackend as RustTokenizersBackend

from gptqmodel.models.ports.xverse import XverseConfig, tokenization_xverse
from gptqmodel.utils.hf import load_hf_tokenizer
from gptqmodel_torch.tokenization.owned_byte_fallback import _UNSET, _byte_fallback_descriptor


def test_xverse_owned_metaspace_decode_preserves_release_rules(tmp_path, monkeypatch):
    config = XverseConfig()
    config.save_pretrained(tmp_path)
    pieces = ["<unk>", "▁a", "▁", "<0xC3>", "<0xA9>", "<0xFF>", "a"]
    vocab = {piece: token_id for token_id, piece in enumerate(pieces)}
    backend = Tokenizer(models.BPE(vocab, [("▁", "a")], unk_token="<unk>", byte_fallback=True))
    backend.pre_tokenizer = pre_tokenizers.Metaspace(prepend_scheme="never")
    backend.decoder = decoders.Sequence([decoders.Metaspace(prepend_scheme="never"), decoders.ByteFallback()])
    token = AddedToken("<skip>", special=True, normalized=False)
    backend.add_special_tokens([token])
    reference = RustTokenizersBackend(tokenizer_object=backend, unk_token="<unk>", pad_token="<unk>")
    reference.save_pretrained(tmp_path)

    # The XVERSE release spells Metaspace with the legacy boolean field.
    graph_file = tmp_path / "tokenizer.json"
    graph = json.loads(graph_file.read_text())
    for stage in (graph["pre_tokenizer"], graph["decoder"]["decoders"][0]):
        del stage["prepend_scheme"]
        stage["add_prefix_space"] = False
    graph_file.write_text(json.dumps(graph))

    calls = []

    def build_decoder(effective_pieces, descriptor):
        assert descriptor["decoders"][0]["prepend_scheme"] == "never"
        table = dict(effective_pieces.items())
        calls.append("build")

        class NativeDecoder:
            def _try_decode_compact_strict(self, ids):
                calls.append("native")
                if all(type(token_id) is int and token_id in table and table[token_id] != "<0xFF>" for token_id in ids):
                    return backend.decoder.decode([table[token_id] for token_id in ids])
                return None

            def _try_decode_compact_filtered(self, ids, skipped, strict):
                assert strict is True
                return self._try_decode_compact_strict([token_id for token_id in ids if token_id not in skipped])

        return NativeDecoder(), False

    def with_builders(backend, **kwargs):
        return tokenicer_owned_byte_fallback_decode(
            backend,
            builders=(build_decoder, lambda ids, _: ids),
            **kwargs,
        )

    monkeypatch.setattr(tokenization_xverse, "owned_byte_fallback_decode", with_builders)
    actual = load_hf_tokenizer(tmp_path, model_config=config, local_files_only=True)
    assert _byte_fallback_descriptor(actual._tokenizer) is not None
    assert actual._owned_decode.get_warm(False) is _UNSET
    pairs = [" a", "a"]
    options = {"padding": True, "return_offsets_mapping": True, "return_special_tokens_mask": True}
    assert actual(pairs, text_pair=pairs[::-1], **options).data == reference(pairs, text_pair=pairs[::-1], **options).data

    extra = backend.token_to_id("<skip>")
    row = [1, 3, 4, extra] * 128
    for skip in (True, False):
        assert actual.decode(row, skip_special_tokens=skip) == reference.decode(row, skip_special_tokens=skip)
        unusual = [2, 1, 5, 999999]
        assert actual.decode(unusual, skip_special_tokens=skip) == reference.decode(unusual, skip_special_tokens=skip)
    assert calls.count("build") == 1
    assert calls.count("native") >= 2

    decoder = actual.backend_tokenizer
    assert actual._owned_decode is None
    decoder.decoder = decoders.Fuse()
    assert actual.decode(row) == decoder.decode(row, skip_special_tokens=False)

    explicit = load_hf_tokenizer(tmp_path, model_config=config, local_files_only=True, use_fast=False)
    assert type(explicit) is RustTokenizersBackend
    explicit_file = tmp_path / "explicit.json"
    backend.save(str(explicit_file))
    explicit = load_hf_tokenizer(tmp_path, model_config=config, local_files_only=True, tokenizer_file=str(explicit_file))
    assert type(explicit) is RustTokenizersBackend
    with monkeypatch.context() as patch:
        patch.setattr(tokenization_xverse, "_MAX_XVERSE_NATIVE_VOCAB_SIZE", 4)
        over_limit = load_hf_tokenizer(tmp_path, model_config=config, local_files_only=True)
        assert type(over_limit) is RustTokenizersBackend
    monkeypatch.setattr(tokenization_xverse, "owned_byte_fallback_decode", lambda _backend, **_kwargs: None)
    saved_graph = load_hf_tokenizer(tmp_path, model_config=config, local_files_only=True)
    assert type(saved_graph) is tokenization_xverse.TokenizersBackend
    assert saved_graph.decode(row) == reference.decode(row)

    monkeypatch.setattr(tokenization_xverse, "saved_graph_supported", lambda: False)
    fallback = load_hf_tokenizer(tmp_path, model_config=config, local_files_only=True)
    assert type(fallback) is RustTokenizersBackend
    assert fallback.decode(row) == reference.decode(row)
