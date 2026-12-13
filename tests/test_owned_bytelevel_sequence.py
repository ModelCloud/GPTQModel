# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest
from test_package_tokenizer_selection import _write_qwen_bpe
from tokenizers import Tokenizer, decoders
from transformers.tokenization_utils_tokenizers import TokenizersBackend

from gptqmodel.utils.hf import load_hf_tokenizer, load_model_config
from gptqmodel_torch.tokenization import owned_serialized


@pytest.mark.parametrize("model_type", ["lfm2", "lfm2_vl"])
@pytest.mark.parametrize("extra_stage", [False, True])
def test_owned_serialized_bytelevel_sequence(tmp_path, monkeypatch, model_type, extra_stage):
    path = _write_qwen_bpe(tmp_path / "checkpoint", model_type, "TokenizersBackend")
    graph_path = str(Path(path) / "tokenizer.json")
    backend = Tokenizer.from_file(graph_path)
    stages = [decoders.ByteLevel()]
    if extra_stage:
        stages.append(decoders.Replace("a", "z"))
    backend.decoder = decoders.Sequence(stages)
    backend.save(graph_path)
    reference = TokenizersBackend.from_pretrained(path)
    calls = []

    class Decoder:
        def __init__(self, pieces):
            self.pieces = dict(pieces.items())

        def _try_decode_compact(self, ids):
            calls.append(tuple(ids))
            return decoders.ByteLevel().decode([self.pieces[token_id] for token_id in ids])

    monkeypatch.setattr(owned_serialized, "_native_decoder_builder", lambda: Decoder)
    config = load_model_config(path)
    actual = load_hf_tokenizer(path, model_config=config)
    ids = [1, 5, reference.eos_token_id] * 64
    for skip in (False, True):
        assert actual.decode(ids, skip_special_tokens=skip) == reference.decode(ids, skip_special_tokens=skip)
    assert calls == ([] if extra_stage else [tuple(ids), tuple(ids)])

    options = {"text_pair": "ab a", "return_offsets_mapping": True, "return_special_tokens_mask": True}
    assert actual("a ab", **options).data == reference("a ab", **options).data
    explicit = load_hf_tokenizer(path, model_config=config, tokenizer_file=graph_path)
    assert type(explicit) is TokenizersBackend
    assert explicit.decode(ids) == reference.decode(ids)
    raw = actual.backend_tokenizer
    raw.decoder = decoders.Fuse()
    assert actual.decode(ids) == raw.decode(ids, skip_special_tokens=False)
    assert calls == ([] if extra_stage else [tuple(ids), tuple(ids)])
