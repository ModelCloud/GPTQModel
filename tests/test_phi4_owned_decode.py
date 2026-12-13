# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

from test_package_tokenizer_selection import _write_qwen_bpe
from tokenizers import decoders
from transformers.tokenization_utils_tokenizers import TokenizersBackend

from gptqmodel.models.ports.phi4.processing_phi4 import Phi4MMProcessor
from gptqmodel.models.ports.phi4.tokenization_phi4 import Phi4MMTokenizer
from gptqmodel.utils.hf import load_hf_tokenizer, load_model_config
from gptqmodel_torch.tokenization import owned_serialized


def test_phi4_owned_decode_uses_same_serialized_tokenizer(tmp_path, monkeypatch):
    path = _write_qwen_bpe(tmp_path / "checkpoint", "phi4mm", "TokenizersBackend")
    (Path(path) / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    assert Phi4MMTokenizer is TokenizersBackend
    reference = Phi4MMTokenizer.from_pretrained(path)
    calls = []

    class Decoder:
        def __init__(self, pieces):
            self.pieces = dict(pieces.items())

        def _try_decode_compact(self, ids):
            calls.append(tuple(ids))
            return decoders.ByteLevel().decode([self.pieces[token_id] for token_id in ids])

    monkeypatch.setattr(owned_serialized, "_native_decoder_builder", lambda: Decoder)
    config = load_model_config(path)
    normal = load_hf_tokenizer(path, model_config=config)
    processor = Phi4MMProcessor.from_pretrained(path)
    ids = [1, 5, reference.eos_token_id] * 64
    for tokenizer in (normal, processor.tokenizer):
        assert tokenizer.decode(ids) == reference.decode(ids)
    assert calls == [tuple(ids), tuple(ids)]

    explicit = load_hf_tokenizer(path, model_config=config, tokenizer_file=str(Path(path) / "tokenizer.json"))
    assert type(explicit) is TokenizersBackend
    assert explicit.decode(ids) == reference.decode(ids)
    explicit_processor = Phi4MMProcessor.from_pretrained(path, tokenizer=reference)
    assert explicit_processor.tokenizer is reference
    pipeline_processor = Phi4MMProcessor.from_pretrained(path, decoder=decoders.Fuse())
    assert type(pipeline_processor.tokenizer) is TokenizersBackend
    assert pipeline_processor.tokenizer.decode(ids) == reference.decode(ids)
    assert calls == [tuple(ids), tuple(ids)]
