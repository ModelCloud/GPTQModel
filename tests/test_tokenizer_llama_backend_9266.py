# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""SentencePiece-only Llama assets load the same backend as AutoTokenizer (#9266)."""

import json

from gptqmodel.utils.hf import load_hf_tokenizer
from gptqmodel_torch.tokenization.engines.sentencepiece_model_pb2 import (
    CONTROL,
    NORMAL,
    UNKNOWN,
    ModelProto,
)


def _sentencepiece_dir(tmp_path):
    model = ModelProto()
    for text, kind in (
        ("<unk>", UNKNOWN),
        ("<s>", CONTROL),
        ("</s>", CONTROL),
        ("▁Once", NORMAL),
        ("▁upon▁a", NORMAL),
        ("▁time", NORMAL),
    ):
        model.pieces.add(piece=text, score=-1.0, type=kind)
    (tmp_path / "tokenizer.model").write_bytes(model.SerializeToString())
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "LlamaTokenizer",
                "unk_token": "<unk>",
                "bos_token": "<s>",
                "eos_token": "</s>",
            }
        ),
        encoding="utf-8",
    )
    return tmp_path


def test_llama_sentencepiece_assets_use_the_transformer_backend(tmp_path):
    path = _sentencepiece_dir(tmp_path)
    tokenizer = load_hf_tokenizer(str(path), local_files_only=True)

    assert type(tokenizer).__name__ == "TokenizersBackend"
    # ``▁upon▁a`` is one multi-word piece; the slow class splits it apart.
    assert tokenizer.encode("Once upon a time") == [3, 4, 5]


def test_explicit_slow_request_keeps_the_declared_class(tmp_path):
    path = _sentencepiece_dir(tmp_path)
    tokenizer = load_hf_tokenizer(str(path), local_files_only=True, use_fast=False)

    assert type(tokenizer).__name__ == "LlamaTokenizer"
