# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import subprocess
import sys
from pathlib import Path

import pytest

from gptqmodel_torch.tokenization import sentencepiece
from gptqmodel_torch.tokenization.engines.sentencepiece_model_pb2 import (
    CONTROL,
    NORMAL,
    UNKNOWN,
    ModelProto,
)


_VOCAB = {"a": 0, "b": 1, "c": 2, "ab": 3, "bc": 4, "abc": 5}


@pytest.mark.parametrize(("scores", "skip_tokens", "expected"), [
    (
        {"ab": 0.1, "bc": 0.2, "abc": 0.3},
        None,
        [("ab", "c"), ("a", "bc"), ("b", "c"), ("a", "b")],
    ),
    (None, None, [("a", "b"), ("b", "c"), ("a", "bc"), ("ab", "c")]),
    (None, {"b"}, [("a", "bc"), ("ab", "c")]),
])
def test_generate_merges_preserves_rank_order(scores, skip_tokens, expected):
    scores = None if scores is None else scores.items()
    assert sentencepiece._generate_merges(_VOCAB, scores, skip_tokens) == expected


def _write_historical_model(path):
    model = ModelProto()
    model.trainer_spec.model_type = 2
    model.normalizer_spec.name = "identity"
    model.normalizer_spec.remove_extra_whitespaces = False
    model.normalizer_spec.escape_whitespaces = True
    model.pieces.add(piece="<unk>", score=0, type=UNKNOWN)
    model.pieces.add(piece="<s>", score=0, type=CONTROL)
    model.pieces.add(piece="</s>", score=0, type=CONTROL)
    for index, piece in enumerate(("▁", "a", "b", "c", "ab", "bc", "abc")):
        model.pieces.add(piece=piece, score=index / 10, type=NORMAL)
    path.write_bytes(model.SerializeToString())


def test_historical_sentencepiece_conversion_uses_owned_merges(tmp_path):
    model_path = tmp_path / "tokenizer.model"
    _write_historical_model(model_path)
    script = """
import importlib.abc
import json
import sys

class BlockTransformers(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "transformers" or fullname.startswith("transformers."):
            raise AssertionError(f"Transformers import attempted: {fullname}")
        return None

sys.meta_path.insert(0, BlockTransformers())
from tokenizers import Tokenizer
from tokenizers.models import BPE

from gptqmodel_torch.tokenization.equivalence import register_transformers_equivalent
from gptqmodel_torch.tokenization.sentencepiece import normalize_sentencepiece

vocab = {"<unk>": 0, "<s>": 1, "</s>": 2, "▁": 3, "a": 4, "b": 5, "c": 6, "ab": 7, "bc": 8, "abc": 9}

class HistoricalLlamaTokenizer:
    def __init__(self, vocab_file):
        self.vocab_file = vocab_file
        self.backend_tokenizer = Tokenizer(BPE(vocab, merges=[], unk_token="<unk>"))

register_transformers_equivalent(HistoricalLlamaTokenizer, "LlamaTokenizer")
tokenizer = HistoricalLlamaTokenizer(sys.argv[1])
normalize_sentencepiece(
    tokenizer,
    None,
    historical_conversion=True,
    prefer_serialized_tokenizer=False,
)
graph = json.loads(tokenizer.backend_tokenizer.to_str())
assert graph["model"]["merges"]
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(model_path)],
        cwd=Path(__file__).parents[1],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
