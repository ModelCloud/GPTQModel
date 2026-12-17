# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""FNet tokenizer resolution, framework parity, and no-Transformers loading."""

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

from gptqmodel_torch.tokenization import _tokenizer_classes, legacy
from gptqmodel_torch.tokenization._tokenizer_classes import (
    package_tokenizer_class_from_name,
    tokenizer_class_from_name,
)
from gptqmodel_torch.tokenization.engines.sentencepiece_model_pb2 import (
    CONTROL,
    NORMAL,
    UNKNOWN,
    ModelProto,
    SentencePiece,
)
from gptqmodel_torch.tokenization.legacy import legacy_tokenizer_class


REPO = Path(__file__).resolve().parents[1]

_FNET_PIECES = (
    ("<pad>", 0.0, CONTROL),
    ("<unk>", 0.0, UNKNOWN),
    ("[CLS]", 0.0, CONTROL),
    ("[SEP]", 0.0, CONTROL),
    ("[MASK]", 0.0, NORMAL),
    ("▁hello", -1.0, NORMAL),
    ("▁world", -2.0, NORMAL),
    ("▁!", -3.0, NORMAL),
    ("▁h", -4.0, NORMAL),
)


def _write_fnet_checkpoint(path):
    path.mkdir(parents=True, exist_ok=True)
    proto = ModelProto()
    proto.trainer_spec.model_type = 1
    proto.normalizer_spec.add_dummy_prefix = True
    proto.normalizer_spec.escape_whitespaces = True
    proto.normalizer_spec.remove_extra_whitespaces = True
    for piece, score, kind in _FNET_PIECES:
        entry = SentencePiece()
        entry.piece = piece
        entry.score = score
        entry.type = kind
        proto.pieces.append(entry)
    proto.trainer_spec.unk_id = next(
        index for index, (piece, _, _) in enumerate(_FNET_PIECES) if piece == "<unk>"
    )
    (path / "spiece.model").write_bytes(proto.SerializeToString())
    (path / "config.json").write_text(
        json.dumps({"model_type": "fnet"}), encoding="utf-8"
    )
    (path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "FNetTokenizer"}), encoding="utf-8"
    )
    return path


def test_fnet_tokenizer_class_resolution_prefers_package(monkeypatch):
    from gptqmodel.models.ports.native.auto import _tokenizer_by_name
    from gptqmodel_torch.tokenization.legacy_fnet import FNetTokenizer

    expected = legacy_tokenizer_class("FNetTokenizer")
    assert expected is FNetTokenizer
    assert expected.__module__ == "gptqmodel_torch.tokenization.legacy_fnet"
    assert package_tokenizer_class_from_name("FNetTokenizer") is expected
    assert package_tokenizer_class_from_name("FNetTokenizerFast") is expected
    assert _tokenizer_by_name("FNetTokenizer") is expected
    assert _tokenizer_by_name("FNetTokenizerFast") is expected

    def fail(_name):
        raise AssertionError("framework lookup used for package-owned FNetTokenizer")

    monkeypatch.setattr(_tokenizer_classes, "_framework_tokenizer_class", fail)
    assert tokenizer_class_from_name("FNetTokenizer") is expected


def test_fnet_provider_registry():
    entry = ("legacy_fnet", "FNetTokenizer", "spiece.model")
    assert legacy._PROVIDERS["fnet"] == entry
    assert legacy._BY_CLASS["FNetTokenizer"] == entry
    assert "legacy_fnet" in legacy._SERIALIZED_TOKENIZER_MODULES


def test_fnet_matches_framework_and_round_trips(tmp_path):
    import transformers

    from gptqmodel_torch.tokenization.legacy_albert import AlbertTokenizer
    from gptqmodel_torch.tokenization.legacy_fnet import FNetTokenizer

    path = _write_fnet_checkpoint(tmp_path / "fnet")
    framework = transformers.FNetTokenizer.from_pretrained(str(path))
    package = legacy.load_legacy_tokenizer(str(path))

    assert type(package) is FNetTokenizer
    assert isinstance(package, AlbertTokenizer)
    assert package.model_input_names == framework.model_input_names == [
        "input_ids",
        "token_type_ids",
    ]
    for text in ("hello world", "HELLO WORLD", "hello!", ""):
        assert package.tokenize(text) == framework.tokenize(text)
        assert package.encode(text) == framework.encode(text)
        assert package.decode(package.encode(text)) == framework.decode(
            framework.encode(text)
        )
        assert package(text)["input_ids"] == framework(text)["input_ids"]
        assert package(text).keys() == framework(text).keys()
        assert package(text, text_pair="hello")["input_ids"] == framework(
            text, text_pair="hello"
        )["input_ids"]
    assert package.get_vocab() == framework.get_vocab()
    assert package.all_special_tokens == framework.all_special_tokens

    (path / "tokenizer_config.json").unlink()
    assert type(legacy.load_legacy_tokenizer(str(path))) is FNetTokenizer

    saved = tmp_path / "fnet_saved"
    framework.save_pretrained(str(saved))
    assert (saved / "tokenizer.json").exists()
    serialized = legacy.load_legacy_tokenizer(str(saved))
    assert type(serialized) is FNetTokenizer
    serialized_framework = transformers.FNetTokenizer.from_pretrained(str(saved))
    for text in ("hello world", "HELLO WORLD", "hello!"):
        assert serialized.tokenize(text) == serialized_framework.tokenize(text)
        assert serialized.encode(text) == serialized_framework.encode(text)


def test_fnet_loads_without_transformers(tmp_path):
    path = _write_fnet_checkpoint(tmp_path / "fnet")
    program = textwrap.dedent(
        """
        import importlib.abc
        import sys

        class BlockTransformers(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "transformers" or fullname.startswith("transformers."):
                    raise ImportError(f"blocked {fullname}")
                return None

        sys.meta_path.insert(0, BlockTransformers())

        from gptqmodel.models.ports.native.auto import NativeTokenizer, _tokenizer_by_name
        from gptqmodel.utils.hf import load_hf_tokenizer
        from gptqmodel_torch.tokenization._tokenizer_classes import (
            package_tokenizer_class_from_name,
            tokenizer_class_from_name,
        )
        from gptqmodel_torch.tokenization.legacy import legacy_tokenizer_class

        cls = legacy_tokenizer_class("FNetTokenizer")
        assert cls is not None
        assert cls.__module__ == "gptqmodel_torch.tokenization.legacy_fnet"
        assert package_tokenizer_class_from_name("FNetTokenizer") is cls
        assert tokenizer_class_from_name("FNetTokenizer") is cls
        assert _tokenizer_by_name("FNetTokenizer") is cls
        assert package_tokenizer_class_from_name("UnportedTokenizer") is None

        path = sys.argv[1]
        for tokenizer in (
            NativeTokenizer.from_pretrained(path),
            load_hf_tokenizer(path, local_files_only=True),
        ):
            assert type(tokenizer) is cls
            assert tokenizer.encode("hello world") == [5, 6]

        assert not any(
            name == "transformers" or name.startswith("transformers.")
            for name in sys.modules
        )
        print("FNET_WITHOUT_TRANSFORMERS_OK")
        """
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(REPO), env.get("PYTHONPATH")])
    )
    result = subprocess.run(
        [sys.executable, "-c", program, str(path)],
        cwd=str(REPO),
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0 and "FNET_WITHOUT_TRANSFORMERS_OK" in result.stdout, (
        f"exit={result.returncode}\nstdout:\n{result.stdout[-4000:]}\nstderr:\n{result.stderr[-4000:]}"
    )
