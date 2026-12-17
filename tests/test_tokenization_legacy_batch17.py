# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""UDOP and VideoPrism tokenizers match the framework and load without Transformers."""

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from gptqmodel_torch.tokenization.engines.sentencepiece_model_pb2 import (
    CONTROL,
    NORMAL,
    UNKNOWN,
    ModelProto,
)


REPO = Path(__file__).resolve().parents[1]


def _write_sentencepiece(path):
    proto = ModelProto()
    proto.trainer_spec.unk_id = 2
    proto.trainer_spec.pad_id = 0
    proto.trainer_spec.eos_id = 1
    proto.trainer_spec.unk_piece = "<unk>"
    proto.trainer_spec.pad_piece = "<pad>"
    proto.trainer_spec.eos_piece = "</s>"
    proto.normalizer_spec.add_dummy_prefix = True
    proto.normalizer_spec.escape_whitespaces = True
    proto.normalizer_spec.remove_extra_whitespaces = True
    for piece, score, kind in (
        ("<pad>", 0.0, CONTROL),
        ("</s>", 0.0, CONTROL),
        ("<unk>", 0.0, UNKNOWN),
        ("▁", -1.0, NORMAL),
        ("▁hello", -2.0, NORMAL),
        ("▁world", -3.0, NORMAL),
        ("▁hel", -4.0, NORMAL),
        ("lo", -5.0, NORMAL),
    ):
        proto.pieces.add(piece=piece, score=score, type=kind)
    path.write_bytes(proto.SerializeToString())


def _write_checkpoint(path, model_type, tokenizer_class):
    path.mkdir(parents=True, exist_ok=True)
    _write_sentencepiece(path / "spiece.model")
    (path / "config.json").write_text(
        json.dumps({"model_type": model_type}), encoding="utf-8"
    )
    (path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": tokenizer_class}), encoding="utf-8"
    )
    return path


def test_legacy_batch17_class_resolution(monkeypatch):
    from gptqmodel.models.ports.native.auto import _tokenizer_by_name
    from gptqmodel_torch.tokenization import _tokenizer_classes
    from gptqmodel_torch.tokenization._tokenizer_classes import (
        package_tokenizer_class_from_name,
        tokenizer_class_from_name,
    )
    from gptqmodel_torch.tokenization.legacy import legacy_tokenizer_class

    expected = {
        "UdopTokenizer": "legacy_udop",
        "VideoPrismTokenizer": "legacy_videoprism",
    }
    for name, module in expected.items():
        tokenizer_class = legacy_tokenizer_class(name)
        assert tokenizer_class is not None
        assert tokenizer_class.__module__ == (
            f"gptqmodel_torch.tokenization.{module}"
        )
        assert package_tokenizer_class_from_name(name) is tokenizer_class
        assert _tokenizer_by_name(name) is tokenizer_class
        assert tokenizer_class_from_name(name) is tokenizer_class
        assert tokenizer_class_from_name(name + "Fast") is tokenizer_class

    monkeypatch.setattr(
        _tokenizer_classes,
        "_framework_tokenizer_class",
        lambda name: pytest.fail(f"framework lookup used for {name}"),
    )
    assert tokenizer_class_from_name("UdopTokenizer") is legacy_tokenizer_class(
        "UdopTokenizer"
    )
    assert package_tokenizer_class_from_name("UnportedTokenizer") is None
    assert _tokenizer_by_name("UnportedTokenizer") is None


def test_udop_matches_framework_and_round_trips(tmp_path):
    from transformers import UdopTokenizer as FrameworkUdopTokenizer

    from gptqmodel.utils.hf import load_hf_tokenizer
    from gptqmodel_torch.tokenization.legacy_udop import UdopTokenizer

    path = _write_checkpoint(tmp_path / "udop", "udop", "UdopTokenizer")
    tokenizer = load_hf_tokenizer(
        str(path), local_files_only=True, return_tokenicer=True
    ).tokenizer
    assert type(tokenizer) is UdopTokenizer
    framework = FrameworkUdopTokenizer.from_pretrained(str(path))

    for text in ("hello world", "hello", "unknown xyz"):
        tokens = tokenizer.tokenize(text)
        assert tokens == framework.tokenize(text)
        ids = tokenizer.convert_tokens_to_ids(tokens)
        assert ids == framework.convert_tokens_to_ids(framework.tokenize(text))
        assert tokenizer.decode(ids) == framework.decode(ids)
    assert tokenizer.tokenize("hello world", pair="hello") == framework.tokenize(
        "hello world", pair="hello"
    )

    words = ["hello", "world"]
    boxes = [[0, 0, 10, 10], [10, 10, 20, 20]]
    labels = [1, 2]
    assert tokenizer(
        words, boxes=boxes, word_labels=labels
    ) == framework(words, boxes=boxes, word_labels=labels)
    assert tokenizer(
        "hello", text_pair=["world"], boxes=[[0, 0, 10, 10]]
    ) == framework("hello", text_pair=["world"], boxes=[[0, 0, 10, 10]])
    assert tokenizer(
        [words], boxes=[boxes], word_labels=[labels]
    ) == framework([words], boxes=[boxes], word_labels=[labels])
    assert tokenizer(
        words,
        boxes=boxes,
        word_labels=labels,
        padding=True,
        return_tensors=None,
    ) == framework(
        words,
        boxes=boxes,
        word_labels=labels,
        padding=True,
        return_tensors=None,
    )

    serialized = tmp_path / "udop_saved"
    framework.save_pretrained(serialized)
    (serialized / "config.json").write_text(
        json.dumps({"model_type": "udop"}), encoding="utf-8"
    )
    reloaded = load_hf_tokenizer(
        str(serialized), local_files_only=True, return_tokenicer=True
    ).tokenizer
    assert type(reloaded) is UdopTokenizer
    assert reloaded(
        words, boxes=boxes, word_labels=labels
    ) == framework(words, boxes=boxes, word_labels=labels)


def test_videoprism_matches_framework_and_round_trips(tmp_path):
    from transformers import VideoPrismTokenizer as FrameworkVideoPrismTokenizer

    from gptqmodel.utils.hf import load_hf_tokenizer
    from gptqmodel_torch.tokenization.legacy_videoprism import VideoPrismTokenizer

    path = _write_checkpoint(
        tmp_path / "videoprism", "videoprism", "VideoPrismTokenizer"
    )
    tokenizer = load_hf_tokenizer(
        str(path), local_files_only=True, return_tokenicer=True
    ).tokenizer
    assert type(tokenizer) is VideoPrismTokenizer
    framework = FrameworkVideoPrismTokenizer.from_pretrained(str(path))

    for text in ("hello world", "hello", "unknown xyz"):
        assert tokenizer.tokenize(text) == framework.tokenize(text)
        assert tokenizer(text)["input_ids"] == framework(text)["input_ids"]
        ids = tokenizer(text)["input_ids"]
        assert tokenizer.decode(ids) == framework.decode(ids)
    assert tokenizer("hello", "world")["input_ids"] == framework("hello", "world")[
        "input_ids"
    ]
    assert tokenizer.get_vocab() == framework.get_vocab()

    serialized = tmp_path / "videoprism_saved"
    framework.save_pretrained(serialized)
    (serialized / "config.json").write_text(
        json.dumps({"model_type": "videoprism"}), encoding="utf-8"
    )
    reloaded = load_hf_tokenizer(
        str(serialized), local_files_only=True, return_tokenicer=True
    ).tokenizer
    assert type(reloaded) is VideoPrismTokenizer
    assert reloaded("hello world")["input_ids"] == framework("hello world")[
        "input_ids"
    ]


def test_legacy_batch17_loads_without_transformers(tmp_path):
    udop = _write_checkpoint(tmp_path / "udop", "udop", "UdopTokenizer")
    videoprism = _write_checkpoint(
        tmp_path / "videoprism", "videoprism", "VideoPrismTokenizer"
    )
    program = textwrap.dedent(
        """
        import importlib.abc
        import sys
        from types import SimpleNamespace

        class BlockTransformers(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "transformers" or fullname.startswith("transformers."):
                    raise ImportError(f"blocked {fullname}")
                return None

        sys.meta_path.insert(0, BlockTransformers())

        from gptqmodel.models.ports.native.auto import _tokenizer_by_name
        from gptqmodel_torch.tokenization import legacy
        from gptqmodel_torch.tokenization._framework import AutoTokenizer
        from gptqmodel_torch.tokenization._tokenizer_classes import (
            package_tokenizer_class_from_name,
            tokenizer_class_from_name,
        )
        from gptqmodel_torch.tokenization.legacy_udop import UdopTokenizer
        from gptqmodel_torch.tokenization.legacy_videoprism import VideoPrismTokenizer

        assert _tokenizer_by_name("UdopTokenizer") is UdopTokenizer
        assert _tokenizer_by_name("VideoPrismTokenizer") is VideoPrismTokenizer
        assert package_tokenizer_class_from_name("UdopTokenizer") is UdopTokenizer
        assert (
            package_tokenizer_class_from_name("VideoPrismTokenizer")
            is VideoPrismTokenizer
        )
        assert tokenizer_class_from_name("UdopTokenizerFast") is UdopTokenizer

        udop = legacy.load_legacy_tokenizer(
            sys.argv[1], model_config=SimpleNamespace(model_type="udop")
        )
        assert type(udop) is UdopTokenizer
        assert udop.tokenize("hello world") == ["▁hello", "▁world"]
        assert udop(
            ["hello", "world"],
            boxes=[[0, 0, 1, 1], [1, 1, 2, 2]],
        )["input_ids"] == [4, 5, 1]
        assert type(AutoTokenizer.from_pretrained(sys.argv[1])) is UdopTokenizer

        videoprism = legacy.load_legacy_tokenizer(
            sys.argv[2], model_config=SimpleNamespace(model_type="videoprism")
        )
        assert type(videoprism) is VideoPrismTokenizer
        assert videoprism.tokenize("hello world") == ["▁hello", "▁world"]
        assert videoprism("hello world")["input_ids"] == [4, 5]
        assert (
            type(AutoTokenizer.from_pretrained(sys.argv[2])) is VideoPrismTokenizer
        )

        assert not any(
            name == "transformers" or name.startswith("transformers.")
            for name in sys.modules
        )
        print("WITHOUT_TRANSFORMERS_BATCH17_OK")
        """
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(REPO), env.get("PYTHONPATH")])
    )
    result = subprocess.run(
        [sys.executable, "-c", program, str(udop), str(videoprism)],
        cwd=str(REPO),
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0 and "WITHOUT_TRANSFORMERS_BATCH17_OK" in result.stdout, (
        f"exit={result.returncode}\nstdout:\n{result.stdout[-4000:]}\n"
        f"stderr:\n{result.stderr[-4000:]}"
    )
