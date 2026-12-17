# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned Perceiver, RAG and SeamlessM4T tokenizers match the framework."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from gptqmodel_torch.tokenization import legacy
from gptqmodel_torch.tokenization.bpe import bytes_to_unicode
from gptqmodel_torch.tokenization.engines.sentencepiece_model_pb2 import (
    CONTROL,
    NORMAL,
    UNKNOWN,
    USER_DEFINED,
    ModelProto,
)


_CLASSES = (
    ("PerceiverTokenizer", "legacy_perceiver"),
    ("RagTokenizer", "legacy_rag"),
    ("SeamlessM4TTokenizer", "legacy_seamless"),
)

_PROVIDERS = (
    ("perceiver", "PerceiverTokenizer", "legacy_perceiver", None),
    ("rag", "RagTokenizer", "legacy_rag", None),
    (
        "seamless_m4t",
        "SeamlessM4TTokenizer",
        "legacy_seamless",
        "sentencepiece.bpe.model",
    ),
    (
        "seamless_m4t_v2",
        "SeamlessM4TTokenizer",
        "legacy_seamless",
        "sentencepiece.bpe.model",
    ),
)

_SPM_PIECES = (
    ("<pad>", 0.0, CONTROL),
    ("<unk>", 0.0, UNKNOWN),
    ("<s>", 0.0, CONTROL),
    ("</s>", 0.0, CONTROL),
    ("__eng__", 0.0, USER_DEFINED),
    ("__fra__", 0.0, USER_DEFINED),
    ("▁hello", -1.0, NORMAL),
    ("▁world", -2.0, NORMAL),
    ("▁he", -3.0, NORMAL),
    ("llo", -4.0, NORMAL),
    ("▁wor", -5.0, NORMAL),
    ("ld", -6.0, NORMAL),
    ("▁", -7.0, NORMAL),
    ("h", -8.0, NORMAL),
    (".", -9.0, NORMAL),
)

_BERT_VOCAB = (
    "[PAD]",
    "[UNK]",
    "[CLS]",
    "[SEP]",
    "[MASK]",
    "hello",
    "world",
    "##s",
    "!",
    ".",
)


def _write_perceiver_checkpoint(path: Path) -> Path:
    path.mkdir(parents=True)
    (path / "config.json").write_text(
        json.dumps({"model_type": "perceiver"}), encoding="utf-8"
    )
    (path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "PerceiverTokenizer"}), encoding="utf-8"
    )
    return path


def _write_sentencepiece(path: Path) -> None:
    proto = ModelProto()
    proto.trainer_spec.model_type = 2
    proto.trainer_spec.pad_id = 0
    proto.trainer_spec.unk_id = 1
    proto.trainer_spec.bos_id = 2
    proto.trainer_spec.eos_id = 3
    proto.trainer_spec.unk_piece = "<unk>"
    proto.trainer_spec.bos_piece = "<s>"
    proto.trainer_spec.eos_piece = "</s>"
    proto.trainer_spec.pad_piece = "<pad>"
    proto.normalizer_spec.add_dummy_prefix = True
    proto.normalizer_spec.escape_whitespaces = True
    proto.normalizer_spec.remove_extra_whitespaces = True
    for piece, score, kind in _SPM_PIECES:
        proto.pieces.add(piece=piece, score=score, type=kind)
    path.write_bytes(proto.SerializeToString())


def _write_seamless_checkpoint(
    path: Path, *, model_type: str = "seamless_m4t"
) -> Path:
    path.mkdir(parents=True)
    _write_sentencepiece(path / "sentencepiece.bpe.model")
    (path / "config.json").write_text(
        json.dumps({"model_type": model_type}), encoding="utf-8"
    )
    (path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "SeamlessM4TTokenizer"}), encoding="utf-8"
    )
    return path


def _write_bert_tokenizer(path: Path) -> None:
    path.mkdir(parents=True)
    (path / "vocab.txt").write_text(
        "\n".join(_BERT_VOCAB) + "\n", encoding="utf-8"
    )
    (path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "bert",
                "hidden_size": 32,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "intermediate_size": 64,
                "vocab_size": len(_BERT_VOCAB),
            }
        ),
        encoding="utf-8",
    )
    (path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "BertTokenizer"}), encoding="utf-8"
    )


def _gpt2_vocab_and_merges():
    byte_encoder = bytes_to_unicode()
    vocab = {char: index for index, char in enumerate(byte_encoder.values())}
    merges = []
    for first, second in (
        ("h", "e"),
        ("he", "l"),
        ("hel", "l"),
        ("hell", "o"),
        ("Ġ", "w"),
        ("Ġw", "o"),
        ("Ġwo", "r"),
        ("Ġwor", "l"),
        ("Ġworl", "d"),
    ):
        merged = first + second
        if merged not in vocab:
            vocab[merged] = len(vocab)
        merges.append(f"{first} {second}")
    vocab["<|endoftext|>"] = len(vocab)
    return vocab, merges


def _write_gpt2_tokenizer(path: Path) -> None:
    path.mkdir(parents=True)
    vocab, merges = _gpt2_vocab_and_merges()
    (path / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (path / "merges.txt").write_text(
        "#version: 0.2\n" + "\n".join(merges) + "\n", encoding="utf-8"
    )
    (path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "gpt2",
                "n_embd": 32,
                "n_layer": 1,
                "n_head": 2,
                "vocab_size": len(vocab),
            }
        ),
        encoding="utf-8",
    )
    (path / "tokenizer_config.json").write_text(
        '{"tokenizer_class": "GPT2Tokenizer"}', encoding="utf-8"
    )


def _write_rag_checkpoint(path: Path) -> Path:
    path.mkdir(parents=True)
    (path / "config.json").write_text(
        (
            "{"
            '"model_type": "rag", '
            '"question_encoder": {'
            '"model_type": "bert", "hidden_size": 32, "num_hidden_layers": 1, '
            '"num_attention_heads": 2, "intermediate_size": 64, "vocab_size": 10'
            "}, "
            '"generator": {'
            '"model_type": "gpt2", "n_embd": 32, "n_layer": 1, "n_head": 2, '
            '"vocab_size": 266'
            "}"
            "}"
        ),
        encoding="utf-8",
    )
    (path / "tokenizer_config.json").write_text(
        '{"tokenizer_class": "RagTokenizer"}', encoding="utf-8"
    )
    _write_bert_tokenizer(path / "question_encoder_tokenizer")
    _write_gpt2_tokenizer(path / "generator_tokenizer")
    return path


@pytest.mark.parametrize(("class_name", "module_name"), _CLASSES)
def test_batch15_class_resolution_prefers_package(class_name, module_name):
    from gptqmodel.models.ports.native.auto import _tokenizer_by_name
    from gptqmodel_torch.tokenization._tokenizer_classes import (
        package_tokenizer_class_from_name,
        tokenizer_class_from_name,
    )

    expected = legacy.legacy_tokenizer_class(class_name)
    assert expected is not None
    assert expected.__module__ == f"gptqmodel_torch.tokenization.{module_name}"
    assert package_tokenizer_class_from_name(class_name) is expected
    assert _tokenizer_by_name(class_name) is expected
    assert tokenizer_class_from_name(class_name) is expected

    fast_name = class_name + "Fast"
    assert package_tokenizer_class_from_name(fast_name) is expected
    assert _tokenizer_by_name(fast_name) is expected
    assert tokenizer_class_from_name(fast_name) is expected


@pytest.mark.parametrize(
    ("model_type", "class_name", "module_name", "asset"), _PROVIDERS
)
def test_batch15_provider_registry(model_type, class_name, module_name, asset):
    assert legacy._PROVIDERS[model_type] == (module_name, class_name, asset)
    assert legacy._BY_CLASS[class_name] == (module_name, class_name, asset)
    assert module_name in legacy._SERIALIZED_TOKENIZER_MODULES


@pytest.mark.parametrize(
    ("builder", "model_type", "class_name"),
    (
        (_write_perceiver_checkpoint, "perceiver", "PerceiverTokenizer"),
        (_write_seamless_checkpoint, "seamless_m4t", "SeamlessM4TTokenizer"),
        (_write_rag_checkpoint, "rag", "RagTokenizer"),
    ),
)
def test_batch15_loads_by_model_type_without_tokenizer_config(
    tmp_path, builder, model_type, class_name
):
    path = builder(tmp_path / model_type)
    (path / "tokenizer_config.json").unlink()
    tokenizer = legacy.load_legacy_tokenizer(str(path))
    assert type(tokenizer).__name__ == class_name


def test_perceiver_matches_framework(tmp_path):
    import transformers

    path = _write_perceiver_checkpoint(tmp_path / "perceiver")
    package = legacy.load_legacy_tokenizer(str(path))
    framework = transformers.PerceiverTokenizer.from_pretrained(str(path))

    assert type(package).__module__ == "gptqmodel_torch.tokenization.legacy_perceiver"
    assert package.get_vocab() == framework.get_vocab()
    assert package.vocab_size == framework.vocab_size == 256
    for text in ("Hello", "Hi", "日本語", "é"):
        assert package.tokenize(text) == framework.tokenize(text)
        assert package(text) == framework(text)
        assert package.decode(package(text)["input_ids"]) == framework.decode(
            framework(text)["input_ids"]
        )
    assert package("Hello", "world") == framework("Hello", "world")
    assert package.get_special_tokens_mask([1, 2]) == framework.get_special_tokens_mask(
        [1, 2]
    )
    assert package.get_special_tokens_mask(
        [1], [2]
    ) == framework.get_special_tokens_mask([1], [2])
    assert package.build_inputs_with_special_tokens(
        [1, 2]
    ) == framework.build_inputs_with_special_tokens([1, 2])
    assert package.save_vocabulary(str(tmp_path)) == ()

    saved = tmp_path / "saved_perceiver"
    saved.mkdir()
    package.save_pretrained(str(saved))
    reloaded = legacy.load_legacy_tokenizer(str(saved))
    assert type(reloaded) is type(package)
    assert reloaded("Hi") == package("Hi")


def test_perceiver_loads_through_package_loaders(tmp_path):
    from gptqmodel.utils.hf import load_hf_tokenizer
    from gptqmodel_torch.tokenization import _framework

    path = _write_perceiver_checkpoint(tmp_path / "perceiver")
    tokenizer = load_hf_tokenizer(
        str(path), local_files_only=True, return_tokenicer=True
    ).tokenizer
    assert type(tokenizer).__module__ == (
        "gptqmodel_torch.tokenization.legacy_perceiver"
    )
    assert tokenizer("Hi")["input_ids"] == [4, 78, 111, 5]

    auto = _framework.AutoTokenizer.from_pretrained(str(path))
    assert type(auto).__module__ == "gptqmodel_torch.tokenization.legacy_perceiver"
    assert auto("Hi") == tokenizer("Hi")


@pytest.mark.parametrize("model_type", ("seamless_m4t", "seamless_m4t_v2"))
def test_seamless_matches_framework(tmp_path, model_type):
    import transformers

    path = _write_seamless_checkpoint(tmp_path / model_type, model_type=model_type)
    package = legacy.load_legacy_tokenizer(str(path))
    framework = transformers.SeamlessM4TTokenizer.from_pretrained(str(path))

    assert type(package).__module__ == "gptqmodel_torch.tokenization.legacy_seamless"
    assert package.get_vocab() == framework.get_vocab()
    assert package.src_lang == framework.src_lang == "__eng__"
    assert package.tgt_lang == framework.tgt_lang == "__fra__"
    assert package.prefix_tokens == framework.prefix_tokens
    assert package.suffix_tokens == framework.suffix_tokens

    for text in ("hello world", "hello world.", " hello  world "):
        assert package.tokenize(text) == framework.tokenize(text)
        assert package(text) == framework(text)
        ids = package(text)["input_ids"]
        assert package.decode(ids) == framework.decode(ids)

    assert package("hello", src_lang="fra") == framework("hello", src_lang="fra")
    assert package(text_target="hello", tgt_lang="fra") == framework(
        text_target="hello", tgt_lang="fra"
    )
    batch_kwargs = {"max_length": 16}
    assert dict(
        package.prepare_seq2seq_batch(
            ["hello"], tgt_texts=["hello"], **batch_kwargs
        )
    ) == dict(
        framework.prepare_seq2seq_batch(
            ["hello"], tgt_texts=["hello"], **batch_kwargs
        )
    )
    assert package._build_translation_inputs(
        "hello", None, "eng", "fra"
    ) == framework._build_translation_inputs("hello", None, "eng", "fra")
    with pytest.raises(ValueError, match="src_lang"):
        package._build_translation_inputs("hello", None, None, "fra")

    saved = tmp_path / f"saved_{model_type}"
    saved.mkdir()
    package.save_pretrained(str(saved))
    assert (saved / "tokenizer.json").exists()
    reloaded = legacy.load_legacy_tokenizer(str(saved))
    framework_reloaded = transformers.SeamlessM4TTokenizer.from_pretrained(str(saved))
    assert type(reloaded).__module__ == (
        "gptqmodel_torch.tokenization.legacy_seamless"
    )
    assert reloaded("hello world") == framework_reloaded("hello world")
    assert reloaded.prefix_tokens == framework_reloaded.prefix_tokens

    auto = __import__(
        "gptqmodel_torch.tokenization._framework", fromlist=["AutoTokenizer"]
    ).AutoTokenizer.from_pretrained(str(path))
    assert type(auto).__module__ == (
        "gptqmodel_torch.tokenization.legacy_seamless"
    )


def test_rag_matches_framework(tmp_path):
    import transformers

    path = _write_rag_checkpoint(tmp_path / "rag")
    package = legacy.load_legacy_tokenizer(str(path))
    framework = transformers.RagTokenizer.from_pretrained(str(path))

    assert type(package).__module__ == "gptqmodel_torch.tokenization.legacy_rag"
    assert package("hello world") == framework("hello world")
    package._switch_to_target_mode()
    framework._switch_to_target_mode()
    assert package("hello world") == framework("hello world")
    ids = package("hello world")["input_ids"]
    assert package.decode(ids) == framework.decode(ids)
    assert package.batch_decode([ids]) == framework.batch_decode([ids])
    package._switch_to_input_mode()
    framework._switch_to_input_mode()
    assert package("hello world") == framework("hello world")

    saved = tmp_path / "saved_rag"
    saved.mkdir()
    package.save_pretrained(str(saved))
    shutil.copy2(path / "config.json", saved / "config.json")
    reloaded = legacy.load_legacy_tokenizer(str(saved))
    framework_reloaded = transformers.RagTokenizer.from_pretrained(str(saved))
    assert type(reloaded).__module__ == "gptqmodel_torch.tokenization.legacy_rag"
    assert reloaded("hello world") == framework_reloaded("hello world")


def test_rag_loads_through_package_loaders(tmp_path):
    from gptqmodel.utils.hf import load_hf_tokenizer
    from gptqmodel_torch.tokenization import _framework
    from gptqmodel_torch.tokenization.util import _namespace_config_from_dict

    path = _write_rag_checkpoint(tmp_path / "rag")
    framework = __import__("transformers").RagTokenizer.from_pretrained(str(path))

    tokenizer = load_hf_tokenizer(
        str(path), local_files_only=True, return_tokenicer=True
    ).tokenizer
    assert type(tokenizer).__module__ == "gptqmodel_torch.tokenization.legacy_rag"
    assert tokenizer("hello world") == framework("hello world")

    auto = _framework.AutoTokenizer.from_pretrained(str(path))
    assert type(auto).__module__ == "gptqmodel_torch.tokenization.legacy_rag"
    assert auto("hello world") == framework("hello world")

    config = _namespace_config_from_dict(
        json.loads((path / "config.json").read_text(encoding="utf-8")), str(path)
    )
    explicit = type(tokenizer).from_pretrained(str(path), config=config)
    assert explicit("hello world") == framework("hello world")


def test_batch15_loads_without_transformers(tmp_path):
    perceiver = _write_perceiver_checkpoint(tmp_path / "perceiver")
    seamless = _write_seamless_checkpoint(tmp_path / "seamless")
    rag = _write_rag_checkpoint(tmp_path / "rag")
    script = """
import importlib.abc
import sys

class BlockTransformers(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "transformers" or fullname.startswith("transformers."):
            raise ImportError(f"blocked {fullname}")
        return None

sys.meta_path.insert(0, BlockTransformers())

from gptqmodel.models.ports.native.auto import _tokenizer_by_name
from gptqmodel.utils.hf import load_hf_tokenizer
from gptqmodel_torch.tokenization import _tokenizer_classes
from gptqmodel_torch.tokenization.legacy import load_legacy_tokenizer

expected = {
    "PerceiverTokenizer": "legacy_perceiver",
    "RagTokenizer": "legacy_rag",
    "SeamlessM4TTokenizer": "legacy_seamless",
}
for name, module in expected.items():
    resolved = _tokenizer_classes.tokenizer_class_from_name(name)
    assert resolved is not None
    assert resolved.__module__ == f"gptqmodel_torch.tokenization.{module}"
    assert _tokenizer_classes.tokenizer_class_from_name(name + "Fast") is resolved
    assert _tokenizer_by_name(name) is resolved

perceiver, seamless, rag = sys.argv[1:4]
perceiver_tokenizer = load_hf_tokenizer(
    perceiver, local_files_only=True, return_tokenicer=True
).tokenizer
assert type(perceiver_tokenizer).__name__ == "PerceiverTokenizer"
assert perceiver_tokenizer("Hi")["input_ids"] == [4, 78, 111, 5]

seamless_tokenizer = load_hf_tokenizer(
    seamless, local_files_only=True, return_tokenicer=True
).tokenizer
assert type(seamless_tokenizer).__name__ == "SeamlessM4TTokenizer"
assert seamless_tokenizer("hello world")["input_ids"] == [5, 13, 14, 2, 13, 2, 4]

rag_tokenizer = load_hf_tokenizer(
    rag, local_files_only=True, return_tokenicer=True
).tokenizer
assert type(rag_tokenizer).__name__ == "RagTokenizer"
assert rag_tokenizer("hello world")["input_ids"] == [2, 5, 6, 3]
rag_tokenizer._switch_to_target_mode()
assert rag_tokenizer("hello world")["input_ids"] == [259, 264]

assert type(load_legacy_tokenizer(perceiver)).__name__ == "PerceiverTokenizer"
assert "transformers" not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(perceiver), str(seamless), str(rag)],
        cwd=Path(__file__).parents[1],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
