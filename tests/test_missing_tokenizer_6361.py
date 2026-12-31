# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""#6361: a checkpoint without tokenizer files must not load an empty tokenizer.

Transformers 5 no longer raises for a directory that has ``config.json`` but no
``tokenizer.json``/``tokenizer_config.json``/``vocab.json``. It builds a
one-token tokenizer that encodes every string to ``[]``. GPT-QModel used to
accept it, so ``quantize()`` blamed the calibration data, ``generate()`` failed
with a reshape error, and the empty tokenizer's ``pad_token_id=0`` (token
``"!"`` in the real Qwen2.5 vocabulary) was written into the model config.

These tests are CPU-only and use a local checkpoint for the real tokenizer.
"""

from __future__ import annotations

import copy
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest


# Keep the tiny model on CPU even on accelerator hosts.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    AutoConfig,
    AutoTokenizer,
    LlamaConfig,
    PreTrainedTokenizerFast,
    Qwen2Config,
    Qwen2ForCausalLM,
)

from gptqmodel import BACKEND, CalibrationConfig, GPTQModel, PlacementConfig, QuantizeConfig
from gptqmodel.utils.loading import load_tokenizer


REAL_CHECKPOINT = Path("/monster/data/model/Qwen2.5-0.5B-Instruct")
TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
)
PROBE_TEXT = "The capital of France is Paris."
CALIBRATION_TEXTS = [
    "The capital of France is Paris. It is a large city with many museums and parks.",
    "The quick brown fox jumps over the lazy dog near the river bank in the morning.",
]


def _tiny_qwen2_config(*, pad_token_id):
    return Qwen2Config(
        vocab_size=151936,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=64,
        bos_token_id=151643,
        eos_token_id=151645,
        pad_token_id=pad_token_id,
        # Untied weights save in well under a second; the tied safetensors path
        # spends several seconds de-duplicating identical tensors.
        tie_word_embeddings=False,
    )


def _write_tiny_checkpoint(path: Path, *, pad_token_id, tokenizer_files) -> Path:
    path.mkdir(parents=True)
    Qwen2ForCausalLM(_tiny_qwen2_config(pad_token_id=pad_token_id)).save_pretrained(path)
    for name, source in tokenizer_files.items():
        shutil.copyfile(source, path / name)
    return path


def _quantize_config():
    return QuantizeConfig(bits=4, group_size=16, desc_act=False, placement=PlacementConfig(device="cpu"))


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory):
    root = tmp_path_factory.mktemp("issue6361")

    # No tokenizer files and no weights: the loader must reject it at the
    # tokenizer step, before any model construction.
    notok = root / "notok"
    notok.mkdir()
    _tiny_qwen2_config(pad_token_id=None).save_pretrained(notok)

    if not REAL_CHECKPOINT.is_dir():
        return SimpleNamespace(
            notok=notok,
            reference=None,
            mutated=None,
            tokenizer=None,
            expected_pad_id=None,
            expected_pad_token=None,
        )

    tokenizer_files = {
        name: REAL_CHECKPOINT / name
        for name in TOKENIZER_FILES
        if (REAL_CHECKPOINT / name).is_file()
    }
    assert "tokenizer.json" in tokenizer_files, tokenizer_files

    reference = _write_tiny_checkpoint(
        root / "reference", pad_token_id=None, tokenizer_files=tokenizer_files
    )
    # The checkpoint an older GPT-QModel save produced from the empty
    # tokenizer: pad id 0 in both config files, and no tokenizer files.
    mutated = _write_tiny_checkpoint(root / "mutated", pad_token_id=0, tokenizer_files={})

    real_tokenizer = AutoTokenizer.from_pretrained(REAL_CHECKPOINT)
    return SimpleNamespace(
        notok=notok,
        reference=reference,
        mutated=mutated,
        tokenizer=real_tokenizer,
        expected_pad_id=real_tokenizer.pad_token_id,
        expected_pad_token=real_tokenizer.pad_token,
    )


def _require_real_tokenizer(checkpoints):
    if checkpoints.reference is None:
        pytest.skip(f"{REAL_CHECKPOINT} is required for the real-tokenizer cases")


def test_missing_tokenizer_files_raise_actionable_error(checkpoints):
    with pytest.raises(ValueError) as excinfo:
        GPTQModel.load(
            str(checkpoints.notok),
            quantization=_quantize_config(),
            backend=BACKEND.TORCH,
        )

    message = str(excinfo.value)
    assert str(checkpoints.notok) in message
    for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json"):
        assert name in message
    assert "GPTQModel.load(..., tokenizer=" in message
    assert "quantize(..., tokenizer=" in message
    # The real Qwen2.5 vocabulary is much larger than the one-token tokenizer.
    assert "1 token(s)" in message
    assert "vocab_size=151936" in message


def test_failed_load_does_not_mutate_pad_ids(checkpoints, monkeypatch):
    config = AutoConfig.from_pretrained(checkpoints.notok)
    assert config.pad_token_id is None

    with pytest.raises(ValueError, match="Tokenizer files are missing"):
        load_tokenizer(str(checkpoints.notok), model_config=config)
    # Tokenicer aligns the config pad token while loading; the failure must
    # restore the original value instead of leaving 0 behind.
    assert config.pad_token_id is None

    # An explicitly supplied empty tokenizer is rejected the same way, and it
    # must not rewrite the config either.
    empty_tokenizer = AutoTokenizer.from_pretrained(checkpoints.notok)
    assert len(empty_tokenizer) == 1
    explicit_config = AutoConfig.from_pretrained(checkpoints.notok)
    with pytest.raises(ValueError, match="unusable"):
        load_tokenizer(empty_tokenizer, model_config=explicit_config)
    assert explicit_config.pad_token_id is None

    # A full load must fail at the tokenizer step, before the model (and its
    # generation config) is built.
    from gptqmodel.models import loader as loader_module

    def _no_model(*_args, **_kwargs):
        raise AssertionError("model was constructed despite the missing tokenizer")

    monkeypatch.setattr(
        loader_module, "_load_dense_model", _no_model
    )
    with pytest.raises(ValueError, match="Tokenizer files are missing"):
        GPTQModel.load(
            str(checkpoints.notok),
            quantization=_quantize_config(),
            backend=BACKEND.TORCH,
        )


def test_valid_tokenizer_still_loads_unchanged(checkpoints):
    _require_real_tokenizer(checkpoints)
    config = AutoConfig.from_pretrained(checkpoints.reference)

    loaded = load_tokenizer(str(checkpoints.reference), model_config=config)

    assert type(loaded).__name__ == type(checkpoints.tokenizer).__name__
    assert len(loaded) == len(checkpoints.tokenizer)
    assert loaded(PROBE_TEXT)["input_ids"] == checkpoints.tokenizer(PROBE_TEXT)["input_ids"]
    assert loaded.pad_token_id == checkpoints.expected_pad_id
    assert loaded.pad_token == checkpoints.expected_pad_token
    assert config.pad_token_id == checkpoints.expected_pad_id


def test_load_does_not_forward_an_absent_tokenizer(checkpoints, monkeypatch):
    """#6403: ``tokenizer=None`` must not become a definition load kwarg.

    ``GPTQModel.load()`` forwards its keyword arguments to the resolved model
    definition. Sending the default ``tokenizer=None`` tripped every definition
    that validates its load arguments: ``deepseek_v41_flash`` rejected the whole
    V4.1 load path with ``Unsupported ... load arguments: tokenizer`` before the
    checkpoint was read.
    """

    _require_real_tokenizer(checkpoints)
    captured = {}

    class _Stop(Exception):
        pass

    def _capture(*args, **kwargs):
        captured.update(kwargs)
        raise _Stop

    # Both funnels forward the caller's options to the definition; intercept
    # whichever one this checkpoint resolves to.
    from types import SimpleNamespace

    definition = SimpleNamespace(_load_source=_capture, _load_quantized=_capture)
    monkeypatch.setattr("gptqmodel.models.auto.check_and_get_model_definition", lambda *a, **kw: definition)

    with pytest.raises(_Stop):
        GPTQModel.load(str(checkpoints.reference), backend=BACKEND.TORCH)
    assert "tokenizer" not in captured

    captured.clear()
    with pytest.raises(_Stop):
        GPTQModel.load(
            str(checkpoints.reference),
            backend=BACKEND.TORCH,
            tokenizer=checkpoints.tokenizer,
        )
    assert captured["tokenizer"] is checkpoints.tokenizer


def test_quantize_explicit_tokenizer_repairs_pad_token(checkpoints, tmp_path):
    _require_real_tokenizer(checkpoints)

    # Reference: a directory that has the tokenizer files.
    reference_model = GPTQModel.load(
        str(checkpoints.reference),
        quantization=copy.deepcopy(_quantize_config()),
        backend=BACKEND.TORCH,
    )
    assert reference_model.model.config.pad_token_id == checkpoints.expected_pad_id
    reference_model.quantize(
        CalibrationConfig(dataset=CALIBRATION_TEXTS, batch_size=1, min_length=1),
        backend=BACKEND.TORCH,
    )
    reference_out = tmp_path / "reference_q"
    reference_model.save(reference_out)

    # The old bug: the empty tokenizer had already written pad 0, so the
    # documented `tokenizer=` override saved `"!"` / 0. The supplied tokenizer
    # must repair both config files instead.
    model = GPTQModel.load(
        str(checkpoints.mutated),
        quantization=copy.deepcopy(_quantize_config()),
        backend=BACKEND.TORCH,
        tokenizer=checkpoints.tokenizer,
    )
    assert model.model.config.pad_token_id == checkpoints.expected_pad_id
    assert model.model.generation_config.pad_token_id == checkpoints.expected_pad_id

    model.quantize(
        CalibrationConfig(dataset=CALIBRATION_TEXTS, batch_size=1, min_length=1),
        backend=BACKEND.TORCH,
        tokenizer=checkpoints.tokenizer,
    )
    assert model.model.config.pad_token_id == checkpoints.expected_pad_id
    assert model.model.generation_config.pad_token_id == checkpoints.expected_pad_id
    mutated_out = tmp_path / "mutated_q"
    model.save(mutated_out)

    reference_config = json.loads((reference_out / "config.json").read_text())
    mutated_config = json.loads((mutated_out / "config.json").read_text())
    assert reference_config["pad_token_id"] == checkpoints.expected_pad_id
    assert mutated_config["pad_token_id"] == checkpoints.expected_pad_id

    reference_generation = json.loads((reference_out / "generation_config.json").read_text())
    mutated_generation = json.loads((mutated_out / "generation_config.json").read_text())
    assert reference_generation["pad_token_id"] == checkpoints.expected_pad_id
    assert mutated_generation["pad_token_id"] == checkpoints.expected_pad_id

    reference_tokenizer = json.loads((reference_out / "tokenizer_config.json").read_text())
    mutated_tokenizer = json.loads((mutated_out / "tokenizer_config.json").read_text())
    assert reference_tokenizer["pad_token"] == checkpoints.expected_pad_token
    assert mutated_tokenizer["pad_token"] == checkpoints.expected_pad_token


def test_quantize_rejects_an_unusable_override_without_mutating(checkpoints):
    """A rejected `tokenizer=` override must leave both pad ids untouched."""

    _require_real_tokenizer(checkpoints)
    model = GPTQModel.load(
        str(checkpoints.mutated),
        quantization=copy.deepcopy(_quantize_config()),
        backend=BACKEND.TORCH,
        tokenizer=checkpoints.tokenizer,
    )
    assert model.model.config.pad_token_id == checkpoints.expected_pad_id
    assert model.model.generation_config.pad_token_id == checkpoints.expected_pad_id

    empty_tokenizer = AutoTokenizer.from_pretrained(checkpoints.notok)
    with pytest.raises(ValueError, match="unusable"):
        model.quantize(
            CalibrationConfig(dataset=CALIBRATION_TEXTS, batch_size=1, min_length=1),
            backend=BACKEND.TORCH,
            tokenizer=empty_tokenizer,
        )
    assert model.model.config.pad_token_id == checkpoints.expected_pad_id
    assert model.model.generation_config.pad_token_id == checkpoints.expected_pad_id


def test_quantized_checkpoint_without_tokenizer_files_needs_override(checkpoints, tmp_path):
    """The `generate()` crash case: a quantized save with tokenizer files stripped."""

    _require_real_tokenizer(checkpoints)
    model = GPTQModel.load(
        str(checkpoints.reference),
        quantization=copy.deepcopy(_quantize_config()),
        backend=BACKEND.TORCH,
    )
    model.quantize(
        CalibrationConfig(dataset=CALIBRATION_TEXTS, batch_size=1, min_length=1),
        backend=BACKEND.TORCH,
    )
    quantized = tmp_path / "quantized"
    model.save(quantized)
    for name in TOKENIZER_FILES:
        (quantized / name).unlink(missing_ok=True)

    with pytest.raises(ValueError, match="Tokenizer files are missing"):
        GPTQModel.load(str(quantized), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"))

    reloaded = GPTQModel.load(
        str(quantized),
        backend=BACKEND.TORCH,
        placement=PlacementConfig(device="cpu"),
        tokenizer=checkpoints.tokenizer,
    )
    assert reloaded.model.config.pad_token_id == checkpoints.expected_pad_id
    assert reloaded.model.generation_config.pad_token_id == checkpoints.expected_pad_id
    assert reloaded.tokenizer(PROBE_TEXT)["input_ids"] == checkpoints.tokenizer(PROBE_TEXT)["input_ids"]


@pytest.mark.parametrize("config_vocab_size", [33, 50_000])
def test_relative_vocab_rule_keeps_legitimate_small_tokenizers(tmp_path, config_vocab_size):
    """A usable tokenizer is not rejected merely for being smaller than the embedding.

    The rule is relative: the empty tokenizer has a special-token-only
    vocabulary far below the embedding. A real tokenizer whose vocabulary is in
    the tens stays usable even when the embedding is padded with unused rows.
    """

    vocab = {"<pad>": 0, "<unk>": 1, "<eos>": 2, **{f"t{i}": i + 3 for i in range(30)}}
    backend = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        unk_token="<unk>",
        eos_token="<eos>",
    )
    tokenizer.save_pretrained(tmp_path)

    config = LlamaConfig(
        vocab_size=config_vocab_size,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
    )
    loaded = load_tokenizer(str(tmp_path), model_config=config)
    assert len(loaded) == 33
    assert loaded("hello world")["input_ids"]
    assert loaded.pad_token_id == 0
    assert config.pad_token_id == 0
