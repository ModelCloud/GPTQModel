# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

"""#6402: ``quantize_config`` must not discard the checkpoint's generation pad.

When ``quantize_config`` is supplied the loader builds the model from a config
object instead of going through ``from_pretrained``, so transformers never
applies the checkpoint's ``generation_config.json``. ``autofix_model_config``
then migrated the id derived from ``config.pad_token_id`` over the file's value,
which silently rewrote a pinned generation policy (and, after ``quantize()`` and
``save()``, the published artifact).

The file is authoritative unless the caller supplied a tokenizer: that override
is the documented #6361 repair for a checkpoint whose own tokenizer was empty or
unusable, so its pad id wins. These tests pin both halves of that contract.
"""

from __future__ import annotations

import json

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from gptqmodel import CalibrationConfig, DtypeConfig, EagerAttn, GPTQModel, PlacementConfig, Tokenizer
from gptqmodel.quantization.config import QuantizeConfig
from gptqmodel.utils.backend import BACKEND
from tests.tiny_tokenizer import write_tiny_tokenizer


VOCAB = 32
CALIBRATION_TEXTS = [
    "The quick brown fox jumps over the lazy dog.",
    "The capital of France is Paris.",
]


def _write_checkpoint(
    path,
    *,
    generation_pad_token_id,
    model_pad_token_id=0,
    write_generation_config=True,
) -> None:
    path.mkdir(parents=True, exist_ok=True)
    config = Qwen3Config(
        vocab_size=VOCAB,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        bos_token_id=2,
        eos_token_id=3,
        pad_token_id=model_pad_token_id,
        tie_word_embeddings=False,
    )
    config._attn_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        model = Qwen3ForCausalLM(config).eval()
    model.save_pretrained(path, safe_serialization=True)
    write_tiny_tokenizer(path, vocab_size=VOCAB)
    if write_generation_config:
        (path / "generation_config.json").write_text(
            json.dumps({"do_sample": False, "pad_token_id": generation_pad_token_id})
        )


def _quantize_config():
    # ``QuantizeConfig.device`` and an explicit ``device`` argument conflict.
    return QuantizeConfig(bits=4, group_size=16, placement=PlacementConfig(device="cpu"))


def _load(path, *, quantize_config=False, tokenizer=None):
    kwargs = {'dtypes': DtypeConfig(compute=torch.float32), 'backend': BACKEND.TORCH, 'attn': EagerAttn()}
    if quantize_config:
        kwargs["quant"] = _quantize_config()
    else:
        kwargs['placement'] = PlacementConfig(device='cpu')
    if tokenizer is not None:
        kwargs["tokenizer"] = tokenizer
    return GPTQModel.load(str(path), **kwargs)


def _tokenizer_with_other_pad_id(path):
    """A caller-supplied tokenizer whose pad id is not the fixture's ``0``."""

    tokenizer = Tokenizer.load(src=str(path))
    tokenizer.pad_token = tokenizer.eos_token
    assert tokenizer.pad_token_id == 2
    return tokenizer


@pytest.mark.parametrize(
    "pinned_pad_token_id",
    [None, 1],
    ids=["checkpoint-unset", "checkpoint-pinned"],
)
def test_quantize_config_load_preserves_the_declared_generation_pad(
    tmp_path, pinned_pad_token_id
):
    path = tmp_path / "source"
    _write_checkpoint(path, generation_pad_token_id=pinned_pad_token_id)

    loaded = _load(path, quantize_config=True)

    # The tokenizer really does disagree with the checkpoint policy (its pad is
    # 0), so a regression cannot pass by accident.
    assert loaded.tokenizer.pad_token_id == 0
    assert loaded.model.generation_config.pad_token_id == pinned_pad_token_id


def test_quantize_config_load_matches_plain_hf_for_a_pinned_pad(tmp_path):
    """The reference #6402 is measured against: a plain transformers load."""

    from transformers import AutoModelForCausalLM

    path = tmp_path / "source"
    _write_checkpoint(path, generation_pad_token_id=1)

    reference = AutoModelForCausalLM.from_pretrained(str(path))
    assert reference.generation_config.pad_token_id == 1

    loaded = _load(path, quantize_config=True)
    assert loaded.model.generation_config.pad_token_id == 1


def test_explicit_tokenizer_still_overrides_a_declared_generation_pad(tmp_path):
    """#6361: a caller-supplied tokenizer is the repair and stays authoritative."""

    path = tmp_path / "source"
    _write_checkpoint(path, generation_pad_token_id=1)
    tokenizer = _tokenizer_with_other_pad_id(path)

    loaded = _load(path, quantize_config=True, tokenizer=tokenizer)

    assert loaded.model.config.pad_token_id == 2
    assert loaded.model.generation_config.pad_token_id == 2


def test_explicit_tokenizer_repairs_an_unset_generation_pad(tmp_path):
    """#6361: an explicit ``null`` in the file must not survive the repair."""

    path = tmp_path / "source"
    _write_checkpoint(path, generation_pad_token_id=None)
    tokenizer = _tokenizer_with_other_pad_id(path)

    loaded = _load(path, quantize_config=True, tokenizer=tokenizer)

    assert loaded.model.generation_config.pad_token_id == 2


def test_quantize_and_save_keep_the_pinned_generation_pad(tmp_path):
    """End to end: the published artifact keeps the policy it shipped with."""

    source = tmp_path / "source"
    _write_checkpoint(source, generation_pad_token_id=1)
    assert json.loads((source / "generation_config.json").read_text())["pad_token_id"] == 1

    loaded = _load(source, quantize_config=True)
    loaded.quantize(
        CalibrationConfig(
            dataset=CALIBRATION_TEXTS,
            batch_size=1,
            min_length=1,
        ),
        backend=BACKEND.TORCH,
    )
    assert loaded.model.generation_config.pad_token_id == 1

    output = tmp_path / "quantized"
    loaded.save(output)
    assert json.loads((output / "generation_config.json").read_text())["pad_token_id"] == 1


def test_missing_generation_config_still_inherits_the_derived_pad(tmp_path):
    """A checkpoint with no generation policy keeps the derived behaviour."""

    path = tmp_path / "source"
    _write_checkpoint(path, generation_pad_token_id=None, write_generation_config=False)

    loaded = _load(path, quantize_config=True)

    assert loaded.model.generation_config.pad_token_id == 0
