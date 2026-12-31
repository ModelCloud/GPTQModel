# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""#9629: a re-save must reject a changed packed-layout field.

``resolve_resave_format_conversion`` compared ``bits``/``group_size``/``sym``/
``desc_act``/``pack_dtype`` only after deciding the checkpoint format changed.
Flipping one of those fields while keeping the format therefore saved a
checkpoint whose metadata contradicted its packed tensors: ``sym`` silently
mislabelled symmetric zero points, and ``desc_act=True`` produced a file its
own loader rejected. The guard now runs for every re-save, before the format
fast path.
"""

import hashlib
import shutil
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from gptqmodel import BACKEND, CalibrationConfig, GPTQModel, OffloadConfig, PlacementConfig
from gptqmodel.quantization.config import FORMAT, GPTQConfig


CALIBRATION = ["the quick brown fox jumps over the lazy dog the quick brown fox"] * 8


def _write_tokenizer(directory: Path) -> None:
    backend = Tokenizer(WordLevel(unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    vocab = {token: index for index, token in enumerate(
        ["[UNK]", "[PAD]", "[BOS]", "[EOS]", "the", "quick", "brown", "fox",
         "jumps", "over", "lazy", "dog"]
    )}
    backend.model = WordLevel(vocab, unk_token="[UNK]")
    PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        bos_token="[BOS]",
        eos_token="[EOS]",
    ).save_pretrained(str(directory))


def _directory_digest(directory: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(p for p in directory.rglob("*") if p.is_file()):
        digest.update(str(path.relative_to(directory)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


@pytest.fixture(scope="module")
def quantized(tmp_path_factory):
    root = tmp_path_factory.mktemp("resave-layout-guard-9629")
    dense = root / "dense"
    dense.mkdir()
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        tie_word_embeddings=False,
    )
    config._attn_implementation = "eager"
    LlamaForCausalLM(config).save_pretrained(dense)
    _write_tokenizer(dense)

    model = GPTQModel.load(
        str(dense),
        quantization=GPTQConfig(bits=4, group_size=32, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=False)),
        backend=BACKEND.GPTQ_TORCH,
    )
    model.quantize(CalibrationConfig(dataset=CALIBRATION, batch_size=2, min_length=1))
    checkpoint = root / "checkpoint"
    model.save(str(checkpoint))
    return checkpoint


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("sym", False),
        ("desc_act", True),
        ("bits", 8),
        ("group_size", 64),
        ("pack_dtype", torch.int16),
    ],
)
def test_changed_layout_field_is_refused_without_touching_output(quantized, tmp_path, field, value):
    output = tmp_path / field
    shutil.copytree(quantized, output)
    before = _directory_digest(output)

    model = GPTQModel.load(str(output), backend=BACKEND.GPTQ_TORCH, placement=PlacementConfig(device="cpu"))
    setattr(model.quantize_config, field, value)

    with pytest.raises(ValueError, match=field):
        model.save(str(output))

    assert _directory_digest(output) == before


def test_supported_format_change_still_saves(quantized, tmp_path):
    output = tmp_path / "format-change"
    shutil.copytree(quantized, output)

    model = GPTQModel.load(str(output), backend=BACKEND.GPTQ_TORCH, placement=PlacementConfig(device="cpu"))
    model.quantize_config.format = FORMAT.GPTQ_V2
    model.save(str(output))

    reloaded = GPTQModel.load(str(output), backend=BACKEND.GPTQ_TORCH, placement=PlacementConfig(device="cpu"))
    assert reloaded.quantize_config.format == FORMAT.GPTQ_V2


def test_unchanged_resave_still_succeeds(quantized, tmp_path):
    output = tmp_path / "plain"
    shutil.copytree(quantized, output)

    model = GPTQModel.load(str(output), backend=BACKEND.GPTQ_TORCH, placement=PlacementConfig(device="cpu"))
    model.save(str(output))

    reloaded = GPTQModel.load(str(output), backend=BACKEND.GPTQ_TORCH, placement=PlacementConfig(device="cpu"))
    assert reloaded.quantize_config.bits == 4
