# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Paro quantization must run on MPS, which has no float64 device support.

``_fold_epoch_loss`` keeps the running epoch loss as an fp64 scalar on the
loss's device. On MPS the first fold raised "Cannot convert a MPS Tensor to
float64 dtype", so ``device="mps"`` Paro failed in the first optimization
stage. The fp64 total now lives on the host for MPS losses.
"""

import pytest
import torch
from tokenizers import Tokenizer, models
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import WordLevelTrainer
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

import gptqmodel.quantization.paro.optimization as paro_optimization
from gptqmodel import BACKEND, GPTQModel, OffloadConfig
from gptqmodel.quantization.config import CalibrationConfig, ParoConfig
from gptqmodel.utils.load_policy import PlacementConfig


pytestmark = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="requires an MPS device"
)

TEXTS = [
    "paro mps regression sample one with enough tokens to survive the length filter",
    "paro mps regression sample two with repeated words so the forward stays ordinary",
] * 2


def _fixture(tmp_path):
    torch.manual_seed(1)
    config = LlamaConfig(
        vocab_size=128,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    LlamaForCausalLM(config).save_pretrained(tmp_path)
    tokenizer = Tokenizer(models.WordLevel(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.train_from_iterator(
        TEXTS, trainer=WordLevelTrainer(special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]"])
    )
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, bos_token="[BOS]", eos_token="[EOS]", unk_token="[UNK]", pad_token="[PAD]"
    )
    fast.save_pretrained(tmp_path)
    return fast


def test_fold_epoch_loss_on_mps_matches_host_fp64_fold():
    losses = [
        torch.tensor(value, dtype=torch.float32)
        for value in (0.1, 1e-8, -3.5, 12345.678)
    ]

    # Raised TypeError (no float64 on MPS) before the host accumulator.
    accumulator = paro_optimization._fold_epoch_loss(None, losses[0].to("mps"))
    assert accumulator.dtype == torch.float64
    for loss in losses[1:]:
        accumulator = paro_optimization._fold_epoch_loss(accumulator, loss.to("mps"))

    assert accumulator.item() == sum(float(loss) for loss in losses)


def test_paro_quantizes_on_mps(tmp_path):
    tokenizer = _fixture(tmp_path)
    calibration = [
        {
            "input_ids": tokenizer(text, return_tensors="pt")["input_ids"],
            "attention_mask": tokenizer(text, return_tensors="pt")["attention_mask"],
        }
        for text in TEXTS
    ]
    quant = ParoConfig(bits=4, group_size=64, placement=PlacementConfig(device="mps"), offload=OffloadConfig(enabled=False))
    model = GPTQModel.load(str(tmp_path), quantization=quant, backend=BACKEND.AUTO)

    model.quantize(CalibrationConfig(dataset=calibration, batch_size=1, min_length=1), backend=BACKEND.AUTO)

    packed = [name for name in model.model.state_dict() if name.endswith(".qweight")]
    assert packed, "quantization must publish packed projection weights"
    assert model.quantized is True
