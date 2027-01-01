# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""MACaQ quantization must run on MPS, which has no float64 device support.

``Macaq.hessian_weighted_error`` widens the restored weight, the reference
weight and the Hessian to float64 for the H-weighted reconstruction error.
On MPS that cast raised "Cannot convert a MPS Tensor to float64 dtype" after
every module had already been quantized, so ``device="mps"`` MACaQ never
finished. The metric now runs on the host when the operands live on MPS.
"""

import pytest
import torch
from tokenizers import Tokenizer, models
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import WordLevelTrainer
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from gptqmodel import BACKEND, GPTQModel, OffloadConfig
from gptqmodel.quantization.config import CalibrationConfig, MacaqConfig
from gptqmodel.quantization.macaq import Macaq
from gptqmodel.utils.load_policy import PlacementConfig


pytestmark = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="requires an MPS device"
)

TEXTS = [
    "macaq mps regression sample one with enough tokens to survive the length filter",
    "macaq mps regression sample two with repeated words so the forward stays ordinary",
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


def test_hessian_weighted_error_on_mps_matches_cpu():
    generator = torch.Generator().manual_seed(0)
    weight = torch.randn(8, 32, generator=generator)
    dequantized = weight + 0.05 * torch.randn(8, 32, generator=generator)
    activations = torch.randn(64, 32, generator=generator)
    hessian = activations.t() @ activations / activations.shape[0]

    expected = Macaq.hessian_weighted_error(
        weight_original=weight, dequantized=dequantized, hessian=hessian
    )
    # Raised TypeError (no float64 on MPS) before the host fallback.
    actual = Macaq.hessian_weighted_error(
        weight_original=weight.to("mps"),
        dequantized=dequantized.to("mps"),
        hessian=hessian.to("mps"),
    )
    assert actual == pytest.approx(expected, rel=1e-6)


def test_macaq_quantizes_on_mps(tmp_path):
    tokenizer = _fixture(tmp_path)
    calibration = [
        {
            "input_ids": tokenizer(text, return_tensors="pt")["input_ids"],
            "attention_mask": tokenizer(text, return_tensors="pt")["attention_mask"],
        }
        for text in TEXTS
    ]
    quant = MacaqConfig(bits=4, group_size=32, placement=PlacementConfig(device="mps"), offload=OffloadConfig(enabled=False))
    model = GPTQModel.load(str(tmp_path), quantization=quant, backend=BACKEND.TORCH)

    model.quantize(CalibrationConfig(dataset=calibration, batch_size=1, min_length=1), backend=BACKEND.TORCH)

    packed = [name for name in model.model.state_dict() if name.endswith(".W_packed")]
    assert packed, "quantization must publish packed projection weights"
    assert model.quantized is True
