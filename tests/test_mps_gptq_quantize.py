# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""GPTQ quantization on MPS must run, not fail before the first module.

The device pool keyed MPS by its raw spelling, so a pool discovered as ``mps``
rejected every ``mps:0`` submit from the forward executor ("Device not in
pool"). On Apple silicon that made ``device="mps"`` quantization unusable and
forced the slower CPU path, which also left the Metal block kernel unreachable.
"""

import pytest
import torch
from tokenizers import Tokenizer, models
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import WordLevelTrainer
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from gptqmodel import BACKEND, GPTQModel, OffloadConfig, QuantizeConfig
from gptqmodel.quantization import METHOD
from gptqmodel.quantization.config import CalibrationConfig
from gptqmodel.utils.load_policy import PlacementConfig


pytestmark = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="requires an MPS device"
)

TEXTS = [
    "mps gptq regression sample one with enough tokens to survive the length filter",
    "mps gptq regression sample two with repeated words so the forward stays ordinary",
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


def test_gptq_quantizes_on_mps(tmp_path):
    tokenizer = _fixture(tmp_path)
    calibration = [
        {
            "input_ids": tokenizer(text, return_tensors="pt")["input_ids"],
            "attention_mask": tokenizer(text, return_tensors="pt")["attention_mask"],
        }
        for text in TEXTS
    ]
    qcfg = QuantizeConfig(
        bits=4, group_size=128, desc_act=False, placement=PlacementConfig(device="mps"), method=METHOD.GPTQ, offload=OffloadConfig(enabled=False)
    )
    model = GPTQModel.load(str(tmp_path), quantization=qcfg, backend=BACKEND.TORCH)

    # Before the pool-key fix this raised ValueError("Device not in pool: mps:0")
    # from the first forward batch.
    model.quantize(CalibrationConfig(dataset=calibration, batch_size=1, min_length=1), backend=BACKEND.TORCH)

    packed = [name for name in model.model.state_dict() if name.endswith(".qweight")]
    assert packed, "quantization must publish packed projection weights"
    assert model.quantized is True
