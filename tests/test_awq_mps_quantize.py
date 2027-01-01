# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""AWQ quantization must run on MPS, which has no float64 device support.

The scale grid, the symmetric code bound and the replay MSE all widen to
float64 to avoid overflow in the activation dtype. MPS has no float64 at all,
so those per-channel operands move to the host and the accumulated scalar
returns to the device. Before that, ``device="mps"`` AWQ failed at the first
scale candidate.
"""

import pytest
import torch
from tokenizers import Tokenizer, models
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import WordLevelTrainer
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from gptqmodel import BACKEND, GPTQModel, OffloadConfig, QuantizeConfig
from gptqmodel.quantization import FORMAT, METHOD
from gptqmodel.quantization.config import CalibrationConfig
from gptqmodel.utils.load_policy import PlacementConfig


pytestmark = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="requires an MPS device"
)

TEXTS = [
    "awq mps regression sample one with enough tokens to survive the length filter",
    "awq mps regression sample two with repeated words so the forward stays ordinary",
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


def test_awq_quantizes_on_mps(tmp_path):
    tokenizer = _fixture(tmp_path)
    calibration = [
        {
            "input_ids": tokenizer(text, return_tensors="pt")["input_ids"],
            "attention_mask": tokenizer(text, return_tensors="pt")["attention_mask"],
        }
        for text in TEXTS
    ]
    qcfg = QuantizeConfig(
        bits=4, group_size=128, desc_act=False, placement=PlacementConfig(device="mps"),
        method=METHOD.AWQ, format=FORMAT.GEMM, offload=OffloadConfig(enabled=False),
    )
    model = GPTQModel.load(str(tmp_path), quantization=qcfg, backend=BACKEND.TORCH)

    # Before the float64 host fallback this raised
    # "Cannot convert a MPS Tensor to float64 dtype" in the scale search.
    model.quantize(CalibrationConfig(dataset=calibration, batch_size=1, min_length=1), backend=BACKEND.TORCH)

    packed = [name for name in model.model.state_dict() if name.endswith(".qweight")]
    assert packed, "quantization must publish packed projection weights"
    assert model.quantized is True


def test_scale_search_math_returns_device_scales_and_a_host_score():
    """The per-channel float64 width happens on the host; scales stay on MPS."""

    from gptqmodel.quantization.awq.search import candidate_scales, wide_float64
    from gptqmodel_torch.awq_search import replay_mse

    torch.manual_seed(0)
    x_mean = torch.rand(64, dtype=torch.float16, device="mps")
    w_mean = torch.rand(64, dtype=torch.float16, device="mps") * 1e-2

    wide = wide_float64(x_mean)
    assert wide.dtype == torch.float64
    assert wide.device.type == "cpu"

    scales = list(candidate_scales(x_mean, w_mean, n_grid=4))
    assert len(scales) == 4
    assert all(scale.device.type == "mps" for scale in scales)

    ref = torch.randn(8, 64, dtype=torch.float16, device="mps")
    quant = ref + 1
    loss = replay_mse([(ref, quant)], device="mps", denominator_floor=1)
    assert loss.device.type == "cpu"
    assert loss.dtype == torch.float64
    expected = (ref.float().cpu() - quant.float().cpu()).square().mean().item()
    assert loss.item() == pytest.approx(expected, rel=1e-5)
