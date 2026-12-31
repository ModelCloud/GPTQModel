# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest
import torch

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, OffloadConfig, PlacementConfig
from gptqmodel.nn_modules.qlinear.mixllm import MixLLMLinear
from gptqmodel.quantization.config import MixLLMConfig


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="MixLLM accelerator round-trip requires CUDA or ROCm.",
)


@pytest.fixture
def mixllm_source(tmp_path):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from tests.tiny_remote_models import build_wordlevel_tokenizer

    source = tmp_path / "source"
    source.mkdir()
    config = Qwen2Config(
        num_hidden_layers=1, hidden_size=128, intermediate_size=256,
        num_attention_heads=4, num_key_value_heads=4, vocab_size=64,
        pad_token_id=0, bos_token_id=1, eos_token_id=2,
        tie_word_embeddings=False, max_position_embeddings=64,
    )
    torch.manual_seed(0)
    Qwen2ForCausalLM(config).save_pretrained(source)
    build_wordlevel_tokenizer().save(source)
    return source


@pytest.mark.gpu
def test_mixllm_accelerator_quantize_reload_round_trip(tmp_path, mixllm_source):
    qcfg = MixLLMConfig(
        bits=4, high_bits=8, group_size=128, high_percent=10,
        offload=OffloadConfig(enabled=False), placement=PlacementConfig(device="cuda"),
    )
    model = GPTQModel.load(str(mixllm_source), quantization=qcfg, dtypes=DtypeConfig(compute=torch.bfloat16))
    calibration = [
        {"input_ids": torch.tensor([[1, 3, 5, 7, 9, 11, 13, 15]]),
         "attention_mask": torch.ones((1, 8), dtype=torch.int64)}
        for _ in range(4)
    ]
    model.quantize(
        CalibrationConfig(dataset=calibration, batch_size=1, min_length=1),
        backend=BACKEND.MIXLLM_TORCH,
    )
    input_ids = torch.tensor([[1, 3, 5, 7, 9, 11]]).cuda()
    model.model.to("cuda").eval()
    with torch.inference_mode():
        before = model.model(input_ids).logits.clone()
    saved = tmp_path / "quantized"
    model.save(str(saved))
    reloaded = GPTQModel.load(str(saved), dtypes=DtypeConfig(compute=torch.bfloat16), placement=PlacementConfig(device="cuda"))
    modules = [
        module for module in reloaded.model.modules()
        if isinstance(module, MixLLMLinear)
    ]
    assert modules
    assert any(module.mixllm_w8_indices.numel() for module in modules)
    with torch.inference_mode():
        after = reloaded.model(input_ids).logits.clone()
    torch.testing.assert_close(before, after, rtol=0, atol=0)



@pytest.mark.gpu
def test_mixllm_preserves_split_placement_on_calibration_rejection(mixllm_source):
    model = GPTQModel.load(
        str(mixllm_source),
        quantization=MixLLMConfig(offload=OffloadConfig(enabled=False), placement=PlacementConfig(device="cuda:0")),
        dtypes=DtypeConfig(compute=torch.bfloat16),
    )
    projection = model.model.get_output_embeddings()
    projection.to("cuda:0")
    calibration = CalibrationConfig(
        dataset=[{"input_ids": [[1, 3, 5, 7, 9, 11, 13, 15]]}],
        batch_size=1,
        min_length=1,
    )
    with pytest.raises(ValueError, match="single resident device"):
        model.quantize(calibration, backend=BACKEND.MIXLLM_TORCH)
    assert projection.weight.device == torch.device("cuda:0")
    assert model.model.get_input_embeddings().weight.device == torch.device("cpu")
