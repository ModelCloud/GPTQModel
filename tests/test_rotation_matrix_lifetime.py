# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import weakref

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers

from gptqmodel import CalibrationConfig, DtypeConfig, GPTQModel, OffloadConfig, QuantizeConfig
from gptqmodel.models import base
from gptqmodel.models.ports.native.llama.modeling_llama import LlamaConfig, LlamaForCausalLM
from gptqmodel.models.ports.runtime import TokenizersBackend
from gptqmodel.quantization.config import FORMAT
from gptqmodel.utils.backend import BACKEND
from gptqmodel.utils.load_policy import PlacementConfig
from tests.accelerator_gates import requires_nvidia_cuda


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda:0", marks=pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")),
])
def test_quantization_releases_its_auxiliary_rotation_matrix(tmp_path, monkeypatch, device):
    config = LlamaConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=64,
        pad_token_id=0, bos_token_id=1, eos_token_id=2, tie_word_embeddings=False,
    )
    LlamaForCausalLM(config).half().eval().save(tmp_path)
    tokenize = Tokenizer(models.WordLevel(
        {"[PAD]": 0, "[BOS]": 1, "[EOS]": 2, "[UNK]": 3, "hello": 4, "world": 5},
        unk_token="[UNK]",
    ))
    tokenize.pre_tokenizer = pre_tokenizers.Whitespace()
    TokenizersBackend(
        tokenizer_object=tokenize, pad_token="[PAD]", bos_token="[BOS]", eos_token="[EOS]", unk_token="[UNK]",
    ).save(tmp_path)
    qmodel = GPTQModel.load(str(tmp_path), quantization=QuantizeConfig(
        bits=4, group_size=16, desc_act=False, placement=PlacementConfig(device=device), format=FORMAT.GPTQ_V2,
        rotation="hadamard", offload=OffloadConfig(enabled=False), pack_impl="original",
    ), backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.float16))

    rotate = base.rotate_model
    quantize_with_calibration = qmodel._quantize_with_calibration
    observed = []

    def inspect_rotation(*args, **kwargs):
        model, rotation = rotate(*args, **kwargs)
        assert rotation.shape == (32, 32)
        assert rotation.dtype == torch.float64
        assert rotation.device.type == torch.device(device).type
        observed.append(weakref.ref(rotation))
        return model, rotation

    def inspect_calibration(*args, **kwargs):
        assert len(observed) == 1
        assert observed[0]() is None
        return quantize_with_calibration(*args, **kwargs)

    monkeypatch.setattr(base, "rotate_model", inspect_rotation)
    monkeypatch.setattr(qmodel, "_quantize_with_calibration", inspect_calibration)
    data = CalibrationConfig(
        dataset=[{"input_ids": [4, 7, 9, 12, 25, 6, 31, 11], "attention_mask": [1] * 8}], min_length=1,
    )
    qmodel.quantize(data, backend=BACKEND.TORCH)
    assert qmodel.quantized
