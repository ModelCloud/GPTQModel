# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel import BACKEND, DtypeConfig, GPTQModel, PlacementConfig
from gptqmodel.models.ports.native.bloom.configuration_bloom import BloomConfig
from gptqmodel.models.ports.native.bloom.modeling_bloom import BloomForCausalLM
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
from gptqmodel.quantization.config import AWQConfig, CalibrationConfig, GPTQConfig
from tests.test_llama_local_port import save_tokenizer


@pytest.mark.parametrize(("exact", "method"), [(False, "gptq"), (True, "gptq"), (True, "awq")])
def test_bloom_tensor_parallel_partial_sums_have_explicit_plan_and_roundtrip(tmp_path, exact, method):
    torch.manual_seed(37)
    config = BloomConfig(vocab_size=96, hidden_size=64, n_layer=1, n_head=4,
                         bos_token_id=1, eos_token_id=2, pad_token_id=0,
                         pretraining_tp=2, slow_but_exact=exact)
    source = tmp_path / "source"
    original = BloomForCausalLM(config).eval().half()
    original.save(source)
    save_tokenizer(source)
    config_type, packed_type = (AWQConfig, AwqTorchLinear) if method == "awq" else (GPTQConfig, TorchLinear)
    quantize_config = config_type(bits=4, placement=PlacementConfig(device="cpu"), group_size=32, fallback=None)
    model = GPTQModel.load(str(source), quantization=quantize_config, dtypes=DtypeConfig(compute=torch.float16), backend=BACKEND.TORCH)
    for name in ("self_attn.out", "mlp.down"):
        spec = model.module_plan().find(name)
        assert spec is not None
        assert spec.quantize is not exact
    ids = torch.tensor([[1, 5, 7, 8, 10, 11, 13, 14, 15, 16, 17, 18]])
    row = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
    model.quantize(CalibrationConfig(dataset=[row] * 4, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    block = model.model.transformer.h[0]
    assert isinstance(block.self_attn.fused_qkv, packed_type)
    assert isinstance(block.mlp.up, packed_type)
    for name in ("self_attn.out", "mlp.down"):
        layer = block.get_submodule(name)
        if exact:
            torch.testing.assert_close(layer.weight, original.transformer.h[0].get_submodule(name).weight, rtol=0, atol=0)
        else:
            assert isinstance(layer, packed_type)
    with torch.inference_mode():
        expected = model.model(**row, use_cache=False).logits
    assert torch.isfinite(expected).all()
    output = tmp_path / "packed"
    model.save(str(output))
    reloaded = GPTQModel.load(str(output), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float16))
    with torch.inference_mode():
        actual = reloaded.model(**row, use_cache=False).logits
    torch.testing.assert_close(actual, expected, atol=1e-3, rtol=1e-3)
