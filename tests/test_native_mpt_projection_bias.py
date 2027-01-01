# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from torch import nn

from gptqmodel.models.definitions.mpt import MptQModel
from gptqmodel.models.ports.native.mpt.configuration_mpt import MptConfig
from gptqmodel.models.ports.native.mpt.modeling_mpt import MptForCausalLM


@pytest.mark.parametrize("no_bias", [True, False])
def test_native_mpt_projection_biases_load_with_checkpoint_config(tmp_path, no_bias):
    torch.manual_seed(42)
    config = MptConfig(d_model=32, n_heads=4, n_layers=1, vocab_size=37, max_seq_len=64,
                       bos_token_id=1, eos_token_id=2, pad_token_id=0, no_bias=no_bias)
    model = MptForCausalLM(config).eval()
    block = model.transformer.blocks[0]
    ids = torch.tensor([[1, 3, 4, 5, 6]])
    with torch.no_grad():
        for parent, names in ((block.self_attn, ("fused_qkv", "out")), (block.mlp, ("up", "down"))):
            for name in names:
                layer = getattr(parent, name)
                reference = nn.Linear(layer.in_features, layer.out_features, bias=not no_bias)
                reference.weight.copy_(layer.weight)
                if reference.bias is not None:
                    reference.bias.copy_(torch.linspace(-0.15, 0.15, reference.out_features))
                setattr(parent, name, reference)
        expected = model(ids, use_cache=False).logits
    model.save(tmp_path)
    loaded = MptQModel.loader.load(tmp_path).eval()
    with torch.inference_mode():
        actual = loaded(ids, use_cache=False).logits
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for name in ("self_attn.fused_qkv", "self_attn.out", "mlp.up", "mlp.down"):
        decoder = loaded.transformer.blocks[0].get_submodule(name)
        if no_bias:
            assert decoder.bias is None
        else:
            torch.testing.assert_close(decoder.bias, block.get_submodule(name).bias, rtol=0, atol=0)


def test_mpt_quantized_checkpoint_preserves_nonzero_projection_biases(tmp_path):
    from gptqmodel import BACKEND, DtypeConfig, GPTQModel, PlacementConfig
    from gptqmodel.quantization.config import CalibrationConfig, GPTQConfig
    from tests.test_llama_local_port import save_tokenizer

    torch.manual_seed(19)
    config = MptConfig(d_model=32, n_heads=4, n_layers=1, vocab_size=96, max_seq_len=64,
                       bos_token_id=1, eos_token_id=2, pad_token_id=0, no_bias=False)
    model = MptForCausalLM(config).half().eval()
    names = ("self_attn.fused_qkv", "self_attn.out", "mlp.up", "mlp.down")
    expected = {}
    for name in names:
        bias = model.transformer.blocks[0].get_submodule(name).bias
        with torch.no_grad():
            bias.copy_(torch.linspace(-0.125, 0.125, bias.numel(), dtype=bias.dtype))
        expected[name] = bias.detach().clone()
    source = tmp_path / "source"
    model.save(source)
    save_tokenizer(source)
    wrapper = GPTQModel.load(str(source), quantization=GPTQConfig(bits=4, group_size=32, placement=PlacementConfig(device="cpu")),
                             backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.float16))
    ids = torch.tensor([[1, 4, 5, 6, 7, 8, 9, 10]])
    sample = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
    wrapper.quantize(CalibrationConfig(dataset=[sample] * 3, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    with torch.inference_mode():
        expected_logits = wrapper.model(**sample, use_cache=False).logits
    output = tmp_path / "packed"
    wrapper.save(str(output))
    restored = GPTQModel.load(str(output), placement=PlacementConfig(device="cpu"), backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.float16))
    for name in names:
        layer = restored.model.transformer.blocks[0].get_submodule(name)
        assert hasattr(layer, "qweight")
        torch.testing.assert_close(layer.bias, expected[name], rtol=0, atol=0)
    with torch.inference_mode():
        actual = restored.model(**sample, use_cache=False).logits
    torch.testing.assert_close(actual, expected_logits, rtol=0, atol=0)
