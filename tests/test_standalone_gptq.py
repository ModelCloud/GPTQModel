# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from gptqmodel_torch.gptq import GPTQLinear


@pytest.mark.parametrize("fmt", ["gptq", "gptq_v2"])
def test_act_order_and_asymmetric_zero_lanes(fmt):
    # Independent integer packing, including neighboring zero points 0, 1 and 15.
    groups = torch.tensor([1, 0, 1, 1, 0, 1, 0, 0] * 2, dtype=torch.int32)
    codes = (torch.arange(128).view(8, 16) * 7) % 16
    zeros = torch.tensor([[0, 1, 15, 0, 6, 1, 5, 10], [15, 0, 1, 13, 0, 1, 1, 15]])
    def word(values):
        unsigned = sum(int(code) << (4 * i) for i, code in enumerate(values))
        return unsigned - (1 << 32) if unsigned >= 1 << 31 else unsigned
    layer = GPTQLinear(16, 8, 8, True, checkpoint_format=fmt)
    layer.qweight.copy_(torch.tensor([[word(row[i:i+8]) for row in codes] for i in (0, 8)]))
    stored = (zeros - int(fmt == "gptq")) % 16
    layer.qzeros.copy_(torch.tensor([[word(row)] for row in stored]))
    layer.scales.copy_(torch.arange(16).view(2, 8) / 12 + 1)
    layer.g_idx.copy_(groups)
    x = torch.randn(2, 3, 16)
    dense = (codes - zeros[groups.long()].T) * layer.scales[groups.long()].T
    torch.testing.assert_close(layer(x), torch.nn.functional.linear(x, dense, layer.bias))


@pytest.mark.parametrize("fmt", ["gptq", "gptq_v2"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_gptq_reference_and_blocked_reload(tmp_path, fmt, device):
    from safetensors.torch import load_file
    from tokenizers import Tokenizer, models
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    from tests.test_standalone_llama import _worker, assert_greedy_decoding

    config = LlamaConfig(vocab_size=96, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128)
    torch.manual_seed(12)
    dense, packed = tmp_path / "dense", tmp_path / fmt
    LlamaForCausalLM(config).half().save_pretrained(dense)
    tokenizer = Tokenizer(models.WordLevel({str(i): i for i in range(96)}, unk_token="0"))
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="0").save_pretrained(dense)
    program = """
import sys
from tests.test_standalone_llama import _block_model_dependencies
_block_model_dependencies()
from gptqmodel_torch.checkpoint import quantize_checkpoint
quantize_checkpoint(sys.argv[1], sys.argv[2], group_size=32, checkpoint_format=sys.argv[3])
"""
    subprocess.run([sys.executable, "-c", program, str(dense), str(packed), fmt],
                   cwd=Path(__file__).resolve().parents[1], check=True)
    reference, actual = tmp_path / "reference.json", tmp_path / "standalone.json"
    _worker("reference", packed, device, reference)
    _worker("standalone", packed, device, actual)
    torch.testing.assert_close(load_file(actual.with_suffix(".safetensors"))["logits"],
                               load_file(reference.with_suffix(".safetensors"))["logits"], atol=1e-3, rtol=2e-3)
    assert_greedy_decoding(actual, reference)


@pytest.mark.parametrize("desc_act,corrupt", [(False, False), (True, False), (True, True)])
def test_checkpoint_group_map_validation(tmp_path, desc_act, corrupt):
    from safetensors.torch import save_file

    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.llama import StandaloneLlama

    config = {"model_type": "llama", "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1,
                  "num_attention_heads": 4, "vocab_size": 64, "quantization_config": {
                      "quant_method": "gptq", "bits": 4, "group_size": 16, "desc_act": desc_act}}
    (tmp_path / "config.json").write_text(json.dumps(config))
    state = StandaloneLlama(config).state_dict()
    target = "model.layers.0.self_attn.q.g_idx"
    if corrupt:
        state[target][0] = -1
    else:
        del state[target]
    save_file(state, tmp_path / "model.safetensors")
    if desc_act:
        with pytest.raises(ValueError, match="group index outside" if corrupt else "Missing checkpoint tensors"):
            load_checkpoint(tmp_path)
    else:
        loaded = load_checkpoint(tmp_path)
        torch.testing.assert_close(loaded.state_dict()[target], torch.arange(32, dtype=torch.int32) // 16)


@pytest.mark.parametrize("fmt", ["gptq", "gptq_v2"])
def test_bfloat16_extreme_affine_grid_survives_packing(fmt):
    from gptqmodel_torch.gptq import quantize_gptq_weight

    maximum = torch.finfo(torch.bfloat16).max
    weight = torch.tensor([-maximum, 0, maximum, 0, 0, 0, 0, 0], dtype=torch.bfloat16).expand(8, -1).clone()
    packed = quantize_gptq_weight(weight, group_size=8, checkpoint_format=fmt)
    layer = GPTQLinear(8, 8, 8, False, checkpoint_format=fmt).to(torch.bfloat16)
    layer.load_state_dict(packed)
    decoded = layer(torch.eye(8, dtype=torch.bfloat16))
    assert decoded.dtype == torch.bfloat16 and decoded.isfinite().all()
    assert (decoded[0] < -maximum / 2).all() and (decoded[2] > maximum / 2).all()
    assert decoded[1].count_nonzero() == 0
    assert layer.qweight.dtype == torch.int32


@pytest.mark.parametrize("requested", [None, torch.bfloat16, torch.float16])
def test_gptq_scale_rounding_after_load(tmp_path, requested):
    from safetensors.torch import save_file

    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.llama import StandaloneLlama

    config = {
        "model_type": "llama", "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1,
        "num_attention_heads": 2, "vocab_size": 32,
        "quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": 8, "format": "gptq_v2"},
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    state = StandaloneLlama(config).state_dict()
    target = "model.layers.0.self_attn.q"
    state["model.token_embedding.weight"] = state["model.token_embedding.weight"].half()
    for key, tensor in state.items():
        if key.endswith(".scales"):
            tensor.fill_(0.100116)
        elif key.endswith(".qweight"):
            tensor.fill_(0x77777777)
        elif key.endswith(".qzeros"):
            tensor.zero_()
    save_file(state, tmp_path / "model.safetensors")
    with torch.inference_mode():
        loaded = load_checkpoint(tmp_path, dtype=requested)
        layer = loaded.get_submodule(target)
        assert layer.scales.dtype == torch.float32
        dtype = requested or torch.float16
        assert loaded.dtype == dtype
        expected = (layer.scales[0] * 7).to(dtype)
        output = layer(torch.eye(16, dtype=dtype))
        torch.testing.assert_close(output, expected.expand_as(output), atol=0, rtol=0)


def test_gptq_range_safe_weight_and_scale_replacement():
    layer = GPTQLinear(8, 8, 8, False, checkpoint_format="gptq_v2")
    layer.qweight.fill_(0x11111111)
    layer.qzeros.zero_()
    layer.set_scales(torch.ones_like(layer.scales))
    x = torch.tensor([[1., -1., 0., 0., 0., 0., 0., 0.]], dtype=torch.float16)
    assert layer(x).count_nonzero() == 0
    layer.scales.fill_(1e5)
    torch.testing.assert_close(layer(x), torch.zeros_like(x), atol=0, rtol=0)


@pytest.mark.parametrize("fmt", ["gptq", "gptq_v2"])
def test_standalone_gptq_cuda_rounds_once_after_reduction(fmt):
    from gptqmodel_torch.gptq import _unpack_last, quantize_gptq_weight

    if not torch.cuda.is_available() or torch.version.hip is not None or not torch.cuda.is_bf16_supported():
        pytest.skip("NVIDIA CUDA BF16 required")
    generator = torch.Generator(device="cuda").manual_seed(402)
    width, outputs, group = 3072, 256, 128
    source = (torch.randn(outputs, width, generator=generator, device="cuda") / 64).to(torch.bfloat16)
    packed = quantize_gptq_weight(source, group_size=group, checkpoint_format=fmt)
    bias = torch.randn(outputs, generator=generator, device="cuda", dtype=torch.float32)
    values = torch.randn(9, width, generator=generator, device="cuda", dtype=torch.bfloat16)

    layer_no_bias = GPTQLinear(width, outputs, group, False, checkpoint_format=fmt).to("cuda")
    layer_no_bias.load_state_dict(packed)
    layer_with_bias = GPTQLinear(width, outputs, group, True, checkpoint_format=fmt).to("cuda")
    layer_with_bias.load_state_dict({**packed, "bias": bias})

    groups = layer_no_bias.g_idx.long()
    codes = _unpack_last(layer_no_bias.qweight.T)
    zeros = _unpack_last(layer_no_bias.qzeros)
    if fmt == "gptq":
        zeros = (zeros + 1) & 15
    weight = ((codes - zeros[groups].T).float() * layer_no_bias.scales[groups].T).to(torch.bfloat16)

    with torch.inference_mode():
        expected_no_bias = torch.mm(values, weight.T, out_dtype=torch.float32).to(values.dtype)
        expected_with_bias = torch.addmm(bias, values, weight.T, out_dtype=torch.float32).to(values.dtype)
        torch.testing.assert_close(layer_no_bias(values), expected_no_bias, atol=0, rtol=0)
        torch.testing.assert_close(layer_with_bias(values), expected_with_bias, atol=0, rtol=0)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
def test_standalone_gptq_keeps_wide_bias_in_fp32_epilogue(device):
    # FP32 bias -65536.0 overflows to -inf if narrowed to FP16 before canceling +65536.0.
    layer = GPTQLinear(16, 8, 16, True, checkpoint_format="gptq_v2").to(device)
    layer.qweight.fill_(0x11111111)
    layer.qzeros.zero_()
    layer.scales.fill_(4096.0)
    with torch.no_grad():
        layer.bias.fill_(-65536.0)
    x = torch.ones(2, 16, device=device, dtype=torch.float16)
    with torch.inference_mode():
        torch.testing.assert_close(layer(x), torch.zeros(2, 8, device=device, dtype=torch.float16), atol=0, rtol=0)

    # Autograd path must remain differentiable and keep the wide bias in FP32.
    x_grad = x.clone().requires_grad_(True)
    out = layer(x_grad)
    torch.testing.assert_close(out, torch.zeros_like(out), atol=0, rtol=0)
    out.sum().backward()
    assert x_grad.grad is not None and layer.bias.grad is not None

    # FP32 bias precision below BF16 ULP participates in the FP32 epilogue before rounding once.
    bf16_layer = GPTQLinear(16, 8, 16, True, checkpoint_format="gptq_v2").to(device)
    bf16_layer.qweight.fill_(0x11111111)
    bf16_layer.qzeros.zero_()
    bf16_layer.scales.fill_(0.004 / 16.0)
    with torch.no_grad():
        bf16_layer.bias.fill_(1.0009765625)
    x_bf16 = torch.ones(2, 16, device=device, dtype=torch.bfloat16)
    expected = torch.full((2, 8), 0.004 + 1.0009765625, device=device, dtype=torch.float32).to(torch.bfloat16)
    with torch.inference_mode():
        torch.testing.assert_close(bf16_layer(x_bf16), expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
def test_standalone_gptq_adds_fp16_bias_before_rounding_strided_batch(device):
    layer = GPTQLinear(16, 8, 16, True, checkpoint_format="gptq_v2").to(device, torch.float16)
    layer.qweight.fill_(0x11111111)
    layer.qzeros.zero_()
    layer.scales.fill_(4096.0)
    with torch.no_grad():
        layer.bias.fill_(-65504.0)
    x = torch.ones(2, 16, 3, device=device, dtype=torch.float16).transpose(1, 2)
    # The product 65536 overflows FP16, but subtracting the stored bias first leaves 32.
    expected = torch.full((2, 3, 8), 32.0, device=device, dtype=torch.float16)
    with torch.inference_mode():
        torch.testing.assert_close(layer(x.contiguous()), expected, atol=0, rtol=0)
        torch.testing.assert_close(layer(x), expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
def test_standalone_gptq_preserves_activation_precision_under_autocast(device):
    layer = GPTQLinear(16, 8, 16, False, checkpoint_format="gptq_v2").to(device)
    layer.qweight.fill_(0x11111111)
    layer.qzeros.zero_()
    layer.scales.fill_(1.0)
    x = torch.full((2, 16), 1.000244140625, device=device, dtype=torch.float32)
    expected = torch.full((2, 8), 16.00390625, device=device, dtype=torch.float32)
    autocast_dtype = torch.float16 if device == "cuda" else torch.bfloat16
    with torch.inference_mode():
        torch.testing.assert_close(layer(x), expected, atol=0, rtol=0)
        with torch.autocast(device, dtype=autocast_dtype):
            torch.testing.assert_close(layer(x), expected, atol=0, rtol=0)


@pytest.mark.parametrize("packed", [True, False], ids=["packed", "dense"])
def test_standalone_gptq_load_uses_projection_bias_dtype(tmp_path, packed):
    from safetensors.torch import save_file

    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.llama import StandaloneLlama

    config = {
        "model_type": "llama", "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1,
        "num_attention_heads": 2, "vocab_size": 32, "attention_bias": True,
        "quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": 16, "format": "gptq_v2"},
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    saved = StandaloneLlama(config).state_dict()
    target = "model.layers.0.self_attn.q"
    bias_key = target + ".bias"
    if packed:
        saved[target + ".qweight"].fill_(0x11111111)
        saved[target + ".qzeros"].zero_()
        saved[target + ".scales"].fill_(4096.0)
        saved[bias_key].fill_(-65536.0)
    else:
        for name in ("qweight", "qzeros", "scales", "g_idx"):
            del saved[f"{target}.{name}"]
        saved[target + ".weight"] = torch.ones(16, 16)
        saved[bias_key].fill_(-16.0)
    save_file(saved, tmp_path / "model.safetensors")

    loaded = load_checkpoint(tmp_path, dtype=torch.float16).get_submodule(target)
    expected_bias = saved[bias_key] if packed else saved[bias_key].half()
    torch.testing.assert_close(loaded.bias, expected_bias, atol=0, rtol=0)
    x = torch.ones(2, 16, dtype=torch.float16)
    torch.testing.assert_close(loaded(x), torch.zeros_like(x), atol=0, rtol=0)


@pytest.mark.parametrize("fmt", ["gptq", "gptq_v2"])
def test_gptq_linear_allocates_unpack_offsets_once(fmt, monkeypatch):
    layer = GPTQLinear(64, 128, 32, False, checkpoint_format=fmt)
    layer.qweight.fill_(0x11111111)
    layer.qzeros.fill_(0x22222222)
    layer.scales.fill_(0.5)
    layer.g_idx.copy_(torch.arange(64, dtype=torch.int32) // 32)
    calls = []
    original = torch.arange

    def counting_arange(*args, **kwargs):
        calls.append((args, kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(torch, "arange", counting_arange)
    layer(torch.randn(1, 2, 64))
    assert len(calls) <= 1, f"forward rebuilt unpack offsets {len(calls)} times"


@pytest.mark.parametrize("fmt", ["gptq", "gptq_v2"])
@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
def test_gptq_linear_forward_preserves_packed_buffers(fmt, device):
    torch.manual_seed(7)
    layer = GPTQLinear(16, 24, 8, True, checkpoint_format=fmt).to(device)
    layer.qweight.copy_(torch.randint(-(2**31), 2**31 - 1, layer.qweight.shape, dtype=torch.int32, device=device))
    layer.qzeros.copy_(torch.randint(-(2**31), 2**31 - 1, layer.qzeros.shape, dtype=torch.int32, device=device))
    layer.scales.copy_(torch.randn(layer.scales.shape, device=device))
    layer.g_idx.copy_(torch.tensor([1, 0] * 8, dtype=torch.int32, device=device))
    with torch.no_grad():
        layer.bias.copy_(torch.randn(layer.bias.shape, device=device))
    buffers = {name: getattr(layer, name).clone() for name in ("qweight", "qzeros", "scales", "g_idx", "bias")}
    x = torch.randn(2, 3, 16, device=device, dtype=torch.float32)
    output = layer(x)
    for name, expected in buffers.items():
        assert torch.equal(getattr(layer, name), expected), f"{name} mutated by forward"
    # Independent Torch oracle over the stored packed buffers.
    groups = layer.g_idx.long()
    shifts = torch.arange(0, 32, 4, device=device, dtype=torch.int32)
    codes = ((layer.qweight.T.unsqueeze(-1) >> shifts) & 15).flatten(-2)
    zeros = ((layer.qzeros.unsqueeze(-1) >> shifts) & 15).flatten(-2)
    if fmt == "gptq":
        zeros = (zeros + 1) & 15
    weight = (codes - zeros[groups].T).float() * layer.scales[groups].T
    expected = torch.nn.functional.linear(x, weight, layer.bias)
    torch.testing.assert_close(output, expected, atol=0, rtol=0)
