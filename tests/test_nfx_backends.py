# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Every native backend consumes the same Torch-packed checkpoint."""

import pytest
import torch

from gptqmodel_nfx import cpu, cuda, encode, hip


BACKENDS = [
    pytest.param(cpu.NfxCpuLinear, "cpu", marks=pytest.mark.skipif(not cpu.available(), reason="no CPU toolchain")),
    pytest.param(cuda.NfxCudaLinear, "cuda", marks=pytest.mark.skipif(not cuda.available(), reason="no CUDA toolchain")),
    pytest.param(hip.NfxHipLinear, "cuda", marks=pytest.mark.skipif(not hip.available(), reason="no ROCm toolchain")),
]


@pytest.mark.parametrize("layer_type,device", BACKENDS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=["nf28", "nf57"])
def test_checkpoint_decode_and_inference(layer_type, device, dtype):
    gen = torch.Generator().manual_seed(5)
    weight = torch.randn(17, 64, dtype=dtype, generator=gen)
    # Force an escape group. Signed zero checks that decode preserves the bits.
    weight[0, :3] = torch.tensor([torch.finfo(dtype).tiny, 4.0, -0.0], dtype=dtype)
    packed, escapes, base = encode(weight)
    assert escapes.numel() > 0
    bias = torch.randn(17, dtype=dtype, generator=gen)
    x = torch.randn(5, 64, dtype=dtype, generator=gen)
    layer = layer_type(packed.to(device), escapes.to(device), base, 64, 17, dtype, bias.to(device))
    # Restore into a layer configured with a different exponent base.
    restored = layer_type(packed.to(device), escapes.to(device), base - 1, 64, 17, dtype, bias.to(device))
    restored.load_state_dict(layer.state_dict())
    bits = torch.int32 if dtype == torch.float32 else torch.int64
    assert torch.equal(restored.decode().cpu().view(bits), weight.view(bits))
    out = restored(x.to(device)).cpu()
    tol = 1e-5 if dtype == torch.float32 else 1e-12
    torch.testing.assert_close(out, x @ weight.T + bias, rtol=tol, atol=tol)


@pytest.mark.parametrize("layer_type,device", BACKENDS[1:])
def test_corrupt_escape_index_rejected_before_forward(layer_type, device):
    weight = torch.ones((2, 8), dtype=torch.float64)
    packed, escapes, base = encode(weight)
    packed[0].zero_()
    packed[0, 8] = 128
    with pytest.raises(ValueError, match="escape index"):
        layer_type(packed.to(device), escapes.to(device), base, 8, 2, weight.dtype)


@pytest.mark.parametrize("layer_type,device", BACKENDS[1:])
def test_large_batch_preserves_dtype_with_autocast(layer_type, device):
    weight = torch.randn(12, 32)
    layer = layer_type.from_weight(weight, device=device)
    x = torch.randn(64, 32, device=device)
    with torch.autocast("cuda", dtype=torch.float16):
        result = layer(x)
    assert result.dtype == torch.float32
    torch.testing.assert_close(result.cpu(), x.cpu() @ weight.T, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("layer_type,device", BACKENDS)
def test_batched_offset_activations(layer_type, device):
    weight = torch.randn(11, 16)
    layer = layer_type.from_weight(weight.to(device))
    x = torch.randn(97, device=device)[1:].view(2, 3, 16)
    torch.testing.assert_close(layer(x).cpu(), x.cpu() @ weight.T, rtol=1e-5, atol=1e-5)
