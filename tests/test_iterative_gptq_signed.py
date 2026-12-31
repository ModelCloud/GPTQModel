# SPDX-FileCopyrightText: 2026 Junhao Zhang
# SPDX-License-Identifier: Apache-2.0
# GPU=-1
"""Independent oracle for signed steps, including all codes and both FP16 endpoints."""

import pytest
import torch
from torch import nn

from gptqmodel import BACKEND, KERNEL_FEATURE, GPTQConfig
from gptqmodel.models.base import select_in_session_quant_linear
from gptqmodel.nn_modules.qlinear._signed_scales import recover_signed_codes
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.quantization import FORMAT
from gptqmodel.quantization.iterative_gptq import _export_grid
from gptqmodel.utils.importer import hf_select_quant_linear, hf_select_quant_linear_v2, signed_scale_backend
from gptqmodel.utils.model import pack_module


def _linear(bits, signed=True):
    return TorchLinear(
        bits=bits, group_size=128, desc_act=False, sym=True, in_features=256, out_features=32,
        name="proj", format=FORMAT.GPTQ_V2, gptq_signed_scales=signed, compile=False,
    )


def _grid(bits):
    z = 1 << (bits - 1)
    q = torch.arange(256, dtype=torch.int32).repeat(32, 1) % (2 * z)
    idx = torch.arange(256, dtype=torch.int32) // 128
    scales = torch.tensor([[-0.125, 0.25], [0.125, -0.25]]).repeat(16, 1)
    return z, q, idx, scales


@pytest.mark.parametrize("bits", [3, 4])
@pytest.mark.parametrize("pattern", ["negative", "mixed", "positive", "limits"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@torch.no_grad()
def test_signed_grid_round_trip(bits, pattern, dtype, monkeypatch):
    z, q, idx, steps = _grid(bits)
    if pattern == "positive":
        steps = steps.abs()
    elif pattern == "negative":
        steps = -steps.abs()
    elif pattern == "limits":
        steps = steps.sign() * torch.tensor([2.0**-24, 65504 / z])
    centered = (q - z).reshape(32, 2, 128)
    weight, scales, zeros = _export_grid(centered, steps, z, signed=True)
    mirrored, magnitude, reflected = _export_grid(centered, steps, z)
    reference = (q - z) * steps[:, idx]
    assert torch.equal(weight, reference) and torch.equal(mirrored, reference)
    reflected_q = torch.where(steps[:, idx] < 0, (2 * z - 1) - q, q)
    assert torch.equal((reflected_q - reflected[:, idx]) * magnitude[:, idx], reference)
    src = nn.Linear(256, 32, bias=False)
    src.weight.copy_(weight)
    packed = _linear(bits)
    assert pack_module(
        packed, src, name="proj", scales=scales, zeros=zeros, g_idx=idx
    ) == "module.pack_with_codes"
    packed.eval()
    packed.post_init()
    assert torch.equal(packed._unpack_weight_codes().T, q)
    assert torch.equal(packed.unpack_zero_points().T, zeros)
    assert torch.equal(packed.scales.view(torch.int16), steps.T.half().view(torch.int16))
    assert torch.equal(packed.dequantize_weight(dtype=torch.float32).T, reference)

    def unexpected(*args, **kwargs):
        pytest.fail("Signed scales reached an unverified kernel")

    monkeypatch.setattr(packed, "_try_forward_fused", unexpected)
    monkeypatch.setattr(packed, "_try_packed_cuda", unexpected)
    before = {k: v.clone() for k, v in packed.state_dict().items()}
    inputs = torch.eye(256, dtype=dtype)
    for x in (inputs[:0], inputs[:1], inputs):
        out = packed(x)
        assert out.dtype == dtype and torch.equal(out, reference.T[:len(x)].to(dtype))
    for k, v in packed.state_dict().items():
        assert v.dtype == before[k].dtype and torch.equal(v, before[k])


@pytest.mark.parametrize("value", [0.0, -0.0, 2.0**-25, -2.0**-25, 8192, -8192, float("inf"), float("nan")])
def test_invalid_signed_steps(value):
    z, q, idx, scales = _grid(4)
    scales[0, 0] = value
    with pytest.raises(ValueError, match="signed"):
        _linear(4).pack_with_codes(
            nn.Linear(256, 32), scales=scales, zeros=torch.full_like(scales, z), g_idx=idx, codes=q,
        )


def test_no_clipping_or_implicit_sign_policy():
    z, q, idx, scales = _grid(4)
    zeros = torch.full_like(scales, z)
    src = nn.Linear(256, 32, bias=False)
    with pytest.raises(ValueError, match="positive"):
        _linear(4, signed=False).pack_with_codes(src, scales=scales, zeros=zeros, g_idx=idx, codes=q)
    with pytest.raises(ValueError, match="midpoint"):
        _linear(4).pack_with_codes(src, scales=scales, zeros=zeros - 1, g_idx=idx, codes=q)
    with pytest.raises(ValueError, match="contiguous"):
        _linear(4).pack_with_codes(src, scales=scales, zeros=zeros, g_idx=1 - idx, codes=q)
    source = (q - z) * scales[:, idx]
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        assert torch.equal(recover_signed_codes(source.to(dtype), scales, midpoint=z, name="q"), q)
    source[0, 0] = 0.01
    with pytest.raises(ValueError, match="reconstruct"):
        recover_signed_codes(source, scales, midpoint=z, name="q")
    source[0, 0] = 100
    with pytest.raises(ValueError, match="outside"):
        recover_signed_codes(source, scales, midpoint=z, name="q")


def test_signed_backend_gate():
    cfg = GPTQConfig(bits=3, format=FORMAT.GPTQ_V2, iterative={"mode": "signed"})
    assert KERNEL_FEATURE.SIGNED_SCALES in TorchLinear.SUPPORTS
    assert select_in_session_quant_linear(cfg, "cpu") is TorchLinear
    if torch.version.hip is None:
        assert signed_scale_backend(BACKEND.AUTO, "cuda:1") == BACKEND.GPTQ_TORCH
        assert signed_scale_backend(BACKEND.MARLIN, "cuda:0", load_bits=4, dtype=torch.float16) == BACKEND.MARLIN
    for bits, dtype in ((3, torch.float16), (4, torch.bfloat16), (4, None)):
        with pytest.raises(ValueError, match="W4 inference"):
            signed_scale_backend(BACKEND.MARLIN, "cuda:0", load_bits=bits, dtype=dtype)
    for pack in (False, True):
        args = {
            "bits": 3, "group_size": 128, "desc_act": False, "sym": True, "meta": cfg.to_dict()["meta"], "pack": pack,
        }
        with pytest.raises(ValueError, match="GPTQModel.load"):
            hf_select_quant_linear(**args, checkpoint_format="gptq_v2")
        with pytest.raises(ValueError, match="GPTQModel.load"):
            hf_select_quant_linear_v2(**args, format="gptq_v2", quant_method="gptq")
    assert signed_scale_backend(BACKEND.AUTO, "cpu") == BACKEND.GPTQ_TORCH
    for backend, device in [(BACKEND.GPTQ_TORCH, "mps"), (BACKEND.MARLIN, "cuda"), (BACKEND.MARLIN, "cpu")]:
        with pytest.raises(ValueError, match="Torch CPU"):
            signed_scale_backend(backend, device)


@pytest.mark.parametrize("bits", [3, 4])
def test_signed_pack_retry(bits):
    z, q, idx, steps = _grid(bits)
    src = nn.Linear(256, 32, bias=False)
    packed = _linear(bits)
    zeros = torch.full_like(steps, z)
    packed.pack_with_codes(src, scales=steps, zeros=zeros, g_idx=idx, codes=q)
    before = {k: v.clone() for k, v in packed.state_dict().items()}
    changed = 2 * z - 1 - q
    bad = -steps
    bad[0, 0] = torch.nextafter(bad[0, 0], torch.tensor(1.0))
    with pytest.raises(ValueError, match="rounded to FP16"):
        packed.pack_with_codes(src, scales=bad, zeros=zeros, g_idx=idx, codes=changed)
    assert before.keys() == packed.state_dict().keys()
    for key, value in packed.state_dict().items():
        assert torch.equal(value, before[key])
    packed.pack_with_codes(src, scales=-steps, zeros=zeros, g_idx=idx, codes=changed)
    packed.post_init()
    assert torch.equal(packed._unpack_weight_codes().T, changed)
    assert torch.equal(packed.dequantize_weight(dtype=torch.float32).T, (changed - z) * -steps[:, idx])


@pytest.mark.parametrize("bits", [3, 4])
def test_signed_bias_and_storage(bits):
    z, q, idx, steps = _grid(bits)
    packed = TorchLinear(
        bits=bits, group_size=128, desc_act=False, sym=True, in_features=256, out_features=32, bias=True,
        name="proj", format=FORMAT.GPTQ_V2, gptq_signed_scales=True,
    )
    src = nn.Linear(256, 32, bias=True)
    with torch.no_grad():
        src.bias.copy_(torch.arange(32) / 32)
    packed.pack_with_codes(src, scales=steps, zeros=torch.full_like(steps, z), g_idx=idx, codes=q)
    packed.eval()
    packed.post_init()
    weight = (q.double() - z) * steps.double()[:, idx]
    x = torch.arange(256).remainder(11).float()[None, :] / 16
    expected = x.double() @ weight.T + src.bias.detach().double()
    for _ in range(2):
        torch.testing.assert_close(packed(x), expected.float(), rtol=0, atol=0)
        assert torch.equal(src.bias, packed.bias)
        for tensor in (*packed.buffers(), *packed.parameters(), *vars(packed).values()):
            if isinstance(tensor, torch.Tensor):
                assert tensor.numel() < q.numel()
