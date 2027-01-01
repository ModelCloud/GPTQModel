# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GGUF must keep finite bias-cancelled dot products that overflow FP32."""

from __future__ import annotations

import pytest
import torch

from gptqmodel.nn_modules.qlinear import gguf_triton as gguf_triton_module
from gptqmodel.nn_modules.qlinear.gguf import GGUFTorchLinear, _dequantize_gguf_tensor_numpy
from gptqmodel.nn_modules.qlinear.gguf_triton import GGUFTritonKernel


requires_triton_cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or not gguf_triton_module.triton_available(),
    reason="CUDA and Triton are required",
)


def _source(
    bits: str,
    *,
    in_features: int = 256,
    out_features: int = 4,
    seed: int | None = None,
):
    linear = torch.nn.Linear(
        in_features, out_features, bias=True, dtype=torch.float32
    )
    with torch.no_grad():
        if seed is None:
            linear.weight.fill_(1)
        else:
            generator = torch.Generator().manual_seed(seed)
            linear.weight.normal_(0, 0.5, generator=generator)
        linear.bias.zero_()
    source = GGUFTorchLinear(
        bits=bits,
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        register_buffers=False,
    )
    source.pack_original(linear, scales=None, zeros=None)
    source.post_init()
    return source


def _triton_pair(
    bits: str,
    *,
    in_features: int = 256,
    out_features: int = 4,
    seed: int | None = None,
):
    source = _source(
        bits,
        in_features=in_features,
        out_features=out_features,
        seed=seed,
    )
    module = GGUFTritonKernel(
        bits=bits,
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        register_buffers=True,
    )
    module.load_state_dict(source.state_dict(), strict=True)
    return source, module.to("cuda").eval()


def _dense_weight(source: GGUFTorchLinear) -> torch.Tensor:
    return torch.from_numpy(
        _dequantize_gguf_tensor_numpy(
            source.qweight.cpu().numpy(), source.gguf_tensor_qtype
        )
    ).to(dtype=torch.float64)


def _overflow_input(dense: torch.Tensor, *, device, dtype=torch.bfloat16):
    """Return ``(x, dot, target)`` whose FP32 dot overflows but is cancellable.

    At ``2**120`` a unit Q4_K/Q5_K/Q1_0 weight crosses the FP32 maximum. Q6_K
    decodes slightly below 1.0, so step the activation up until the dot
    overflows and keep the target at ``2**121`` so the FP32 bias still fits.
    """

    x = torch.full((1, 256), 2.0**120, dtype=dtype, device=device)
    dot = x.double() @ dense.T
    target = 2.0**120
    if dot[0, 0].item() <= torch.finfo(torch.float32).max:
        # 1.004 rounds to the next BF16 value above 2**120 and stays below
        # the FP32 bias limit for FP32 inputs.
        x = torch.full((1, 256), 2.0**120 * 1.004, dtype=dtype, device=device)
        dot = x.double() @ dense.T
        target = 2.0**121
    assert dot[0, 0].item() > torch.finfo(torch.float32).max
    assert abs(dot[0, 0].item() - target) < torch.finfo(torch.float32).max
    return x, dot, target


def _random_overflow_case(bits: str):
    """Build a random-weight layer whose row 1 dot overflows at column ``j0``."""

    in_features = 300
    out_features = 300
    source, module = _triton_pair(
        bits,
        in_features=in_features,
        out_features=out_features,
        seed=0,
    )
    dense = _dense_weight(source).to("cuda")[:, :in_features].contiguous()
    l1 = dense.abs().sum(dim=1)
    j0 = int(l1.argmax())
    signs = torch.where(dense[j0] >= 0, 1.0, -1.0)
    fp32_max = torch.finfo(torch.float32).max
    x_mag_t = torch.tensor(1.01 * fp32_max / l1[j0].item(), dtype=torch.bfloat16)
    while x_mag_t.double().item() * l1[j0].item() <= fp32_max:
        x_mag_t = torch.nextafter(
            x_mag_t, torch.tensor(float("inf"), dtype=torch.bfloat16)
        )
    x = torch.zeros((2, in_features), dtype=torch.bfloat16, device="cuda")
    x[0] = 1.0
    x[1] = signs.to(torch.bfloat16) * x_mag_t.to("cuda")
    dot = x.double() @ dense.T
    assert dot[1, j0].item() > fp32_max
    bias = torch.zeros(out_features, dtype=torch.float32, device="cuda")
    bias[j0] = -0.5 * dot[1, j0].item()
    assert torch.isfinite(bias).all()
    module.bias.copy_(bias)
    return module, x, dot, bias, j0


@pytest.mark.parametrize("bits", ["q4_k", "q5_k", "q6_k", "q1_0"])
def test_bf16_finite_bias_cancels_fp32_overflow(bits):
    source = _source(bits)
    dense = _dense_weight(source)
    x, dot, target = _overflow_input(dense, device="cpu")
    source.bias.fill_(-(dot[0, 0].item() - target))
    expected = (dot + source.bias.double()).to(torch.bfloat16)

    with torch.inference_mode():
        out = source(x)

    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, expected, rtol=2e-2, atol=0.0)


def test_nonfinite_input_keeps_the_nonfinite_result():
    source = _source("q4_k")
    x = torch.full((1, 256), float("inf"), dtype=torch.bfloat16)
    with torch.inference_mode():
        out = source(x)
    assert not torch.isfinite(out).any()


def test_finite_input_is_unchanged():
    source = _source("q4_k")
    x = torch.ones((1, 256), dtype=torch.bfloat16)
    expected_dense = _dense_weight(source)
    expected = (x.double() @ expected_dense.T).to(torch.bfloat16)
    with torch.inference_mode():
        out = source(x)
    assert torch.equal(out, expected)


@pytest.mark.cuda
@requires_triton_cuda
@pytest.mark.parametrize("bits", ["q4_k", "q5_k", "q6_k", "q1_0"])
def test_triton_bf16_finite_bias_cancels_fp32_overflow(bits):
    source, module = _triton_pair(bits)
    dense = _dense_weight(source).to("cuda")
    x, dot, target = _overflow_input(dense, device="cuda")
    module.bias.fill_(-(dot[0, 0].item() - target))

    with torch.inference_mode():
        raw_dot = module._forward_triton(
            x.float(), output_dtype=torch.float32, wide_dot=True
        )
        out = module(x)

    # The matmul output itself overflows FP32; the repaired epilogue must
    # return the finite bias-cancelled result.
    assert not torch.isfinite(raw_dot).any()
    assert torch.isfinite(out).all()
    assert out.dtype == torch.bfloat16
    expected = (dot + module.bias.double()).to(torch.bfloat16)
    assert torch.equal(out, expected)


@pytest.mark.cuda
@requires_triton_cuda
@pytest.mark.parametrize("bits", ["q4_k", "q5_k", "q6_k", "q1_0"])
def test_triton_fp32_finite_bias_cancels_fp32_overflow(bits):
    source, module = _triton_pair(bits)
    dense = _dense_weight(source).to("cuda")
    x, dot, target = _overflow_input(dense, device="cuda", dtype=torch.float32)
    module.bias.fill_(-(dot[0, 0].item() - target))

    with torch.inference_mode():
        out = module(x)

    expected = (dot + module.bias.double()).to(torch.float32)
    assert torch.isfinite(out).all()
    assert out.dtype == torch.float32
    assert torch.equal(out, expected)


@pytest.mark.cuda
@requires_triton_cuda
@pytest.mark.parametrize("bits", ["q4_k", "q5_k", "q6_k", "q1_0"])
def test_triton_finite_outputs_match_torch_bias_cast(bits):
    _, module = _triton_pair(bits)
    torch.manual_seed(0)
    x = torch.randn(5, 256, device="cuda", dtype=torch.bfloat16)

    with torch.inference_mode():
        dot = module._forward_triton(
            x.float(), output_dtype=torch.float32, wide_dot=True
        )
        bias = module.bias.to(device="cuda").contiguous()
        finite_reference = (dot + bias.float()).to(x.dtype)
        actual = module(x)

    assert torch.isfinite(actual).all()
    assert actual.dtype == x.dtype
    assert torch.equal(actual, finite_reference)


@pytest.mark.cuda
@requires_triton_cuda
@pytest.mark.parametrize("bits", ["q4_k", "q5_k", "q6_k", "q1_0"])
@pytest.mark.parametrize("fallback", [False, True])
def test_triton_repair_matches_dense_oracle(bits, fallback, monkeypatch):
    if fallback:
        monkeypatch.setattr(gguf_triton_module.gguf_bias_cuda, "supported", lambda _: False)
    module, x, dot, bias, j0 = _random_overflow_case(bits)

    with torch.inference_mode():
        raw = module._forward_triton(
            x.float().contiguous(), output_dtype=torch.float32, wide_dot=True
        )
        out = module(x)
        finite_reference = (raw + bias.float()).to(x.dtype)

    expected = (dot + bias.double()).to(torch.bfloat16)
    repaired = ~torch.isfinite(raw)
    assert repaired[1, j0]
    assert torch.isfinite(out[1, j0])
    assert out.dtype == x.dtype
    assert torch.equal(out[~repaired], finite_reference[~repaired])
    assert torch.equal(out[repaired], expected[repaired])


@pytest.mark.cuda
@requires_triton_cuda
@pytest.mark.parametrize("bits", ["q4_k", "q5_k", "q6_k", "q1_0"])
@pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan")])
def test_triton_nonfinite_input_keeps_nonfinite_result(bits, value):
    _, module = _triton_pair(bits)
    x = torch.full((1, 256), value, dtype=torch.bfloat16, device="cuda")
    with torch.inference_mode():
        out = module(x)
    assert not torch.isfinite(out).any()


@pytest.mark.cuda
@requires_triton_cuda
@pytest.mark.parametrize("bits", ["q4_k", "q5_k", "q6_k", "q1_0"])
def test_triton_overflow_repair_replays_inside_cuda_graph(bits):
    source, module = _triton_pair(bits)
    dense = _dense_weight(source).to("cuda")
    x, dot, target = _overflow_input(dense, device="cuda")
    module.bias.fill_(-(dot[0, 0].item() - target))

    with torch.inference_mode():
        eager = module(x)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = module(x)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(captured, eager)

        # The captured kernel must read the live input and bias and repair the
        # new overflow without a host synchronization.
        x.mul_(1.0078125)
        dot2 = x.double() @ dense.T
        assert dot2[0, 0].item() > torch.finfo(torch.float32).max
        target2 = dot2[0, 0] * 0.5
        module.bias.fill_(-(dot2[0, 0].item() - target2.item()))
        eager2 = module(x)
        graph.replay()
        torch.cuda.synchronize()
        expected2 = (dot2 + module.bias.double()).to(torch.bfloat16)

    assert torch.equal(captured, eager2)
    assert torch.equal(captured, expected2)


@pytest.mark.cuda
@requires_triton_cuda
@pytest.mark.parametrize("fallback", [False, True])
def test_triton_q1_0_u32_layout_repair(monkeypatch, fallback):
    if fallback:
        monkeypatch.setattr(gguf_triton_module.gguf_bias_cuda, "supported", lambda _: False)
    module, x, dot, bias, j0 = _random_overflow_case("q1_0")
    x_work = x.float().contiguous()

    with torch.inference_mode():
        raw_dot = module._forward_triton(
            x_work, output_dtype=torch.float32, wide_dot=True
        )

    # Build the SM80 word layout from the byte layout this GPU cached.
    cache = module._get_triton_cache(x.device, wide_dot=True)
    words = cache["sign_bytes"].to(torch.int32)
    sign_words = (
        words[:, 0::4, :]
        | torch.bitwise_left_shift(words[:, 1::4, :], 8)
        | torch.bitwise_left_shift(words[:, 2::4, :], 16)
        | torch.bitwise_left_shift(words[:, 3::4, :], 24)
    ).contiguous()
    u32_cache = dict(cache)
    u32_cache["use_u32"] = True
    u32_cache["sign_words"] = sign_words
    monkeypatch.setattr(
        gguf_triton_module,
        "_select_q1_0_g128_u32_fixed_launch_config",
        lambda **kwargs: {
            "BLOCK_SIZE_M": 16,
            "BLOCK_SIZE_N": 32,
            "num_warps": 4,
            "num_stages": 2,
        },
    )

    with torch.inference_mode():
        out = module._bias_epilogue(raw_dot, x_work, bias, u32_cache, torch.bfloat16)

    repaired = ~torch.isfinite(raw_dot)
    expected = (dot + bias.double()).to(torch.bfloat16)
    assert repaired[1, j0]
    assert torch.isfinite(out[1, j0])
    assert out.dtype == torch.bfloat16
    assert torch.equal(out[repaired], expected[repaired])


@pytest.mark.cuda
@requires_triton_cuda
@pytest.mark.parametrize("bits", ["q4_k", "q5_k", "q6_k", "q1_0"])
@pytest.mark.parametrize("rows", [1, 128])
@pytest.mark.parametrize("operand", ["activation", "bias", "biasless"])
@torch.inference_mode()
def test_triton_logical_negative_views(bits, rows, operand):
    _, module = _triton_pair(bits)
    x = torch.ones(rows, 256, device="cuda", dtype=torch.float32)
    if operand == "biasless":
        module.bias = None
    if operand == "bias":
        module.bias.fill_(3)
        module.bias = torch._neg_view(module.bias)
    else:
        x = torch._neg_view(x)
    actual = module(x)
    if module.bias is not None:
        module.bias = module.bias.resolve_neg()
    expected = module(x.resolve_neg())
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
