# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GGUF Triton biased forward must not hold extra full activation/output planes.

The biased path used to widen the activation to FP32 and write the matmul to a
second FP32 output before adding the bias into the public dtype.  On a
4096 x 4096 prefill that kept two additional full-size planes live.  This test
pins the transient allocation to the final output and checks the result against
an independent NumPy GGUF decoder plus an FP64 Torch dot product.
"""

from __future__ import annotations

import pytest
import torch

from gptqmodel.nn_modules.qlinear import gguf_triton as gguf_triton_module
from gptqmodel.nn_modules.qlinear.gguf import (
    GGUFTorchLinear,
    _dequantize_gguf_tensor_numpy,
)
from gptqmodel.nn_modules.qlinear.gguf_triton import GGUFTritonKernel


MIB = 1024 * 1024
requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA or ROCm GPU required"
)


def _source(
    in_features: int, out_features: int, bits: str = "q4_k", std: float = 0.001
) -> GGUFTorchLinear:
    torch.manual_seed(4811)
    linear = torch.nn.Linear(
        in_features, out_features, bias=True, dtype=torch.float32
    )
    with torch.no_grad():
        # Keep outputs well inside the narrow dtypes' rounding grid so the
        # independent oracle check is not dominated by the final cast.
        linear.weight.normal_(mean=0.0, std=std)
        linear.bias.normal_(mean=0.0, std=0.1)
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


def _module(
    source: GGUFTorchLinear,
    in_features: int,
    out_features: int,
    bits: str = "q4_k",
) -> GGUFTritonKernel:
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
    return module.to("cuda").eval()


def _peak_forward(fn):
    with torch.inference_mode():
        for _ in range(2):
            warm = fn()
        del warm
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        actual = fn()
        torch.cuda.synchronize()
        peak_delta = torch.cuda.max_memory_allocated() - baseline
    return actual, peak_delta


@requires_cuda
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("bits", "dtype"),
    [
        ("q4_k", torch.bfloat16),
        ("q4_k", torch.float32),
        ("q5_k", torch.float16),
    ],
)
def test_biased_prefill_peak_is_one_output_plane(bits, dtype):
    rows, in_features, out_features = 256, 4096, 4096
    source = _source(in_features, out_features, bits=bits)
    module = _module(source, in_features, out_features, bits=bits)
    x = torch.randn(rows, in_features, device="cuda", dtype=dtype)
    actual, peak_delta = _peak_forward(lambda: module(x))

    output_bytes = rows * out_features * dtype.itemsize
    limit = output_bytes + MIB
    assert peak_delta <= limit, (
        f"{dtype}: biased forward peaked {peak_delta / MIB:.2f} MiB above "
        f"baseline for a {output_bytes / MIB:.2f} MiB output"
    )

    # Independent NumPy GGUF decode + FP64 Torch dot product and FP32 bias add.
    dense = torch.from_numpy(
        _dequantize_gguf_tensor_numpy(
            source.qweight.detach().cpu().numpy(), module.gguf_tensor_qtype
        )
    ).to(device="cuda", dtype=torch.float64)
    expected = (x.double() @ dense.T + module.bias.double()).to(dtype)
    torch.testing.assert_close(
        actual, expected, rtol=2e-3, atol=2e-3
    )
    assert actual.dtype == dtype
    assert actual.shape == (rows, out_features)


@requires_cuda
@pytest.mark.cuda
@pytest.mark.parametrize("bits", ["q6_k", "q1_0"])
def test_fp32_two_stage_bias_adds_in_place(bits):
    rows, in_features, out_features = 128, 1024, 1024
    source = _source(in_features, out_features, bits=bits, std=0.02)
    module = _module(source, in_features, out_features, bits=bits)
    x = torch.randn(rows, in_features, device="cuda", dtype=torch.float32)
    actual, peak_delta = _peak_forward(lambda: module(x))

    output_bytes = rows * out_features * torch.float32.itemsize
    limit = output_bytes + MIB // 4
    assert peak_delta <= limit, (
        f"{bits}: FP32 biased forward peaked {peak_delta / MIB:.2f} MiB above "
        f"baseline for a {output_bytes / MIB:.2f} MiB output"
    )

    dense = torch.from_numpy(
        _dequantize_gguf_tensor_numpy(
            source.qweight.detach().cpu().numpy(), module.gguf_tensor_qtype
        )
    ).to(device="cuda", dtype=torch.float64)
    expected = (x.double() @ dense.T + module.bias.double()).to(torch.float32)
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)
    assert actual.dtype == torch.float32


@requires_cuda
@pytest.mark.cuda
@pytest.mark.parametrize("bits", ["q6_k", "q1_0"])
def test_fp32_in_place_bias_replays_in_cuda_graph(bits):
    in_features, out_features = 256, 64
    source = _source(in_features, out_features, bits=bits, std=0.02)
    module = _module(source, in_features, out_features, bits=bits)
    x = torch.randn(4, in_features, device="cuda", dtype=torch.float32)

    with torch.inference_mode():
        expected = module(x)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = module(x)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(captured, expected)

        x.mul_(1.25)
        expected = module(x)
        graph.replay()
        torch.cuda.synchronize()
    assert torch.equal(captured, expected)


@requires_cuda
@pytest.mark.cuda
def test_sm80_u32_bf16_prefill_peak_is_one_output_plane(monkeypatch):
    monkeypatch.setattr(
        gguf_triton_module, "_cuda_device_capability", lambda _device: (8, 0)
    )
    rows = 128
    in_features, out_features = 2048, 1024
    source = _source(in_features, out_features, bits="q1_0_g128", std=0.02)
    module = _module(source, in_features, out_features, bits="q1_0_g128")
    x = torch.randn(rows, in_features, device="cuda", dtype=torch.bfloat16)
    actual, peak_delta = _peak_forward(lambda: module(x))

    cache = module._get_triton_cache(x.device)
    assert cache["use_u32"] is True
    output_bytes = rows * out_features * torch.bfloat16.itemsize
    limit = output_bytes + MIB
    assert peak_delta <= limit, (
        f"SM80 u32 BF16 prefill peaked {peak_delta / MIB:.2f} MiB above "
        f"baseline for a {output_bytes / MIB:.2f} MiB output"
    )

    dense = torch.from_numpy(
        _dequantize_gguf_tensor_numpy(
            source.qweight.detach().cpu().numpy(), module.gguf_tensor_qtype
        )
    ).to(device="cuda", dtype=torch.float64)
    expected = (
        x.double() @ dense.T + module.bias.double()
    ).to(torch.bfloat16)
    # One BF16 ULP at this output scale is ~0.0078; allow the mandatory
    # public-dtype rounding rather than an FP32-scale tolerance.
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
    assert actual.dtype == torch.bfloat16
