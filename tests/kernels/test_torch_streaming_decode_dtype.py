# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""TorchLinear decode must preserve stored scales until multiplication."""

import pytest
import torch

from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.quantization import FORMAT
from gptqmodel.utils.backend_config import TorchConfig


_K = 32
_N = 160


def _module(weight, scale, *, bias=None, bits=4):
    linear = torch.nn.Linear(_K, _N, bias=bias is not None, dtype=torch.float32)
    with torch.no_grad():
        linear.weight.fill_(weight)
        if bias is not None:
            linear.bias.fill_(bias)
    module = TorchLinear(
        bits=bits,
        group_size=_K,
        sym=False,
        desc_act=False,
        in_features=_K,
        out_features=_N,
        bias=bias is not None,
        format=FORMAT.GPTQ_V2,
        backend=TorchConfig(triton_dequant=False, rocm_gemv=False, rocm_gemm=False),
    )
    with torch.no_grad():
        module.pack_block(
            linear,
            torch.full((_N, 1), scale),
            torch.zeros((_N, 1)),
            torch.zeros(_K, dtype=torch.int32),
        )
    module.qzero_format(2)
    module._init_wf_unsqueeze_buffers()
    return module.eval()


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required"),
        ),
    ],
)
@pytest.mark.parametrize(
    "scale",
    [
        pytest.param(1.0, id="exact-scale"),
        pytest.param(1 + 4 / 1024, id="lossy-scale-cast"),
        pytest.param(1 + 3 / 1024, id="double-rounding"),
    ],
)
@pytest.mark.parametrize("bits", [2, 4, 8])
@pytest.mark.parametrize("rows", [1, 512])
def test_decode_preserves_fp16_scale_for_bf16_activations(device, scale, bits, rows):
    # With code 3, either rounding the scale early or rounding the product
    # in FP16 first can round the BF16 weight in the wrong direction.
    module = _module(scale * 3, scale, bits=bits).to(device)
    assert module.scales.dtype is torch.float16
    x = torch.zeros((rows, _K), dtype=torch.bfloat16, device=device)
    x[:, 0] = 1
    oracle = (torch.tensor(scale, dtype=torch.float64) * 3).to(x.dtype)
    oracle = oracle.expand(rows, _N).to(device)

    with torch.inference_mode():
        if device == "cuda":
            module.enable_streaming(True, tile_cols=64)
            assert module._should_use_streaming(x)
            torch.testing.assert_close(module(x), oracle, rtol=0, atol=0)
            module.enable_streaming(False)
        torch.testing.assert_close(module(x), oracle, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU streaming required")
def test_gpu_streaming_matches_eager_and_fp64_oracle():
    weight = 15 * (1 + 1 / 1024)
    scale = 1 + 1 / 1024
    x = torch.full((1, _K), 32.0, dtype=torch.float32, device="cuda")
    module = _module(weight, scale, bias=-15375.0).to("cuda").eval()
    module.enable_streaming(True, tile_cols=64)
    with torch.inference_mode():
        assert module._should_use_streaming(x)
        streaming = module(x)
        module.enable_streaming(False)
        eager = module(x)

    decoded = torch.full((_K, _N), weight, dtype=torch.float64, device="cuda")
    oracle = (x.double() @ decoded - 15375.0).to(torch.float32)

    torch.testing.assert_close(streaming, eager, rtol=0, atol=0)
    torch.testing.assert_close(streaming, oracle, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU streaming required")
def test_out_of_range_weight_uses_wide_fallback():
    module = _module(15.0, 1.0)
    module.scales.fill_(8192.0)
    module = module.to("cuda").enable_streaming(True, tile_cols=64)
    x = torch.zeros((1, _K), dtype=torch.float16, device="cuda")
    x[0, 0] = 0.125

    with torch.inference_mode():
        assert not module._should_use_streaming(x)
        actual = module(x)

    # 15 * 8192 overflows FP16 as a weight, while its contribution fits.
    expected = torch.full_like(actual, 15 * 8192 * 0.125)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
