# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native scratch reuse must finish before a single adapter sees the biased base."""

import pytest
import torch

from tests.kernels.test_fp8_lean_tile_scratch import _make_kernel


pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required"),
]


class _RankOne:
    calls = 0

    def apply(self, *, x, out):
        self.calls += 1
        assert x.dtype == out.dtype
        return out.float() + x[..., :1].reshape(*out.shape[:-1], 1).float()


@torch.inference_mode()
def _check(layer, x, base, *, narrow=False):
    adapter = _RankOne()
    layer.adapter = adapter
    actual = layer(x)
    assert adapter.calls == 1
    expected = base.float() + x[..., :1].float()
    if narrow:
        expected = expected.to(x.dtype)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_fp8_adapter_across_lean_output_tiles():
    if not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 required")
    bias = torch.arange(8192, dtype=torch.float32).remainder(13)
    layer = _make_kernel(8192, 128, scale=1.0, bias=bias)
    x = torch.ones((2, 1024, 128), dtype=torch.bfloat16, device="cuda")
    _check(layer, x, (bias.cuda() + 128).expand(2, 1024, -1))


def test_awq_triton_adapter_after_bias():
    pytest.importorskip("triton")
    from gptqmodel.nn_modules.qlinear.gemm_awq_triton import AwqGEMMTritonLinear

    layer = AwqGEMMTritonLinear(
        bits=4, group_size=128, sym=False, desc_act=False, in_features=128, out_features=256,
        bias=True, dtype=torch.float16, register_buffers=True,
        schedule={"path": "fused", "split_k_iters": 1},
    ).cuda().eval()
    layer.scales.fill_(0.5)
    layer.qweight.fill_(0x33333333)
    layer.qzeros.fill_(0x11111111)
    # Midpoint rounds to 130 in FP16 before the adapter widens the base.
    layer.bias = torch.full((256,), 2.0625, dtype=torch.float32, device="cuda")
    layer.post_init()
    x = torch.ones((2, 4, 128), dtype=torch.float16, device="cuda")
    _check(layer, x, torch.full((2, 4, 256), 130., device=x.device))


def test_qqq_adapter_sees_original_strided_activations():
    from gptqmodel.nn_modules.qlinear.qqq import QQQLinear
    from gptqmodel.utils.qqq import qqq_runtime_available, qqq_runtime_error
    from tests.kernels.test_qqq_strided_activation_4740 import _build, _column_strided

    if not qqq_runtime_available():
        pytest.skip(qqq_runtime_error() or "QQQ CUDA runtime unavailable")
    layer = _build(QQQLinear)
    x = _column_strided(16).view(2, 8, -1)
    with torch.inference_mode():
        base = layer(x.contiguous())
    _check(layer, x, base, narrow=True)


@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("rows", [1, 32])
@torch.inference_mode()
def test_awq_gemv_fused_and_pending_bias_precede_adapter_once(fast, rows):
    from tests.kernels.test_awq_native_bias_scratch import _gemv_fast_module, _gemv_module, _require_runtime

    _require_runtime()
    build = _gemv_fast_module if fast else _gemv_module
    layer, *_ = build(1024, 1024, torch.float32)
    x = torch.zeros(1, rows, 1024, dtype=torch.float16, device="cuda")
    # Exactly halfway between FP16 values. The adapter must see the rounded base.
    storage = torch.full((1024, 2), 130.0625, device=x.device, dtype=torch.float32)
    for bias in (storage[:, 0].contiguous(), storage[:, 0].double(), None):
        layer.bias = bias
        _check(layer, x, torch.full_like(x, 0 if bias is None else 130))
