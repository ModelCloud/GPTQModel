# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Streaming TorchLinear decode must use the forward's activation dtype."""

from contextlib import nullcontext

import pytest
import torch

from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.quantization import FORMAT


_K = 32
_N = 128


def _module(weight, scale, *, bias=None, dtype=torch.float32):
    linear = torch.nn.Linear(_K, _N, bias=bias is not None, dtype=torch.float32)
    with torch.no_grad():
        linear.weight.fill_(weight)
        if bias is not None:
            linear.bias.fill_(bias)
    module = TorchLinear(
        bits=4,
        group_size=_K,
        sym=False,
        desc_act=False,
        in_features=_K,
        out_features=_N,
        bias=bias is not None,
        format=FORMAT.GPTQ_V2,
    )
    with torch.no_grad():
        module.pack_block(
            linear,
            torch.full((_N, 1), scale, dtype=dtype),
            torch.zeros((_N, 1), dtype=dtype),
            torch.zeros(_K, dtype=torch.int32),
        )
    module.qzero_format(2)
    module._init_wf_unsqueeze_buffers()
    return module.eval()


def _run_streaming_cpu(module, monkeypatch, x):
    module.enable_streaming(True, tile_cols=64)

    class Stream:
        def wait_stream(self, other):
            pass

        def wait_event(self, event):
            pass

    class Event:
        def record(self, stream):
            pass

    compute = Stream()
    dequant = Stream()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda **kwargs: compute)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda tensor, stream: None)
    monkeypatch.setattr(module, "_stream_get_dequant_stream", lambda device: dequant)

    with torch.inference_mode():
        return module._forward_streaming(x, (x.shape[0], _N))


def test_streaming_cancelling_bias_uses_fp32_activation_dtype(monkeypatch):
    weight = 15 * (1 + 1 / 1024)
    scale = 1 + 1 / 1024
    x = torch.full((1, _K), 32.0, dtype=torch.float32)
    module = _module(weight, scale, bias=-15375.0)

    actual = _run_streaming_cpu(module, monkeypatch, x)
    oracle = torch.zeros((1, _N), dtype=torch.float32)

    torch.testing.assert_close(actual, oracle, rtol=0, atol=0)


def test_streaming_bf16_activation_decodes_in_activation_dtype(monkeypatch):
    scale = 0.0333251953125
    weight = scale * 3
    x = torch.zeros((1, _K), dtype=torch.bfloat16)
    x[0, 0] = 1
    module = _module(weight, scale, dtype=torch.float16)

    actual = _run_streaming_cpu(module, monkeypatch, x)
    expected_weight = torch.tensor(scale, dtype=torch.bfloat16) * 3
    oracle = expected_weight.expand(_N).reshape(1, _N)

    torch.testing.assert_close(actual, oracle, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA streaming required")
def test_cuda_streaming_matches_eager_and_fp64_oracle():
    weight = 15 * (1 + 1 / 1024)
    scale = 1 + 1 / 1024
    x = torch.full((1, _K), 32.0, dtype=torch.float32, device="cuda")
    module = _module(weight, scale, bias=-15375.0).to("cuda").eval()
    module.enable_streaming(True, tile_cols=64)
    assert module._should_use_streaming(x)

    with torch.inference_mode():
        streaming = module(x)
        module.enable_streaming(False)
        eager = module(x)

    decoded = torch.full((_K, _N), weight, dtype=torch.float64, device="cuda")
    oracle = (x.double() @ decoded - 15375.0).to(torch.float32)

    torch.testing.assert_close(streaming, eager, rtol=0, atol=0)
    torch.testing.assert_close(streaming, oracle, rtol=0, atol=0)
