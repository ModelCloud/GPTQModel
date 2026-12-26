# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Quant-linear forward entry points must not silently misread a strided input.

Every kernel may normalize a non-contiguous activation, honor its strides, or
raise a clear layout error.  It must not return a different number for the
same logical activation merely because the caller passed a view.  These cases
cover the layouts that fused projections and model ports hand to a kernel:
row-strided batches, column-major (transposed) views, a strided last
dimension, a storage offset, and the same shapes at rank 3.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from gptqmodel.quantization import FORMAT
from tests.accelerator_gates import requires_nvidia_cuda


K = 256
N = 128
G = 64
DTYPE = torch.float16


def _sz():
    return torch.rand(N, K // G) * 0.5 + 0.5, torch.randint(0, 15, (N, K // G))


def _gptq(cls, *, device="cuda", dtype=DTYPE, **kwargs):
    linear = nn.Linear(K, N, bias=True)
    module = cls(
        bits=4,
        group_size=G,
        sym=False,
        desc_act=False,
        in_features=K,
        out_features=N,
        bias=True,
        format=FORMAT.GPTQ_V2,
        register_buffers=True,
        **kwargs,
    )
    scales, zeros = _sz()
    module.pack(linear, scales, zeros, torch.arange(K) // G)
    return module.to(device, dtype=dtype).eval()


def _awq(cls, *, dtype=DTYPE, **kwargs):
    linear = nn.Linear(K, N, bias=True)
    module = cls(
        bits=4,
        group_size=G,
        sym=True,
        desc_act=False,
        in_features=K,
        out_features=N,
        bias=True,
        register_buffers=True,
        **kwargs,
    )
    scales, zeros = _sz()
    module.pack(linear, scales, zeros, None)
    return module.to("cuda", dtype=dtype).eval()


def _build_torch():
    from gptqmodel.nn_modules.qlinear.torch import TorchLinear

    return _gptq(TorchLinear)


def _build_triton():
    from gptqmodel.nn_modules.qlinear.tritonv2 import TritonV2Linear

    return _gptq(TritonV2Linear)


def _build_awq():
    from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear

    return _awq(AwqTorchLinear)


def _build_gguf_torch():
    from gptqmodel.nn_modules.qlinear.gguf import GGUFTorchLinear

    linear = nn.Linear(K, N, bias=True)
    module = GGUFTorchLinear(
        bits="q4_0", group_size=-1, sym=True, desc_act=False,
        in_features=K, out_features=N, bias=True, register_buffers=True,
    )
    module.pack_original(linear, None, None)
    return module.to("cuda", dtype=DTYPE).eval()


def _build_nf12():
    from gptqmodel.nn_modules.qlinear.nf12 import NF12Linear

    linear = nn.Linear(K, N, bias=True)
    module = NF12Linear(
        bits=12, in_features=K, out_features=N, bias=True, register_buffers=True,
    )
    module.pack_original(linear)
    return module.to("cuda", dtype=DTYPE).eval()


def _build_fp8():
    from gptqmodel.nn_modules.qlinear.fp8 import TorchFP8Linear
    from tests.fp8_test_utils import pack_fp8_module

    linear = nn.Linear(K, N, bias=True)
    module = TorchFP8Linear(
        bits=8, group_size=-1, sym=True, desc_act=False,
        in_features=K, out_features=N, bias=True, register_buffers=True,
    )
    pack_fp8_module(module, linear)
    return module.to("cuda", dtype=DTYPE).eval()


def _build_marlin():
    from gptqmodel.nn_modules.qlinear.marlin import MarlinLinear

    module = MarlinLinear(
        bits=4, group_size=128, desc_act=False, sym=True,
        in_features=K, out_features=N, bias=True, register_buffers=True,
    ).cuda()
    module.qweight.fill_(0x11111111)
    module.scales.fill_(0.01)
    module.qzeros.zero_()
    module.bias.normal_()
    module.post_init()
    return module.to(dtype=DTYPE).eval()


def _build_gguf_triton():
    from gptqmodel.nn_modules.qlinear.gguf import GGUFTorchLinear
    from gptqmodel.nn_modules.qlinear.gguf_triton import GGUFTritonKernel

    linear = nn.Linear(K, N, bias=True)
    source = GGUFTorchLinear(
        bits="q4_k", group_size=-1, sym=True, desc_act=False,
        in_features=K, out_features=N, bias=True, register_buffers=True,
    )
    source.pack_original(linear, None, None)
    module = GGUFTritonKernel(
        bits="q4_k", group_size=-1, sym=True, desc_act=False,
        in_features=K, out_features=N, bias=True, register_buffers=True,
    )
    module.load_state_dict(source.state_dict(), strict=True)
    return module.to("cuda", dtype=DTYPE).eval()


def _build_gguf_cpp():
    from gptqmodel.nn_modules.qlinear.gguf import GGUFTorchLinear
    from gptqmodel.nn_modules.qlinear.gguf_cpp import GGUFCppKernel

    ok, error = GGUFCppKernel.validate_once()
    if not ok:
        pytest.skip(f"GGUF CPU bridge is unavailable: {error}")
    linear = nn.Linear(K, N, bias=True)
    source = GGUFTorchLinear(
        bits="q4_k", group_size=-1, sym=True, desc_act=False,
        in_features=K, out_features=N, bias=True, register_buffers=True,
    )
    source.pack_original(linear, None, None)
    module = GGUFCppKernel(
        bits="q4_k", group_size=-1, sym=True, desc_act=False,
        in_features=K, out_features=N, bias=True, register_buffers=True,
    )
    module.load_state_dict(source.state_dict(), strict=True)
    return module.eval()


def _build_torch_aten():
    from gptqmodel.nn_modules.qlinear.torch_aten_kernel import TorchAtenLinear

    return _gptq(TorchAtenLinear, device="cpu", dtype=torch.float32)


BUILDERS = {
    "torch": _build_torch,
    "tritonv2": _build_triton,
    "awq_torch": _build_awq,
    "gguf_torch": _build_gguf_torch,
    "nf12": _build_nf12,
    "fp8": _build_fp8,
    "marlin": _build_marlin,
    "gguf_triton": _build_gguf_triton,
    "gguf_cpp": _build_gguf_cpp,
    "torch_aten": _build_torch_aten,
}


def _layouts(x: torch.Tensor):
    rows, width = x.shape
    row_padded = torch.empty(rows * 2, width, device=x.device, dtype=x.dtype)
    row_padded[::2] = x
    row_padded[1::2] = x + 100
    wide = torch.empty(rows, width * 2, device=x.device, dtype=x.dtype)
    wide[:, ::2] = x
    wide[:, 1::2] = x + 100
    offset = torch.cat([torch.zeros(1, width, device=x.device, dtype=x.dtype), x])
    batch = x.reshape(2, 4, width)
    batch_padded = torch.empty(4, 4, width, device=x.device, dtype=x.dtype)
    batch_padded[::2] = batch
    batch_padded[1::2] = batch + 100
    return {
        "row_strided": (row_padded[::2], None),
        "column_major": (x.t().contiguous().t(), None),
        "last_dim_strided": (wide[:, ::2], None),
        "storage_offset": (offset[1:], None),
        "batched": (batch, (2, 4)),
        "batched_row_strided": (batch_padded[::2], (2, 4)),
        "batched_column_major": (
            batch.transpose(1, 2).contiguous().transpose(1, 2),
            (2, 4),
        ),
    }


def _is_layout_error(error: Exception) -> bool:
    text = str(error).lower()
    return any(word in text for word in ("contiguous", "stride", "layout"))


def _assert_layout_contract(module, x: torch.Tensor) -> None:
    base = module(x)
    for name, (view, lead) in _layouts(x).items():
        try:
            output = module(view)
        except (RuntimeError, ValueError, NotImplementedError) as error:
            assert _is_layout_error(error), (
                f"{type(module).__name__} rejected {name} with a non-layout error: {error}"
            )
            continue
        reference = base.reshape(lead + (module.out_features,)) if lead else base
        torch.testing.assert_close(
            output,
            reference,
            rtol=2e-3,
            atol=2e-3,
            msg=lambda msg: f"{type(module).__name__} changed its result for {name}: {msg}",
        )


def _assert_bias_layout(module, x: torch.Tensor) -> None:
    bias = getattr(module, "bias", None)
    if bias is None:
        return
    base = module(x)
    stored = bias.detach().clone()
    padded = torch.empty(stored.numel() * 2, device=stored.device, dtype=stored.dtype)
    padded[::2] = stored
    padded[1::2] = stored + 100
    module.bias = padded[::2]
    try:
        output = module(x)
    except (RuntimeError, ValueError, NotImplementedError) as error:
        assert _is_layout_error(error), (
            f"{type(module).__name__} rejected a strided bias with a non-layout error: {error}"
        )
        return
    torch.testing.assert_close(
        output,
        base,
        rtol=2e-3,
        atol=2e-3,
        msg=lambda msg: f"{type(module).__name__} changed its result for a strided bias: {msg}",
    )


@pytest.mark.cuda
@pytest.mark.parametrize("name", list(BUILDERS))
def test_activation_layout_contract(name):
    if name not in ("gguf_cpp", "torch_aten") and not torch.cuda.is_available():
        pytest.skip("CUDA is required for this kernel")
    if name == "marlin" and not requires_nvidia_cuda():
        pytest.skip("Marlin requires NVIDIA CUDA")
    torch.manual_seed(0)
    module = BUILDERS[name]()
    tensor = next(module.parameters(), None)
    if tensor is None:
        tensor = next(module.buffers(), None)
    device = tensor.device if tensor is not None else torch.device("cpu")
    dtype = torch.float32 if name in ("gguf_cpp", "torch_aten") else DTYPE
    x = torch.randn(8, module.in_features, device=device, dtype=dtype)
    _assert_layout_contract(module, x)
    _assert_bias_layout(module, x)
