# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bound the QQQ Torch fallback INT8 weight-plane expansion.

``QQQTorchLinear._int8_weight_for_forward`` builds one transient INT8 weight
plane for the integer GEMM.  The grouped path used to materialise a full-size
FP32 plane next to the UINT8 codes and the INT8 result, peaking at six bytes
per weight.  The row-chunked path keeps one INT8 output while unpacking and
scaling bounded row slices, and must produce the same bits.
"""

from __future__ import annotations

import weakref

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

import gptqmodel.nn_modules.qlinear.qqq as qqq_module
from gptqmodel.nn_modules.qlinear.qqq import QQQTorchLinear


MIB = 1024 * 1024


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live bytes of tensors produced by Torch ops during one call."""

    def __init__(self, ignore=()):
        super().__init__()
        self._refs = {}
        self.peak = 0
        self._ignore = {
            tensor.untyped_storage().data_ptr()
            for tensor in ignore
            if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
        }

    def _clean(self):
        for ptr in [p for p, (ref, _) in self._refs.items() if ref() is None]:
            del self._refs[ptr]

    def _track(self, result):
        if isinstance(result, torch.Tensor):
            items = [result]
        elif isinstance(result, (tuple, list)):
            items = [item for item in result if isinstance(item, torch.Tensor)]
        else:
            items = []
        self._clean()
        for tensor in items:
            if tensor.numel() == 0:
                continue
            storage = tensor.untyped_storage()
            ptr = storage.data_ptr()
            if ptr in self._refs or ptr in self._ignore:
                continue
            self._refs[ptr] = (weakref.ref(storage), storage.nbytes())

    def live_bytes(self):
        self._clean()
        return sum(size for _, size in self._refs.values())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        self.peak = max(self.peak, self.live_bytes())
        return result


def _build(
    *,
    in_features: int = 1024,
    out_features: int = 4096,
    group_size: int = 128,
    dtype: torch.dtype = torch.float16,
) -> QQQTorchLinear:
    torch.manual_seed(730 + in_features + out_features + group_size)
    linear = torch.nn.Linear(in_features, out_features, bias=False, dtype=torch.float16)
    with torch.no_grad():
        linear.weight.normal_(0, 0.05)
    module = QQQTorchLinear(
        bits=4,
        group_size=group_size,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        register_buffers=False,
    )
    if module.group_size == in_features:
        scales = torch.rand(out_features, 1, dtype=torch.float16) * 0.02 + 0.005
        module.pack(linear, scales)
    else:
        scales = (
            torch.rand(out_features, in_features // group_size, dtype=torch.float16)
            * 0.02
            + 0.005
        )
        s_extra = torch.rand(out_features, dtype=torch.float32) * 0.002 + 0.001
        module.pack(linear, scales, s_extra)
    module.post_init()
    return module.to(dtype=dtype).eval()


def _full_plane_oracle(module: QQQTorchLinear) -> torch.Tensor:
    """Independent full-plane INT8 weight the chunked path must match bit for bit."""

    codes = module._unpack_weight_codes()
    if module.group_size == module.in_features:
        signed = codes.to(torch.int8)
        signed.bitwise_xor_(8)
        signed.sub_(8)
        return signed.mul_(16)
    s_group = module._unpermute_scales(
        module._checkpoint_scale("s_group"), module._scale_perm_i
    ).to(torch.float32)
    groups = module.in_features // module.group_size
    weight = codes.to(torch.float32)
    weight.sub_(8.0)
    weight = weight.reshape(groups, module.group_size, module.out_features)
    weight.mul_(s_group.reshape(groups, 1, module.out_features))
    weight = weight.reshape(module.in_features, module.out_features)
    return weight.round_().clamp_(-128.0, 127.0).to(torch.int8)


@pytest.mark.parametrize("group_size", [-1, 128])
def test_int8_weight_chunking_matches_full_plane_oracle(group_size, monkeypatch):
    # A 512K-element budget forces 8 row chunks over this 4M-element layer.
    monkeypatch.setattr(
        qqq_module, "_INT8_WEIGHT_CHUNK_ELEMENTS", 512 * 1024, raising=False
    )
    module = _build(group_size=group_size)
    assert module._int8_weight_chunk_rows() < module.in_features

    actual = module._int8_weight_for_forward()
    expected = _full_plane_oracle(module)

    assert actual.dtype is torch.int8
    assert actual.shape == (module.in_features, module.out_features)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("group_size", [-1, 128])
def test_int8_weight_small_layer_keeps_single_pass(group_size):
    module = _build(in_features=256, out_features=256, group_size=group_size)
    assert module._int8_weight_chunk_rows() == module.in_features
    actual = module._int8_weight_for_forward()
    assert torch.equal(actual, _full_plane_oracle(module))


def test_int8_weight_chunking_bounds_grouped_fallback_scratch(monkeypatch):
    """A 1024 x 4096 grouped layer must not hold codes, FP32 and INT8 together."""

    monkeypatch.setattr(
        qqq_module, "_INT8_WEIGHT_CHUNK_ELEMENTS", 512 * 1024, raising=False
    )
    module = _build(group_size=128)
    with torch.inference_mode():
        with _LiveBytesProbe(ignore=(module.B, module.s_group, module.s_channel)) as probe:
            weight = module._int8_weight_for_forward()
        del weight

    weight_bytes = module.in_features * module.out_features
    # The full-plane implementation peaks at 6 bytes per weight (~24 MiB);
    # the chunked path holds one INT8 output plus 2 MiB of chunk scratch.
    assert probe.peak < 4 * weight_bytes, f"peak {probe.peak / MIB:.1f} MiB"


def test_int8_weight_chunking_does_not_retain_expanded_plane():
    module = _build(in_features=1024, out_features=4096, group_size=128)
    assert not hasattr(module, "_torch_weight_cache")
    weight = module._int8_weight_for_forward()
    assert torch.is_tensor(weight)
    del weight
    assert not hasattr(module, "_torch_weight_cache")
    for name, tensor in module.named_buffers():
        assert not (
            tensor.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and tensor.numel() >= module.in_features * module.out_features
        ), f"{name} retains an expanded weight plane"


@pytest.mark.parametrize("group_size", [-1, 128])
def test_chunked_fallback_matches_full_plane(group_size, monkeypatch):
    """Bounded input-row GEMM slices must match the full FP32 weight product."""

    monkeypatch.setattr(
        qqq_module, "_FALLBACK_GEMM_CHUNK_ELEMENTS", 64 * 1024, raising=False
    )
    module = _build(in_features=512, out_features=1024, group_size=group_size)
    assert module._fallback_gemm_chunk_rows() < module.in_features

    x = torch.randn(3, 512, dtype=torch.float16)
    quant_a, _ = module.dynamic_quant(x)
    with torch.inference_mode():
        actual = module._int8_chunked_matmul(quant_a)
    expected = torch.matmul(quant_a.float(), _full_plane_oracle(module).float())
    assert torch.equal(actual, expected)


def test_chunked_fallback_bounds_forward_scratch(monkeypatch):
    """The GPU/CPU non-INT8 fallback must not widen the whole weight at once."""

    monkeypatch.setattr(
        qqq_module, "_FALLBACK_GEMM_CHUNK_ELEMENTS", 512 * 1024, raising=False
    )
    module = _build(in_features=1024, out_features=4096, group_size=128)
    x = torch.randn(4, 1024, dtype=torch.float16)
    monkeypatch.setattr(qqq_module, "_qqq_cpu_kernel", lambda: None)
    monkeypatch.setattr(module, "_can_use_int8_matmul", lambda _quant_a: False)

    with torch.inference_mode():
        module(x)
        with _LiveBytesProbe(ignore=(x, module.B, module.s_group, module.s_channel)) as probe:
            output = module(x)

    weight_bytes = module.in_features * module.out_features
    # The full FP32 plane alone would be four bytes per weight.
    assert probe.peak < 3 * weight_bytes, f"peak {probe.peak / MIB:.1f} MiB"
    assert output.shape == (4, module.out_features)
    assert output.dtype is torch.float16
