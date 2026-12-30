# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bounded forward scratch for the portable CPTC/FITQ inference paths."""

from __future__ import annotations

import struct
import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.nn_modules.qlinear.cptc import CPTCLinear
from gptqmodel.nn_modules.qlinear.fitq import CODE_ORDER, FITQLinear
from gptqmodel.quantization.cptc import (
    CPTC_CODEBOOK_E2M5,
    gaussian_table,
)


MIB = 1024 * 1024


def _f32_bits(value: float) -> int:
    return struct.unpack("<i", struct.pack("<f", float(value)))[0]


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live storage bytes of tensors produced by Torch ops."""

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
        dead = [ptr for ptr, (ref, _) in self._refs.items() if ref() is None]
        for ptr in dead:
            del self._refs[ptr]

    def live_bytes(self):
        self._clean()
        return sum(size for _, size in self._refs.values())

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
        self.peak = max(self.peak, self.live_bytes())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


def _fitq_layer(bits: str, n: int, k: int, device: str):
    bits_value = {"t3": 3.0, "t4": 4.0}[bits]
    module = FITQLinear(bits=bits_value, in_features=k, out_features=n, bias=False).to(device)
    generator = torch.Generator(device=device).manual_seed(17)
    module.fitq_streams.copy_(
        torch.randint(
            -(2**31),
            2**31 - 1,
            module.fitq_streams.shape,
            generator=generator,
            dtype=torch.int32,
            device=device,
        )
    )
    module.fitq_s_row.copy_(
        torch.full((n,), 0.02, dtype=torch.float16).view(torch.int16).to(device)
    )
    module.fitq_sign_in.copy_(
        torch.randint(0, 2**31 - 1, module.fitq_sign_in.shape, generator=generator,
                      dtype=torch.int32, device=device)
    )
    module.fitq_sign_out.copy_(
        torch.randint(0, 2**31 - 1, module.fitq_sign_out.shape, generator=generator,
                      dtype=torch.int32, device=device)
    )
    module.fitq_meta.copy_(
        torch.tensor(
            [CODE_ORDER.index(bits), k, min(128, n), _f32_bits(1.0)],
            dtype=torch.int32,
            device=device,
        )
    )
    module.clear_weight_cache()
    return module


def _cptc_yaqa_layer(device: str, n: int = 2048, k: int = 2048) -> CPTCLinear:
    layer = CPTCLinear(
        4,
        k,
        n,
        bias=False,
        yaqa=True,
        codebook_format=CPTC_CODEBOOK_E2M5,
        trellis_depth=8,
        block_size=128,
    ).to(device)
    generator = torch.Generator(device=device).manual_seed(19)
    layer.cptc_packed.copy_(
        torch.randint(0, 256, layer.cptc_packed.shape, dtype=torch.uint8,
                      generator=generator, device=device)
    )
    layer.cptc_table.copy_(gaussian_table(layer.spec, device))
    layer.cptc_coeffs.copy_(
        torch.tensor(layer.spec.coefficients(), dtype=torch.int32, device=device)
    )
    layer.cptc_scale_bits.copy_(
        torch.full(layer.cptc_scale_bits.shape, 0.01, dtype=torch.float32,
                   device=device).view(torch.int32)
    )
    for name in ("cptc_input_signs", "cptc_output_signs"):
        bits = torch.randint(0, 2, getattr(layer, name).shape, generator=generator,
                             device=device, dtype=torch.int8)
        getattr(layer, name).copy_(torch.where(bits == 0, 1, -1))
    layer._validate_loaded_state()
    return layer


def test_fitq_torch_forward_decode_scratch_is_bounded():
    module = _fitq_layer("t3", 1024, 1024, "cpu")
    x = torch.randn(64, 1024, dtype=torch.bfloat16)

    probe = _LiveBytesProbe(ignore=(x,))
    with torch.no_grad(), probe:
        actual = module(x)

    # The unbounded reference materializes every tile's int64 window, gather
    # and weighted product at once (~155 MiB at this shape).
    assert probe.peak < 64 * MIB, f"FITQ decode held {probe.peak / MIB:.1f} MiB"
    expected = torch.nn.functional.linear(x.float(), module.dequantize_weight())
    torch.testing.assert_close(actual, expected.to(x.dtype), rtol=5e-2, atol=2e-1)


def test_fitq_tiled_forward_writes_one_output_buffer():
    module = _fitq_layer("t3", 1024, 512, "cpu")
    module.DECODE_TILE_VALUES = 1 << 15
    x = torch.randn(2048, 512, dtype=torch.bfloat16)

    probe = _LiveBytesProbe(ignore=(x,))
    with torch.no_grad(), probe:
        actual = module(x)

    # The old path kept every rounded tile and a second concatenated output.
    assert probe.peak < 20 * MIB, f"FITQ tiled forward held {probe.peak / MIB:.1f} MiB"
    assert actual.shape == (2048, 1024)
    assert actual.dtype == x.dtype


def test_cptc_yaqa_cpu_forward_bounds_activation_and_rotation_scratch():
    layer = _cptc_yaqa_layer("cpu")
    x = torch.randn(2048, 2048, dtype=torch.bfloat16)

    probe = _LiveBytesProbe(ignore=(x,))
    with torch.no_grad(), probe:
        actual = layer(x)

    # The old path materialized a second FP32 activation, a full-size Hadamard
    # intermediate and separate output rotation temporaries (~90 MiB). The
    # remaining clone copies alone push this shape to 66 MiB; consuming the
    # owned activation and output planes keeps it near 50 MiB.
    assert probe.peak < 58 * MIB, f"CPTC YAQA forward held {probe.peak / MIB:.1f} MiB"
    assert actual.shape == (2048, 2048)
    assert actual.dtype == x.dtype
