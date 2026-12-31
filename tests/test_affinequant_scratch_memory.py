# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Bounded scratch and parity regressions for AffineQuant.

The peak tests fail on the pre-chunking implementation because the codec
materializes full int64 planes, ``AffineQuantLinear.forward`` casts the whole
square inverse to FP32, and the block trainer materializes full fake-quant
intermediates.  Parity tests pin bitwise codec results, fake-quant values and
gradients, and FP64-oracle inference after the bounded row and column tiles.
"""

from __future__ import annotations

import gc
import weakref
from typing import Iterable

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.looper.affinequant_processor import AffineQuantQuantResult
from gptqmodel.nn_modules.qlinear.affinequant import AffineQuantLinear
from gptqmodel.quantization import affinequant as affinequant_module
from gptqmodel.quantization.affinequant import (
    AffineQuantBlockTrainer,
    AffineQuantTargetSpec,
    fake_quantize_weight,
)
from gptqmodel.quantization.affinequant_codec import decode_weight, encode_weight, payload_bytes
from gptqmodel.quantization.config import FORMAT
from gptqmodel.utils.backend import BACKEND


MIB = 1 << 20
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live storage bytes of tensors produced by Torch ops in one call."""

    def __init__(self, ignore: Iterable[torch.Tensor] = ()) -> None:
        super().__init__()
        self._refs: dict[int, tuple[weakref.ReferenceType, int]] = {}
        self.peak = 0
        self._ignore = {
            tensor.untyped_storage().data_ptr()
            for tensor in ignore
            if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
        }

    def _clean(self) -> None:
        for pointer in [key for key, (ref, _) in self._refs.items() if ref() is None]:
            del self._refs[pointer]

    def _track(self, result) -> None:
        items = []
        pending = [result]
        while pending:
            value = pending.pop()
            if isinstance(value, torch.Tensor):
                items.append(value)
            elif isinstance(value, dict):
                pending.extend(value.values())
            elif isinstance(value, (tuple, list)):
                pending.extend(value)
        self._clean()
        for tensor in items:
            if tensor.numel() == 0:
                continue
            storage = tensor.untyped_storage()
            pointer = storage.data_ptr()
            if pointer in self._refs or pointer in self._ignore:
                continue
            self._refs[pointer] = (weakref.ref(storage), storage.nbytes())
        self.peak = max(self.peak, sum(size for _, size in self._refs.values()))

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


def _measure_peak_mib(fn, ignore=()):
    warm = fn()
    del warm
    gc.collect()
    probe = _LiveBytesProbe(ignore)
    with probe:
        output = fn()
    return probe.peak / MIB, output


def _forward_payload(device: torch.device, *, in_features=4096, out_features=512):
    generator = torch.Generator(device="cpu").manual_seed(17)
    weight = torch.randn((out_features, in_features), generator=generator, dtype=torch.float32)
    matrix = torch.eye(in_features, dtype=torch.float32) + 0.01 * torch.randn(
        (in_features, in_features), generator=generator, dtype=torch.float32
    )
    inverse = torch.linalg.inv(matrix.double()).float()
    shift = 0.1 * torch.randn(in_features, generator=generator, dtype=torch.float32)
    bias = 0.1 * torch.randn(out_features, generator=generator, dtype=torch.float32)
    transformed = (weight @ matrix.T).to(device)
    grid = encode_weight(transformed, bits=4, group_size=128, sym=False)
    result = AffineQuantQuantResult(
        codes=grid.codes,
        scales=grid.scales,
        zeros=grid.zeros_packed,
        inverse=inverse.to(device),
        shift=shift.to(device),
        bias=bias.to(device),
        in_features=in_features,
        out_features=out_features,
        bits=4,
        group_size=128,
        sym=False,
    )
    return result, grid.decoded.to(device), inverse, shift, bias


def _make_forward_module(device: torch.device, payload):
    result, _, _, _, _ = payload
    module = AffineQuantLinear(
        bits=4,
        in_features=result.in_features,
        out_features=result.out_features,
        bias=True,
        group_size=128,
        desc_act=False,
        sym=False,
        pack_dtype=torch.int32,
        dtype=torch.float32,
        backend=BACKEND.AFFINEQUANT_TORCH,
        format=FORMAT.AFFINEQUANT,
    )
    module.pack(linear=None, affinequant_result=result)
    return module.to(device)


@pytest.mark.parametrize("device", DEVICES)
def test_affinequant_codec_peak_memory(device):
    device = torch.device(device)
    generator = torch.Generator(device="cpu").manual_seed(11)
    weight = torch.randn((2048, 2048), generator=generator, dtype=torch.float32).to(device)

    encode_peak, grid = _measure_peak_mib(
        lambda: encode_weight(weight, bits=4, group_size=128, sym=False),
        ignore=(weight,),
    )
    assert encode_peak <= 70.0, f"encode peak {encode_peak:.1f} MiB"

    decode_peak, decoded = _measure_peak_mib(
        lambda: decode_weight(
            grid.codes,
            grid.scales,
            grid.zeros_packed,
            in_features=2048,
            group_size=128,
            bits=4,
            sym=False,
            validate=False,
        ),
        ignore=(grid.codes, grid.scales, grid.zeros_packed),
    )
    assert decode_peak <= 70.0, f"decode peak {decode_peak:.1f} MiB"
    assert torch.equal(decoded, grid.decoded)


@pytest.mark.parametrize("device", DEVICES)
def test_affinequant_forward_peak_memory(device):
    device = torch.device(device)
    payload = _forward_payload(device)
    module = _make_forward_module(device, payload)
    rows_list = (1, 16) if device.type == "cpu" else (1, 16, 2048)
    for rows in rows_list:
        x = torch.randn((rows, 4096), dtype=torch.float32, device=device)
        with torch.inference_mode():
            peak, output = _measure_peak_mib(
                lambda: module(x),
                ignore=(x,) + tuple(module.buffers()),
            )
        limit = 60.0 if rows <= 16 else 140.0
        assert peak <= limit, f"rows={rows} forward peak {peak:.1f} MiB"
        assert output.shape == (rows, 512)
        assert output.dtype == x.dtype


@pytest.mark.parametrize("device", DEVICES)
def test_affinequant_fake_quantize_peak_memory(device):
    device = torch.device(device)
    generator = torch.Generator(device="cpu").manual_seed(23)
    weight = torch.randn((2048, 2048), generator=generator, dtype=torch.float32).to(device)
    weight.requires_grad_(True)
    groups = 2048 // 128
    low = torch.randn((2048, groups), generator=generator, dtype=torch.float32).to(device)
    up = torch.randn((2048, groups), generator=generator, dtype=torch.float32).to(device)
    low.requires_grad_(True)
    up.requires_grad_(True)

    peak, output = _measure_peak_mib(
        lambda: fake_quantize_weight(
            weight,
            bits=4,
            group_size=128,
            sym=False,
            low_factor=low,
            up_factor=up,
        ),
        ignore=(weight, low, up),
    )
    assert peak <= 90.0, f"fake-quant peak {peak:.1f} MiB"
    assert output.shape == weight.shape
    assert torch.isfinite(output).all()


def _reference_fake_quantize(weight, low_factor, up_factor, *, bits, group_size, sym):
    maxq = float((1 << bits) - 1)
    z0 = float((1 << (bits - 1)) - 1)
    raw_min, raw_max = affinequant_module._group_min_max(weight, group_size)
    grid_min = raw_min.detach()
    grid_max = raw_max.detach()
    low_scaled = grid_min * torch.sigmoid(low_factor) if low_factor is not None else grid_min
    high_scaled = grid_max * torch.sigmoid(up_factor) if up_factor is not None else grid_max
    if sym:
        peak = torch.maximum(low_scaled.abs(), high_scaled.abs())
        scale = torch.where(peak == 0, torch.ones_like(peak), (peak / z0).clamp(1e-5, 1e4))
        zero = torch.full_like(scale, z0)
    else:
        low = torch.minimum(low_scaled, torch.zeros_like(low_scaled))
        high = torch.maximum(high_scaled, torch.zeros_like(high_scaled))
        span = high - low
        scale = torch.where(span == 0, torch.ones_like(span), (span / maxq).clamp(1e-5, 1e4))
        zero = torch.where(
            span == 0,
            torch.zeros_like(span),
            torch.round((-low / scale).clamp(0.0, maxq)),
        )
    index = affinequant_module._group_index(weight.shape[1], group_size, device=weight.device)
    scale_col = scale.index_select(1, index)
    zero_col = zero.detach().index_select(1, index)
    scaled = weight / scale_col
    rounded = torch.round(scaled)
    codes = scaled + (rounded - scaled).detach()
    codes = (codes + zero_col).clamp(0.0, maxq)
    return scale_col * (codes - zero_col)


def test_affinequant_fake_quantize_chunk_parity(monkeypatch):
    for chunk in (5, 1000):
        if hasattr(affinequant_module, "_CHUNK_ELEMENTS"):
            monkeypatch.setattr(affinequant_module, "_CHUNK_ELEMENTS", chunk)
        for sym in (False, True):
            for group_size in (4, -1):
                generator = torch.Generator(device="cpu").manual_seed(3)
                base = torch.randn((9, 13), generator=generator, dtype=torch.float32)
                groups = affinequant_module._group_count(13, group_size)
                low = torch.randn((9, groups), generator=generator, dtype=torch.float32)
                up = torch.randn((9, groups), generator=generator, dtype=torch.float32)
                expected_weight = base.clone().requires_grad_(True)
                expected_low = low.clone().requires_grad_(True)
                expected_up = up.clone().requires_grad_(True)
                expected = _reference_fake_quantize(
                    expected_weight,
                    expected_low,
                    expected_up,
                    bits=4,
                    group_size=group_size,
                    sym=sym,
                )
                actual_weight = base.clone().requires_grad_(True)
                actual_low = low.clone().requires_grad_(True)
                actual_up = up.clone().requires_grad_(True)
                actual = fake_quantize_weight(
                    actual_weight,
                    bits=4,
                    group_size=group_size,
                    sym=sym,
                    low_factor=actual_low,
                    up_factor=actual_up,
                )
                assert torch.equal(actual, expected)
                grad = torch.randn_like(expected)
                expected_grads = torch.autograd.grad(
                    expected,
                    (expected_weight, expected_low, expected_up),
                    grad_outputs=grad,
                )
                actual_grads = torch.autograd.grad(
                    actual,
                    (actual_weight, actual_low, actual_up),
                    grad_outputs=grad,
                )
                for expected_grad, actual_grad in zip(expected_grads, actual_grads):
                    assert torch.equal(actual_grad, expected_grad)


def test_affinequant_chunked_forward_oracle(monkeypatch):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = _forward_payload(device, in_features=512, out_features=129)
    result, decoded, _, _, _ = payload
    if hasattr(AffineQuantLinear, "TRANSFORM_TILE_VALUES"):
        monkeypatch.setattr(AffineQuantLinear, "TRANSFORM_TILE_VALUES", 4 * 512)
        monkeypatch.setattr(AffineQuantLinear, "MIN_INVERSE_TILE_VALUES", 8 * 512)
        monkeypatch.setattr(AffineQuantLinear, "INVERSE_TILE_VALUES", 8 * 512)
    module = _make_forward_module(device, payload)
    x = torch.randn((17, 512), dtype=torch.float32, device=device)
    with torch.inference_mode():
        actual = module(x)
    stored_shift = result.shift.to(torch.float16).double()
    stored_inverse = result.inverse.to(torch.float16).double()
    stored_bias = result.bias.double()
    expected = ((x.double() - stored_shift) @ stored_inverse) @ decoded.double().T + stored_bias
    torch.testing.assert_close(actual, expected.float(), rtol=2e-3, atol=2e-3)
    with torch.inference_mode():
        repeated = module(x)
    assert torch.equal(actual, repeated)


@pytest.mark.parametrize("device", DEVICES)
def test_affinequant_trainer_peak_memory(device):
    device = torch.device(device)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    class Block(torch.nn.Module):
        def __init__(self, width):
            super().__init__()
            self.fc1 = torch.nn.Linear(width, width, bias=True)
            self.fc2 = torch.nn.Linear(width, width, bias=True)

        def forward(self, x):
            return self.fc2(torch.relu(self.fc1(x)))

    torch.manual_seed(1)
    width = 1024
    block = Block(width).to(device=device, dtype=dtype)
    batches = [torch.randn(4, width, device=device, dtype=dtype) for _ in range(2)]
    with torch.no_grad():
        targets = [block(batch) for batch in batches]
    peaks = {name: (torch.ones(width, device=device), torch.ones(width, device=device)) for name in ("fc1", "fc2")}
    specs = [AffineQuantTargetSpec(name=name, bits=4, group_size=128, sym=False) for name in ("fc1", "fc2")]
    pristine = {key: value.detach().clone() for key, value in block.state_dict().items()}
    ignore = list(block.parameters()) + list(block.buffers()) + batches + targets

    def run():
        trainer = AffineQuantBlockTrainer(
            block,
            specs,
            activation_peaks={name: peaks[name][0] for name in peaks},
            weight_peaks={name: peaks[name][1] for name in peaks},
        )
        return trainer.train(
            inputs=batches,
            targets=targets,
            epochs=1,
            micro_batch=2,
            let_lr=1e-3,
            lwc_lr=1e-3,
        )

    peak, results = _measure_peak_mib(run, ignore=ignore)
    assert peak <= 130.0, f"trainer peak {peak:.1f} MiB"
    for name, value in block.state_dict().items():
        assert torch.equal(value, pristine[name])
    for result in results.values():
        assert torch.isfinite(result.transformed_weight).all()
        assert result.stats["finite"] is True


def test_affinequant_diagonal_payload_bytes():
    in_features, out_features, group_size = 4096, 8, 128
    generator = torch.Generator(device="cpu").manual_seed(41)
    weight = torch.randn((out_features, in_features), generator=generator, dtype=torch.float32)
    diagonal = torch.linspace(0.25, 1.5, in_features, dtype=torch.float32)
    grid = encode_weight(weight * diagonal.unsqueeze(0), bits=4, group_size=group_size, sym=False)
    result = AffineQuantQuantResult(
        codes=grid.codes,
        scales=grid.scales,
        zeros=grid.zeros_packed,
        inverse=torch.reciprocal(diagonal),
        shift=torch.zeros(in_features, dtype=torch.float32),
        bias=None,
        in_features=in_features,
        out_features=out_features,
        bits=4,
        group_size=group_size,
        sym=False,
        layout_version="affinequant-v1",
        use_matrix=False,
    )
    module = AffineQuantLinear(
        bits=4,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        group_size=group_size,
        desc_act=False,
        sym=False,
        pack_dtype=torch.int32,
        dtype=torch.float32,
        backend=BACKEND.AFFINEQUANT_TORCH,
        format=FORMAT.AFFINEQUANT,
        layout_version="affinequant-v1",
        use_matrix=False,
    )
    module.pack(linear=None, affinequant_result=result)
    payload = sum(tensor.numel() * tensor.element_size() for tensor in module.state_dict().values())
    expected = payload_bytes(out_features, in_features, group_size, 4, False)
    expected += in_features * 2 + in_features * 2 + out_features * 4
    square_bytes = expected + (in_features * in_features - in_features) * 2
    assert module.aq_inverse.shape == (in_features,)
    assert payload == expected
    assert square_bytes - payload == 33_546_240


def _diagonal_forward_payload(device: torch.device, *, in_features=4096, out_features=512):
    generator = torch.Generator(device="cpu").manual_seed(19)
    weight = torch.randn((out_features, in_features), generator=generator, dtype=torch.float32)
    diagonal = torch.linspace(0.25, 1.5, in_features, dtype=torch.float32)
    diagonal[0] = 1e-4
    inverse = torch.reciprocal(diagonal)
    shift = 0.1 * torch.randn(in_features, generator=generator, dtype=torch.float32)
    bias = 0.1 * torch.randn(out_features, generator=generator, dtype=torch.float32)
    transformed = (weight * diagonal.unsqueeze(0)).to(device)
    grid = encode_weight(transformed, bits=4, group_size=128, sym=False)
    result = AffineQuantQuantResult(
        codes=grid.codes,
        scales=grid.scales,
        zeros=grid.zeros_packed,
        inverse=inverse.to(device),
        shift=shift.to(device),
        bias=bias.to(device),
        in_features=in_features,
        out_features=out_features,
        bits=4,
        group_size=128,
        sym=False,
        layout_version="affinequant-v1",
        use_matrix=False,
    )
    return result


def _make_diagonal_forward_module(device: torch.device, result):
    module = AffineQuantLinear(
        bits=4,
        in_features=result.in_features,
        out_features=result.out_features,
        bias=True,
        group_size=128,
        desc_act=False,
        sym=False,
        pack_dtype=torch.int32,
        dtype=torch.float32,
        backend=BACKEND.AFFINEQUANT_TORCH,
        format=FORMAT.AFFINEQUANT,
        layout_version="affinequant-v1",
        use_matrix=False,
    )
    module.pack(linear=None, affinequant_result=result)
    return module.to(device)


@pytest.mark.parametrize("device", DEVICES)
def test_affinequant_diagonal_forward_peak_memory(device):
    device = torch.device(device)
    matrix_payload = _forward_payload(device)
    matrix_module = _make_forward_module(device, matrix_payload)
    diagonal_result = _diagonal_forward_payload(device)
    diagonal_module = _make_diagonal_forward_module(device, diagonal_result)
    rows_list = (1, 16) if device.type == "cpu" else (1, 16, 2048)
    for rows in rows_list:
        x = torch.randn((rows, 4096), dtype=torch.float32, device=device)
        with torch.inference_mode():
            matrix_peak, matrix_output = _measure_peak_mib(
                lambda: matrix_module(x),
                ignore=(x,) + tuple(matrix_module.buffers()),
            )
            diagonal_peak, diagonal_output = _measure_peak_mib(
                lambda: diagonal_module(x),
                ignore=(x,) + tuple(diagonal_module.buffers()),
            )
        assert matrix_output.shape == diagonal_output.shape == (rows, 512)
        assert diagonal_peak < matrix_peak, f"rows={rows} matrix={matrix_peak:.1f} diagonal={diagonal_peak:.1f}"
        assert matrix_peak - diagonal_peak >= 8.0, (
            f"rows={rows} matrix={matrix_peak:.1f} diagonal={diagonal_peak:.1f}"
        )
