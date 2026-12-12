# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The owned torch <-> MLX conversion layer.

MLX infers a dtype on import and is not trustworthy about it: it narrows
float64 to float32 silently. These tests pin that every conversion states the
dtype explicitly, verifies it, and round-trips bit exactly.
"""

import pathlib

import pytest
import torch


mx = pytest.importorskip("mlx.core")

import gptqmodel_nfx._mlx_bridge as bridge
import gptqmodel_torch.mlx_bridge as core


_DTYPES = (
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.uint32,
    torch.uint64,
    torch.float16,
    torch.bfloat16,
    torch.float32,
)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_round_trip_is_bit_exact_for_every_supported_dtype(dtype):
    if dtype.is_floating_point:
        source = torch.randn(64).to(dtype)
    else:
        source = torch.arange(64, dtype=torch.int64).to(dtype)

    on_device = bridge.to_mx(source)
    assert on_device.dtype == core._mlx_dtype(dtype)

    back = bridge.to_torch(on_device, dtype=dtype)
    assert torch.equal(back.cpu(), source.cpu())


def test_float64_is_preserved_not_narrowed():
    # ``mx.from_dlpack`` returns float32 for a float64 tensor, with the value
    # already truncated; the bridge must not take that path.
    values = [1.2345678901234567, -3.141592653589793, 2.718281828459045]
    source = torch.tensor(values, dtype=torch.float64)

    on_device = bridge.to_mx(source)
    assert on_device.dtype == mx.float64
    assert bridge.to_torch(on_device, dtype=torch.float64).tolist() == values


def test_empty_tensor_round_trips():
    source = torch.empty((0, 8), dtype=torch.uint8)
    on_device = bridge.to_mx(source)
    assert on_device.shape == (0, 8)
    assert bridge.to_torch(on_device, dtype=torch.uint8).shape == (0, 8)


def test_large_float64_host_transfer_is_exact_and_shape_preserving():
    # ``bytes(storage)`` walks the storage one element at a time (seconds per
    # MB), so the FP64 path reads the raw buffer instead. It must still keep
    # the 2-D shape and every bit.
    source = torch.randn(1024, 512, dtype=torch.float64)

    on_device = core.to_mx(source)
    assert on_device.dtype == mx.float64
    assert tuple(on_device.shape) == tuple(source.shape)
    assert torch.equal(core.copy_to_torch(on_device), source)


def test_rebuild_restores_shape_and_bits():
    # ``mx.view`` leaves the byte buffer 1-D, so the rebuild must reshape back.
    source = torch.randn(7, 5, dtype=torch.float32)

    rebuilt = core._rebuild(source, mx.float32)
    assert tuple(rebuilt.shape) == tuple(source.shape)
    assert torch.equal(core.copy_to_torch(rebuilt), source)


def test_unknown_dtype_is_rejected_rather_than_guessed():
    with pytest.raises(TypeError):
        core._mlx_dtype(torch.complex64)


def test_dtype_map_covers_every_declared_entry():
    for _dtype, name in core._TORCH_TO_MLX.items():
        assert hasattr(mx, name), f"missing MLX dtype {name}"


def test_transfer_layer_does_not_reference_numpy():
    """The conversion path must not fall back to NumPy."""

    source = pathlib.Path(core.__file__).read_text(encoding="utf-8")
    assert "numpy" not in source
    assert "np." not in source
