# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Transient and evicted TTNN device buffers must be released explicitly."""

from __future__ import annotations

import torch

from gptqmodel.nn_modules.qlinear.ttnn import TTNNLinear, TTNNPackedLayer


class _Storage:
    def __init__(self, address, label, *, leaf):
        self.address = address
        self.label = label
        self.leaf = leaf
        self.deallocations = 0


class _Tracked:
    def __init__(self, fake, label, shape, *, storage=None, leaf=False):
        self.fake = fake
        self.label = label
        self.shape = tuple(shape)
        if storage is None:
            self.fake._next_address += 1
            storage = _Storage(self.fake._next_address, label, leaf=leaf)
            fake.storages.append(storage)
        self.storage = storage
        fake.handles.append(self)

    @property
    def freed(self):
        return self.storage.deallocations > 0

    def buffer_address(self):
        return self.storage.address

    def _check_live(self):
        assert not self.freed, f"operation read freed tensor {self.label}"

    def __getitem__(self, key):
        self._check_live()
        assert isinstance(key, tuple) and len(key) == 2
        first, second = key
        assert isinstance(first, slice) and first.start is None and first.stop is None
        assert isinstance(second, slice) and second.start is None and second.stop is not None
        shape = (self.shape[0], min(self.shape[1], second.stop))
        return self.fake._new("slice", shape, [self])


class _TrackedTTNN:
    TILE_LAYOUT = "tile"
    float32 = "float32"
    bfloat16 = "bfloat16"

    def __init__(self):
        self._next_address = 0
        self.storages = []
        self.handles = []
        self.deallocated = []

    def _check(self, *tensors):
        for tensor in tensors:
            tensor._check_live()

    def _new(self, label, shape, inputs=()):
        self._check(*inputs)
        return _Tracked(self, label, shape)

    def _alias(self, tensor, label, shape):
        self._check(tensor)
        return _Tracked(self, label, shape, storage=tensor.storage)

    def leaf(self, label, shape=()):
        return _Tracked(self, label, shape, leaf=True)

    def logical_right_shift(self, tensor, _shift):
        return self._new("shift", tensor.shape, [tensor])

    def bitwise_and(self, tensor, _mask):
        return self._new("and", tensor.shape, [tensor])

    def stack(self, tensors, _dim):
        self._check(*tensors)
        return self._new("stack", (len(tensors),) + tensors[0].shape)

    def permute(self, tensor, order):
        self._check(tensor)
        return self._new("permute", tuple(tensor.shape[i] for i in order), [tensor])

    def reshape(self, tensor, shape):
        self._check(tensor)
        shape = tuple(shape)
        same_last = tensor.shape[-1] == shape[-1]
        same_second_last = (
            len(tensor.shape) >= 2
            and len(shape) >= 2
            and tensor.shape[-2] == shape[-2]
        )
        aligned_second_last = (
            len(tensor.shape) >= 2
            and len(shape) >= 2
            and shape[-2] % 32 == 0
            and tensor.shape[-2] % 32 == 0
        )
        if same_last and (same_second_last or aligned_second_last):
            # TTNN reshape is a metadata-only view under these conditions and
            # shares the input's device buffer.
            return self._alias(tensor, "view", shape)
        return self._new("reshape", shape, [tensor])

    def typecast(self, tensor, _dtype):
        return self._new("cast", tensor.shape, [tensor])

    def transpose(self, tensor, dim0, dim1):
        self._check(tensor)
        shape = list(tensor.shape)
        shape[dim0], shape[dim1] = shape[dim1], shape[dim0]
        return self._new("transpose", shape, [tensor])

    def embedding(self, indices, table, layout=None):
        assert layout == self.TILE_LAYOUT
        self._check(indices, table)
        return self._new("embed", indices.shape + (table.shape[-1],), [indices, table])

    def subtract(self, left, right, **kwargs):
        self._check(left, right)
        return self._new("sub", left.shape, [left, right])

    def multiply(self, left, right, **kwargs):
        self._check(left, right)
        return self._new("mul", left.shape, [left, right])

    def add(self, left, right, **kwargs):
        self._check(left, right)
        return self._new("add", left.shape, [left, right])

    def linear(self, activation, weight, **kwargs):
        self._check(activation, weight)
        shape = activation.shape[:-1] + (weight.shape[-1],)
        return self._new("linear", shape, [activation, weight])

    def deallocate(self, tensor):
        assert not tensor.freed, (
            f"double deallocate of {tensor.label}; "
            f"buffer {tensor.storage.label} already released"
        )
        tensor.storage.deallocations += 1
        self.deallocated.append(tensor)


def _layer():
    layer = TTNNLinear.__new__(TTNNLinear)
    layer.in_features = 32
    layer.out_features = 32
    layer.scales = None
    return layer


def _packed_layer(fake, *, wide=False):
    return TTNNPackedLayer(
        weight_words=fake.leaf("weight_words", shape=(32, 4)),
        zero_words=fake.leaf("zero_words", shape=(2, 4)),
        scales=fake.leaf("scales", shape=(2, 32)),
        g_idx=fake.leaf("g_idx", shape=(1, 1, 1, 32)),
        bias=None,
        in_features=32,
        out_features=32,
        shard_out_features=32,
        device_count=1,
        compute_config=object(),
        scale_residual=fake.leaf("scale_residual", shape=(2, 32)) if wide else None,
    )


def _assert_ownership(fake, leaves, live):
    allowed = {item.storage for item in leaves + live}
    for storage in fake.storages:
        if storage.leaf or storage in allowed:
            assert storage.deallocations == 0, (
                f"live buffer {storage.label} was released {storage.deallocations} times"
            )
        else:
            assert storage.deallocations == 1, (
                f"op-created buffer {storage.label} was released "
                f"{storage.deallocations} times; expected exactly once"
            )
    for leaf in leaves:
        assert not leaf.freed, f"input {leaf.label} was released"


def test_ttnn_nibble_planes_releases_shifts_and_planes():
    fake = _TrackedTTNN()
    layer = _layer()
    words = fake.leaf("words", shape=(32, 4))

    planes = layer._nibble_planes(fake, words)

    _assert_ownership(fake, [words], [planes])
    assert planes.shape == (8, 32, 4)
    assert planes.label == "stack"
    fake.deallocate(planes)
    _assert_ownership(fake, [words], [])


def test_ttnn_dequant_releases_every_op_created_device_tensor():
    fake = _TrackedTTNN()
    layer = _layer()
    packed = _packed_layer(fake)
    layer.scales = packed.scales
    leaves = [
        packed.weight_words,
        packed.zero_words,
        packed.scales,
        packed.g_idx,
    ]

    weights = layer._dequantize(fake, packed)

    _assert_ownership(fake, leaves, [weights])
    assert weights.label == "cast"
    assert any(handle.label == "view" for handle in fake.handles), (
        "the test must exercise TTNN reshape's shared-buffer view path"
    )
    fake.deallocate(weights)

    activation = fake.leaf("activation", shape=(1, 32))
    output = layer._compute_on_device(fake, packed, activation)
    _assert_ownership(fake, leaves + [activation], [output])
    fake.deallocate(output)


def test_ttnn_wide_dequant_releases_every_op_created_device_tensor():
    fake = _TrackedTTNN()
    layer = _layer()
    packed = _packed_layer(fake, wide=True)
    layer.scales = packed.scales
    leaves = [
        packed.weight_words,
        packed.zero_words,
        packed.scales,
        packed.g_idx,
        packed.scale_residual,
    ]

    weights = layer._dequantize(fake, packed)

    _assert_ownership(fake, leaves, [weights])
    assert weights.label == "mul"
    assert any(handle.label == "view" for handle in fake.handles)


def test_grid_cache_eviction_releases_device_buffers(monkeypatch):
    from gptqmodel.utils import ttnn_runtime
    from gptqmodel.utils.tt_int4_kernel import (
        _GRID_WEIGHT_CACHE,
        _GRID_WEIGHT_CACHE_MAX,
        clear_grid_weight_cache,
        run_fused_gemm_grid,
    )
    from tests.test_tenstorrent_support import _GridFakeTTNN

    class _ReleasingGridFake(_GridFakeTTNN):
        def __init__(self):
            super().__init__()
            self.deallocated = []

        def deallocate(self, tensor):
            self.deallocated.append(tensor)

    driver = _ReleasingGridFake()
    monkeypatch.setattr(ttnn_runtime, "import_ttnn", lambda: driver)
    device = object()
    act = torch.ones(32, 32)
    clear_grid_weight_cache()
    codes_by_call = []
    try:
        for index in range(_GRID_WEIGHT_CACHE_MAX + 2):
            codes = torch.full((1, 1, 1024), index, dtype=torch.int32)
            codes_by_call.append(codes)
            run_fused_gemm_grid(act, codes, 0.0173, 7, device=device, grid=(1, 1))
        assert driver.deallocated, "evicted grid operands kept their device buffers"
        assert len(_GRID_WEIGHT_CACHE) <= _GRID_WEIGHT_CACHE_MAX
    finally:
        clear_grid_weight_cache()
