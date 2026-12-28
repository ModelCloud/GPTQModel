# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Transient and evicted TTNN device buffers must be released explicitly."""

from __future__ import annotations

import torch

from gptqmodel.nn_modules.qlinear.ttnn import TTNNLinear, TTNNPackedLayer


class _Tracked:
    def __init__(self, fake, label, *, leaf=False, shape=()):
        self.fake = fake
        self.label = label
        self.leaf = leaf
        self.shape = shape
        self.freed = False
        fake.created.append(self)

    def __getitem__(self, _key):
        # Slice views keep the underlying device allocation.
        return self

    def _op(self, label):
        return _Tracked(self.fake, label)


class _TrackedTTNN:
    TILE_LAYOUT = "tile"
    float32 = "float32"
    bfloat16 = "bfloat16"

    def __init__(self):
        self.created = []
        self.deallocated = []

    def leaf(self, label, shape=()):
        return _Tracked(self, label, leaf=True, shape=shape)

    def logical_right_shift(self, tensor, _shift):
        return tensor._op("shift")

    def bitwise_and(self, tensor, _mask):
        return tensor._op("and")

    def stack(self, tensors, _dim):
        return tensors[0]._op("stack")

    def permute(self, tensor, _order):
        return tensor

    def reshape(self, tensor, _shape):
        return tensor

    def typecast(self, tensor, _dtype):
        return tensor._op("cast")

    def transpose(self, tensor, _dim0, _dim1):
        return tensor

    def embedding(self, indices, table, layout=None):
        assert layout == self.TILE_LAYOUT
        return indices._op("embed")

    def subtract(self, left, right, **kwargs):
        return left._op("sub")

    def multiply(self, left, right, **kwargs):
        return left._op("mul")

    def add(self, left, right, **kwargs):
        return left._op("add")

    def linear(self, activation, weight, **kwargs):
        return activation._op("linear")

    def deallocate(self, tensor):
        assert not tensor.freed, f"double deallocate of {tensor.label}"
        tensor.freed = True
        self.deallocated.append(tensor)


def _layer():
    layer = TTNNLinear.__new__(TTNNLinear)
    layer.in_features = 32
    layer.out_features = 32
    layer.scales = None
    return layer


def _packed_layer(fake, *, wide=False):
    return TTNNPackedLayer(
        weight_words=fake.leaf("weight_words"),
        zero_words=fake.leaf("zero_words"),
        scales=fake.leaf("scales", shape=(2, 32)),
        g_idx=fake.leaf("g_idx"),
        bias=None,
        in_features=32,
        out_features=32,
        shard_out_features=32,
        device_count=1,
        compute_config=object(),
        scale_residual=fake.leaf("scale_residual") if wide else None,
    )


def _assert_only_live(fake, leaves, live):
    allowed = set(leaves) | set(live)
    leaked = [item.label for item in fake.created if not item.freed and item not in allowed]
    assert not leaked, f"device tensors leaked: {leaked}"
    for leaf in leaves:
        assert not leaf.freed, f"input {leaf.label} was released"


def test_ttnn_dequant_releases_every_transient_device_tensor():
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

    _assert_only_live(fake, leaves, [weights])
    assert weights.label == "cast"
    fake.deallocate(weights)

    activation = fake.leaf("activation")
    output = layer._compute_on_device(fake, packed, activation)
    _assert_only_live(fake, leaves + [activation], [output])


def test_ttnn_wide_dequant_releases_every_transient_device_tensor():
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

    _assert_only_live(fake, leaves, [weights])
    assert weights.label == "mul"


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
