# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# GPU=-1
"""Retained storage accounting for dense KV caches in the calibration driver.

``DynamicSlidingWindowLayer`` stores its tail as a view into the full prefill
allocation.  The calibration driver must report the unique backing storage that
is actually retained instead of the logical view payload, and must report the
logical payload separately.
"""

from types import SimpleNamespace

import pytest
import torch

from gptqmodel.models.ports.runtime.cache import DynamicLayer, DynamicSlidingWindowLayer
from scripts import calibrate_kv_cache


def _devices():
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    return devices


def _storage_bytes(tensor):
    return tensor.untyped_storage().nbytes()


def _logical_bytes(tensor):
    return tensor.numel() * tensor.element_size()


def _input(shape, device, seed):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(shape, generator=generator, dtype=torch.float32).to(device=device, dtype=torch.float16)


def _dense_layer(keys=None, values=None) -> DynamicLayer:
    layer = DynamicLayer()
    layer.keys = keys
    layer.values = values
    layer.is_initialized = keys is not None or values is not None
    return layer


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("window", [2, 128])
def test_dense_bytes_reports_retained_storage_for_sliding_window_views(device, window):
    seq_len, dim = 4096, 64
    key = _input((1, 2, seq_len, dim), device, seed=10402)
    value = _input((1, 2, seq_len, dim), device, seed=10403)
    layer = DynamicSlidingWindowLayer(window)
    layer.update(key, value)
    cache = SimpleNamespace(layers=[layer])

    retained, per_layer = calibrate_kv_cache._dense_bytes(cache)
    expected_retained = _storage_bytes(layer.keys) + _storage_bytes(layer.values)
    assert retained == expected_retained
    assert per_layer == [expected_retained]

    logical, per_layer_logical = calibrate_kv_cache._dense_logical_bytes(cache)
    expected_logical = _logical_bytes(layer.keys) + _logical_bytes(layer.values)
    assert logical == expected_logical
    assert per_layer_logical == [expected_logical]

    # The trigger is present: the view keeps a much larger prefill allocation.
    assert retained > logical


@pytest.mark.parametrize("device", _devices())
def test_dense_bytes_counts_unique_shared_storage_once(device):
    dim = 16
    big_key = torch.zeros(1, 2, 512, dim, device=device, dtype=torch.float16)
    big_value = torch.zeros(1, 2, 512, dim, device=device, dtype=torch.float16)
    keys = big_key[:, :, -15:, :]
    values = big_value[:, :, -15:, :]
    layer = _dense_layer(keys=keys, values=values)
    cache = SimpleNamespace(layers=[layer, _dense_layer(keys=keys, values=values)])

    retained, per_layer = calibrate_kv_cache._dense_bytes(cache)
    expected_retained = _storage_bytes(big_key) + _storage_bytes(big_value)
    assert retained == expected_retained
    assert per_layer == [expected_retained, 0]

    logical, per_layer_logical = calibrate_kv_cache._dense_logical_bytes(cache)
    expected_logical = _logical_bytes(keys) + _logical_bytes(values)
    assert logical == 2 * expected_logical
    assert per_layer_logical == [expected_logical, expected_logical]


@pytest.mark.parametrize("device", _devices())
def test_dense_bytes_matches_logical_payload_when_storage_is_compact(device):
    key = _input((1, 2, 8, 16), device, seed=10404)
    value = _input((1, 2, 8, 16), device, seed=10405)
    layer = DynamicLayer()
    layer.update(key, value)
    cache = SimpleNamespace(layers=[layer, _dense_layer()])

    retained, per_layer = calibrate_kv_cache._dense_bytes(cache)
    expected = _logical_bytes(layer.keys) + _logical_bytes(layer.values)
    assert retained == expected
    assert per_layer == [expected, 0]


@pytest.mark.parametrize("device", _devices())
def test_dense_logical_bytes_reports_view_payload_separately(device):
    dim = 16
    big_key = torch.zeros(1, 2, 512, dim, device=device, dtype=torch.float16)
    big_value = torch.zeros(1, 2, 512, dim, device=device, dtype=torch.float16)
    keys = big_key[:, :, -15:, :]
    values = big_value[:, :, -15:, :]
    cache = SimpleNamespace(layers=[_dense_layer(keys=keys, values=values)])

    logical, per_layer_logical = calibrate_kv_cache._dense_logical_bytes(cache)

    expected = _logical_bytes(keys) + _logical_bytes(values)
    assert logical == expected
    assert per_layer_logical == [expected]
    assert logical < _storage_bytes(big_key) + _storage_bytes(big_value)
