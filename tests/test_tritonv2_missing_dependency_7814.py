# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Triton V2 eligibility must fail closed when its runtime is unusable (#7814).

``TritonV2Linear.validate`` used to skip ``cached_validate_once``, so a host
without Triton still selected the kernel and the first forward raised
``ModuleNotFoundError``. The probe also bypassed the minimum-version and
free-threaded-Python gates.
"""

import importlib.util
import sys

import pytest
import torch

from gptqmodel.models._const import DEVICE
from gptqmodel.nn_modules.qlinear.tritonv2 import TritonV2Linear


def _validate():
    return TritonV2Linear.validate(
        bits=4,
        group_size=32,
        in_features=64,
        out_features=64,
        pack_dtype=torch.int32,
        dtype=torch.float16,
        device=DEVICE.CUDA,
    )


def _clear_cache():
    TritonV2Linear.cached_validate_once.cache_clear()


def test_validate_rejects_missing_triton(monkeypatch):
    _clear_cache()
    monkeypatch.setitem(sys.modules, "triton", None)
    monkeypatch.setattr(sys, "platform", "linux")
    try:
        ok, error = _validate()
        assert ok is False
        assert isinstance(error, ImportError)
        assert "triton" in str(error).lower()

        # The probe itself must report the failure instead of raising so the
        # selector can fall back to another backend.
        ok_once, error_once = TritonV2Linear.validate_once()
        assert ok_once is False
        assert isinstance(error_once, ImportError)
        assert "triton" in str(error_once).lower()
    finally:
        _clear_cache()


@pytest.mark.skipif(
    importlib.util.find_spec("triton") is None,
    reason="the version gate needs an importable Triton",
)
def test_validate_rejects_old_triton(monkeypatch):
    import triton

    _clear_cache()
    monkeypatch.setattr(triton, "__version__", "1.9.0")
    monkeypatch.setattr(sys, "platform", "linux")
    try:
        ok, error = _validate()
        assert ok is False
        assert "2.0.0" in str(error)
    finally:
        _clear_cache()


@pytest.mark.skipif(
    importlib.util.find_spec("triton") is None,
    reason="the GIL gate needs an importable Triton",
)
def test_validate_rejects_free_threaded_python_before_triton_3_4(monkeypatch):
    import triton

    from gptqmodel.nn_modules.qlinear import tritonv2

    _clear_cache()
    monkeypatch.setattr(triton, "__version__", "3.3.0")
    monkeypatch.setattr(tritonv2, "has_gil_disabled", lambda: True)
    monkeypatch.setattr(sys, "platform", "linux")
    try:
        ok, error = _validate()
        assert ok is False
        assert "3.4.0" in str(error)
    finally:
        _clear_cache()


def test_xpu_probe_fails_closed_when_device_is_unavailable(monkeypatch):
    from gptqmodel.nn_modules.qlinear import tritonv2

    def unavailable():
        raise RuntimeError("no XPU")

    monkeypatch.setattr(torch.xpu, "current_device", unavailable)
    assert not tritonv2.triton_xpu_available()


@pytest.mark.parametrize("device", ["cuda", "xpu"])
def test_runtime_probe_decodes_real_packed_weights(device):
    from gptqmodel.nn_modules.qlinear.tritonv2 import _probe_decoder

    if not getattr(torch, device).is_available():
        pytest.skip(f"{device} unavailable")
    pytest.importorskip("triton")
    assert _probe_decoder(torch.device(device, getattr(torch, device).current_device()))
