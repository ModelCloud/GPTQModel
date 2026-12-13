# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""CPU and MPS are single-device families; every spelling must name one device.

torch reports an MPS tensor as ``mps:0`` while a quantize config or the pool's
own discovery says plain ``mps``. Treating those as different keys made a pool
built from ``mps`` reject every ``mps:0`` submit, so MPS quantization failed
with "Device not in pool" before it started.
"""

import torch

from gptqmodel.utils.looper_helpers import _canonical_device
from gptqmodel.utils.threadx import DeviceThreadPool, _coerce_device


def _key(device) -> str:
    # The key helper is instance state only by accident; it reads no attributes.
    return DeviceThreadPool._key(object.__new__(DeviceThreadPool), device)


def test_single_device_families_collapse_their_ordinal():
    assert _key(torch.device("mps")) == _key(torch.device("mps", 0)) == "mps"
    assert _key(torch.device("cpu")) == _key(torch.device("cpu", 0)) == "cpu"


def test_accelerators_keep_their_ordinal():
    # Distinct CUDA ordinals are distinct devices and must stay separate.
    assert _key(torch.device("cuda", 0)) == "cuda:0"
    assert _key(torch.device("cuda", 1)) == "cuda:1"
    assert _key(torch.device("cuda")) == "cuda"


def test_coerce_device_normalises_the_mps_spelling():
    assert _coerce_device("mps") == torch.device("mps", 0)
    assert _coerce_device(torch.device("mps")) == torch.device("mps", 0)
    assert _coerce_device("mps:0") == torch.device("mps", 0)
    assert _coerce_device("cpu") == torch.device("cpu")


def test_coerce_device_normalises_the_mps_support_family():
    from gptqmodel.models._const import DEVICE

    assert _coerce_device(DEVICE.MPS) == torch.device("mps", 0)


def test_canonical_device_normalises_the_mps_spelling():
    assert _canonical_device(torch.device("mps")) == torch.device("mps", 0)
    assert _canonical_device(torch.device("mps", 0)) == torch.device("mps", 0)
    assert _canonical_device(torch.device("cpu")) == torch.device("cpu")
