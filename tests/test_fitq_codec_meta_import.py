# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Regression test for importing ``fitq_codec`` under a meta-device context.

``gptqmodel.quantization.fitq_codec`` builds ``CODES`` at import and calls
``_f32`` for every default unit. The previous ``_f32`` built a torch tensor and
called ``.item()``, which fails on a meta tensor with::

    RuntimeError: Tensor.item() cannot be called on meta tensors

Transformers' AWQ load imports the qlinear kernels, and through
``nn_modules/qlinear/fitq.py`` this module, inside ``with torch.device('meta'):``,
so every AWQ checkpoint load through Transformers failed before inference.
"""

from __future__ import annotations

import sys

import pytest
import torch


_MOD = "gptqmodel.quantization.fitq_codec"


@pytest.fixture(autouse=True)
def _restore_module():
    """Re-running the module body defines new ``FITQCode`` objects; restore the
    original entry so other tests keep the identities they imported."""

    original = sys.modules.get(_MOD)
    try:
        yield
    finally:
        if original is None:
            sys.modules.pop(_MOD, None)
        else:
            sys.modules[_MOD] = original


def _drop_module():
    sys.modules.pop(_MOD, None)


def test_f32_matches_torch_view_path():
    _drop_module()
    from gptqmodel.quantization.fitq_codec import _f32

    cases = [
        0x00000000,  # +0.0
        0x80000000,  # -0.0
        0x3F800000,  # +1.0
        0xBF800000,  # -1.0
        0x00000001,  # min subnormal
        0x7F7FFFFF,  # max finite
        0x7F800000,  # +inf
        0x3C99E99B,  # t2 default unit
        0x3E14F4B8,  # t3p5 default unit
    ]
    for bits in cases:
        got = _f32(bits)
        signed = bits - (1 << 32) if bits >= 1 << 31 else bits
        want = torch.tensor([signed], dtype=torch.int32).view(torch.float32).item()
        assert isinstance(got, float)
        assert got == want and str(got) == str(want), f"bits=0x{bits:08X} got={got!r} want={want!r}"

    nan = _f32(0x7FC00000)
    assert nan != nan


def test_module_imports_under_meta_device():
    _drop_module()
    with torch.device("meta"):
        import gptqmodel.quantization.fitq_codec as codec

    for code in codec.CODES.values():
        assert isinstance(code.default_unit, float)
