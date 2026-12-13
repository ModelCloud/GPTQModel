# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import tracemalloc

import numpy as np
import pytest

import ttbfp
from ttbfp import reference


@pytest.mark.parametrize("bits, signed", [(2, False), (4, False), (8, False), (8, True)])
def test_block_major_prepack_matches_reference_without_extra_flat_storage(bits, signed):
    rows, cols = 513, 251
    x = np.random.default_rng(972).standard_normal((rows, cols), dtype=np.float32)
    exp, flat = reference.pack(x, bits)
    blocks = exp.shape[1]
    expected = flat.reshape(rows, blocks, 2 * bits).transpose(1, 0, 2)
    if signed:
        mag = (expected & 127).astype(np.int16)
        expected = np.where(expected & 128, -mag, mag).astype(np.uint8)

    prepack = ttbfp.prepack_s8 if signed else ttbfp.pack_transposed
    prepack(x, bits)
    tracemalloc.start()
    try:
        actual_exp, actual = prepack(x, bits)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    np.testing.assert_array_equal(actual_exp, exp.T)
    np.testing.assert_array_equal(actual, expected.reshape(blocks, -1))
    returned = actual_exp.nbytes + actual.nbytes
    assert peak < returned + returned // 2


def test_prepack_with_older_native_library_preserves_bits(monkeypatch):
    x = np.random.default_rng(974).standard_normal((21, 27), dtype=np.float32)
    expected = (ttbfp.pack_transposed(x, 4), ttbfp.prepack_s8(x))

    monkeypatch.setattr(ttbfp, "_quantize_block_major", None)
    legacy = (ttbfp.pack_transposed(x, 4), ttbfp.prepack_s8(x))
    for old, actual in zip(legacy, expected, strict=True):
        for old_bytes, actual_bytes in zip(old, actual, strict=True):
            np.testing.assert_array_equal(old_bytes, actual_bytes)
