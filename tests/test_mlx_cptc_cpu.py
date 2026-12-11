# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""CPU-runnable regression tests for CPTC Metal argument binding.

The Metal kernels themselves need Apple Silicon, but the scale-anchor binding
and prefill matmul selection are pure Python and can be checked everywhere.
"""

import numpy as np

from gptqmodel.quantization.mlx_cptc import (
    _prefill_matmul_mode,
    _scale_kernel_input,
)


def test_scale_kernel_input_none():
    assert _scale_kernel_input(None) == (None, False)


def test_scale_kernel_input_scalar_anchor_becomes_vector():
    scale = np.array(0.25, dtype=np.float32)

    bound, instream = _scale_kernel_input(scale)

    assert instream is True
    assert bound.shape == (1,)
    assert bound[0] == np.float32(0.25)


def test_scale_kernel_input_vector_is_preserved():
    scale = np.array([0.25, 0.5], dtype=np.float32)

    bound, instream = _scale_kernel_input(scale)

    assert instream is False
    assert bound is scale


def test_prefill_matmul_mode():
    # Absolute BF16 tables need an activation split only.
    assert _prefill_matmul_mode(None) == (True, True)
    # Scalar in-stream anchors need both activation and weight residuals.
    assert _prefill_matmul_mode(np.array(0.25, dtype=np.float32)) == (True, False)
    # Per-block E2M5 scales keep the existing plain matmul path.
    assert _prefill_matmul_mode(np.array([0.25, 0.5], dtype=np.float32)) == (False, False)
