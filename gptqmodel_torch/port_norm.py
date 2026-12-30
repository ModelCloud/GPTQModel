# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Shared normalization operators for native ports."""


def waveform_unit_norm(vector, length=None, padding_value=0.0):
    """Use the unpadded prefix for NumPy statistics and restore padding."""
    import numpy as np

    samples = vector[:length]
    result = (vector - samples.mean()) / np.sqrt(samples.var() + 1e-7)
    if length is not None and length < result.shape[0]:
        result[length:] = padding_value
    return result
