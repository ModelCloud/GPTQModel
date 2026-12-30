# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""The AWQ Torch tiling policy stays inside the measured shape domain."""

import torch

from gptqmodel.nn_modules.qlinear.torch_awq import _awq_torch_tile_columns


def _kwargs(**overrides):
    values = {
        "decode_dtype": torch.float16,
        "compute_dtype": torch.float16,
        "bias_dtype": torch.float16,
    }
    values.update(overrides)
    return values


def test_tile_policy_keeps_full_path_outside_measured_domain():
    assert _awq_torch_tile_columns(4096, 8192, rows=1, **_kwargs()) == 8192
    assert _awq_torch_tile_columns(4096, 11008, rows=2049, **_kwargs()) == 11008
    assert _awq_torch_tile_columns(1024, 9216, rows=1, **_kwargs()) == 9216
    assert _awq_torch_tile_columns(4096, 11012, rows=1, **_kwargs()) == 11012


def test_tile_policy_bounds_wide_layers_by_rows_and_operand_width():
    assert _awq_torch_tile_columns(4096, 11008, rows=1, **_kwargs()) == 8192
    assert _awq_torch_tile_columns(4096, 11008, rows=2048, **_kwargs()) == 4096
    assert _awq_torch_tile_columns(8192, 28672, rows=1, **_kwargs()) == 4096
    assert (
        _awq_torch_tile_columns(
            4096,
            11008,
            rows=1,
            **_kwargs(bias_dtype=torch.float64),
        )
        == 2048
    )
