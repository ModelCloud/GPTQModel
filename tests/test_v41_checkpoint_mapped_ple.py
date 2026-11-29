# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the mapped Engram table that the DeepSeek V4.1 Flash port reads."""

import pytest
import torch
from safetensors.torch import save_file

from gptqmodel.utils.ple_mmap import MappedPLETable


@pytest.mark.parametrize("separate_shards", [False, True])
def test_mapped_ple_gathers_owned_rows_in_order(tmp_path, separate_shards):
    prefix = "layers.0.engram.embed"
    weight = torch.arange(96).reshape(3, 32).to(torch.float8_e4m3fn)
    scale = torch.ones((3, 1), dtype=torch.float8_e8m0fnu)
    weight_path = tmp_path / "weight.safetensors"
    scale_path = tmp_path / "scale.safetensors" if separate_shards else weight_path
    if separate_shards:
        save_file({prefix + ".weight": weight}, weight_path)
        save_file({prefix + ".scale": scale}, scale_path)
    else:
        save_file({prefix + ".weight": weight, prefix + ".scale": scale}, weight_path)

    with MappedPLETable(weight_path, prefix, scale_path=scale_path, max_gather_rows=3) as table:
        assert (table.rows, table.width) == (3, 32)
        table.prefetch([2, 0, 2])
        gathered = table.gather([2, 0, 2])
        table.release()
        with pytest.raises(ValueError, match="bounded row count"):
            table.gather([0, 1, 2, 0])
        with pytest.raises(IndexError, match="outside table"):
            table.gather([3])

    expected_weight = b"".join(weight.view(torch.uint8)[row].numpy().tobytes() for row in (2, 0, 2))
    expected_scale = b"".join(scale.view(torch.uint8)[row].numpy().tobytes() for row in (2, 0, 2))
    assert gathered == (expected_weight, expected_scale)
    with pytest.raises(RuntimeError, match="closed"):
        table.gather([0])
