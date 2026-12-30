# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native NFX CPU prefill scratch bound and tiled-row parity."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from gptqmodel_nfx import cpu


ROOT = Path(__file__).resolve().parents[1]


def _require_vbmi() -> None:
    if not cpu.available():
        pytest.skip("NFX CPU C++ toolchain unavailable")
    if not cpu.load().has_vbmi():
        pytest.skip("native NFX prefill requires AVX-512 VBMI")


@pytest.mark.parametrize("fmt", ["nf28", "nf57"])
def test_prefill_scratch_is_bounded_by_row_tile(fmt):
    _require_vbmi()
    rows = 8192
    command = [
        sys.executable, str(ROOT / "scripts/bench_nfx_native_scratch.py"),
        "--format", fmt, "--rows", str(rows), "--n", "4096", "--k", "4096",
        "--threads", "16", "--warmup", "0", "--iters", "1", "--worker",
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    record = json.loads(result.stdout.strip().splitlines()[-1])
    element_bytes = 4 if fmt == "nf28" else 8
    output_bytes = rows * 4096 * element_bytes
    # Before the tiled path, the per-thread partial grew with M and added
    # 32 MiB at M=8192. The row tile caps that allocation at 4 MiB plus the
    # small decoded weight panel.
    assert record["peak_increment_bytes"] <= output_bytes + 12 * 2**20


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_tiled_prefill_matches_fp64_oracle_and_row_tiles(dtype):
    _require_vbmi()
    torch.set_num_threads(16)
    generator = torch.Generator().manual_seed(613)
    n, k = 4097, 64
    weight = torch.randn(n, k, generator=generator, dtype=dtype)
    bias = torch.randn(n, generator=generator, dtype=dtype)
    layer = cpu.NfxCpuLinear.from_weight(weight, bias)
    x = torch.randn(2048, k, generator=generator, dtype=dtype)
    with torch.inference_mode():
        full = layer(x)
        tiled = layer(x[:1025])
    oracle = (x[:1025].double() @ weight.double().T + bias.double()).to(dtype)
    tolerance = 2e-5 if dtype == torch.float32 else 1e-11
    torch.testing.assert_close(tiled, oracle, rtol=tolerance, atol=tolerance)
    # The trailing tile and the odd output column must not alter the first tile.
    assert torch.equal(tiled, full[:1025])
    with torch.inference_mode():
        assert torch.equal(tiled, layer(x[:1025]))
