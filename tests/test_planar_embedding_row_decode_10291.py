# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Regression for #10291: planar embeddings row-decode below 64 MiB.

A 32768 x 768 FP16 table is 48 MiB. Whole-table planar decode materializes
the full int32 code table and dense table (~339 MiB incremental allocation
for one token), while the existing row decoder reads only the requested
packed words (~0.03 MiB). The continuous-layout 64 MiB table floor must not
apply to split-plane planar layouts.
"""

from __future__ import annotations

import pytest
import torch

from gptqmodel.nn_modules.qlinear.torch import TorchQuantEmbeddings
from gptqmodel.quantization import FORMAT


VOCAB = 32768
DIM = 768
TABLE_MIB = VOCAB * DIM * 2 / 2**20

_PLANES = {
    3: ((2, 0), (1, 2)),
    5: ((4, 0), (1, 4)),
    6: ((4, 0), (2, 4)),
    7: ((4, 0), (2, 4), (1, 6)),
}


def _gate_module(
    *,
    bits: int,
    fmt: FORMAT,
    in_features: int = VOCAB,
    out_features: int = DIM,
) -> TorchQuantEmbeddings:
    """Tiny CPU module whose gate sees an accelerator-resident table."""
    module = TorchQuantEmbeddings(
        bits=bits,
        group_size=32,
        sym=False,
        desc_act=False,
        in_features=64,
        out_features=64,
        bias=False,
        format=fmt,
    ).eval()
    module.in_features = in_features
    module.out_features = out_features
    module.qweight = torch.empty(1, device="meta")
    return module


def _meta_ids(count: int) -> torch.Tensor:
    return torch.empty(count, dtype=torch.int64, device="meta")


def test_planar_accelerator_gate_ignores_continuous_table_floor():
    planar = _gate_module(bits=7, fmt=FORMAT.GPTQ_P)
    assert planar.planar
    assert planar._embedding_row_decode_eligible(_meta_ids(1))
    assert planar._embedding_row_decode_eligible(_meta_ids(VOCAB // 12))
    assert not planar._embedding_row_decode_eligible(_meta_ids(VOCAB // 12 + 1))

    # The query-width gate and the other eligibility checks still apply.
    assert not planar._embedding_row_decode_eligible(
        torch.empty(1, dtype=torch.int16, device="meta")
    )
    assert not planar._embedding_row_decode_eligible(
        torch.empty(1, dtype=torch.int64, device="cpu")
    )
    planar.training = True
    assert not planar._embedding_row_decode_eligible(_meta_ids(1))
    planar.training = False

    # Continuous layouts keep the measured 64 MiB floor.
    continuous = _gate_module(bits=4, fmt=FORMAT.GPTQ_V2)
    assert not continuous.planar
    assert not continuous._embedding_row_decode_eligible(_meta_ids(1))
    single_plane = _gate_module(bits=4, fmt=FORMAT.GPTQ_P)
    assert not single_plane.planar
    assert not single_plane._embedding_row_decode_eligible(_meta_ids(1))
    at_floor = _gate_module(bits=4, fmt=FORMAT.GPTQ_V2, in_features=32768, out_features=1024)
    assert at_floor._embedding_row_decode_eligible(_meta_ids(1))

    # Planar 3-bit is split-plane under gptq_p and skips the floor too.
    planar_3bit = _gate_module(bits=3, fmt=FORMAT.GPTQ_P)
    assert planar_3bit.planar
    assert planar_3bit._embedding_row_decode_eligible(_meta_ids(1))


def _planar_module(device: torch.device | str, bits: int) -> TorchQuantEmbeddings:
    module = TorchQuantEmbeddings(
        bits=bits,
        group_size=32,
        sym=False,
        desc_act=False,
        in_features=VOCAB,
        out_features=DIM,
        bias=False,
        format=FORMAT.GPTQ_P,
        compile=False,
    ).to(device).eval()
    with torch.no_grad():
        module.qweight.fill_(0x01234567)
        module.qzeros.zero_()
        scales = torch.linspace(
            0.25, 1.5, module.scales.numel(), dtype=torch.float32
        ).reshape(module.scales.shape)
        module.scales.copy_(scales.to(module.scales.dtype))
    module.post_init()
    return module


def _planar_row_oracle(module: TorchQuantEmbeddings, input_ids: torch.Tensor) -> torch.Tensor:
    """Independent bit-level oracle for the requested planar embedding rows."""
    qweight = module.qweight.detach().cpu()
    qzeros = module.qzeros.detach().cpu()
    scales = module.scales.detach().cpu()
    g_idx = module.g_idx.detach().cpu()
    ids = input_ids.detach().cpu().reshape(-1)
    bits = module.bits
    planes = _PLANES[bits]
    cols = torch.arange(DIM)
    zero_blocks = cols // 32
    zero_offsets = cols % 32

    rows = []
    for token in ids.tolist():
        codes = torch.zeros(DIM, dtype=torch.int64)
        block = token // 32
        offset = token % 32
        plane_row = 0
        for width, bit_offset in planes:
            pack_factor = 32 // width
            words = qweight[
                block * bits + plane_row + offset // pack_factor
            ].to(torch.int64)
            shifts = (offset % pack_factor) * width
            codes |= ((words >> shifts) & ((1 << width) - 1)) << bit_offset
            plane_row += width
        group = int(g_idx[token].item())
        zeros = torch.zeros(DIM, dtype=torch.int64)
        zrow = 0
        for width, bit_offset in planes:
            pack_factor = 32 // width
            word_cols = zero_blocks * bits + zrow + zero_offsets // pack_factor
            words = qzeros[group][word_cols].to(torch.int64)
            shifts = (zero_offsets % pack_factor) * width
            zeros |= ((words >> shifts) & ((1 << width) - 1)) << bit_offset
            zrow += width
        rows.append((scales[group] * (codes - zeros)).to(torch.float16))
    return torch.stack(rows, dim=0).reshape(*input_ids.shape, DIM)


@pytest.mark.parametrize("bits", [3, 5, 6, 7])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="accelerator required")
def test_planar_single_token_below_64_mib_uses_row_decode(monkeypatch, bits):
    device = torch.device("cuda")
    module = _planar_module(device, bits)
    module._triton_dequant_enabled = False
    input_ids = torch.tensor([[0, 1, 31, 32, VOCAB - 1]], device=device)

    expected = _planar_row_oracle(module, input_ids)

    calls = []
    original = module.dequantize_weight

    def tracked(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(module, "dequantize_weight", tracked)

    # Warm the cached row metadata so the measurement isolates forward scratch.
    module(input_ids)
    torch.cuda.synchronize()
    calls.clear()

    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    result = module(input_ids)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - before

    assert calls == [], "planar lookup below 64 MiB must not decode the whole table"
    assert peak < TABLE_MIB * 2**20 / 2, (
        f"single-token planar lookup allocated {peak / 2**20:.2f} MiB; "
        "whole-table planar decode materializes the full code and dense tables"
    )
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
