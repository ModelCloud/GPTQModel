# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""CDQuant/ReCast forward must release the FP32 activation before concatenation."""

import pytest
import torch

from gptqmodel.nn_modules.qlinear.cdquant import CDQuantLinear
from gptqmodel.nn_modules.qlinear.recast import ReCastLinear
from gptqmodel.quantization import FORMAT


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _module(kind: str, *, in_features: int, out_features: int, dtype: torch.dtype):
    if kind == "cdquant":
        module = CDQuantLinear(
            bits=2,
            in_features=in_features,
            out_features=out_features,
            group_size=128,
            bias=True,
            format=FORMAT.CDQUANT,
            dtype=dtype,
        )
        module.cdquant_codes.random_(0, 256)
        module.cdquant_scales.fill_(1.0)
        module.cdquant_offsets.zero_()
    else:
        module = ReCastLinear(
            bits=2,
            in_features=in_features,
            out_features=out_features,
            group_size=128,
            sym=True,
            recast_mode="signed",
            bias=True,
            format=FORMAT.RECAST,
            dtype=dtype,
        )
        module.recast_codes.random_(0, 256)
        module.recast_scales.fill_(1.0)
    module.bias.zero_()
    module.post_init()
    return module


def _tiled_cat_reference(module, x: torch.Tensor) -> torch.Tensor:
    """The previous per-output-tile ``cat`` implementation, kept as an oracle."""

    rows = module.input_rows(x)
    dtype = x.dtype
    flat = x.reshape(rows, module.in_features).to(torch.float32)
    rows_per_tile = max(1, module.DECODE_TILE_VALUES // max(1, module.in_features))
    chunks = []
    for start in range(0, module.out_features, rows_per_tile):
        stop = min(start + rows_per_tile, module.out_features)
        weight = module._decoded_rows(start, stop)
        y = torch.nn.functional.linear(flat, weight)
        if module.bias is not None:
            y = y + module.bias[start:stop]
        chunks.append(y)
        del weight
    out = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=-1)
    return out.reshape(*x.shape[:-1], module.out_features).to(dtype)


@pytest.mark.parametrize("kind", ("cdquant", "recast"))
@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16, torch.float32))
@pytest.mark.parametrize("device", DEVICES)
def test_tiled_forward_matches_cat_reference_bitwise(kind, dtype, device):
    torch.manual_seed(11)
    module = _module(kind, in_features=64, out_features=96, dtype=dtype).to(device)
    module.DECODE_TILE_VALUES = 8 * module.in_features
    x = torch.randn(5, 64, device=device, dtype=dtype)
    with torch.inference_mode():
        actual = module(x)
        expected = _tiled_cat_reference(module, x)
    assert actual.dtype == dtype
    assert torch.equal(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA/ROCm device")
@pytest.mark.parametrize("kind", ("cdquant", "recast"))
def test_tiled_forward_bounds_peak_allocation(kind):
    device = torch.device("cuda")
    in_features, out_features, rows = 4096, 4096, 2048
    module = _module(kind, in_features=in_features, out_features=out_features, dtype=torch.bfloat16).to(device)
    x = torch.randn(rows, in_features, device=device, dtype=torch.bfloat16)

    with torch.inference_mode():
        warm = module(x)
        del warm
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        out = module(x)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - baseline

    assert out.shape == (rows, out_features) and out.dtype == x.dtype
    # The old path kept the FP32 activation (32 MiB) live through torch.cat,
    # so it peaked at 112 MiB (activation + chunks + cat output + cast output).
    # Releasing the activation before concatenation measures 79-82 MiB on
    # RTX 4090/5090; 96 MiB allows allocator/GEMM workspace variance while
    # staying below the 112 MiB baseline.
    assert peak < 96 << 20, f"{kind} forward peak {peak / 2**20:.1f} MiB exceeds 96 MiB"
