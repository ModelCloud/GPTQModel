# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""AQLM and GPTVQ inference-forward transient scratch and parity regressions."""

from __future__ import annotations

import weakref

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.nn_modules.qlinear._numerics import (
    autocast_active,
    codebook_rounding_dtype,
    linear_fp32_reduce,
    linear_wide_bias,
)
from gptqmodel.nn_modules.qlinear.aqlm_torch import AQLMLinear
from gptqmodel.nn_modules.qlinear.gptvq import GPTVQLinear
from gptqmodel.quantization import gptvq_codec as gptvq_codec
from gptqmodel.quantization.aqlm_codec import (
    AQLM_CODE_LAYOUT_PAIRED12,
    AQLM_CODE_LAYOUT_SIGNED,
    decode_aqlm_weight,
    pack_codebook_indices,
)
from gptqmodel.quantization.gptvq import GPTVQQuantResult
from gptqmodel.utils.backend import BACKEND


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
MIB = 1024 * 1024


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live storage bytes of tensors produced by Torch ops in one call."""

    def __init__(self, ignore=()):
        super().__init__()
        self._refs = {}
        self.peak = 0
        self._ignore = {
            tensor.untyped_storage().data_ptr()
            for tensor in ignore
            if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
        }

    def _clean(self):
        for ptr in [ptr for ptr, (ref, _) in self._refs.items() if ref() is None]:
            del self._refs[ptr]

    def _track(self, result):
        if isinstance(result, torch.Tensor):
            items = [result]
        elif isinstance(result, (tuple, list)):
            items = [item for item in result if isinstance(item, torch.Tensor)]
        else:
            items = []
        self._clean()
        for tensor in items:
            if tensor.numel() == 0:
                continue
            storage = tensor.untyped_storage()
            ptr = storage.data_ptr()
            if ptr in self._refs or ptr in self._ignore:
                continue
            self._refs[ptr] = (weakref.ref(storage), storage.nbytes())
        self.peak = max(self.peak, sum(size for _, size in self._refs.values()))

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


def _measure_peak(device, run, ignore=()):
    run()
    if device == "cuda":
        torch.cuda.synchronize()
    probe = _LiveBytesProbe(ignore=ignore)
    with probe:
        output = run()
    if device == "cuda":
        torch.cuda.synchronize()
    del output
    return probe.peak / MIB


def _aqlm_module(
    device,
    out_features=4096,
    in_features=4096,
    *,
    bits=12,
    num_codebooks=2,
    dtype=torch.float16,
    seed=11,
    layout_version=AQLM_CODE_LAYOUT_SIGNED,
):
    generator = torch.Generator().manual_seed(seed)
    codebook_size = 1 << bits
    codebooks = torch.randn(
        (num_codebooks, codebook_size, 1, 8), generator=generator
    ).to(dtype=dtype, device=device)
    indices = torch.randint(
        0,
        codebook_size,
        (out_features, in_features // 8, num_codebooks),
        generator=generator,
    )
    codes = pack_codebook_indices(indices, bits, layout_version=layout_version).to(device)
    scales = (
        torch.rand((out_features, 1, 1, 1), generator=generator) + 0.5
    ).to(dtype=dtype, device=device)
    module = AQLMLinear(
        bits=2,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        backend=BACKEND.AQLM_TORCH,
        num_codebooks=num_codebooks,
        nbits_per_codebook=bits,
        in_group_size=8,
        out_group_size=1,
        layout_version=layout_version,
        dtype=dtype,
        register_buffers=True,
    ).to(device)
    module.codebooks.copy_(codebooks)
    module.codes.copy_(codes)
    module.scales.copy_(scales)
    module._validate_loaded_state()
    return module


def _gptvq_module(device, out_features=4096, in_features=4096, seed=11):
    generator = torch.Generator().manual_seed(seed)
    groups = gptvq_codec.gptvq_group_count(out_features, in_features)
    packed = torch.randint(
        0,
        256,
        (groups, gptvq_codec.GPTVQ_GROUP_BYTES),
        dtype=torch.uint8,
        generator=generator,
    ).to(device)
    table = torch.randint(
        -127,
        128,
        (
            groups,
            gptvq_codec.GPTVQ_CODEBOOK_SIZE,
            gptvq_codec.GPTVQ_VECTOR_SIZE,
        ),
        dtype=torch.int8,
        generator=generator,
    ).to(device)
    scale = (torch.rand(groups, generator=generator) * 0.05 + 0.01).to(device)
    result = GPTVQQuantResult(
        indices=packed,
        codebook=table,
        codebook_scale=scale,
        quantized_weight=None,
        in_features=in_features,
        out_features=out_features,
        bits=2,
        group_size=gptvq_codec.GPTVQ_GROUP_SIZE,
        group_rows=gptvq_codec.GPTVQ_GROUP_ROWS,
        group_columns=gptvq_codec.GPTVQ_GROUP_COLUMNS,
        vector_size=gptvq_codec.GPTVQ_VECTOR_SIZE,
        index_bits=gptvq_codec.GPTVQ_INDEX_BITS,
        layout_version=gptvq_codec.GPTVQ_LAYOUT_VERSION,
        stats={},
    )
    module = GPTVQLinear(
        bits=2,
        in_features=in_features,
        out_features=out_features,
        bias=False,
    ).to(device)
    module.pack(None, gptvq_result=result)
    module.post_init()
    return module


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    ("rows", "cpu_limit_mib", "cuda_limit_mib"),
    [(1, 14.0, 14.0), (2048, 28.5, 26.5)],
)
def test_aqlm_forward_peak_scratch_is_bounded(device, rows, cpu_limit_mib, cuda_limit_mib):
    limit_mib = cpu_limit_mib if device == "cpu" else cuda_limit_mib
    module = _aqlm_module(device)
    x = torch.randn(
        (rows, 4096),
        dtype=torch.float16,
        generator=torch.Generator().manual_seed(101),
    ).to(device)
    peak = _measure_peak(
        device,
        lambda: module(x),
        ignore=(x, *module.buffers()),
    )
    # Previous base: 16.26 MiB at M=1 and 32.0 MiB at M=2048; the current
    # baseline before direct staging measured 29.25 CPU / 27.00 CUDA at M=2048,
    # while direct staging measured 28.25 CPU / 26.00 CUDA.
    assert peak < limit_mib, f"{device} AQLM forward M={rows} peak {peak:.2f} MiB"


@pytest.mark.parametrize("device", DEVICES)
def test_aqlm_decode_peak_scratch_is_bounded(device):
    generator = torch.Generator().manual_seed(17)
    codebooks = torch.randn((2, 256, 1, 8), generator=generator).to(
        dtype=torch.float16, device=device
    )
    codes = pack_codebook_indices(
        torch.randint(0, 256, (2048, 256, 2), generator=generator), 8
    ).to(device)
    scales = (
        torch.rand((2048, 1, 1, 1), generator=generator) + 0.5
    ).to(dtype=torch.float16, device=device)
    peak = _measure_peak(
        device,
        lambda: decode_aqlm_weight(
            codebooks,
            codes,
            scales,
            out_dtype=torch.float32,
            device=device,
        ),
        ignore=(codebooks, codes, scales),
    )
    # Base: 26.02 MiB on CPU and CUDA.
    assert peak < 24.0, f"{device} AQLM decode peak {peak:.2f} MiB"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    ("rows", "limit_mib"),
    [(1, 14.0), (512, 30.0)],
)
def test_aqlm_paired12_forward_peak_scratch_is_bounded(device, rows, limit_mib):
    module = _aqlm_module(device, layout_version=AQLM_CODE_LAYOUT_PAIRED12)
    x = torch.randn(
        (rows, 4096),
        dtype=torch.float16,
        generator=torch.Generator().manual_seed(101),
    ).to(device)
    peak = _measure_peak(
        device,
        lambda: module(x),
        ignore=(x, *module.buffers()),
    )
    assert peak < limit_mib, f"{device} paired12 AQLM forward M={rows} peak {peak:.2f} MiB"


@pytest.mark.parametrize("device", DEVICES)
def test_aqlm_paired12_decode_peak_scratch_is_bounded(device):
    generator = torch.Generator().manual_seed(17)
    codebooks = torch.randn((2, 4096, 1, 8), generator=generator).to(
        dtype=torch.float16, device=device
    )
    raw = torch.randint(0, 4096, (2048, 256, 2), generator=generator, dtype=torch.int64)
    codes = pack_codebook_indices(
        raw, 12, layout_version=AQLM_CODE_LAYOUT_PAIRED12
    ).to(device)
    scales = (
        torch.rand((2048, 1, 1, 1), generator=generator) + 0.5
    ).to(dtype=torch.float16, device=device)
    peak = _measure_peak(
        device,
        lambda: decode_aqlm_weight(
            codebooks,
            codes,
            scales,
            out_dtype=torch.float32,
            device=device,
            layout_version=AQLM_CODE_LAYOUT_PAIRED12,
        ),
        ignore=(codebooks, codes, scales),
    )
    assert peak < 24.0, f"{device} paired12 AQLM decode peak {peak:.2f} MiB"


def test_aqlm_default_recipe_cpu_forward_peak_and_parity_are_bounded():
    module = _aqlm_module(
        "cpu",
        bits=16,
        num_codebooks=1,
        dtype=torch.float16,
    )
    x = torch.randn(
        (1, 4096),
        dtype=torch.float16,
        generator=torch.Generator().manual_seed(103),
    )
    peak = _measure_peak(
        "cpu",
        lambda: module(x),
        ignore=(x, *module.buffers()),
    )
    # The default 1x16 recipe's CPU decode previously allocated zeros beside
    # the gathered FP32 codebook plane (13.00 MiB peak); reusing the first
    # gathered plane keeps it below 10 MiB (9.01 MiB).
    assert peak < 10.0, f"CPU 1x16 AQLM forward peak {peak:.2f} MiB"
    assert torch.equal(module(x).view(torch.uint8), _legacy_aqlm_tiled_forward(module, x).view(torch.uint8))


@pytest.mark.parametrize("device", DEVICES)
def test_gptvq_forward_peak_scratch_is_bounded(device):
    module = _gptvq_module(device)
    x = torch.randn(
        (1, 4096),
        dtype=torch.float16,
        generator=torch.Generator().manual_seed(101),
    ).to(device)
    peak = _measure_peak(
        device,
        lambda: module(x),
        ignore=(x, *module.buffers()),
    )
    # Base: 12.09 MiB live scratch on CPU and CUDA.
    assert peak < 11.0, f"{device} GPTVQ forward peak {peak:.2f} MiB"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("rows", [2048])
def test_gptvq_prefill_forward_peak_scratch_is_bounded(device, rows):
    module = _gptvq_module(device)
    x = torch.randn(
        (rows, 4096),
        dtype=torch.float16,
        generator=torch.Generator().manual_seed(107),
    ).to(device)
    peak = _measure_peak(
        device,
        lambda: module(x),
        ignore=(x, *module.buffers()),
    )
    # Base: 56.06 MiB CPU / 56.56 MiB CUDA from widening the whole prefill
    # activation plane to FP32 beside the output and decoded weight tile.
    assert peak < 32.0, f"{device} GPTVQ prefill forward peak {peak:.2f} MiB"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    ("rows", "limit_mib"),
    [(1024, 11.0), (2048, 23.0)],
)
def test_gptvq_decode_peak_scratch_is_bounded(device, rows, limit_mib):
    generator = torch.Generator().manual_seed(17)
    groups = gptvq_codec.gptvq_group_count(rows, rows)
    packed = torch.randint(
        0, 256, (groups, 512), dtype=torch.uint8, generator=generator
    ).to(device)
    table = torch.randint(
        -127,
        128,
        (groups, gptvq_codec.GPTVQ_CODEBOOK_SIZE, 2),
        dtype=torch.int8,
        generator=generator,
    ).to(device)
    scale = (torch.rand(groups, generator=generator) * 0.05 + 0.01).to(device)
    peak = _measure_peak(
        device,
        lambda: gptvq_codec.decode_gptvq_weight(
            packed,
            table,
            scale,
            out_features=rows,
            in_features=rows,
            dtype=torch.float32,
        ),
        ignore=(packed, table, scale),
    )
    # Base: 12.06 MiB at 1024 and 24.25 MiB at 2048 on CPU and CUDA.
    assert peak < limit_mib, f"{device} GPTVQ decode {rows} peak {peak:.2f} MiB"


def _legacy_gptvq_decode(packed, table, scale, out_features, in_features):
    groups = packed.shape[0]
    decoded_table = table.to(torch.float32) * scale[:, None, None]
    view = packed.reshape(groups, 8, 64)
    low = (view & 0x0F).to(torch.int64)
    high = ((view >> 4) & 0x0F).to(torch.int64)
    indices = torch.stack((low, high), dim=-1).reshape(groups, 1024)
    gather = indices.unsqueeze(-1).expand(-1, -1, 2)
    values = torch.gather(decoded_table, 1, gather).reshape(groups, 8, 256)
    blocks = values.view(
        out_features // 8, in_features // 256, 8, 256
    )
    return blocks.permute(0, 2, 1, 3).reshape(
        out_features, in_features
    ).contiguous()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    ("out_features", "in_features"),
    [(1024, 1024), (1024, 2048)],
)
def test_gptvq_decode_matches_int64_oracle_bitwise(
    device, out_features, in_features
):
    generator = torch.Generator().manual_seed(29)
    groups = gptvq_codec.gptvq_group_count(out_features, in_features)
    packed = torch.randint(
        0, 256, (groups, 512), dtype=torch.uint8, generator=generator
    ).to(device)
    table = torch.randint(
        -127,
        128,
        (groups, gptvq_codec.GPTVQ_CODEBOOK_SIZE, 2),
        dtype=torch.int8,
        generator=generator,
    ).to(device)
    scale = (torch.rand(groups, generator=generator) * 0.05 + 0.01).to(device)
    actual = gptvq_codec.decode_gptvq_weight(
        packed,
        table,
        scale,
        out_features=out_features,
        in_features=in_features,
        dtype=torch.float32,
    )
    expected = _legacy_gptvq_decode(
        packed, table, scale, out_features, in_features
    )
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "codebook_dtype", [torch.float16, torch.bfloat16, torch.float32]
)
@pytest.mark.parametrize("out_dtype", [torch.float16, torch.float32])
def test_aqlm_decode_storage_dtypes_match_fp32_oracle_bitwise(
    device, codebook_dtype, out_dtype
):
    from gptqmodel.quantization.aqlm_codec import unpack_codebook_indices

    generator = torch.Generator().manual_seed(31)
    rows, groups, num_codebooks = 17, 4, 2
    codebooks = torch.randn(
        (num_codebooks, 256, 1, 8), generator=generator
    ).to(dtype=codebook_dtype, device=device)
    raw_indices = torch.randint(
        0, 256, (rows, groups, num_codebooks), generator=generator
    )
    codes = pack_codebook_indices(raw_indices, 8).to(device)
    scales = (
        torch.rand((rows, 1, 1, 1), generator=generator) + 0.25
    ).to(dtype=codebook_dtype, device=device)

    actual = decode_aqlm_weight(
        codebooks, codes, scales, out_dtype=out_dtype, device=device
    )
    tiled = decode_aqlm_weight(
        codebooks, codes, scales, out_dtype=out_dtype, device=device, tile_rows=3
    )
    assert torch.equal(actual, tiled)

    indices = unpack_codebook_indices(codes, 8)
    reference_cb = codebooks.to(torch.float32)
    reference = torch.zeros(
        (rows, groups, 8), dtype=torch.float32, device=device
    )
    for codebook_index in range(num_codebooks):
        selected = reference_cb[codebook_index].reshape(256, 8)[
            indices[:, :, codebook_index]
        ]
        reference.add_(selected)
        del selected
    reference.mul_(scales.to(torch.float32).reshape(rows, 1, 1))
    expected = reference.reshape(rows, groups * 8).to(out_dtype)
    assert torch.equal(actual, expected)


def _legacy_aqlm_tiled_forward(module, x):
    """Pre-change forward: retain every tile and concatenate them at the end."""

    rounding_dtype = codebook_rounding_dtype(x.dtype, module.codebooks.dtype)
    tile_rows = module._decode_tile_rows()
    bias = getattr(module, "bias", None)
    wide_output = None
    if module.adapter is not None:
        wide_output = (
            torch.float32
            if bias is None
            else torch.promote_types(torch.float32, bias.dtype)
        )
    use_wide = (
        wide_output is not None
        or rounding_dtype != x.dtype
        or autocast_active(x.device.type)
    )
    tiles = []
    for start in range(0, module.out_features, tile_rows):
        end = min(module.out_features, start + tile_rows)
        weight = decode_aqlm_weight(
            module.codebooks,
            module.codes[start:end],
            module.scales[start:end],
            out_dtype=rounding_dtype,
            device=x.device,
        )
        tile_bias = None if bias is None else bias[start:end]
        if use_wide:
            tiles.append(
                linear_wide_bias(x, weight, tile_bias, out_dtype=wide_output)
            )
        else:
            tiles.append(linear_fp32_reduce(x, weight, tile_bias))
        del weight
    out = tiles[0] if len(tiles) == 1 else torch.cat(tiles, dim=-1)
    out = out.reshape(*x.shape[:-1], module.out_features)
    if module.adapter is not None:
        out = module.adapter.apply(x=x, out=out)
    return out.to(dtype=x.dtype)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("adapter", [False, True])
@pytest.mark.parametrize("force_staging", [False, True])
def test_aqlm_multi_tile_forward_matches_legacy_cat_bitwise(
    device, adapter, force_staging, monkeypatch
):
    module = _aqlm_module(
        device,
        out_features=512,
        in_features=4096,
        bits=8,
        num_codebooks=2,
        seed=41,
    )
    module.DECODE_TILE_VALUES = 1 << 20
    if adapter:
        from gptqmodel.adapter.adapter import Lora

        lora_a = torch.randn(
            (4096, 4),
            generator=torch.Generator().manual_seed(47),
            dtype=torch.float32,
        ).to(device=device, dtype=torch.float16)
        lora_b = torch.randn(
            (4, 512),
            generator=torch.Generator().manual_seed(53),
            dtype=torch.float32,
        ).to(device=device, dtype=torch.float16)
        module.adapter = Lora(rank=4, lora_A=lora_a, lora_B=lora_b)
    x = torch.randn(
        (4, 4096),
        dtype=torch.float16,
        generator=torch.Generator().manual_seed(43),
    ).to(device)
    if force_staging:
        monkeypatch.setattr(AQLMLinear, "DIRECT_CAT_BYTES", 0, raising=False)
    actual = module(x)
    expected = _legacy_aqlm_tiled_forward(module, x)
    assert torch.equal(actual, expected)
