# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Q4_K/Q5_K/Q6_K Triton metadata builds must not duplicate whole-layer scratch.

The cache retains only compact scale/minimum planes, but the old build decoded
all rows at once in FP16/FP32 and then held separate product and transposed
copies, so a large K-quant layer briefly held several times its retained
metadata (38 MiB extra for Q6_K 4096x11008). These tests pin the in-place
metadata build and check that every cache plane is bitwise identical to an
independent NumPy decode.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from gptqmodel.nn_modules.qlinear.gguf import GGUFTorchLinear
from gptqmodel.nn_modules.qlinear.gguf_triton import GGUFTritonKernel


requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm GPU required")


def _packed_source(bits: str, in_features: int, out_features: int) -> GGUFTorchLinear:
    torch.manual_seed(4811)
    linear = torch.nn.Linear(in_features, out_features, bias=False, dtype=torch.float16)
    with torch.no_grad():
        linear.weight.normal_(mean=0.0, std=0.02)
    source = GGUFTorchLinear(
        bits=bits,
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        register_buffers=False,
    )
    source.pack_original(linear, scales=None, zeros=None)
    source.post_init()
    return source


def _triton_module(
    source: GGUFTorchLinear,
    bits: str,
    in_features: int,
    out_features: int,
    device: str,
) -> GGUFTritonKernel:
    module = GGUFTritonKernel(
        bits=bits,
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        register_buffers=True,
    )
    module.load_state_dict(source.state_dict(), strict=True)
    return module.to(device).eval()


def _unpack_q4_k_scales_numpy(scales: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rows, blocks = scales.shape[:2]
    packed = np.ascontiguousarray(scales).reshape(rows * blocks, 3, 4)
    d, m, md = packed[:, 0, :], packed[:, 1, :], packed[:, 2, :]
    sc = np.concatenate([d & 0x3F, (md & 0x0F) | ((d >> 2) & 0x30)], axis=-1).reshape(rows, blocks, 8)
    mins = np.concatenate([m & 0x3F, (md >> 4) | ((m >> 2) & 0x30)], axis=-1).reshape(rows, blocks, 8)
    return sc, mins


def _expected_q4_q5_metadata(blocks: np.ndarray, dtype: torch.dtype) -> tuple[np.ndarray, np.ndarray]:
    rows, num_blocks = blocks.shape[:2]
    d = np.ascontiguousarray(blocks[..., :2]).view(np.float16)[..., 0]
    dmin = np.ascontiguousarray(blocks[..., 2:4]).view(np.float16)[..., 0]
    sc, mins = _unpack_q4_k_scales_numpy(blocks[..., 4:16])
    np_dtype = np.float16 if dtype == torch.float16 else np.float32
    scale = (d.astype(np_dtype).reshape(rows, num_blocks, 1) * sc.astype(np_dtype)).transpose(1, 2, 0)
    min_value = (dmin.astype(np_dtype).reshape(rows, num_blocks, 1) * mins.astype(np_dtype)).transpose(1, 2, 0)
    return np.ascontiguousarray(scale), np.ascontiguousarray(min_value)


def _expected_q6_scale(blocks: np.ndarray, *, force_wide: bool = False) -> tuple[np.ndarray, torch.dtype]:
    rows, num_blocks = blocks.shape[:2]
    subscales = np.ascontiguousarray(blocks[..., 192:208]).view(np.int8)
    d = np.ascontiguousarray(blocks[..., 208:210]).view(np.float16)[..., 0]
    product = d.astype(np.float32).reshape(rows, num_blocks, 1) * subscales.astype(np.float32)
    limit = np.finfo(np.float16).max / 32.0
    wide = force_wide or bool(np.any((product > limit) | (product < -limit)))
    dtype = np.float32 if wide else np.float16
    return np.ascontiguousarray(product.astype(dtype).transpose(1, 2, 0)), (torch.float32 if wide else torch.float16)


@pytest.mark.parametrize("bits", ["q4_k", "q5_k", "q6_k"])
@pytest.mark.parametrize("wide_dot", [False, True])
def test_k_quant_metadata_matches_numpy_oracle(bits, wide_dot):
    in_features, out_features = 1024, 37
    source = _packed_source(bits, in_features, out_features)
    module = _triton_module(source, bits, in_features, out_features, "cpu")

    entry = module._build_triton_cache(torch.device("cpu"), wide_dot=wide_dot)
    blocks, _, _ = module._reshape_blocks(device=torch.device("cpu"))
    blocks_np = blocks.detach().contiguous().numpy()

    if bits in ("q4_k", "q5_k"):
        expected_dtype = torch.float32 if wide_dot else torch.float16
        expected_scale, expected_min = _expected_q4_q5_metadata(blocks_np, expected_dtype)
        assert entry["scale"].dtype == expected_dtype
        assert entry["min"].dtype == expected_dtype
        assert entry["scale"].is_contiguous()
        assert entry["min"].is_contiguous()
        torch.testing.assert_close(entry["scale"].cpu(), torch.from_numpy(expected_scale), rtol=0, atol=0)
        torch.testing.assert_close(entry["min"].cpu(), torch.from_numpy(expected_min), rtol=0, atol=0)
    else:
        expected_scale, expected_dtype = _expected_q6_scale(blocks_np, force_wide=wide_dot)
        assert entry["scale"].dtype == expected_dtype
        assert entry["scale"].is_contiguous()
        torch.testing.assert_close(
            entry["scale"].cpu(),
            torch.from_numpy(expected_scale),
            rtol=0,
            atol=0,
        )


def test_q6_k_wide_scale_cache_falls_back_to_fp32():
    in_features, out_features = 256, 64
    module = GGUFTritonKernel(
        bits="q6_k",
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        register_buffers=True,
    ).eval()
    blocks = np.zeros((out_features, 210), dtype=np.uint8)
    blocks[:, :128] = 0x11
    blocks[:, 128:192] = 0xAA
    blocks[:, 192:208] = 0x7F  # signed int8 127
    blocks[:, 208:210] = np.array([1000], dtype=np.float16).view(np.uint8)
    module.qweight.copy_(torch.from_numpy(blocks))

    entry = module._build_triton_cache(torch.device("cpu"), wide_dot=False)
    assert entry["scale"].dtype == torch.float32
    expected = np.full((1, 16, out_features), 1000.0 * 127.0, dtype=np.float32)
    torch.testing.assert_close(
        entry["scale"].cpu(),
        torch.from_numpy(expected),
        rtol=0,
        atol=0,
    )


@requires_cuda
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("bits", "qtype"),
    [("q4_k", "Q4_K"), ("q5_k", "Q5_K"), ("q6_k", "Q6_K")],
)
def test_k_quant_cache_build_peak_is_bounded(bits, qtype):
    in_features, out_features = 4096, 11008
    source = _packed_source(bits, in_features, out_features)
    module = _triton_module(source, bits, in_features, out_features, "cuda")
    module._permute_packed_weight()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()

    with torch.inference_mode():
        entry = module._build_triton_cache(torch.device("cuda"), wide_dot=False)
    torch.cuda.synchronize()

    peak_delta = torch.cuda.max_memory_allocated() - baseline
    retained_delta = torch.cuda.memory_allocated() - baseline
    # Q6_K keeps an FP32 subscale/product plane before its final transposition;
    # Q4_K/Q5_K only need the widened uint8 planes. Both must stay below the
    # pre-fix whole-layer peak (2.12x and 8.12x retained metadata respectively).
    max_peak_ratio = 4.0 if qtype == "Q6_K" else 1.8
    assert peak_delta <= max_peak_ratio * retained_delta, (
        f"{qtype}: cache build peaked at {peak_delta / retained_delta:.2f}x "
        f"its {retained_delta / 2**20:.2f} MiB retained metadata "
        f"(limit {max_peak_ratio:.2f}x)"
    )
    assert entry["scale"].is_contiguous()
    if qtype != "Q6_K":
        assert entry["min"].is_contiguous()
