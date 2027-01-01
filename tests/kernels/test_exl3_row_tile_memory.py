# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Peak-scratch regressions for the EXL3 prefill forward paths.

The native GEMM used to allocate the rotated input and FP32 accumulation
buffer for the whole batch, so Q4NX prefill peak memory grew with ``rows``.
The reconstruct path kept the full FP16 weight and rotated input alive while
casting the FP32 result to the output dtype.  Both paths now release or tile
that scratch, without changing the result.
"""

from __future__ import annotations

import math

import pytest
import torch

from gptqmodel.exllamav3.ext import exllamav3_ext as ext
from gptqmodel.exllamav3.ext import prewarm_exllamav3_extension
from gptqmodel.exllamav3.modules.quant.exl3 import LinearEXL3
from gptqmodel.nn_modules.exllamav3 import ExllamaV3Linear
from gptqmodel.utils.kernel import KernelConfig
from tests.accelerator_gates import requires_nvidia_cuda


pytestmark = pytest.mark.skipif(
    not requires_nvidia_cuda(),
    reason="EXL3 native scratch regression requires an NVIDIA CUDA device",
)

_DIM = 4096
_R4NX_MULTIPLIER = 0xBC707477
_R4NX_ALPHA = 7.0 / 512.0
_Q4NX_MULTIPLIER = 0x83DCD12D
_Q4NX_ALPHA = 1.0 / math.sqrt(42.5)


@pytest.fixture(scope="module", autouse=True)
def _native_extension():
    if not prewarm_exllamav3_extension():
        pytest.skip("the EXL3 torch.ops extension is not available in this build")


def _projection(*, q4nx: bool, seed: int = 17, kernel: KernelConfig | None = None) -> LinearEXL3:
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(seed)
    trellis = torch.randint(
        0,
        65536,
        (_DIM // 16, _DIM // 16, 48),
        dtype=torch.int32,
        device=device,
        generator=generator,
    ).to(torch.int16)
    suh = ((2 * torch.randint(0, 2, (_DIM,), device=device, generator=generator) - 1) * 0.5).half()
    svh = (torch.randn(_DIM, device=device, generator=generator) * 0.03).half()
    bias = (torch.randn(_DIM, device=device, generator=generator) * 0.01).half()
    marker = torch.ones(1, dtype=torch.int16, device=device) if q4nx else None
    return LinearEXL3(
        config=None,
        in_features=_DIM,
        out_features=_DIM,
        suh=suh,
        svh=svh,
        trellis=trellis,
        bias=bias,
        out_dtype=torch.float16,
        transformers_fix=True,
        key="scratch_test",
        kernel=kernel,
        q4nx=marker,
    )


def _codebook_projection(
    codebook: str, *, dim: int = _DIM, out_features: int | None = None, seed: int = 17
) -> LinearEXL3:
    device = torch.device("cuda")
    out_features = dim if out_features is None else out_features
    words = 64 if codebook == "r4nx" else 56
    generator = torch.Generator(device=device).manual_seed(seed)
    trellis = torch.randint(
        0,
        65536,
        (dim // 16, out_features // 16, words),
        dtype=torch.int32,
        device=device,
        generator=generator,
    ).to(torch.int16)
    suh = ((2 * torch.randint(0, 2, (dim,), device=device, generator=generator) - 1) * 0.5).half()
    svh = (torch.randn(out_features, device=device, generator=generator) * 0.03).half()
    bias = (torch.randn(out_features, device=device, generator=generator) * 0.01).half()
    marker = torch.ones(1, dtype=torch.int32, device=device)
    return LinearEXL3(
        config=None,
        in_features=dim,
        out_features=out_features,
        suh=suh,
        svh=svh,
        trellis=trellis,
        bias=bias,
        out_dtype=torch.float16,
        transformers_fix=True,
        key="scratch_test",
        kernel=None,
        **{codebook: marker},
    )


def _reference_unpack_states(packed: torch.Tensor) -> torch.Tensor:
    kv = packed.shape[-1] // 4
    halves = packed.to(torch.int64) & 0xFFFF
    words = halves[..., 0::2] | (halves[..., 1::2] << 16)
    end = kv * torch.arange(1, 65, device=packed.device)
    index = (end - 1) // 32
    shift = 32 * (index + 1) - end
    previous = torch.where(index > 0, words[..., (index - 1).clamp_min(0)], 0)
    window = (previous << 32) | words[..., index]
    return (window >> shift) & ((1 << (32 - kv)) - 1)


def _reference_tensor_core_perm_inverse() -> torch.Tensor:
    perm = [0] * 256
    for tile in range(32):
        r0 = (tile % 4) * 2
        r1, r2, r3 = r0 + 1, r0 + 8, r0 + 9
        c0 = tile // 4
        c1 = c0 + 8
        perm[tile * 8 + 0] = r0 * 16 + c0
        perm[tile * 8 + 1] = r1 * 16 + c0
        perm[tile * 8 + 2] = r2 * 16 + c0
        perm[tile * 8 + 3] = r3 * 16 + c0
        perm[tile * 8 + 4] = r0 * 16 + c1
        perm[tile * 8 + 5] = r1 * 16 + c1
        perm[tile * 8 + 6] = r2 * 16 + c1
        perm[tile * 8 + 7] = r3 * 16 + c1
    inverse = [0] * len(perm)
    for index, value in enumerate(perm):
        inverse[value] = index
    return torch.tensor(inverse, dtype=torch.long)


def _reference_inner_weight(packed: torch.Tensor, codebook: str) -> torch.Tensor:
    states = _reference_unpack_states(packed)
    shifts = torch.arange(0, 32, 8, dtype=torch.int64, device=packed.device)
    if codebook == "r4nx":
        raw = states & 0xFFFFFFFF
        product = (raw * _R4NX_MULTIPLIER) & 0xFFFFFFFF
        octets = (product.unsqueeze(-1) >> shifts) & 0xFF
        levels = torch.where(octets < 128, octets, octets - 256).to(torch.float32)
        values = levels.flatten(-2) * _R4NX_ALPHA
    else:
        product = states * _Q4NX_MULTIPLIER
        octets = product.unsqueeze(-1) >> shifts
        levels = ((octets >> 4) & 15) + (octets & 15) - 15
        values = levels.flatten(-2).float() * _Q4NX_ALPHA
    tiles = values[..., _reference_tensor_core_perm_inverse()]
    tiles_k, tiles_n = tiles.shape[:2]
    return tiles.reshape(tiles_k, tiles_n, 16, 16).permute(0, 2, 1, 3).reshape(
        tiles_k * 16, tiles_n * 16
    )


def _hadamard_128_fp64() -> torch.Tensor:
    hadamard = torch.ones((1, 1), dtype=torch.float64)
    while hadamard.shape[0] < 128:
        hadamard = torch.cat(
            (
                torch.cat((hadamard, hadamard), dim=1),
                torch.cat((hadamard, -hadamard), dim=1),
            ),
            dim=0,
        )
    return hadamard / math.sqrt(128.0)


def _fp64_oracle(layer: LinearEXL3, x: torch.Tensor, codebook: str) -> torch.Tensor:
    hadamard = _hadamard_128_fp64().to(x.device)
    rows = x.shape[0]
    x_work = (
        x.double() * layer.suh.double()
    ).view(rows, -1, 128) @ hadamard
    weight = _reference_inner_weight(layer.trellis, codebook).double()
    y = x_work.reshape(rows, -1) @ weight
    y = (y.view(rows, -1, 128) @ hadamard).reshape(rows, -1) * layer.svh.double()
    if layer.bias is not None:
        y = y + layer.bias.double()
    return y


def _full_plane_reconstruct_reference(
    layer: LinearEXL3, x: torch.Tensor, params: dict
) -> torch.Tensor:
    """Pre-change reconstruct path: full weight and full FP32 output planes."""
    x = x.reshape(-1, layer.in_features).contiguous()
    rows = x.shape[0]
    out_shape = x.shape[:-1] + (layer.out_features,)
    result_dtype = layer.out_dtype or torch.half
    y = torch.empty((rows, layer.out_features), dtype=torch.float32, device=x.device)
    xh = torch.empty_like(x)
    ext.had_r_128(x, xh, layer.suh, None, 1.0)
    del x
    w = layer.get_inner_weight_tensor()
    ext.hgemm(xh, w, y)
    del w, xh
    ext.had_r_128(y, y, None, layer.svh, 1.0)
    if params.get("include_bias", True) and layer.bias is not None:
        y.add_(layer.bias)
    return y.view(out_shape).to(result_dtype)


def _guarded_projection(*, bias: bool = False, seed: int = 17) -> ExllamaV3Linear:
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(seed)
    trellis = torch.randint(
        0,
        65536,
        (_DIM // 16, _DIM // 16, 48),
        dtype=torch.int32,
        device=device,
        generator=generator,
    ).to(torch.int16)
    suh = ((2 * torch.randint(0, 2, (_DIM,), device=device, generator=generator) - 1) * 0.5).half()
    svh = (torch.randn(_DIM, device=device, generator=generator) * 0.03).half()
    q4nx = torch.ones((), dtype=torch.int32, device=device)
    tensors = {"trellis": trellis, "suh": suh, "svh": svh, "q4nx": q4nx}
    if bias:
        tensors["bias"] = torch.randn(_DIM, device=device, generator=generator)
    return ExllamaV3Linear.from_tensors(
        in_features=_DIM,
        out_features=_DIM,
        name="guard_scratch",
        tensors=tensors,
        kernel=KernelConfig(exl3_fused_gemm=True),
    ).eval()


def _peak_mib(fn) -> tuple[float, torch.Tensor]:
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    out = fn()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - baseline) / 2**20, out


def test_native_q4nx_row_tiles_bound_prefill_scratch():
    """Q4NX prefill must not allocate full-batch FP32 accum and rotated input."""
    # Default Ampere dispatch expands this weight for HGEMM. Select the
    # fused GEMM explicitly so the bound measures its row tiles on every GPU.
    layer = _projection(q4nx=True, kernel=KernelConfig(exl3_fused_gemm=True))
    x = (torch.randn(2048, _DIM, device="cuda") * 0.1).half()

    peak_mib, out = _peak_mib(lambda: layer.forward(x, {}))
    # Untiled: 16 (output) + 32 (FP32 accum) + 16 (rotated input) = 64 MiB.
    # 1024-row tiles: 16 + 16 + 8 = 40 MiB.
    assert peak_mib < 48.0, f"Q4NX prefill retained full-batch scratch: {peak_mib:.1f} MiB"

    # The first rows are independent of the row tile; compare them against the
    # portable torch reconstruct + HGEMM path.
    reference = layer.forward(x[:16], {"reconstruct": True})
    torch.testing.assert_close(out[:16], reference, rtol=2e-3, atol=1e-3)

    # The tiled loop is graph-capture safe: replaying with a changed input
    # matches eager bitwise.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            layer.forward(x, {})
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = layer.forward(x, {})
    changed = (torch.randn(2048, _DIM, device="cuda") * 0.1).half()
    x.copy_(changed)
    graph.replay()
    torch.cuda.synchronize()
    expected = layer.forward(changed, {})
    assert torch.equal(captured, expected), "tiled EXL3 GEMM changed under CUDA Graph replay"


@pytest.mark.parametrize("codebook", ["r4nx", "q4nx"])
def test_reconstruct_output_tiles_bound_weight_scratch(codebook):
    """Tiled reconstruction bounds both codebooks' weight and output planes."""
    layer = _codebook_projection(codebook)
    bounds = {
        "r4nx": ((1, 80.0), (512, 88.0), (2048, 112.0)),
        "q4nx": ((1, 104.0), (512, 112.0), (2048, 140.0)),
    }[codebook]
    for rows, bound in bounds:
        x = (torch.randn(rows, _DIM, device="cuda") * 0.1).half()
        params = {"reconstruct": True} if codebook == "q4nx" else {}
        peak_mib, out = _peak_mib(lambda: layer.forward(x, params))
        assert out.shape == (rows, _DIM)
        assert peak_mib < bound, (
            f"{codebook} rows={rows}: reconstruct retained {peak_mib:.1f} MiB "
            f"of weight/output scratch; bound is {bound:.1f} MiB"
        )


@pytest.mark.parametrize("codebook", ["r4nx", "q4nx"])
@pytest.mark.parametrize("out_features", [640, 768, 1280])
@pytest.mark.parametrize("rows", [1, 17])
def test_reconstruct_tiles_match_fp64_oracle(codebook, out_features, rows):
    """Partial final tiles and small decode shapes match an FP64 oracle."""
    in_features = 128
    layer = _codebook_projection(
        codebook, dim=in_features, out_features=out_features, seed=41
    )
    x = (torch.randn(rows, in_features, device="cuda") * 0.1).half()
    params = {"reconstruct": True} if codebook == "q4nx" else {}
    actual = layer.forward(x, params)
    expected = _fp64_oracle(layer, x, codebook)

    raw_error = ((actual.double() - expected).norm() / expected.norm()).item()
    visible_error = (
        (actual.double() - expected.half().double()).norm()
        / expected.half().double().norm()
    ).item()
    assert raw_error <= 2e-3, f"{codebook} {out_features}x{rows}: raw error {raw_error}"
    assert visible_error <= 2e-3, (
        f"{codebook} {out_features}x{rows}: visible error {visible_error}"
    )


@pytest.mark.parametrize("codebook", ["r4nx", "q4nx"])
@pytest.mark.parametrize("out_features", [640, 1280])
@pytest.mark.parametrize("rows", [1, 17])
def test_reconstruct_tiles_bitwise_match_full_plane(codebook, out_features, rows):
    """Tiled reconstruct, including a partial final tile, is bit-identical."""
    layer = _codebook_projection(
        codebook, dim=128, out_features=out_features, seed=47
    )
    x = (torch.randn(rows, 128, device="cuda") * 0.1).half()
    params = {"reconstruct": True} if codebook == "q4nx" else {}
    actual = layer.forward(x, params)
    expected = _full_plane_reconstruct_reference(layer, x, params)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))

    without_bias = layer.forward(x, {**params, "include_bias": False})
    expected_without_bias = _full_plane_reconstruct_reference(
        layer, x, {**params, "include_bias": False}
    )
    assert torch.equal(
        without_bias.view(torch.int16), expected_without_bias.view(torch.int16)
    )


@pytest.mark.parametrize("codebook", ["r4nx", "q4nx"])
def test_reconstruct_without_bias_and_full_inner_weight_api(codebook):
    """The bias switch and the public full-weight API retain their contract."""
    in_features, out_features = 128, 640
    layer = _codebook_projection(
        codebook, dim=in_features, out_features=out_features, seed=43
    )
    x = (torch.randn(3, in_features, device="cuda") * 0.1).half()
    params = {"reconstruct": True} if codebook == "q4nx" else {}
    actual = layer.forward(x, {**params, "include_bias": False})
    expected = _fp64_oracle(layer, x, codebook)
    if layer.bias is not None:
        expected = expected - layer.bias.double()
    error = ((actual.double() - expected).norm() / expected.norm()).item()
    assert error <= 2e-3

    full = layer.get_inner_weight_tensor()
    reference = _reference_inner_weight(layer.trellis, codebook)
    assert full.shape == (in_features, out_features)
    assert full.dtype == torch.float16
    torch.testing.assert_close(full.double(), reference.double(), rtol=0, atol=1e-3)


@pytest.mark.parametrize("codebook", ["r4nx", "q4nx"])
def test_reconstruct_rejects_trellis_output_mismatch(codebook):
    """A trellis narrower than out_features fails before any GEMM work."""
    layer = _codebook_projection(
        codebook, dim=128, out_features=128, seed=53
    )
    layer.out_features = 64
    x = (torch.randn(3, 128, device="cuda") * 0.1).half()
    params = {"reconstruct": True} if codebook == "q4nx" else {}
    with pytest.raises(ValueError, match="out_features"):
        layer.forward(x, params)


def test_torch_mode_releases_reconstruct_scratch_before_output_cast():
    """Reconstruct path drops weight/rotated input before allocating the cast."""
    layer = _projection(q4nx=False)
    x = (torch.randn(4096, _DIM, device="cuda") * 0.1).half()

    peak_mib, out = _peak_mib(lambda: layer.forward(x, {}))
    # Before release, the output cast overlapped weight + rotated input + FP32
    # result + cast output = 160 MiB. After release the GEMM peak is 132 MiB.
    assert peak_mib < 145.0, f"torch_mode retained reconstruct scratch during output cast: {peak_mib:.1f} MiB"

    reference = layer.forward(x[:16], {"reconstruct": False})
    torch.testing.assert_close(out[:16], reference, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("bias", [False, True])
def test_native_guarded_q4nx_row_tiles_bound_prefill_scratch(dtype, bias):
    """The folded guard tiles its rotated input and FP32 accumulation too."""
    layer = _guarded_projection(bias=bias)
    x = (torch.randn(2048, _DIM, device="cuda") * 0.1).to(dtype)

    with torch.inference_mode():
        peak_mib, out = _peak_mib(lambda: layer(x))
        # Untiled: 16 (output) + 16 (rotated input) + 32 (FP32 accum) = 64 MiB.
        # 1024-row tiles: 16 + 8 + 16 = 40 MiB.
        assert peak_mib < 48.0, f"guarded prefill retained full-batch scratch: {peak_mib:.1f} MiB"

        # One row tile is the single-call kernel shape; compare bitwise.
        untiled = torch.cat([layer(x[:1024]), layer(x[1024:])], dim=0)
        assert torch.equal(out.view(torch.int16), untiled.view(torch.int16))

        # The row-tile loop stays CUDA Graph capture and replay safe.
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                layer(x)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = layer(x)
        changed = (torch.randn(2048, _DIM, device="cuda") * 0.1).to(dtype)
        x.copy_(changed)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(captured, layer(x)), "tiled guarded EXL3 GEMM changed under CUDA Graph replay"
