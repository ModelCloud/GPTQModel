# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""NF57 residue prefill scratch is bounded without changing outputs."""

import pytest
import torch


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires NVIDIA CUDA",
)


def _require_ada():
    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("NF57 residue dispatch requires Ada")


@pytest.fixture(scope="module")
def residue_layer():
    pytest.importorskip("cuda.bindings")
    from gptqmodel_nfx.cuda import NfxCudaLinear
    from gptqmodel_nfx.device import pack_native_weight

    torch.manual_seed(4059)
    weight = torch.randn(4096, 4096, dtype=torch.float64)
    weight[0, :4] = torch.tensor([8.0, 2.0 ** -28, -8.0, 2.0 ** -28], dtype=torch.float64)
    packed, escapes, base = pack_native_weight(weight, "cuda")
    layer = NfxCudaLinear(packed, escapes, base, 4096, 4096, torch.float64, None, fp64_mode="auto")
    return layer, weight


def test_residue_prefill_scratch_is_bounded(residue_layer):
    _require_ada()
    layer, _ = residue_layer
    x = torch.randn(1024, 4096, dtype=torch.float64, device="cuda")
    with torch.inference_mode():
        for _ in range(2):
            out = layer(x)
            del out
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    resident = torch.cuda.memory_allocated()
    with torch.inference_mode():
        out = layer(x)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - resident
    output_bytes = out.numel() * out.element_size()
    # The fused packed-to-residue kernel removes the decoded panel and caps the
    # activation batch at 256 rows. The pre-change path peaks at 104.75 MiB.
    assert peak <= output_bytes + 46 * 2 ** 20, (
        f"residue prefill peak {peak / 2 ** 20:.2f} MiB exceeds "
        f"{(output_bytes + 46 * 2 ** 20) / 2 ** 20:.2f} MiB"
    )
    del out, x


@pytest.mark.parametrize("m", (64, 1024))
def test_residue_linear_matches_oracle_and_is_repeatable(residue_layer, m):
    _require_ada()
    layer, weight = residue_layer
    generator = torch.Generator(device="cuda").manual_seed(419)
    x = torch.randn(m, 4096, dtype=torch.float64, generator=generator, device="cuda")
    with torch.inference_mode():
        actual = layer(x)
        repeated = layer(x)
    assert torch.equal(actual, repeated)
    # Independent CPU FP64 oracle over a deterministic row sample.
    rows = torch.arange(0, m, max(1, m // 8), device="cuda")
    sample = x.index_select(0, rows).cpu().double()
    expected = sample @ weight.T
    observed = actual.index_select(0, rows).cpu().double()
    # The residue path reconstructs the exact integer dot product; the CPU
    # FP64 matmul oracle differs only by its own reduction rounding.
    torch.testing.assert_close(observed, expected, rtol=1e-10, atol=2e-12)


def test_packed_residue_kernel_matches_decode_then_encode():
    _require_ada()
    pytest.importorskip("cuda.bindings")
    from gptqmodel_nfx import _nf57_cuda, _nf57_residues
    from gptqmodel_nfx._ext import load
    from gptqmodel_nfx.device import pack_native_weight

    assert hasattr(_nf57_cuda, "_encode_packed"), "packed residue encoder launcher is missing"
    assert hasattr(_nf57_residues, "_packed_encode_kernel"), "packed residue kernel lookup is missing"
    encode_packed_launcher = _nf57_cuda._encode_packed
    weight = torch.randn(256, 4096, dtype=torch.float64)
    weight[0, :4] = torch.tensor([8.0, 2.0 ** -28, -8.0, 2.0 ** -28], dtype=torch.float64)
    weight[-1, -1] = float("inf")
    packed, escapes, base = pack_native_weight(weight, "cuda")
    width, k = 128, 4096
    decode = load().decode57_bits
    _, encode, _ = _nf57_residues._kernels("cuda")
    encode_packed = _nf57_residues._packed_encode_kernel("cuda")
    stream = torch.cuda.current_stream().cuda_stream
    for start in (0, 128):
        panel = decode(packed[start:start + width], escapes, base, width, k).view(torch.float64)
        expected = torch.empty((25, width, k), dtype=torch.int8, device="cuda")
        invalid_expected = torch.zeros(1, dtype=torch.int32, device="cuda")
        _nf57_cuda._encode(encode, stream, panel, expected, invalid_expected)
        actual = torch.empty_like(expected)
        invalid_actual = torch.zeros(1, dtype=torch.int32, device="cuda")
        encode_packed_launcher(encode_packed, stream, packed[start:start + width], escapes, base, width, k,
                               actual, invalid_actual)
        torch.cuda.synchronize()
        assert torch.equal(actual, expected)
        assert invalid_actual.item() == invalid_expected.item()
