# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The Q1_0_g128 SM80 u32 cache must not widen all sign bytes to int32.

The previous cache build cast the entire ``(blocks, 16, out_features)`` byte
plane to int32 before combining four byte lanes, temporarily holding four
bytes per sign byte alongside the final words.  This test measures the real
device allocation peak during ``_build_triton_cache`` and checks that the
packed word layout still matches the little-endian reference.
"""

from __future__ import annotations

import pytest
import torch

from gptqmodel.nn_modules.qlinear import gguf_triton
from gptqmodel.nn_modules.qlinear.gguf import GGUFTorchLinear
from gptqmodel.nn_modules.qlinear.gguf_triton import GGUFTritonKernel


requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA or ROCm GPU required"
)


def _q1_g128_module(in_features: int = 6144, out_features: int = 2048) -> GGUFTritonKernel:
    torch.manual_seed(4811)
    linear = torch.nn.Linear(in_features, out_features, bias=False, dtype=torch.float16)
    with torch.no_grad():
        linear.weight.normal_(mean=0.0, std=0.02)

    source = GGUFTorchLinear(
        bits="q1_0_g128",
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

    module = GGUFTritonKernel(
        bits="q1_0_g128",
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        register_buffers=True,
    )
    module.load_state_dict(source.state_dict(), strict=True)
    return module.to("cuda").eval()


def test_pack_q1_0_g128_sign_words_matches_little_endian_reference():
    from gptqmodel.nn_modules.qlinear.gguf_triton import _pack_q1_0_g128_sign_words

    torch.manual_seed(4811)
    for shape in ((2, 16, 192), (1, 16, 17), (3, 16, 1)):
        sign_bytes = torch.randint(0, 256, shape, dtype=torch.uint8)
        words = _pack_q1_0_g128_sign_words(sign_bytes)
        widened = sign_bytes.to(torch.int32)
        expected = (
            widened[:, 0::4, :]
            | torch.bitwise_left_shift(widened[:, 1::4, :], 8)
            | torch.bitwise_left_shift(widened[:, 2::4, :], 16)
            | torch.bitwise_left_shift(widened[:, 3::4, :], 24)
        ).contiguous()
        assert words.dtype == torch.int32
        assert words.is_contiguous()
        assert torch.equal(words, expected)

    # Exercise the sign-bit lane at 255 as well as the high byte of each word.
    edge = torch.zeros((2, 16, 17), dtype=torch.uint8)
    edge[:, 0::4, :] = 255
    edge[:, 3::4, :] = 0x80
    words = _pack_q1_0_g128_sign_words(edge)
    widened = edge.to(torch.int32)
    expected = (
        widened[:, 0::4, :]
        | torch.bitwise_left_shift(widened[:, 1::4, :], 8)
        | torch.bitwise_left_shift(widened[:, 2::4, :], 16)
        | torch.bitwise_left_shift(widened[:, 3::4, :], 24)
    ).contiguous()
    assert torch.equal(words, expected)


@requires_cuda
@pytest.mark.cuda
def test_q1_0_g128_u32_cache_build_does_not_widen_all_sign_bytes(monkeypatch):
    pytest.importorskip("triton")

    module = _q1_g128_module()
    module._permute_packed_weight()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()

    monkeypatch.setattr(gguf_triton, "_cuda_device_capability", lambda device: (8, 0))
    with torch.inference_mode():
        entry = module._build_triton_cache(torch.device("cuda"), wide_dot=False)
    torch.cuda.synchronize()

    peak_delta = torch.cuda.max_memory_allocated() - baseline
    retained_delta = torch.cuda.memory_allocated() - baseline

    assert entry["use_u32"] is True
    sign_bytes = entry["sign_bytes"]
    sign_words = entry["sign_words"]
    scale = entry["scale"]
    assert sign_bytes.shape == (48, 16, 2048)
    assert sign_bytes.dtype == torch.uint8
    assert sign_words.shape == (48, 4, 2048)
    assert sign_words.dtype == torch.int32
    assert sign_words.is_contiguous()
    assert scale.shape == (48, 2048)

    # Only the retained metadata (sign words + scales) may be allocated.  The
    # old full-width widening allocated an additional 6 MiB int32 source plus
    # transient shifted/ORed intermediates during this build.
    metadata_bytes = sum(
        tensor.numel() * tensor.element_size() for tensor in (sign_words, scale)
    )
    sign_word_bytes = sign_words.numel() * sign_words.element_size()
    assert peak_delta <= 2 * metadata_bytes, (
        f"cache build peaked {peak_delta / 2**20:.2f} MiB above baseline for "
        f"{metadata_bytes / 2**20:.2f} MiB of retained metadata"
    )
    assert peak_delta - retained_delta <= sign_word_bytes, (
        f"cache build held {(peak_delta - retained_delta) / 2**20:.2f} MiB of "
        f"transient scratch beyond {metadata_bytes / 2**20:.2f} MiB retained"
    )

    # The word layout must be bitwise identical to the old widening formula.
    blocks, _, _ = module._reshape_blocks(device=torch.device("cuda"))
    live_sign_bytes = blocks[..., 2:].permute(1, 2, 0)
    widened = live_sign_bytes.to(torch.int32)
    expected = (
        widened[:, 0::4, :]
        | torch.bitwise_left_shift(widened[:, 1::4, :], 8)
        | torch.bitwise_left_shift(widened[:, 2::4, :], 16)
        | torch.bitwise_left_shift(widened[:, 3::4, :], 24)
    ).contiguous()
    assert torch.equal(sign_words, expected)


@requires_cuda
@pytest.mark.parametrize("rows,k", [(1, 2048), (7, 512), (256, 2048)])
def test_q1_byte_and_word_dot_match_unpacked_signs(rows, k):
    """Check both launch signatures against exact integer-valued products."""
    pytest.importorskip("triton")
    n = 67  # Include a partial column tile.
    rng = torch.Generator(device="cuda").manual_seed(4811)
    signs = torch.randint(2, (k, n), device="cuda", generator=rng)
    shifts = torch.arange(8, device="cuda")[None, :, None]
    packed = (signs.view(-1, 8, n) << shifts).sum(1).byte().view(-1, 16, n)
    scale = torch.randint(-2, 3, (k // 128, n), device="cuda", generator=rng).half()
    x = torch.randint(-2, 3, (rows, k), device="cuda", generator=rng).half()
    bias = torch.ones(n, device="cuda")
    expected = x.float() @ ((signs * 2 - 1) * scale.repeat_interleave(128, 0)).float() + bias
    config = {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "num_warps": 4, "num_stages": 2}
    for word in (False, True):
        layout = "_u32" if word else ""
        specialization = "_k2048" if rows == 1 else ""
        launch = getattr(gguf_triton, f"_launch_q1_0_g128{layout}{specialization}_fixed_matmul")
        data = gguf_triton._pack_q1_0_g128_sign_words(packed) if word else packed
        actual = launch(x, data, scale, fixed_config=config, bias=bias, output_dtype=torch.float32)
        assert torch.equal(actual, expected)
