# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import math
from types import SimpleNamespace

import pytest
import torch

from gptqmodel import CodeBookSearchConfig, LLVQConfig
from gptqmodel.nn_modules.qlinear.llvq_torch import LLVQLinear
from gptqmodel.quantization.llvq_codec import (
    GAIN_BIT,
    LLVQ_SEARCH,
    RADIUS_SQUARED,
    SHAPE_COUNT,
    _walk,
    llvq_decode_words,
    llvq_encode_blocks,
    llvq_tables,
)


DEVICES = (
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
)


@pytest.mark.parametrize("device", DEVICES)
def test_llvq_shell_indices(device):
    t = llvq_tables(torch.device(device))
    random = torch.randint(SHAPE_COUNT, (512,), generator=torch.Generator().manual_seed(47)).to(device)
    ranks = torch.cat((t.offsets[:-1], t.offsets[1:] - 1, random))
    coset = torch.searchsorted(t.offsets[1:], ranks, right=True)
    points = _walk(t, coset, rank=ranks - t.offsets[coset])
    assert (points.square().sum(1) <= RADIUS_SQUARED).all()
    residue = (coset // 4096)[:, None] + 2 * t.golay[coset % 4096].long()
    assert ((points - residue) % 4 == 0).all()
    assert ((((points - residue) // 4).sum(1) % 2) == coset // 4096).all()
    assert torch.equal(_walk(t, coset, points=points), ranks)
    # Extreme legal coordinate sequences in the all-zero and all-one Golay cosets.
    assert points[0].tolist() == [-12, -4, -4, -4] + [0] * 20
    all_ones = int(t.golay.sum(1).argmax())
    assert points[8192 + 4096 + all_ones].tolist() == [11, 7] + [-1] * 22

    blocks = torch.randn(257, 24, generator=torch.Generator().manual_seed(15)).to(device)
    blocks[0].zero_()
    scales = blocks.new_full((257,), 5.)
    gains = blocks.new_tensor([0.8, 1.2])
    words, _, _ = llvq_encode_blocks(blocks, scales, gains, t, **LLVQ_SEARCH["fast"])
    decoded, gain = llvq_decode_words(words, scales, gains, t)
    assert torch.equal(decoded[0], blocks[0])
    assert gain.unique().numel() == 2
    assert (blocks - decoded).square().sum() < 0.3 * blocks.square().sum()


def _packed_llvq_layer(device):
    layer = LLVQLinear(bits=2, in_features=32, out_features=2, bias=True)
    layer.codes[1, 0, -1] = GAIN_BIT >> 40
    layer.row_scales.copy_(torch.tensor([0.5, 2.0]))
    layer.gain_centroids.copy_(torch.tensor([0.5, 1.5]))
    layer.bias.copy_(torch.tensor([0.375, -0.25]))
    layer = layer.to(device).eval()
    layer.post_init()
    return layer


@pytest.mark.parametrize("device", DEVICES)
def test_llvq_packed_forward(device):
    layer = _packed_llvq_layer(device)
    x = torch.zeros((2, 32), device=device, dtype=torch.float16)
    x[:, 0] = x.new_tensor([1.0, -2.0])
    # Shape zero decodes to (-12, -4, -4, -4, 0, ...). A basis input
    # in the first column becomes constant under the normalized Hadamard.
    unit_response = -24 / math.sqrt(192 * 32)
    scales = torch.tensor([0.25, 3.0], device=device)
    bias = torch.tensor([0.375, -0.25], device=device)
    expected = x[:, :1].float() * unit_response * scales + bias
    expected = expected.to(x.dtype)
    with torch.inference_mode():
        for _ in range(2):
            torch.testing.assert_close(layer(x), expected, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm unavailable")
def test_llvq_packed_forward_fullgraph():
    layer = _packed_llvq_layer("cuda")
    x = torch.linspace(-1, 1, 64, device="cuda").reshape(2, 32).to(torch.float16)
    with torch.inference_mode():
        compiled = torch.compile(layer, backend="eager", fullgraph=True)
        torch.testing.assert_close(compiled(x), layer(x), atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm unavailable")
def test_llvq_tiled_packed_forward_fullgraph():
    layer = _packed_llvq_layer("cuda")
    layer.DECODE_TILE_VALUES_ACCEL = 24
    x = torch.linspace(-1, 1, 64, device="cuda").reshape(2, 32).to(torch.float16)
    with torch.inference_mode():
        compiled = torch.compile(layer, backend="eager", fullgraph=True)
        torch.testing.assert_close(compiled(x), layer(x), atol=0, rtol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_llvq_decode_fullgraph_rejects_invalid_words(device):
    last_valid_word = (SHAPE_COUNT - 1) | GAIN_BIT
    words = torch.tensor([0, last_valid_word], dtype=torch.int64, device=device)
    scales = torch.ones(2, dtype=torch.float32, device=device)
    gains = torch.tensor([0.5, 1.5], dtype=torch.float32, device=device)
    tables = llvq_tables(device)
    expected = llvq_decode_words(words, scales, gains, tables)
    compiled = torch.compile(llvq_decode_words, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(words, scales, gains, tables), expected, atol=0, rtol=0)

    # Keep the first word valid and reuse the compiled graph for each bad word.
    for word in (SHAPE_COUNT | GAIN_BIT, 1 << 48, -(1 << 63)):
        words[1] = word
        with pytest.raises(RuntimeError, match="LLVQ decode received an invalid shell or gain index"):
            compiled(words, scales, gains, tables)

    words[1] = last_valid_word
    torch.testing.assert_close(compiled(words, scales, gains, tables), expected, atol=0, rtol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_llvq_column_scales_reuse_the_normalization_buffer(device):
    from gptqmodel.quantization.llvq_codec import llvq_column_scales

    weight = torch.tensor(
        [[1.0, 0.125, -1.0, 1.0, -1.0],
         [-2.0, 0.25, 2.0, 2.0, -2.0],
         [4.0, 0.5, -4.0, -4.0, 4.0]],
        device=device,
    )
    original = weight.clone()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True) as profile:
        actual = llvq_column_scales(weight)

    expected = torch.tensor([1.0, 8.0, 1.0, 1.0, 1.0], device=device)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.equal(weight, original)
    assert not any(
        event.key == "aten::div" and event.input_shapes[0] == list(weight.shape)
        for event in profile.key_averages(group_by_input_shape=True)
    )


def test_llvq_rejects_reserved_shape_index():
    layer = LLVQLinear(bits=2, in_features=24, out_features=1)
    word = SHAPE_COUNT | GAIN_BIT
    layer.codes[0, 0] = torch.tensor(list(word.to_bytes(6, "little")))
    with pytest.raises(ValueError, match="invalid shell index"):
        layer.post_init()


def test_llvq_rejects_invalid_gain_index():
    layer = LLVQLinear(bits=2, in_features=24, out_features=1)
    # A valid 47-bit shell index with gain index 2 (bit 48 set).
    layer.shell_codes = torch.zeros((1, 1, 6), dtype=torch.int64)
    layer.shell_codes[0, 0, 5] = 1 << 8
    with pytest.raises(ValueError, match="invalid gain index"):
        layer.post_init()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "word, match",
    [
        (7 << 47, "invalid gain index"),
        (1 << 48, "invalid gain index"),
        (-(1 << 63), "invalid gain index"),
        (SHAPE_COUNT | GAIN_BIT, "invalid shell index"),
    ],
)
def test_llvq_decode_rejects_invalid_words(device, word, match):
    words = torch.tensor([word], dtype=torch.int64, device=device)
    scales = torch.ones(1, dtype=torch.float32, device=device)
    gains = torch.tensor([1.0, 2.0], dtype=torch.float32, device=device)
    with pytest.raises(ValueError, match=match):
        llvq_decode_words(words, scales, gains, llvq_tables(device))


@pytest.mark.parametrize("device", DEVICES)
def test_llvq_decode_accepts_valid_gain_indices(device):
    words = torch.tensor([0, GAIN_BIT], dtype=torch.int64, device=device)
    scales = torch.ones(2, dtype=torch.float32, device=device)
    gains = torch.tensor([1.0, 2.0], dtype=torch.float32, device=device)
    decoded, gain = llvq_decode_words(words, scales, gains, llvq_tables(device))
    assert gain.tolist() == [0, 1]
    torch.testing.assert_close(decoded[1], decoded[0] * 2.0, atol=0, rtol=0)


def test_shell_counts_match_leech_theta_series():
    # Coefficients of Theta_Leech(q) = E4(q)^3 - 720 Delta(q), m=0..12.
    # These include the origin; Table 1's cumulative counts exclude it.
    expected = [
        1, 0, 196_560, 16_773_120, 398_034_000, 4_629_381_120, 34_417_656_000,
        187_489_935_360, 814_879_774_800, 2_975_551_488_000, 9_486_551_299_680,
        27_052_945_920_000, 70_486_236_999_360,
    ]
    tables = llvq_tables(torch.device("cpu"))
    # Extended Golay weight enumerator, one copy in each parity coset.
    multiplicity = torch.tensor([1, 759, 2576, 759, 1] * 2)
    groups = torch.arange(10)
    balls = tables.cumulative[groups, 0, :, groups // 5, -1].T @ multiplicity
    shells = balls.diff(prepend=torch.zeros(1, dtype=torch.long))
    assert shells[::16].tolist() == expected
    assert int(shells.sum()) == sum(expected) == SHAPE_COUNT


@pytest.mark.parametrize("effort", ["balanced", "all_shells"])
@pytest.mark.parametrize("device", DEVICES)
def test_gaussian_rate_distortion_against_table_8(device, effort, record_property):
    from gptqmodel.quantization.tetra import fit_gain_centroids

    # Unit Gaussian eval vectors, independent of gain fitting. A common RMS
    # scale prevents per-vector norm information leaking into this comparison.
    rng = torch.Generator().manual_seed(2603)
    blocks = torch.randn(4096, 24, generator=rng).to(device)
    fit = torch.randn(1, 8192 * 24, generator=rng).to(device)
    scales = blocks.new_full((len(blocks),), math.sqrt(24))
    gains = fit_gain_centroids(fit, scales[:1])
    t = llvq_tables(blocks.device)
    words, _, _ = llvq_encode_blocks(blocks, scales, gains, t, **LLVQ_SEARCH[effort])
    reconstructed, _ = llvq_decode_words(words, scales, gains, t)
    errors = (blocks - reconstructed).square().mean(dim=1)
    mse = errors.mean().item()
    record_property("gaussian_mse", mse)
    record_property("gaussian_mse_se", errors.std().item() / math.sqrt(len(blocks)))
    record_property("sqnr_bits", -0.5 * math.log2(mse))
    # Table 8 reports 0.078, rounded, on a different draw. Allow 0.002
    # absolute degradation for the bounded search and empirical gain fit.
    assert mse <= 0.080


def test_block_hessian_feedback_solves_tail_normal_equations():
    from gptqmodel.looper.llvq_processor import LLVQ
    from gptqmodel.quantization.tetra import TetraRotation

    rng = torch.Generator().manual_seed(83)
    width = 53
    layer = torch.nn.Linear(width, 8, bias=False)
    weight = torch.randn(8, width, generator=rng)
    weight[:, 7] *= 0.04
    samples = torch.randn(width * 2, width, generator=rng)
    hessian = samples.T @ samples / len(samples) + torch.eye(width)
    config = LLVQConfig(codebook_search=CodeBookSearchConfig("fast"), percdamp=0.0)
    task = LLVQ(layer, config)
    task.nsamples = len(samples)
    result, _ = task.quantize_weight(weight, hessian, target_dtype=torch.float32)
    rotation = TetraRotation(width, config.rotation_seed)
    # d/dW_tail trace((Wq-W) H (Wq-W)^T) = 0 at the Euclidean GPTQ
    # optimum, conditional on the two packed blocks. Evaluate the gradient
    # in the original basis first, independently of the inverse-Cholesky loop.
    gradient = (result.quantized_weight - weight) @ hessian
    multipliers = result.rotation_signs.abs()
    assert 0 < multipliers[7] < 1
    torch.testing.assert_close(rotation.apply_rows(gradient * multipliers)[:, 48:], torch.zeros(8, 5), atol=3e-5, rtol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_exact_directions_on_every_supported_shell(device):
    # Construct legal directions independently of the indexer, in two cosets.
    # Odd coset: replace 2m-3 ones by -3. Even coset: start with eight
    # twos on a Golay octad and add m-2 fours outside it. Flip a two if
    # needed to make sum(k) even. Both constructions have squared norm 16m.
    messages_first_octad = 0xC75 | (1 << 23)
    octad = [i for i in range(24) if (messages_first_octad >> i) & 1]
    outside = [i for i in range(24) if i not in octad]
    points = []
    for shell in range(2, 13):
        odd = torch.ones(24)
        odd[:2 * shell - 3] = -3
        even = torch.zeros(24)
        even[octad] = 2
        even[outside[:shell - 2]] = 4
        if shell % 2:
            even[octad[0]] = -2
        assert odd.square().sum() == even.square().sum() == 16 * shell
        points.extend((odd, even))
    targets = torch.nn.functional.normalize(torch.stack(points).to(device), dim=1)
    scales = targets.new_ones(len(points))
    gains = targets.new_tensor([1., 2.])
    tables = llvq_tables(targets.device)
    words, _, _ = llvq_encode_blocks(targets, scales, gains, tables, **LLVQ_SEARCH["all_shells"])
    actual, _ = llvq_decode_words(words, scales, gains, tables)
    torch.testing.assert_close(actual, targets, atol=1e-6, rtol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_llvq_quiet_column_fit_ignores_zero_output_rows(device):
    from gptqmodel.looper.llvq_processor import LLVQ
    from gptqmodel.quantization.llvq_codec import llvq_column_scales

    rng = torch.Generator().manual_seed(603)
    live = torch.randn((8, 64), generator=rng).to(device) * 0.02
    live[:, 7] *= 0.02
    padded = torch.cat((live, torch.zeros((16, 64), device=device)))
    torch.testing.assert_close(
        llvq_column_scales(torch.zeros_like(padded)), torch.ones(64, device=device), rtol=0, atol=0
    )
    hessian = torch.eye(64, device=device)
    config = LLVQConfig(codebook_search=CodeBookSearchConfig("fast"))

    def quantize(weight):
        task = LLVQ(torch.nn.Linear(64, weight.shape[0], bias=False, device=device), config)
        task.nsamples = 64
        return task.quantize_weight(weight, hessian, target_dtype=torch.float32)[0]

    ordinary, appended = quantize(live), quantize(padded)
    assert ordinary.rotation_signs[7].abs() < 0.1
    torch.testing.assert_close(appended.rotation_signs, ordinary.rotation_signs, rtol=0, atol=0)
    torch.testing.assert_close(appended.codes[:8], ordinary.codes, rtol=0, atol=0)
    torch.testing.assert_close(appended.row_scales[:8], ordinary.row_scales, rtol=0, atol=0)
    torch.testing.assert_close(appended.gain_centroids, ordinary.gain_centroids, rtol=0, atol=0)
    probes = torch.zeros((3, 64), device=device, dtype=torch.float64)
    probes[:, 7] = torch.tensor([1000, -500, 1500], device=device)
    expected = probes @ ordinary.quantized_weight.double().T
    actual = probes @ appended.quantized_weight[:8].double().T
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)


def test_sparse_input_column_survives_rotation_pack_and_reload():
    from gptqmodel.looper.llvq_processor import LLVQ
    from gptqmodel.quantization.tetra import Tetra

    # Most output rows barely use column 37, while several carry a strong
    # signal. A large activation there amplifies noise mixed in from other
    # columns. The calibration Hessian has no such activation spike.
    rng = torch.Generator().manual_seed(603)
    weight = torch.randn(128, 256, generator=rng) * 0.02
    weight[:, 37] *= 0.015
    weight[:4, 37] = torch.tensor([0.2, -0.17, 0.19, -0.14])
    layer = torch.nn.Linear(256, 128, bias=False)
    config = LLVQConfig(codebook_search=CodeBookSearchConfig())
    hessian = torch.eye(256)

    class UnequalizedLLVQ(LLVQ):
        _prepare_rotation = Tetra._prepare_rotation

    def encode(task_type):
        task = task_type(layer, config)
        task.nsamples = 256
        result, loss = task.quantize_weight(weight, hessian, target_dtype=torch.float32)
        mse = (result.quantized_weight.double() - weight.double()).square().sum() / weight.double().square().sum()
        assert loss == pytest.approx(mse.item(), rel=1e-6)
        return result

    old = encode(UnequalizedLLVQ)
    new = encode(LLVQ)
    assert new.rotation_signs[37].abs() < 0.1
    assert (old.rotation_signs.abs() == 1).all()

    def reload(result):
        packed = LLVQLinear(bits=2, in_features=256, out_features=128)
        packed.pack(layer, tetra_result=result)
        loaded = LLVQLinear(bits=2, in_features=256, out_features=128)
        loaded.load_state_dict(packed.state_dict())
        loaded.post_init()
        return loaded

    x = torch.zeros(3, 256)
    x[:, 37] = torch.tensor([1000., -500., 1500.])
    reference = x @ weight.T
    old_output = reload(old)(x)
    new_output = reload(new)(x)
    torch.testing.assert_close(new_output, x @ new.quantized_weight.T, atol=1e-4, rtol=1e-5)
    assert (new_output - reference).square().sum() < 0.5 * (old_output - reference).square().sum()


@pytest.mark.parametrize(
    ("cuda_version", "hip_version", "expected"),
    [
        ("12.6", None, True),
        (None, "6.3", False),
        (None, None, False),
    ],
)
def test_native_kernel_gate_only_supports_cuda(monkeypatch, cuda_version, hip_version, expected):
    from gptqmodel.quantization import llvq_codec as codec

    sentinel = object()
    monkeypatch.setattr(codec.torch.version, "cuda", cuda_version)
    monkeypatch.setattr(codec.torch.version, "hip", hip_version)
    monkeypatch.setattr(codec, "_cuda_kernels", lambda: sentinel)
    assert codec._kernels(SimpleNamespace(is_cuda=True)) is (sentinel if expected else None)
    assert codec._kernels(SimpleNamespace(is_cuda=False)) is None


@pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.version.cuda,
    reason="NVIDIA CUDA required",
)
def test_cuda_indexing_and_shortlist_match_reference(monkeypatch):
    pytest.importorskip("cuda.bindings")
    from gptqmodel.quantization import llvq_codec as codec

    tables = llvq_tables(torch.device("cuda"))
    kernels = codec._kernels(tables.offsets)
    assert kernels is not None
    # Cover every coset and directory-bucket boundary, plus a partial final warp.
    bucket_size = 1 << codec.COSET_BUCKET_SHIFT
    bucket_starts = torch.arange(bucket_size, codec.SHAPE_COUNT, bucket_size, device="cuda")
    words = torch.cat((tables.offsets[:-1], tables.offsets[1:] - 1, bucket_starts - 1, bucket_starts,
                       tables.offsets[:1]))
    cosets = torch.searchsorted(tables.offsets[1:], words, right=True)
    points = _walk(tables, cosets, rank=words - tables.offsets[cosets])
    assert torch.equal(kernels.walk(words | GAIN_BIT, None, tables), points)
    assert torch.equal(kernels.walk(points, cosets, tables), words)
    assert torch.equal(kernels.walk(torch._neg_view(-points.float()), torch._neg_view(-cosets), tables), words)

    # Large decode batches launch a single warp per block and can end on
    # an incomplete warp. Reuse known boundary points as the expected values.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        repeated = words.repeat(4)
        assert repeated.numel() > 65536
        assert torch.equal(kernels.walk(repeated, None, tables), points.repeat(4, 1))

    # Many ties cross the shortlist boundary, including a row of equal costs.
    rng = torch.Generator(device="cuda").manual_seed(6851)
    costs = torch.randint(-3, 4, (17, 4096), generator=rng, device="cuda").float()
    costs[0].zero_()
    costs[0, 1::2] = -0.0
    expected = costs.argsort(dim=-1, stable=True)[:, :8]
    assert torch.equal(kernels.shortlist(costs, 8), expected)
    assert torch.equal(kernels.shortlist(torch._neg_view(-costs), 8), expected)

    blocks = torch.randn(259, 24, generator=rng, device="cuda")
    blocks[0].zero_()
    scales = blocks.norm(dim=1).clamp_min(1e-12)
    gains = blocks.new_tensor([0.8, 1.2])
    optimized = [llvq_encode_blocks(blocks, scales, gains, tables, **search)[0] for search in LLVQ_SEARCH.values()]
    monkeypatch.setattr(codec, "_kernels", lambda _: None)
    for result, search in zip(optimized, LLVQ_SEARCH.values()):
        assert torch.equal(result, llvq_encode_blocks(blocks, scales, gains, tables, **search)[0])


def test_all_shells_config_round_trip():
    from gptqmodel import QuantizeConfig

    assert LLVQConfig().codebook_search == CodeBookSearchConfig()
    with pytest.raises(TypeError, match="search_effort"):
        LLVQConfig(codebook_search=CodeBookSearchConfig(), search_effort="fast")
    config = LLVQConfig(codebook_search=CodeBookSearchConfig("all_shells"))
    payload = config.to_dict()
    assert payload["codebook_search"] == {"preset": "all_shells"}
    assert "search_effort" not in payload
    restored = QuantizeConfig.from_quant_config(payload)
    assert type(restored) is LLVQConfig
    assert restored.codebook_search == config.codebook_search


@pytest.mark.parametrize("device", DEVICES)
def test_llvq_quiet_input_reference_excludes_zero_column_magnitudes(device):
    from gptqmodel.looper.llvq_processor import LLVQ

    rng = torch.Generator().manual_seed(603)
    weight = torch.randn((8, 64), generator=rng).to(device) * 0.02
    weight[:, 7] *= 0.02
    weight[:, 32:] = 0
    config = LLVQConfig(codebook_search=CodeBookSearchConfig("fast"))
    task = LLVQ(torch.nn.Linear(64, 8, bias=False, device=device), config)
    task.nsamples = 64
    result, _ = task.quantize_weight(weight, torch.eye(64, device=device), target_dtype=torch.float32)
    probes = torch.zeros((3, 64), device=device, dtype=torch.float64)
    probes[:, 7] = torch.tensor([1000, -500, 1500], device=device)
    err = probes @ (result.quantized_weight.double() - weight.double()).T
    assert err.square().sum().item() < 2
    assert result.rotation_signs[7].abs() == 0.03125


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="NVIDIA CUDA required")
def test_cuda_decode_negative_view_preserves_logical_words():
    pytest.importorskip("cuda.bindings")
    tables = llvq_tables(torch.device("cuda"))
    # Both sign interpretations select valid but distinct shell points.
    words = torch.tensor([GAIN_BIT // 2 - 1, GAIN_BIT // 2 + 1], device="cuda")
    scales = torch.ones(2, device="cuda")
    gains = torch.ones(1, device="cuda")
    expected, _ = llvq_decode_words(words, scales, gains, tables)
    actual, _ = llvq_decode_words(torch._neg_view(-words), scales, gains, tables)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
