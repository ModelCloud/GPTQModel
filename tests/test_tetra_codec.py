# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Tetra codec coverage.

The 48-bit Tetra word and its shared rank table are pinned against the
constants in arXiv:2609.35465 and against a pure-Python decode written
directly from the field layout.  Nothing here executes a GPU kernel; the
Torch decode is checked on CPU against the oracle.
"""

from fractions import Fraction

import pytest
import torch

from gptqmodel.quantization.tetra_codec import (
    _DECODE_POINT_BLOCK,
    ALPHA,
    CLASS_ROWS,
    DIM,
    N0,
    RATIO,
    ROWS,
    SECTION,
    WORD_MASK,
    _decode_points,
    _nearest_rank,
    _python_tables,
    _rank_class,
    _section_costs,
    _unpack_rank,
    tetra_decode_weights,
    tetra_decode_words,
    tetra_encode_blocks,
    tetra_tables,
    tetra_word_fields,
)


@pytest.fixture(scope="module")
def tables():
    return tetra_tables()


def _oracle_point(word: int, data) -> list[int]:
    """Decode one word by walking the paper's fields explicitly."""

    p = word & 1
    r = (word >> 1) & 1
    s8 = (word >> 2) & 63
    b1 = (word >> 8) & 1
    i1 = (word >> 9) & 2047
    b2 = (word >> 20) & 15
    i2 = (word >> 24) & 2047
    b3 = (word >> 35) & 1
    i3 = (word >> 36) & 2047
    g = (word >> 47) & 1

    prefix = data["prefixes"][s8][b1]
    branch = data["branches"][s8][b2]
    middle = branch & 0xFF
    s16 = (branch >> 8) & 63
    suffix = data["suffixes"][s16][b3]

    row1 = data["rows"][r * CLASS_ROWS + i1]
    middle_class = 0 if i2 < N0 else 1
    row2 = data["rows"][i2 if middle_class == 0 else 808 + i2]
    r3 = p ^ r ^ middle_class
    row3 = data["rows"][r3 * CLASS_ROWS + i3]

    out = [0] * DIM
    for section, (pattern, row) in enumerate(((prefix, row1), (middle, row2), (suffix, row3))):
        for coordinate in range(SECTION):
            bit = (pattern >> coordinate) & 1
            offset = p + 2 * bit
            rank = (row >> (4 * coordinate)) & 0xF
            out[data["order"][section * SECTION + coordinate]] = data["values"][offset][rank]
    assert g in (0, 1)
    return out


def test_table_constants_match_paper(tables):
    data = _python_tables()
    assert len(data["rows"]) == ROWS
    assert len(set(data["rows"])) == ROWS
    assert data["class_cost"] == [88, 96]
    assert data["mixed_cost"] == 72
    assert data["class_cut"][0] == [1, 1, 0, 3, 0, 0, 1, 1]
    assert data["class_cut"][1] == [0, 0, 2, 2, 2, 0, 1, 1]
    assert data["mixed_cut"] == [3, 0, 0, 0, 1, 0, 1, 0]
    for index, key in enumerate(data["rows"]):
        assert _rank_class(_unpack_rank(key)) == index // CLASS_ROWS
    assert len(tables.pattern_bytes) == 128
    assert int(tables.pattern_index.max()) == 127
    # The trellis has 64 states, two prefixes/suffixes and sixteen branches.
    assert tables.prefixes.shape == (64, 2)
    assert tables.suffixes.shape == (64, 2)
    assert tables.branches.shape == (64, 16)
    # Three disjoint octads cover the block; the coordinate order is a permutation.
    assert sorted(tables.order.tolist()) == list(range(DIM))
    assert ALPHA > 0 and RATIO > 1


def test_word_fields_are_independent_bits():
    words = torch.tensor([0, WORD_MASK, 0x0123456789AB, 0xFEDCBA987654], dtype=torch.int64)
    fields = tetra_word_fields(words)
    rebuilt = torch.zeros_like(words)
    for shift, name in (
        (0, "p"),
        (1, "r"),
        (2, "s8"),
        (8, "b1"),
        (9, "i1"),
        (20, "b2"),
        (24, "i2"),
        (35, "b3"),
        (36, "i3"),
        (47, "gain"),
    ):
        rebuilt |= fields[name] << shift
    assert torch.equal(rebuilt & WORD_MASK, words & WORD_MASK)
    assert int(fields["s8"].max()) <= 63
    assert int(fields["i1"].max()) <= 2047
    assert int(fields["i2"].max()) <= 2047
    assert int(fields["i3"].max()) <= 2047


def test_decode_random_words_lands_in_the_leech_lattice(tables):
    torch.manual_seed(0)
    count = 20000
    words = torch.randint(0, 1 << 48, (count,), dtype=torch.int64)
    scales = torch.ones(count)
    centroids = torch.tensor([0.6, 1.4])
    weights, points = tetra_decode_words(words, scales, centroids, tables)
    assert weights.shape == (count, DIM)
    assert points.shape == (count, DIM)
    norm2 = (points.float() ** 2).sum(dim=1)
    assert bool(((norm2 % 16) == 0).all())
    assert float(points.abs().max()) <= 10.0
    # Decoded weights are the unit point scaled by gain * row scale / ||point||.
    shell = norm2 / 16.0
    expected_scale = centroids.gather(0, tetra_word_fields(words)["gain"]) / torch.sqrt(16.0 * shell)
    assert torch.allclose(weights, points.float() * expected_scale.unsqueeze(1), atol=1e-5)


def test_runtime_decode_matches_the_reference_weights(tables):
    torch.manual_seed(7)
    count = 4096
    words = torch.randint(0, 1 << 48, (count,), dtype=torch.int64)
    # Zero, the smallest word, a gain-set word and the largest word.
    words[:4] = torch.tensor([0, 1, 1 << 47, (1 << 48) - 1])
    scales = torch.rand(count) * 4 + 0.01
    centroids = torch.tensor([0.6, 1.4])

    reference, _ = tetra_decode_words(words, scales, centroids, tables)
    actual = tetra_decode_weights(words, scales, centroids, tables)
    assert actual.dtype == torch.float32
    # The runtime path fuses the gain and row scale, so allow one rounding
    # step while still pinning the decoded lattice values exactly.
    torch.testing.assert_close(actual, reference, rtol=1e-6, atol=1e-6)

    # A zero block stays zero even if a caller supplies an unusable scale.
    zero = torch.zeros(3, dtype=torch.int64)
    zero_weights = tetra_decode_weights(
        zero, torch.full((3,), float("inf")), centroids, tables
    )
    assert torch.equal(zero_weights, torch.zeros_like(zero_weights))


def test_decode_points_matches_reference_across_block_boundaries(tables):
    """The blockwise gather must reproduce the vectorized point matrix exactly."""

    torch.manual_seed(11)
    block = _DECODE_POINT_BLOCK
    for count in (0, 1, 2, block - 1, block, block + 1, 2 * block + 3):
        words = torch.randint(0, 1 << 48, (count,), dtype=torch.int64)
        if count >= 4:
            # Zero, the smallest word, a gain-set word and the largest word.
            words[:4] = torch.tensor([0, 1, 1 << 47, WORD_MASK])
        points, gains = _decode_points(words, tables)
        _, reference = tetra_decode_words(
            words, torch.ones(count), torch.tensor([0.6, 1.4]), tables
        )
        assert points.dtype == torch.float32
        assert points.shape == (count, DIM)
        assert torch.equal(points, reference.to(torch.float32))
        assert torch.equal(gains, tetra_word_fields(words)["gain"])


@pytest.mark.parametrize(
    "count", (1, _DECODE_POINT_BLOCK - 1, _DECODE_POINT_BLOCK, _DECODE_POINT_BLOCK + 1)
)
def test_runtime_decode_matches_reference_at_block_boundaries(tables, count):
    torch.manual_seed(13)
    words = torch.randint(0, 1 << 48, (count,), dtype=torch.int64)
    scales = torch.rand(count) * 4 + 0.01
    centroids = torch.tensor([0.6, 1.4])

    reference, _ = tetra_decode_words(words, scales, centroids, tables)
    actual = tetra_decode_weights(words, scales, centroids, tables)
    # The runtime path fuses the gain and row scale, so allow one rounding
    # step while still pinning the decoded lattice values exactly.
    torch.testing.assert_close(actual, reference, rtol=1e-6, atol=1e-6)


def test_decode_matches_pure_python_oracle(tables):
    data = _python_tables()
    torch.manual_seed(1)
    words = torch.randint(0, 1 << 48, (64,), dtype=torch.int64)
    weights, points = tetra_decode_words(
        words, torch.ones(64), torch.tensor([0.9, 1.1]), tables
    )
    for index in range(words.numel()):
        expected = _oracle_point(int(words[index]), data)
        assert points[index].tolist() == expected
        norm = sum(value * value for value in expected)
        scale = float(weights[index].norm())
        if norm:
            assert scale > 0


def test_nearest_rank_matches_brute_force(tables):
    torch.manual_seed(2)
    for offset_value in range(4):
        target = torch.randn(20000) * 12.0 + offset_value
        offset = torch.full_like(target, offset_value, dtype=torch.int64)
        rank, dist = _nearest_rank(target, offset)
        values = tables.values[offset]
        expected_dist = (values.float() - target.unsqueeze(1)) ** 2
        expected_rank = expected_dist.argmin(dim=1)
        assert torch.equal(rank, expected_rank)
        assert torch.allclose(dist, expected_dist.min(dim=1).values, atol=1e-6)
    # Ties keep the value nearer zero, i.e. the lower rank.
    for half_step in (0.5, 1.5, 2.5, -0.5, -1.5, -2.5):
        target = torch.tensor([half_step * 4.0])
        offset = torch.tensor([0])
        rank, _ = _nearest_rank(target, offset)
        brute = ((tables.values[offset].float() - target.unsqueeze(1)) ** 2).argmin(dim=1)
        assert int(rank[0]) == int(brute[0])


@pytest.mark.parametrize("offset", range(4))
def test_nearest_rank_at_midpoints_and_their_float32_neighbors(tables, offset):
    values = tables.values[offset].double()
    ordered = values.sort().values
    midpoints = ((ordered[:-1] + ordered[1:]) / 2).float()
    target = torch.stack((
        torch.nextafter(midpoints, torch.full_like(midpoints, -torch.inf)),
        midpoints,
        torch.nextafter(midpoints, torch.full_like(midpoints, torch.inf)),
    )).flatten()
    rank, dist = _nearest_rank(target, torch.full_like(target, offset, dtype=torch.int64))
    # Even float64 subtraction loses the immediate float32 neighbors of zero.
    distances = [
        [(Fraction(value) - int(code)) ** 2 for code in values.tolist()]
        for value in target.tolist()
    ]
    expected_rank = torch.tensor([row.index(min(row)) for row in distances])
    expected_dist = torch.tensor([float(min(row)) for row in distances])
    torch.testing.assert_close(rank, expected_rank, rtol=0, atol=0)
    torch.testing.assert_close(dist, expected_dist, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("word", [1, 2047 << 9, (2047 << 9) | 2, (N0 - 1) << 24, 2047 << 36])
def test_encode_accepts_exact_points_at_rank_table_cutoffs(tables, word):
    point = torch.tensor([_oracle_point(word, _python_tables())])
    block = point.float()
    norm = block.norm(dim=1)
    # Set the trial scale to one so the trellis sees the exact lattice point.
    ratio = DIM ** 0.5 / (ALPHA * float(norm.item()))
    words, points, _ = tetra_encode_blocks(
        block, norm, torch.tensor([1.0, 1.25]), tables, scale_ratios=(ratio,), shrinks=(1.0,)
    )
    torch.testing.assert_close(words, torch.tensor([word]), rtol=0, atol=0)
    torch.testing.assert_close(points, point, rtol=0, atol=0)


@pytest.mark.parametrize("parity", (0, 1))
def test_section_costs_match_per_pattern_reference(tables, parity):
    """Batched section costs equal the per-pattern nearest-rank computation."""

    generator = torch.Generator().manual_seed(9301)
    target = torch.randn(17, 3, SECTION, generator=generator) * 4.0
    flat = target.reshape(-1, SECTION)
    reference_offsets = parity + 2 * (
        (tables.pattern_bytes.unsqueeze(-1) >> torch.arange(SECTION)) & 1
    )
    ranks, distances = _nearest_rank(flat.unsqueeze(1), reference_offsets)
    expected_classes = (tables.rank_class[ranks].sum(dim=-1) & 1)
    expected_costs = distances.sum(dim=-1)
    expected_classes = expected_classes.reshape(target.shape[:-1] + (128,))
    expected_costs = expected_costs.reshape(target.shape[:-1] + (128,))

    for section in range(3):
        costs, classes = _section_costs(target[:, section], parity, tables)
        torch.testing.assert_close(costs, expected_costs[:, section], rtol=0, atol=0)
        torch.testing.assert_close(classes, expected_classes[:, section], rtol=0, atol=0)


def test_encode_does_not_evaluate_nearest_rank_per_pattern(monkeypatch):
    """The independent search configurations reuse two nearest-rank offsets."""

    from gptqmodel.quantization import tetra_codec as codec

    tables = tetra_tables()
    original = codec._nearest_rank
    observed = []

    def record(target, offset):
        observed.append(tuple(offset.shape))
        return original(target, offset)

    monkeypatch.setattr(codec, "_nearest_rank", record)
    generator = torch.Generator().manual_seed(9302)
    blocks = torch.randn(4, DIM, generator=generator)
    scales = torch.sqrt((blocks * blocks).sum(dim=1))
    centroids = torch.tensor([0.98, 1.02])
    tetra_encode_blocks(
        blocks, scales, centroids, tables, scale_ratios=(1.0,), shrinks=(1.0, 0.7)
    )

    # ``_repair_ranks`` calls pass a 2D offset [rows, 8]. The section search
    # is the only 3D call, and it must not expand the 128 pattern bytes.
    section_shapes = [shape for shape in observed if len(shape) == 3]
    assert section_shapes
    assert all(shape[-2] <= 2 for shape in section_shapes)


@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_encode_row_budget_preserves_outputs(device, monkeypatch):
    """Chunking the search configurations cannot change the selected result."""

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    from gptqmodel.quantization import tetra_codec as codec

    tables = tetra_tables(device)
    generator = torch.Generator().manual_seed(9303)
    blocks = torch.randn(8, DIM, generator=generator).to(device)
    scales = torch.sqrt((blocks * blocks).sum(dim=1))
    centroids = torch.tensor([0.98, 1.02], device=device)
    options = {"scale_ratios": (1.0, RATIO), "shrinks": (1.0, 0.7)}
    baseline = tetra_encode_blocks(blocks, scales, centroids, tables, **options)
    monkeypatch.setattr(codec, "_ENCODE_ROW_BUDGET", 8)
    chunked = tetra_encode_blocks(blocks, scales, centroids, tables, **options)
    for expected, actual in zip(baseline, chunked):
        assert torch.equal(actual, expected)


@pytest.mark.parametrize("scale", [1.0, 2.0**70, 2.0**-80])
def test_encoder_is_invariant_to_weight_scale(tables, scale):
    word = (1 << 47) | 1
    point = torch.tensor([_oracle_point(word, _python_tables())])
    norm = point.double().norm(dim=1)
    words, points, gains = tetra_encode_blocks(
        point.float() * scale, norm.float() * scale, torch.tensor([0.75, 1.0]), tables,
        scale_ratios=(DIM ** 0.5 / (ALPHA * float(norm.item())),), shrinks=(1.0,),
    )
    torch.testing.assert_close(words, torch.tensor([word]), rtol=0, atol=0)
    torch.testing.assert_close(points, point, rtol=0, atol=0)
    torch.testing.assert_close(gains, torch.ones(1, dtype=torch.int64), rtol=0, atol=0)


def test_encoder_uses_zero_when_every_nonzero_gain_is_worse(tables):
    block = torch.full((1, DIM), 1e-4)
    words, points, _ = tetra_encode_blocks(
        block, torch.ones(1), torch.tensor([0.9, 1.1]), tables,
        scale_ratios=(1.0,), shrinks=(1.0,),
    )
    assert block.double().norm() < 0.9 / 2
    assert words.item() == 0
    assert not points.any()


def test_decode_keeps_representable_weights_when_block_norm_overflows(tables):
    word = 1
    point = torch.tensor([_oracle_point(word, _python_tables())], dtype=torch.float64)
    scale = torch.tensor([torch.finfo(torch.float32).max * 0.75])
    centroids = torch.tensor([2.0, 2.5])
    expected = (point / point.norm(dim=1, keepdim=True) * (scale.double() * 2.0)).float()
    assert torch.isfinite(expected).all()

    weights, _ = tetra_decode_words(torch.tensor([word]), scale, centroids, tables)
    torch.testing.assert_close(weights, expected, rtol=1e-6, atol=0)


def test_zero_block_is_the_zero_word(tables):
    words, points, gains = tetra_encode_blocks(
        torch.zeros(4, DIM), torch.ones(4), torch.tensor([0.98, 1.02]), tables
    )
    assert torch.equal(words, torch.zeros_like(words))
    assert torch.equal(points, torch.zeros_like(points))
    assert torch.equal(gains, torch.zeros_like(gains))


@pytest.mark.parametrize(
    "scale_ratios,shrinks",
    (
        ((1.0,), (1.0, 0.7)),
        ((1.0, RATIO), (1.0, 0.7)),
        ((1.0, RATIO), (1.0, 1.0 / RATIO, 0.7, 0.55)),
    ),
)
def test_encode_decode_round_trip(tables, scale_ratios, shrinks):
    torch.manual_seed(3)
    count = 4096
    x = torch.randn(count, DIM)
    scales = torch.sqrt((x * x).sum(dim=1))
    centroids = torch.tensor([0.98, 1.02])
    words, points, gains = tetra_encode_blocks(
        x,
        scales,
        centroids,
        tables,
        scale_ratios=scale_ratios,
        shrinks=shrinks,
    )
    decoded_weights, decoded_points = tetra_decode_words(words, scales, centroids, tables)
    assert torch.equal(decoded_points, points)
    assert int(words.max()) <= WORD_MASK
    # Every block reconstructs to a fraction of its own energy; the encoder
    # never returns an unusable point.
    error = ((decoded_weights - x) ** 2).sum(dim=1)
    energy = (x * x).sum(dim=1)
    relative = error / energy
    assert float(relative.mean()) < 0.20
    assert float(relative.max()) < 2.0
    # The gain bit is chosen from the two centroids.
    assert set(gains.tolist()).issubset({0, 1})


def test_encoder_never_emits_an_invalid_rank(tables):
    torch.manual_seed(4)
    count = 2048
    x = torch.randn(count, DIM) * 3.0
    scales = torch.ones(count)
    centroids = torch.tensor([0.98, 1.02])
    words, _, _ = tetra_encode_blocks(
        x, scales, centroids, tables, scale_ratios=(1.0,), shrinks=(1.0, 0.7)
    )
    fields = tetra_word_fields(words)
    assert int(fields["i1"].max()) < CLASS_ROWS
    assert int(fields["i3"].max()) < CLASS_ROWS
    assert int(fields["i2"].max()) < CLASS_ROWS
    assert int(fields["s8"].max()) < 64
    assert int(fields["b2"].max()) < 16
