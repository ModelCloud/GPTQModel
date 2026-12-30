#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""A/B peak-memory and latency measurements for bounded codec scratch.

Each operation has a legacy arm (the previous full-plane implementation) and
the candidate arm (the shipped bounded implementation).  Both arms run in one
process; outputs are checked bitwise before timing.  Peak memory is the CUDA
allocator peak above the already-resident inputs and packed buffers; latency
uses the alternating protocol from ``scripts/bench_ab.py``.

Run from the repository root:

    python -m scripts.bench_codec_scratch --device cuda:0
"""

from __future__ import annotations

import argparse
from functools import partial

import torch

from gptqmodel.nn_modules.qlinear.llvq_torch import LLVQLinear
from gptqmodel.nn_modules.qlinear.tetra_torch import TetraLinear
from gptqmodel.quantization import llvq_codec, squeezellm_codec, tetra_codec
from gptqmodel.quantization.llvq_codec import (
    GAIN_BIT,
    MAX_COLUMN_SCALE,
    _kernels,
    _walk,
    llvq_tables,
)
from gptqmodel.quantization.squeezellm_codec import (
    PACK_DTYPE,
    padded_in_features,
    validate_bits,
    validate_codes,
)
from gptqmodel.quantization.tetra_codec import (
    DIM,
    RATIO,
    SECTION,
    SECTIONS,
    tetra_tables,
)
from gptqmodel.utils.backend import BACKEND
from scripts.bench_ab import ab


_MIB = 1024 * 1024
_LEGACY_DECODE_POINT_BLOCK = 1024
_LEGACY_ENCODE_ROW_BUDGET = 16384
_DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


# --------------------------------------------------------------------------
# Legacy Tetra decode (full word/coordinate planes)
# --------------------------------------------------------------------------
def _legacy_word_patterns_and_rows(words, tables):
    fields = tetra_codec.tetra_word_fields(words)
    p = fields["p"]
    r = fields["r"]
    prefix = tables.prefixes[fields["s8"], fields["b1"]]
    branch = tables.branches[fields["s8"], fields["b2"]]
    c2 = branch & 0xFF
    s16 = (branch >> 8) & 63
    c3 = tables.suffixes[s16, fields["b3"]]
    row1 = tables.rows[r * 2048 + fields["i1"]]
    mid = fields["i2"] < 1240
    row2 = tables.rows[torch.where(mid, fields["i2"], 808 + fields["i2"])]
    r3 = p ^ r ^ (~mid).to(p.dtype)
    row3 = tables.rows[r3 * 2048 + fields["i3"]]
    patterns = torch.stack((prefix, c2, c3), dim=1)
    rows = torch.stack((row1, row2, row3), dim=1)
    return p, patterns, rows, fields["gain"]


def legacy_decode_points(words, tables):
    count = words.numel()
    device = words.device
    p, patterns, rows, gain = _legacy_word_patterns_and_rows(words, tables)
    coords = torch.arange(SECTION, device=device, dtype=torch.int64)
    values = tables.values.to(torch.float32).reshape(-1)
    order = tables.order.reshape(-1)
    point = torch.empty((count, DIM), dtype=torch.float32, device=device)
    for start in range(0, count, _LEGACY_DECODE_POINT_BLOCK):
        end = min(start + _LEGACY_DECODE_POINT_BLOCK, count)
        size = end - start
        bits = (patterns[start:end].unsqueeze(-1) >> coords) & 1
        ranks = (rows[start:end].unsqueeze(-1) >> (4 * coords)) & 0xF
        index = (
            (p[start:end].unsqueeze(-1).unsqueeze(-1) + 2 * bits) * SECTION + ranks
        ).to(torch.int32)
        point[start:end].scatter_(
            1,
            order.unsqueeze(0).expand(size, -1),
            values[index].reshape(size, DIM),
        )
    return point, gain


def legacy_tetra_decode_words(words, row_scales, gain_centroids, tables, *, dtype=torch.float32):
    device = words.device
    p, patterns, rows, gain = _legacy_word_patterns_and_rows(words, tables)
    coords = torch.arange(SECTION, device=device, dtype=torch.int64)
    bits = (patterns.unsqueeze(-1) >> coords) & 1
    offsets = p.unsqueeze(-1).unsqueeze(-1) + 2 * bits
    ranks = (rows.unsqueeze(-1) >> (4 * coords)) & 0xF
    point_trio = tables.values[offsets, ranks].reshape(-1, DIM)
    point = torch.empty_like(point_trio)
    point.scatter_(1, tables.order.unsqueeze(0).expand(point_trio.shape[0], -1), point_trio)
    point_f = point.to(dtype)
    norm_sq = point_f.square().sum(dim=1)
    norm = torch.sqrt(norm_sq.clamp_min(1.0))
    scaled_point = point_f * (gain_centroids[gain] / norm).unsqueeze(1)
    weights = scaled_point * row_scales.unsqueeze(1)
    weights = torch.where(norm_sq.unsqueeze(1) > 0, weights, 0.0)
    return weights, point


def legacy_tetra_decode_weights(words, row_scales, gain_centroids, tables):
    point, gain = legacy_decode_points(words, tables)
    norm_sq = point.square().sum(dim=1)
    norm = torch.sqrt(norm_sq.clamp_min(1.0))
    scale = (gain_centroids[gain] / norm) * row_scales
    scale = torch.where(norm_sq > 0, scale, torch.zeros_like(scale))
    return point.mul_(scale.unsqueeze(1))


# --------------------------------------------------------------------------
# Legacy Tetra encode (full candidate path planes)
# --------------------------------------------------------------------------
def _legacy_section_costs(target, parity, tables):
    device = target.device
    offsets = torch.arange(2, device=device).view(1, 2, 1)
    if torch.is_tensor(parity):
        parity = parity.reshape(-1, 1, 1)
    offsets = parity + 2 * offsets
    ranks, dist = tetra_codec._nearest_rank(target.unsqueeze(1), offsets)
    index = tables.pattern_bits.unsqueeze(0).expand(target.shape[0], -1, -1)
    distances = torch.gather(dist, 1, index)
    ranks = torch.gather(ranks, 1, index)
    class_bit = tables.rank_class[ranks]
    return distances.sum(dim=-1), class_bit.sum(dim=-1) & 1


def _legacy_build_mid_entries(costs, classes, branches, tables):
    byte = branches & 0xFF
    next_state = (branches >> 8) & 63
    gathered = tetra_codec._gather_pattern(costs, byte, tables)
    gathered_class = tetra_codec._gather_pattern(classes, byte, tables)
    values = []
    for delta in range(2):
        values.append(gathered.masked_fill(gathered_class != delta, torch.inf))
    return torch.stack(values, dim=1), byte, next_state


def _legacy_best_path(e1, e2, e3, e1_byte, e2_byte, e3_byte, next_state, parity):
    num_blocks = e1.shape[0]
    if not torch.is_tensor(parity):
        parity = torch.full((num_blocks,), parity, dtype=torch.int64, device=e1.device)
    costs = []
    for r in range(2):
        for delta in range(2):
            r3 = parity ^ r ^ delta
            e3_selected = torch.gather(
                e3, 1, r3.view(-1, 1, 1).expand(num_blocks, 1, e3.shape[-1])
            ).squeeze(1)
            e3_selected = torch.gather(
                e3_selected.unsqueeze(-1).expand(-1, -1, 16),
                1,
                next_state.reshape(1, -1, 16).expand(num_blocks, -1, -1),
            )
            cost = e1[:, r, :].unsqueeze(-1) + e2[:, delta, :, :] + e3_selected
            costs.append(cost)
    stacked = torch.stack(costs, dim=1).reshape(num_blocks, 2, 2, 64, 16)
    flat = stacked.reshape(num_blocks, -1)
    values, indices = flat.min(dim=1)
    r = indices // (2 * 64 * 16)
    rem = indices % (2 * 64 * 16)
    delta = rem // (64 * 16)
    rem = rem % (64 * 16)
    state = rem // 16
    branch = rem % 16
    r3 = parity ^ r ^ delta
    s16 = next_state[state, branch]
    rows = torch.arange(num_blocks, device=e1.device)
    byte1 = e1_byte[rows, r, state]
    byte2 = e2_byte.reshape(-1)[state * 16 + branch]
    byte3 = e3_byte[rows, r3, s16]
    return values, r, delta, state, branch, r3, s16, byte1, byte2, byte3


def _legacy_encode_scale_parity(x, target, parity, tables):
    device = x.device
    num_blocks = x.shape[0]
    if torch.is_tensor(parity):
        parity = parity.to(device=device)
    else:
        parity = torch.full((num_blocks,), parity, dtype=torch.int64, device=device)
    costs = []
    classes = []
    for section in range(SECTIONS):
        distance, cls = _legacy_section_costs(target[:, section], parity, tables)
        costs.append(distance)
        classes.append(cls)
    e1, e1_byte, _ = tetra_codec._build_end_entries(costs[0], classes[0], tables.prefixes, tables)
    e2, e2_byte, next_state = _legacy_build_mid_entries(
        costs[1], classes[1], tables.branches, tables
    )
    e3, e3_byte, _ = tetra_codec._build_end_entries(costs[2], classes[2], tables.suffixes, tables)
    _, r, delta, state, branch, r3, s16, byte1, byte2, byte3 = _legacy_best_path(
        e1, e2, e3, e1_byte, e2_byte, e3_byte, next_state, parity
    )
    rank1, dist1 = tetra_codec._repair_ranks(
        target[:, 0], parity, byte1, r, tables.class_rank_limit[r], tables
    )
    rank2, dist2 = tetra_codec._repair_ranks(
        target[:, 1],
        parity,
        byte2,
        delta,
        torch.full_like(delta, tables.mixed_rank_limit),
        tables,
    )
    rank3, dist3 = tetra_codec._repair_ranks(
        target[:, 2], parity, byte3, r3, tables.class_rank_limit[r3], tables
    )
    coords = torch.arange(SECTION, device=device)
    offsets1 = parity.unsqueeze(-1) + 2 * ((byte1.unsqueeze(-1) >> coords) & 1)
    offsets2 = parity.unsqueeze(-1) + 2 * ((byte2.unsqueeze(-1) >> coords) & 1)
    offsets3 = parity.unsqueeze(-1) + 2 * ((byte3.unsqueeze(-1) >> coords) & 1)
    point_trio = torch.stack(
        (
            tables.values[offsets1, rank1],
            tables.values[offsets2, rank2],
            tables.values[offsets3, rank3],
        ),
        dim=1,
    ).reshape(num_blocks, DIM)
    point = torch.empty_like(point_trio)
    point.scatter_(1, tables.order.unsqueeze(0).expand(num_blocks, -1), point_trio)
    point_f = point.to(torch.float32)
    norm2 = (point_f * point_f).sum(dim=1)
    projection = (x * point_f).sum(dim=1) / torch.sqrt(norm2.clamp_min(1.0))
    projection = torch.where(norm2 > 0, projection, torch.full_like(projection, -torch.inf))
    return {
        "t": projection,
        "dist": dist1 + dist2 + dist3,
        "point": point,
        "parity": parity,
        "r": r,
        "delta": delta,
        "state": state,
        "branch": branch,
        "r3": r3,
        "s16": s16,
        "byte1": byte1,
        "byte2": byte2,
        "byte3": byte3,
        "rank1": rank1,
        "rank2": rank2,
        "rank3": rank3,
    }


def legacy_tetra_encode_blocks(
    x,
    row_scales,
    gain_centroids,
    tables,
    *,
    scale_ratios=(1.0, RATIO),
    shrinks=(1.0, 0.85, 0.7, 0.55, 0.4, 0.25, 0.1),
):
    device = x.device
    num_blocks = x.shape[0]
    x = x.to(torch.float32)
    row_scales = row_scales.to(torch.float32).reshape(-1)
    gain_centroids = gain_centroids.to(torch.float32).reshape(-1)
    magnitude = x.abs().amax(dim=1)
    safe_magnitude = torch.where(magnitude > 0, magnitude, torch.ones_like(magnitude))
    x = x / safe_magnitude.unsqueeze(1)
    gain_levels = (
        row_scales.double().unsqueeze(1) * gain_centroids.double()
        / safe_magnitude.double().unsqueeze(1)
    ).float()
    best_error = x.square().sum(dim=1)
    lower = tetra_codec.ALPHA * torch.sqrt(best_error / DIM)
    lower = torch.where(magnitude > 0, lower, torch.ones_like(lower))
    best_word = torch.zeros(num_blocks, dtype=torch.int64, device=device)
    best_point = torch.zeros((num_blocks, DIM), dtype=torch.int64, device=device)
    best_gain = torch.zeros(num_blocks, dtype=torch.int64, device=device)
    configs = []
    for ratio in scale_ratios:
        scale = lower * ratio
        for shrink in shrinks:
            search_scale = scale / shrink
            configs.append((search_scale, 0))
            configs.append((search_scale, 1))
    max_configs = max(1, _LEGACY_ENCODE_ROW_BUDGET // max(1, num_blocks))
    for start in range(0, len(configs), max_configs):
        chunk = configs[start : start + max_configs]
        count = len(chunk)
        search_scales = torch.stack([config[0] for config in chunk], dim=0)
        parities = torch.tensor(
            [config[1] for config in chunk], dtype=torch.int64, device=device
        ).repeat_interleave(num_blocks)
        x_chunk = x.repeat(count, 1)
        target = (x_chunk / search_scales.reshape(-1).unsqueeze(1))[
            :, tables.order
        ].reshape(count * num_blocks, SECTIONS, SECTION)
        candidate = _legacy_encode_scale_parity(x_chunk, target, parities, tables)
        gain_levels_chunk = gain_levels.repeat(count, 1)
        gain = (candidate["t"].unsqueeze(1) - gain_levels_chunk).abs().argmin(dim=1)
        word = tetra_codec._pack_word(
            parity=candidate["parity"],
            r=candidate["r"],
            state=candidate["state"],
            branch=candidate["branch"],
            r3=candidate["r3"],
            s16=candidate["s16"],
            byte1=candidate["byte1"],
            byte2=candidate["byte2"],
            byte3=candidate["byte3"],
            rank1=candidate["rank1"],
            rank2=candidate["rank2"],
            rank3=candidate["rank3"],
            gain=gain,
            tables=tables,
        )
        point_f = candidate["point"].to(torch.float32)
        point_norm = torch.sqrt((point_f * point_f).sum(dim=1).clamp_min(1e-12))
        strength = gain_levels_chunk.gather(1, gain.unsqueeze(1))
        recon = point_f * (strength / point_norm.unsqueeze(1))
        error = (recon - x_chunk).square().sum(dim=1)
        errors = error.reshape(count, num_blocks)
        words = word.reshape(count, num_blocks)
        points = candidate["point"].reshape(count, num_blocks, DIM)
        gains = gain.reshape(count, num_blocks)
        for index in range(count):
            better = errors[index] < best_error
            best_error = torch.where(better, errors[index], best_error)
            best_point = tetra_codec._where(better, points[index], best_point)
            best_gain = torch.where(better, gains[index], best_gain)
            best_word = torch.where(better, words[index], best_word)
    return best_word, best_point, best_gain


# --------------------------------------------------------------------------
# Legacy SqueezeLLM pack/unpack and LLVQ codec paths
# --------------------------------------------------------------------------
def legacy_pack_codes(codes, bits):
    bits = validate_bits(bits)
    out_features, in_features = (int(codes.shape[0]), int(codes.shape[1]))
    validate_codes(codes, out_features, in_features, bits)
    padded = padded_in_features(in_features)
    blocks = padded // 32
    padded_codes = torch.zeros((out_features, padded), dtype=torch.int64, device=codes.device)
    padded_codes[:, :in_features] = codes.to(torch.int64)
    codes_blocks = padded_codes.reshape(out_features, blocks, 32).permute(1, 0, 2)
    words = torch.zeros((blocks, bits, out_features), dtype=torch.int64, device=codes.device)
    for index in range(32):
        value = codes_blocks[:, :, index]
        offset = index * bits
        word_index = offset // 32
        shift = offset % 32
        if shift + bits <= 32:
            words[:, word_index, :] |= value << shift
        else:
            words[:, word_index, :] |= (value << shift) & 0xFFFFFFFF
            words[:, word_index + 1, :] |= value >> (32 - shift)
    unsigned = words.reshape(blocks * bits, out_features) & 0xFFFFFFFF
    signed = torch.where(
        unsigned >= 0x80000000, unsigned - 0x100000000, unsigned
    )
    return signed.to(PACK_DTYPE)


def legacy_llvq_column_scales(weight):
    normalized = weight.abs()
    tiny = torch.finfo(weight.dtype).tiny
    row_peak = normalized.amax(dim=1, keepdim=True)
    live_rows = row_peak[:, 0] != 0
    column_peak = normalized.amax(dim=0)
    normalized.div_(row_peak.clamp_min(tiny))
    normalized.div_(normalized.square().mean(dim=1, keepdim=True).sqrt().clamp_min(tiny))
    if not bool(live_rows.all()):
        normalized = normalized[live_rows]
        if normalized.shape[0] == 0:
            return weight.new_ones((weight.shape[1],))
    typical = normalized.median(dim=0).values
    positive_typical = typical[typical > 0]
    if positive_typical.numel() == 0:
        return torch.ones_like(typical)
    reference = positive_typical.median()
    scale = (reference / typical.clamp_min(tiny)).clamp(1, MAX_COLUMN_SCALE)
    safe = column_peak <= torch.finfo(weight.dtype).max / scale
    return torch.where((scale >= 2) & safe, scale, 1.0)


def legacy_llvq_decode_words(words, scales, gains, tables, *, dtype=torch.float32):
    gain = words >> 47
    gain_count = gains.numel()
    kernels = _kernels(words)
    batch = 262144 if kernels is not None else 8192
    if dtype != torch.float32:
        scales = scales.to(dtype)
        gains = gains.to(dtype)
    decoded = scales.new_empty((words.numel(), 24), dtype=dtype)
    for start in range(0, words.numel(), batch):
        stop = start + batch
        llvq_codec._validate_llvq_words(words[start:stop], gain_count)
        if kernels is not None:
            points = kernels.walk(words[start:stop], None, tables)
        else:
            shape = words[start:stop] & (GAIN_BIT - 1)
            coset = torch.searchsorted(tables.offsets[1:], shape, right=True)
            points = _walk(tables, coset, rank=shape - tables.offsets[coset])
        direction = torch.nn.functional.normalize(points.to(dtype), dim=1)
        decoded[start:stop] = direction * (
            scales[start:stop] * gains[gain[start:stop]]
        )[:, None]
    return decoded, gain


def legacy_llvq_decode_weights(words, scales, gains, tables):
    return legacy_llvq_decode_words(words, scales, gains, tables)[0]


# --------------------------------------------------------------------------
# Measurement helpers
# --------------------------------------------------------------------------
def _peak_bytes(fn) -> int:
    fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    output = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    del output
    torch.cuda.empty_cache()
    return peak


def _ab(baseline, candidate, args):
    return ab(
        baseline,
        candidate,
        rounds=args.rounds,
        iters=args.iters,
        warmup=args.warmup,
        warm_gpu_seconds=args.warm_gpu_seconds,
        sync=torch.cuda.synchronize,
    )


def _report(name, before_peak, after_peak, result):
    print(
        f"{name:38s} {before_peak / _MIB:9.1f} {after_peak / _MIB:9.1f} "
        f"{result.baseline.median:9.3f} {result.candidate.median:9.3f} "
        f"{result.speedup:6.2f}x {result.noise_floor * 100:5.1f}% {result.verdict()}"
    )


def _outputs(value):
    return value if isinstance(value, tuple) else (value,)


def _check_equal(name, baseline, candidate):
    for index, (left, right) in enumerate(zip(_outputs(baseline), _outputs(candidate))):
        if not torch.equal(left, right):
            raise SystemExit(f"{name}: arm output {index} differs")


def _build_tetra(device):
    torch.manual_seed(0)
    module = TetraLinear(
        bits=2,
        in_features=4096,
        out_features=4096,
        bias=True,
        register_buffers=True,
        backend=BACKEND.TETRA_TORCH,
    ).to(device)
    with torch.no_grad():
        module.codes.random_(0, 256)
        module.row_scales.fill_(0.5)
        module.gain_centroids.fill_(1.0)
        module.rotation_signs.copy_(
            torch.where(torch.rand(4096, device=device) > 0.5, 1.0, -1.0)
        )
        module.rotation_small.copy_(torch.eye(module.rotation_k, device=device))
        module.bias.uniform_(-1.0, 1.0)
    return module.eval()


def _build_llvq(device):
    torch.manual_seed(1)
    module = LLVQLinear(
        bits=2,
        in_features=4096,
        out_features=4096,
        bias=True,
        register_buffers=True,
        backend=BACKEND.LLVQ_TORCH,
    ).to(device)
    with torch.no_grad():
        nblocks = module.nblocks
        words = torch.randint(
            0, llvq_codec.SHAPE_COUNT, (module.out_features * nblocks,),
            dtype=torch.int64, generator=torch.Generator(device=device).manual_seed(3),
            device=device,
        )
        gain = torch.randint(
            0, 2, (words.numel(),), dtype=torch.int64, generator=torch.Generator(device=device).manual_seed(4),
            device=device,
        )
        words = words | (gain << 47)
        shifts = torch.arange(6, device=device) * 8
        bytes_view = ((words[:, None] >> shifts) & 0xFF).to(torch.uint8)
        module.shell_codes.copy_(bytes_view.reshape(module.out_features, nblocks, 6))
        module.row_scales.fill_(0.5)
        module.gain_centroids.fill_(1.0)
        module.rotation_signs.copy_(
            torch.where(torch.rand(4096, device=device) > 0.5, 1.0, -1.0)
        )
        module.rotation_small.copy_(torch.eye(module.rotation_k, device=device))
        module.bias.uniform_(-1.0, 1.0)
    return module.eval()


def _build_legacy_tetra(device):
    module = _build_tetra(device)
    legacy = TetraLinear(
        bits=2,
        in_features=4096,
        out_features=4096,
        bias=True,
        register_buffers=True,
        backend=BACKEND.TETRA_TORCH,
    ).to(device)
    legacy.load_state_dict(module.state_dict())
    legacy.decode_words = legacy_tetra_decode_words
    legacy.decode_weights = legacy_tetra_decode_weights
    return legacy.eval()


def _build_legacy_llvq(device):
    module = _build_llvq(device)
    legacy = LLVQLinear(
        bits=2,
        in_features=4096,
        out_features=4096,
        bias=True,
        register_buffers=True,
        backend=BACKEND.LLVQ_TORCH,
    ).to(device)
    legacy.load_state_dict(module.state_dict())
    legacy.decode_words = legacy_llvq_decode_words
    legacy.decode_weights = legacy_llvq_decode_weights
    return legacy.eval()


def _run(args):
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    tables = tetra_tables(device)
    print(
        f"device={device} torch={torch.__version__} cuda={torch.version.cuda}"
    )
    print(
        f"{'case':38s} {'before':>9s} {'after':>9s} {'base_ms':>9s} "
        f"{'cand_ms':>9s} {'speedup':>7s} {'noise':>6s} verdict"
    )
    print("(memory columns are MiB peak above resident inputs)")

    # Tetra decode: runtime tile (1024 rows of 4096) and full layer.
    for count, label in ((174762, "tile"), (699050, "full")):
        words = torch.randint(
            0, 1 << 48, (count,), dtype=torch.int64,
            generator=torch.Generator().manual_seed(7),
        ).to(device)
        scales = (
            torch.rand(count, generator=torch.Generator().manual_seed(8)) * 3 + 0.05
        ).to(device)
        cents = torch.tensor([0.6, 1.4], device=device)
        name = f"tetra_decode_words {label}"
        base = partial(legacy_tetra_decode_words, words, scales, cents, tables)
        cand = partial(tetra_codec.tetra_decode_words, words, scales, cents, tables)
        _check_equal(name, base(), cand())
        before = _peak_bytes(base)
        after = _peak_bytes(cand)
        _report(name, before, after, _ab(base, cand, args))

        name = f"tetra_decode_weights {label}"
        base = partial(legacy_tetra_decode_weights, words, scales, cents, tables)
        cand = partial(tetra_codec.tetra_decode_weights, words, scales, cents, tables)
        _check_equal(name, base(), cand())
        before = _peak_bytes(base)
        after = _peak_bytes(cand)
        _report(name, before, after, _ab(base, cand, args))
        del words, scales

    # Tetra encode: one 16k-block chunk and a 64k-block batch.
    for count in (16384, 65536):
        blocks = torch.randn(count, DIM, generator=torch.Generator().manual_seed(11)).to(device)
        scales = torch.sqrt((blocks * blocks).sum(dim=1))
        cents = torch.tensor([0.9, 1.1], device=device)
        options = {"scale_ratios": (1.0,), "shrinks": (1.0, 0.7)}
        name = f"tetra_encode_blocks N={count}"
        base = partial(
            legacy_tetra_encode_blocks, blocks, scales, cents, tables, **options
        )
        cand = partial(
            tetra_codec.tetra_encode_blocks, blocks, scales, cents, tables, **options
        )
        _check_equal(name, base(), cand())
        before = _peak_bytes(base)
        after = _peak_bytes(cand)
        _report(name, before, after, _ab(base, cand, args))
        del blocks, scales

    # SqueezeLLM pack_codes full layer.
    for out_features, in_features in ((4096, 4096), (8192, 4096)):
        codes = torch.randint(0, 16, (out_features, in_features), dtype=torch.int32, device=device)
        name = f"pack_codes {out_features}x{in_features} 4b"
        base = partial(legacy_pack_codes, codes, 4)
        cand = partial(squeezellm_codec.pack_codes, codes, 4)
        _check_equal(name, base(), cand())
        before = _peak_bytes(base)
        after = _peak_bytes(cand)
        _report(name, before, after, _ab(base, cand, args))
        del codes

    # LLVQ column scales full layer.
    for dtype in (torch.bfloat16, torch.float32):
        weight = torch.randn(4096, 4096, device=device, dtype=dtype)
        name = f"llvq_column_scales {str(dtype).split('.')[-1]}"
        base = partial(legacy_llvq_column_scales, weight)
        cand = partial(llvq_codec.llvq_column_scales, weight)
        _check_equal(name, base(), cand())
        before = _peak_bytes(base)
        after = _peak_bytes(cand)
        _report(name, before, after, _ab(base, cand, args))
        del weight

    # LLVQ decode tile and full layer.
    llvq_tables_gpu = llvq_tables(device)
    for count, label in ((174762, "tile"), (699050, "full")):
        words = torch.randint(
            0, llvq_codec.SHAPE_COUNT, (count,), dtype=torch.int64,
            generator=torch.Generator(device=device).manual_seed(9), device=device,
        )
        scales = torch.rand(count, generator=torch.Generator(device=device).manual_seed(10), device=device) * 3 + 0.1
        gains = torch.tensor([0.6, 1.4], device=device)
        name = f"llvq_decode_words {label}"
        base = partial(
            legacy_llvq_decode_words, words, scales, gains, llvq_tables_gpu
        )
        cand = partial(
            llvq_codec.llvq_decode_words, words, scales, gains, llvq_tables_gpu
        )
        _check_equal(name, base(), cand())
        before = _peak_bytes(base)
        after = _peak_bytes(cand)
        _report(name, before, after, _ab(base, cand, args))
        del words, scales

    # End-to-end portable forward: small-M decode and large-M prefill.
    tetra = _build_tetra(device)
    legacy_tetra = _build_legacy_tetra(device)
    llvq = _build_llvq(device)
    legacy_llvq = _build_legacy_llvq(device)
    for rows in (1, 2048, 8192):
        dtype = _DTYPES[args.dtype]
        x = torch.randn(rows, 4096, device=device, dtype=dtype)
        for label, module, legacy in (
            ("tetra_forward", tetra, legacy_tetra),
            ("llvq_forward", llvq, legacy_llvq),
        ):
            with torch.inference_mode():
                base = partial(legacy, x)
                cand = partial(module, x)
                _check_equal(f"{label} M={rows}", (base(),), (cand(),))
                before = _peak_bytes(base)
                after = _peak_bytes(cand)
                _report(f"{label} M={rows}", before, after, _ab(base, cand, args))
        del x
    del tetra, legacy_tetra, llvq, legacy_llvq


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=sorted(_DTYPES), default="float16")
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--warm-gpu-seconds", type=float, default=0.2)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA device required for the peak-allocation measurements")
    _run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
