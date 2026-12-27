# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""CPTC Appendix A.4 parity constraints with one log scale per 64 values."""

import torch

from .cptc import _min_index


SCALE_GROUP = 64
PARITY_GROUP = SCALE_GROUP // 8


def packed_scale_codes(packed, bits):
    """Recover one scale byte from each eight consecutive parity groups."""
    byte_groups = packed.reshape(*packed.shape[:-1], -1, 8, bits)
    parity = byte_groups ^ (byte_groups >> 4)
    parity = parity ^ (parity >> 2)
    parity = (parity ^ (parity >> 1)) & 1
    parity = parity.sum(dim=-1, dtype=torch.int32) & 1
    shifts = torch.arange(8, device=packed.device, dtype=torch.int32)
    return (parity << shifts).sum(dim=-1, dtype=torch.int32).byte()


def decode_scale_codes(codes, anchor):
    scales = anchor * torch.exp2((codes.float() - 128) / 32)
    return torch.where(codes == 0, 0.0, scales)


def _scale_codes(scales, anchor):
    offset = ((torch.log2(scales) - torch.log2(anchor)) * 32).round()
    return torch.where(scales == 0, 0, (offset + 128).clamp(1, 255)).byte()


def _exact_parity_search(blocks, decoded, spec, codes):
    """Keep both parities per prefix and pin the seam in the second pass."""
    count, length = blocks.shape
    choices = 1 << spec.bits
    prefixes = 1 << (spec.trellis_depth - spec.bits)
    device = blocks.device
    states = torch.arange(decoded.numel(), device=device)
    suffix = states & (prefixes - 1)
    symbol_parity = torch.tensor([i.bit_count() % 2 for i in range(choices)], device=device)
    symbol_parity = symbol_parity.repeat(prefixes)
    # cost[q_out, s] = error[s] + best[q_out ^ parity(s), s & (prefixes-1)].
    # That mapping is static, so resolve it once into a flat gather instead of
    # rebuilding a broadcast index tensor on all 128 forward steps.
    lanes = torch.arange(2, device=device)[:, None]
    gather = ((lanes ^ symbol_parity) * prefixes + suffix).flatten()
    batch = torch.arange(count, device=device)
    back = torch.empty((length, count, 2, prefixes), device=device, dtype=torch.uint8)
    shifts = torch.arange(8, device=device)
    metadata = ((codes[..., None] >> shifts) & 1).flatten(1)
    lanes_size = 2 * prefixes

    def search(targets, constraints, seam=None):
        best = torch.full((count, 2, prefixes), torch.inf, device=device)
        if seam is None:
            best[:, 0] = 0
        else:
            best[batch, 0, seam] = 0
        for step in range(length):
            error = targets[:, step, None] - decoded
            error.square_()
            cost = best.reshape(count, lanes_size).index_select(1, gather).view(count, 2, -1)
            cost.add_(error.unsqueeze(1))
            best, previous = _min_index(cost.view(count, 2, prefixes, choices), -1)
            if (step + 1) % PARITY_GROUP == 0:
                required = constraints[:, step // PARITY_GROUP]
                previous[:, 0] = previous[batch, required]
                best[:, 0] = best[batch, required]
                best[:, 1] = torch.inf
            back[step] = previous

        prefix = best[:, 0].argmin(dim=-1) if seam is None else seam
        parity = torch.zeros_like(prefix)
        first = length // 2 if seam is None else 0
        paths = torch.empty_like(blocks, dtype=torch.int32)
        for step in range(length - 1, first - 1, -1):
            symbol = back[step, batch, parity, prefix].long()
            state = (prefix << spec.bits) | symbol
            paths[:, step] = state
            prefix = state & (prefixes - 1)
            if (step + 1) % PARITY_GROUP == 0:
                parity = constraints[:, step // PARITY_GROUP]
            parity = parity ^ symbol_parity[symbol]
        return prefix if seam is None else paths

    if spec.trellis_depth > spec.bits * PARITY_GROUP:
        # A long overlap can pin a whole parity group. Use a seam from a
        # feasible stream with each metadata bit in its group's first symbol.
        offsets = torch.arange(0, spec.trellis_depth - spec.bits, spec.bits, device=device)
        symbols = offsets // spec.bits
        emitted = metadata[:, symbols // PARITY_GROUP] * (symbols % PARITY_GROUP == 0)
        seam = (emitted << offsets).sum(dim=1)
    else:
        seam = search(blocks.roll(length // 2, dims=1), metadata.roll(metadata.shape[1] // 2, dims=1))
    return search(blocks, metadata, seam)


def encode_parity(blocks, decoded, spec, native, codes, search_table=None):
    """Encode constrained paths, retrying invalid heuristic paths with two parities."""
    from .cptc import _encode_batch_size, pack_states

    def valid(paths, expected):
        mask = (1 << (spec.trellis_depth - spec.bits)) - 1
        closed = ((paths >> spec.bits) == (paths.roll(-1, dims=1) & mask)).all(dim=1)
        return closed & (packed_scale_codes(pack_states(paths, spec), spec.bits) == expected).all(dim=1)

    accelerated = (decoded.is_cuda and native is not None and decoded.dtype == torch.float16
                   and spec.bits in (3, 4) and spec.trellis_depth == 16)
    search_table = decoded if search_table is None else search_table
    batch_size = max(1, _encode_batch_size(spec) // 2) if accelerated else min(8, _encode_batch_size(spec))
    paths = []
    for targets, expected in zip(blocks.split(batch_size), codes.split(batch_size), strict=True):
        targets, expected = targets.contiguous(), expected.contiguous()
        if accelerated:
            result = native.encode_parity(targets, search_table, spec.bits, expected)
            failed = (~valid(result, expected)).nonzero().flatten()
            if failed.numel():
                retry_codes = expected[failed]
                exact = native.encode_parity(targets[failed], search_table, spec.bits, retry_codes, True)
                if not bool(valid(exact, retry_codes).all()):
                    raise RuntimeError("CPTC could not encode a closed path with the requested scale bytes")
                result.index_copy_(0, failed, exact)
        else:
            result = _exact_parity_search(targets, decoded.float(), spec, expected)
            if not bool(valid(result, expected).all()):
                raise RuntimeError("CPTC could not encode a closed path with the requested scale bytes")
        paths.append(result)
    return torch.cat(paths)


def encode_scaled_parity(blocks, counts, loading, limits, decoded, spec, native, anchor, search_table=None):
    from .cptc import _block_scales

    groups = blocks.reshape(blocks.shape[0], -1, SCALE_GROUP)
    scales, finite = _block_scales(groups, counts, loading, limits)
    codes = _scale_codes(scales, anchor)
    scales = decode_scale_codes(codes, anchor)
    targets = groups / torch.where(scales > 0, scales, 1).unsqueeze(-1)
    torch.nan_to_num_(targets, nan=0.0, posinf=2048.0, neginf=-2048.0)
    targets.clamp_(-2048, 2048)
    paths = encode_parity(targets.flatten(1), decoded, spec, native, codes, search_table)
    values = decoded[paths]
    if values.dtype != torch.float32:
        values = values.float()
    reconstructed = values.reshape_as(groups) * scales.unsqueeze(-1)
    return paths, reconstructed.flatten(1), finite & torch.isfinite(reconstructed).all()
