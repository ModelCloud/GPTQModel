# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""SealKV reference cache for arXiv:2612.02036."""

from dataclasses import dataclass

import torch

from .turboquant import TurboQuantDynamicCache, TurboQuantLayer, _pack_codes, _rotate, _unpack_codes, _unrotate


@dataclass(frozen=True)
class SealKVConfig:
    """Payload width per coordinate. Means, scales and protected tokens are extra."""

    key_bits: int = 4
    value_bits: int = 4
    seed: int = 0
    codebook: str = "cptc"

    def __post_init__(self):
        for bits in (self.key_bits, self.value_bits):
            if type(bits) is not int or bits not in (2, 3, 4):
                raise ValueError("SealKV key_bits and value_bits must be integers from 2 through 4")
        if self.codebook not in ("cptc", "1mad"):
            raise ValueError("SealKV codebook must be cptc or 1mad")
        if type(self.seed) is not int:
            raise TypeError("SealKV seed must be an integer")


def _encode(rows, bits, book):
    """Tail-biting Viterbi with a boundary estimated by an unconstrained pass."""
    if not rows.numel():
        return _pack_codes(rows.long(), bits)
    states = 1 << (10 - bits)
    branches = 1 << bits
    paths = []
    for batch in rows.flatten(0, -2).split(64):
        # Traverse coordinates backwards so the low bits of a lookup are
        # the current symbol and its high bits belong to following symbols.
        batch = batch.flip((-1,))
        errors = batch.new_zeros(len(batch), states)
        # Only the last ceil(10/bits) coordinates are needed to suggest a
        # boundary. The second pass enforces that boundary at both ends.
        for x in batch[:, -(10 // bits + 1) :].unbind(-1):
            costs = errors.repeat_interleave(branches, dim=1) + (book - x[:, None]).square()
            errors = costs.reshape(-1, branches, states).amin(1)
        boundary = errors.argmin(1, keepdim=True)
        errors.fill_(float("inf")).scatter_(1, boundary, 0)
        back = []
        for x in batch.unbind(-1):
            costs = errors.repeat_interleave(branches, dim=1) + (book - x[:, None]).square()
            errors, choice = costs.reshape(-1, branches, states).min(1)
            back.append(choice.byte())
        state = boundary
        symbols = []
        for choice in reversed(back):
            symbols.append(state & (branches - 1))
            transition = choice.gather(1, state).long() * states + state
            state = transition >> bits
        paths.append(torch.cat(symbols, dim=1))
    return _pack_codes(torch.cat(paths).reshape_as(rows), bits)


class SealKVLayer(TurboQuantLayer):
    sink_size = 128
    window = 256
    block_size = 16

    def _prepare(self):
        generator = torch.Generator(device="cpu").manual_seed(self.state.config.seed % (2**63))
        permutation = torch.randperm(self.head_dim, generator=generator, device="cpu")
        self.signs = ((permutation < self.head_dim // 2).float() * 2 - 1).to(self.device)
        windows = torch.arange(1024, device="cpu")
        if self.state.config.codebook == "1mad":
            hashed = windows * 34038481 + 76625530
            byte_sum = sum((hashed >> shift) & 255 for shift in (0, 8, 16, 24))
            book = (byte_sum - 510) * (2 / 147.800537109375)
        else:
            # CPTC Algorithm 1, Table 6 (L=10, default K=4 pair). Construct
            # the Gaussian conditional-mean table from Eq. 2 on the CPU.
            taps = [((windows * a) & 0xFFFF) >> 10 for a in (0x39C0, 0x4E00)]
            indices = taps[0] + taps[1]
            counts = torch.bincount(indices, minlength=127).double()
            edges = torch.cat((counts.new_zeros(1), counts.cumsum(0))) / len(windows)
            density = torch.exp(-0.5 * torch.special.ndtri(edges).square()) / (2 * torch.pi) ** 0.5
            table = -2 * density.diff() * len(windows) / counts.clamp_min(1)
            book = table[indices]
        self.book = book.bfloat16().to(device=self.device, dtype=torch.float32)
        self.cuda_backend = None
        if self.device.type == "cuda":
            from . import sealkv_cuda

            if sealkv_cuda.supported(self.signs):
                self.cuda_backend = sealkv_cuda

    def _seal(self, block):
        record = {}
        for name, bits in (("k", self.state.config.key_bits), ("v", self.state.config.value_bits)):
            rotated = _unrotate(block[name].float(), self.signs)
            mean = rotated.mean(-2, keepdim=True)
            step = (mean.abs().amax(-1, keepdim=True) / 7).bfloat16()
            levels = (mean / step.float().clamp_min(1e-30)).round().clamp(-8, 7).long()
            residual = rotated - levels * step.float()
            rho = residual.std(-1, correction=0, keepdim=True).clamp_min(1e-12)
            scale = (rho / 2).bfloat16()
            encoder = self.cuda_backend.encode if self.cuda_backend and residual.numel() else _encode
            record[name + "_codes"] = encoder(2 * residual / rho, bits, self.book)
            record[name + "_scale"] = scale
            record[name + "_mean"] = _pack_codes(levels + 8, 4)
            record[name + "_step"] = step
        return record

    def _read(self, chunk, name, bits):
        if name in chunk:
            return chunk[name]
        if self.cuda_backend and chunk[name + "_codes"].numel():
            return self.cuda_backend.replay(chunk, name, bits, self.book, self.signs, self.dtype)
        symbols = _unpack_codes(chunk[name + "_codes"], bits, self.head_dim)
        index = symbols.clone()
        for offset in range(1, (10 + bits - 1) // bits):
            index |= symbols.roll(-offset, -1) << (offset * bits)
        mean = _unpack_codes(chunk[name + "_mean"], 4, self.head_dim) - 8
        rotated = self.book[index & 1023] * chunk[name + "_scale"] + mean * chunk[name + "_step"].float()
        return _rotate(rotated, self.signs).to(self.dtype)

    def _materialize(self, chunks):
        return tuple(
            torch.cat([self._read(chunk, name, bits) for chunk in chunks], dim=-2)
            for name, bits in (("k", self.state.config.key_bits), ("v", self.state.config.value_bits))
        )

    def materialize(self):
        if not self.is_initialized:
            raise RuntimeError("SealKV cache has not been initialized")
        return self._materialize(self._chunks) if self._chunks else self._empty()

    @torch.no_grad()
    def update(self, key_states, value_states, *args, **kwargs):
        self.lazy_initialization(key_states, value_states)
        self._validate_update(key_states, value_states)
        chunks = self._chunks.copy()
        incoming = {"k": key_states, "v": value_states}
        # The first and last records are dense. Copy slices so a short tail
        # cannot keep the entire prefill allocation alive.
        if self._seq_len < self.sink_size:
            count = min(self.sink_size - self._seq_len, key_states.shape[-2])
            sink = {n: x[..., :count, :].clone() for n, x in incoming.items()}
            if chunks:
                sink = {n: torch.cat((chunks[0][n], x), -2) for n, x in sink.items()}
            chunks = [sink]
            incoming = {n: x[..., count:, :] for n, x in incoming.items()}
        elif len(chunks) > 1 and "k" in chunks[-1]:
            tail = chunks.pop()
            incoming = {n: torch.cat((tail[n], x), -2) for n, x in incoming.items()}
        length = incoming["k"].shape[-2]
        sealed = max(0, length - self.window + self.block_size - 1) // self.block_size * self.block_size
        for start in range(0, sealed, self.block_size):
            chunks.append(self._seal({n: x[..., start : start + self.block_size, :] for n, x in incoming.items()}))
        if length > sealed:
            chunks.append({n: x[..., sealed:, :].clone() for n, x in incoming.items()})
        output = self._materialize(chunks) if self._seq_len else (key_states, value_states)
        self._chunks = chunks
        self._seq_len += key_states.shape[-2]
        return output


class SealKVDynamicCache(TurboQuantDynamicCache):
    layer_class = SealKVLayer
