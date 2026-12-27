# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Reformer position tables, attention chunks and locality-sensitive hashing."""

import math
from dataclasses import dataclass

from .config_group import FlatConfigGroup


@dataclass
class AxialPositionConfig(FlatConfigGroup):
    enabled: bool = True
    lengths: list[int] | tuple[int, ...] = (64, 64)
    widths: list[int] | tuple[int, ...] = (64, 192)
    init_std: float = 1.0

    wire_fields = {
        "axial_pos_embds": "enabled",
        "axial_pos_shape": "lengths",
        "axial_pos_embds_dim": "widths",
        "axial_norm_std": "init_std",
    }

    def __post_init__(self):
        if self.enabled and (
            not isinstance(self.lengths, (tuple, list)) or not isinstance(self.widths, (tuple, list))
            or not self.lengths or len(self.lengths) != len(self.widths)
            or any(type(x) is not int or x <= 0 for x in (*self.lengths, *self.widths))
        ):
            raise ValueError("Reformer axial table requires a positive length and width for every axis")

    def validate_coverage(self, positions, hidden_size):
        if self.enabled and (math.prod(self.lengths) < positions or sum(self.widths) != hidden_size):
            raise ValueError("Reformer axial table must cover position and hidden dimensions")


@dataclass
class ChunkConfig(FlatConfigGroup):
    length: int = 64
    before: int = 1
    after: int = 0
    dropout: float = 0.0

    def __post_init__(self):
        if type(self.length) is not int or self.length < 1:
            raise ValueError("Reformer chunk length must be a positive integer")
        if any(type(n) is not int or n < 0 for n in (self.before, self.after)):
            raise ValueError("Reformer adjacent chunk counts must be nonnegative integers")


class LocalChunkConfig(ChunkConfig):
    wire_fields = {
        "local_attn_chunk_length": "length", "local_num_chunks_before": "before",
        "local_num_chunks_after": "after", "local_attention_probs_dropout_prob": "dropout",
    }


class LshChunkConfig(ChunkConfig):
    wire_fields = {key.replace("local_", "lsh_", 1): field for key, field in LocalChunkConfig.wire_fields.items()}


@dataclass
class LshHashConfig(FlatConfigGroup):
    rounds: int = 1
    buckets: int | tuple[int, ...] | list[int] | None = None
    seed: int | None = None

    wire_fields = {"num_hashes": "rounds", "num_buckets": "buckets", "hash_seed": "seed"}

    def __post_init__(self):
        if type(self.rounds) is not int or self.rounds < 1:
            raise ValueError("Reformer hash rounds must be a positive integer")
        if self.seed is not None and (type(self.seed) is not int or not -(1 << 63) <= self.seed < 1 << 64):
            raise ValueError("Invalid Reformer hash_seed")
        if self.buckets is not None:
            factors = self.buckets if isinstance(self.buckets, (tuple, list)) else (self.buckets,)
            if not factors or any(type(n) is not int or n < 2 or n % 2 for n in factors):
                raise ValueError("Reformer num_buckets requires positive even factors")


REFORMER_CONFIG_GROUPS = {
    "axial_position": AxialPositionConfig, "local_chunks": LocalChunkConfig, "lsh_chunks": LshChunkConfig,
    "lsh_hash": LshHashConfig,
}
