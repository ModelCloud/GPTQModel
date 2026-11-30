# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Launch tiles for the portable QQQ W4A8 GEMM."""

# Each tuning entry stores the inclusive small-row limit and both launch
# tiles. Tile fields are (block_m, block_n, num_warps, num_stages).
_TILES = {
    "cuda": (16, (16, 64, 4, 2), (32, 64, 4, 2)),
    "rdna4_grouped": (32, (16, 64, 4, 2), (32, 64, 2, 1)),
    "rdna4_per_channel": (8, (8, 128, 4, 1), (32, 64, 2, 1)),
}


def qqq_gemm_tile(rows: int, group_size: int, family: str) -> tuple[int, int, int, int]:
    """Choose a tile for the tuning family and the kernel's group size (0 per channel)."""

    profile = "cuda"
    if family == "rdna4":
        profile = "rdna4_grouped" if group_size else "rdna4_per_channel"

    max_small_rows, small_tile, large_tile = _TILES[profile]
    return small_tile if rows <= max_small_rows else large_tile
