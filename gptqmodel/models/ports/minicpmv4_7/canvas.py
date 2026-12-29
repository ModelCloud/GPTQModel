# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Place visual thumbnail and detail tokens on the shared M-RoPE canvas."""

from dataclasses import dataclass, field
from itertools import groupby

import torch


@dataclass(frozen=True)
class Crop:
    start: int
    stop: int
    height: int
    width: int


@dataclass
class Frame:
    thumbnail: Crop
    slices: list[Crop] = field(default_factory=list)

    @property
    def start(self):
        return self.thumbnail.start - 1

    @property
    def last_crop(self):
        return self.slices[-1] if self.slices else self.thumbnail


def _frames(tokens, modalities, grids, config):
    frames = []
    cursor = 0
    for modality, run in groupby(modalities):
        stop = cursor + sum(1 for _ in run)
        if modality:
            if modality not in grids or not grids[modality]:
                raise ValueError(f"Missing MiniCPM-V 4.7 patch grid for modality {modality}")
            height, width = grids[modality].popleft()
            if (stop - cursor) != height * width:
                raise ValueError("MiniCPM-V 4.7 visual tokens disagree with the patch grid")
            crop = Crop(cursor, stop, height, width)
            marker = tokens[cursor - 1] if cursor else None
            if marker == config.slice_start_id and frames:
                frames[-1].slices.append(crop)
            elif marker == config.image_start_id:
                frames.append(Frame(crop))
            else:
                raise ValueError("MiniCPM-V 4.7 visual tokens require an opening image or slice marker")
        cursor = stop
    return frames


def _crop_coordinates(positions, crop, origin, top, left, height, width):
    y = torch.linspace(top, top + height - 1, crop.height, device=positions.device).round().long()
    x = torch.linspace(left, left + width - 1, crop.width, device=positions.device).round().long()
    positions[1, crop.start:crop.stop] = origin + y.repeat_interleave(crop.width)
    positions[2, crop.start:crop.stop] = origin + x.repeat(crop.height)


def _place_frame(positions, frame, stop, origin):
    thumb = frame.thumbnail
    height, width = thumb.height, thumb.width
    if frame.slices:
        tile = frame.slices[0]
        cols = next(
            (index for index, (left, right) in enumerate(zip(frame.slices, frame.slices[1:]), start=1)
             if right.start - left.stop > 2),
            len(frame.slices),
        )
        if len(frame.slices) % cols:
            cols = len(frame.slices)
        height, width = len(frame.slices) // cols * tile.height, cols * tile.width

    positions[:, frame.start:stop] = origin
    positions[1:, frame.start] = max(origin - 1, 0)
    if thumb.stop < stop:
        positions[1, thumb.stop] = origin + height
        positions[2, thumb.stop] = origin + width
    _crop_coordinates(positions, thumb, origin, 0, 0, height, width)

    for index, crop in enumerate(frame.slices):
        row, col = divmod(index, cols)
        top, left = row * tile.height, col * tile.width
        positions[1, crop.start - 1] = origin + top
        positions[2, crop.start - 1] = origin + left
        if crop.stop < stop:
            positions[1, crop.stop] = origin + top + crop.height - 1
            positions[2, crop.stop] = origin + left + crop.width - 1
        _crop_coordinates(positions, crop, origin, top, left, crop.height, crop.width)
        if index + 1 < len(frame.slices):
            next_start = frame.slices[index + 1].start
            positions[1, crop.stop + 1:next_start - 1] = origin + (row + 1) * tile.height - 1
            positions[2, crop.stop + 1:next_start - 1] = origin + width
    return origin + max(height, width) + 1


def place_canvas(tokens, modalities, grids, config, device):
    """Return temporal, height and width positions for one unpadded prompt row."""
    positions = torch.empty((3, len(tokens)), dtype=torch.long, device=device)
    markers = {config.image_start_id, config.image_end_id, config.slice_start_id, config.slice_end_id, config.newline_id}
    frames = _frames(tokens, modalities, grids, config)
    cursor = origin = last_crop_stop = 0
    for index, frame in enumerate(frames):
        if frame.start > cursor:
            positions[:, cursor:frame.start] = origin + torch.arange(frame.start - cursor, device=device)
            adjacent = index > 0 and all(token in markers for token in tokens[last_crop_stop:frame.start])
            origin += frame.start - cursor + int(adjacent)
        last_crop_stop = frame.last_crop.stop
        cursor = last_crop_stop
        while cursor < len(tokens) and modalities[cursor] == 0 and tokens[cursor] in markers:
            cursor += 1
        origin = _place_frame(positions, frame, cursor, origin)
    positions[:, cursor:] = origin + torch.arange(len(tokens) - cursor, device=device)
    return positions
