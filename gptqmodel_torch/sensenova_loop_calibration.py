# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Replay shared SenseNova projections against every execution visit."""

from functools import partial

from .calibration import _Qwen35MediaPlan


def _apply_layer(layer, hidden, rotations):
    return layer(hidden, rotations, None, None, None)


def _traverse_loop(replay, visit=None):
    decoder = replay.decoder
    start, end, count = (decoder.loop[key] for key in ("start", "end", "eval_count"))
    for sample, (hidden, positions) in enumerate(zip(replay.hidden, replay.positions, strict=True)):
        rotations = decoder.rotary_embeddings(positions, hidden.dtype)
        for index in tuple(range(start, end)) * count:
            if visit is not None:
                visit(index, hidden, rotations)
            hidden = _apply_layer(replay.layers[index], hidden, rotations)
        if visit is None:
            replay.hidden[sample] = hidden


class _SenseNovaLoopPlan(_Qwen35MediaPlan):
    def is_sequential(self, model):
        return model.calibration_decoder.loop["eval_count"] == 1

    def layer_windows(self, decoder):
        return (None,) * len(decoder.get_blocks())

    def calibrate(self, replay):
        if self.is_sequential(replay.model):
            yield from super().calibrate(replay)
            return
        start, end = replay.decoder.loop["start"], replay.decoder.loop["end"]
        yield from replay.sequential(0, start)
        yield from replay.repeated(start, end, partial(_traverse_loop, replay), _apply_layer)
        yield from replay.sequential(end, len(replay.layers))


SENSENOVA_LOOP_PLAN = _SenseNovaLoopPlan(
    layers="model.language_model.layers", extra_embeddings=("model.visual",), prepared_media=True,
)
