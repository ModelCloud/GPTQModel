# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GPTQ calibration plan for the shared IQuest looped Coder blocks."""

from __future__ import annotations

from functools import partial

from .calibration import CalibrationPlan
from .iquestloopcoder_ops import LoopCache


def _rotations(decoder, positions, hidden):
    return decoder.rotary_embeddings(positions, hidden.dtype)


def _run_layer(layer, hidden, rotations, cache, pass_index, query_offset):
    return layer(
        hidden,
        attention_mask=None,
        position_embeddings=rotations,
        cache=cache,
        pass_index=pass_index,
        query_offset=query_offset,
    )


def _run_captured_layer(layer, hidden, rotations=None, pass_index=0, global_pair=None, local_pair=None):
    return layer(
        hidden,
        attention_mask=None,
        position_embeddings=rotations,
        cache=None,
        pass_index=pass_index,
        query_offset=0,
        replay_global_key_value=global_pair,
        replay_local_key_value=local_pair,
    )


def _traverse_loop(replay, visit=None):
    decoder = replay.decoder
    loop_count = decoder.loop_num
    layers = replay.layers
    for sample, (hidden, positions) in enumerate(zip(replay.hidden, replay.positions, strict=True)):
        rotations = _rotations(decoder, positions, hidden)
        cache = LoopCache(decoder.loop_geometry, expose_empty_local=False)
        for pass_index in range(loop_count):
            for layer_index, layer in enumerate(layers):
                if visit is not None:
                    global_pair = cache.global_key_value(layer_index) if pass_index else None
                    local_pair = (
                        cache.local_key_value(layer_index, pass_index) if pass_index else None
                    )
                    visit(layer_index, hidden, rotations, pass_index, global_pair, local_pair)
                hidden = _run_layer(layer, hidden, rotations, cache, pass_index, 0)
        if visit is None:
            replay.hidden[sample] = hidden


class _IQuestLoopCalibrationPlan(CalibrationPlan):
    def is_sequential(self, model):
        return model.loop_num == 1

    def layer_windows(self, decoder):
        layers = decoder.get_submodule(self.layers)
        return (None,) * len(layers)

    def layer_positions(self, decoder, position_ids, hidden):
        return _rotations(decoder, position_ids, hidden)

    def calibrate(self, replay):
        if self.is_sequential(replay.model):
            yield from replay.sequential(0, len(replay.layers))
            return
        yield from replay.repeated(
            0,
            len(replay.layers),
            partial(_traverse_loop, replay),
            _run_captured_layer,
        )


IQUEST_LOOP_CALIBRATION = _IQuestLoopCalibrationPlan()


__all__ = ["IQUEST_LOOP_CALIBRATION"]
