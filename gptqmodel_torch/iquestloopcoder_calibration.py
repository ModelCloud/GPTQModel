# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Calibration replay for both passes of the shared IQuest layer stack."""

from functools import partial

import torch

from .calibration import CalibrationPlan
from .iquestloopcoder import _IQuestCache


def _apply_layer(
    layer,
    hidden,
    rotations,
    global_mask,
    local_mask,
    pass_index,
    global_key_value=None,
    local_key_value=None,
):
    return layer(
        hidden,
        rotations,
        global_mask,
        None,
        pass_index=pass_index,
        local_mask=local_mask,
        replay_global_key_value=global_key_value,
        replay_local_key_value=local_key_value,
    )


def _traverse(replay, visit=None):
    decoder = replay.decoder
    for sample, (hidden, positions) in enumerate(
        zip(replay.hidden, replay.positions, strict=True)
    ):
        if positions is None:
            positions = torch.arange(hidden.size(1), device=hidden.device)[None, :].expand(
                hidden.size(0), -1
            )
        rotations = decoder.rotary_embeddings(positions, hidden.dtype)
        batch, length = hidden.shape[:2]
        global_mask = decoder._causal_allowed(batch, length, 0, hidden.device)
        cache = _IQuestCache(
            decoder.layer_windows, window=decoder.loop_window, loop_num=decoder.loop_num
        )
        for pass_index in range(decoder.loop_num):
            local_mask = None
            if pass_index:
                local_mask = decoder._local_mask(global_mask, 0, 0, length, hidden.device)
            for index, layer in enumerate(replay.layers):
                if visit is not None:
                    visit(
                        index,
                        hidden,
                        rotations,
                        global_mask,
                        local_mask,
                        pass_index,
                        cache.global_key_value(index) if pass_index else None,
                        cache.local_key_value(index, pass_index) if pass_index else None,
                    )
                hidden = layer(
                    hidden,
                    rotations,
                    global_mask,
                    cache,
                    pass_index=pass_index,
                    local_mask=local_mask,
                )
        if visit is None:
            replay.hidden[sample] = hidden


class _IQuestLoopPlan(CalibrationPlan):
    def is_sequential(self, model):
        return model.loop_num == 1

    def replay(self, model, layer, hidden, positions, mask, **layer_inputs):
        batch, length = hidden.shape[:2]
        global_mask = model._causal_allowed(batch, length, 0, hidden.device)
        return super().replay(model, layer, hidden, positions, global_mask, **layer_inputs)

    def calibrate(self, replay):
        if self.is_sequential(replay.model):
            yield from super().calibrate(replay)
            return
        yield from replay.repeated(
            0,
            len(replay.layers),
            partial(_traverse, replay),
            _apply_layer,
        )


IQUEST_LOOP_CALIBRATION = _IQuestLoopPlan()


__all__ = ["IQUEST_LOOP_CALIBRATION"]
