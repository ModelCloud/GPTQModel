# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GPTQ replay for Inkling 2 block residuals and the shared Mini loop core."""

from dataclasses import dataclass

from torch import Tensor, nn

from .calibration import _CalibrationPhase, _RoutedGatedPlan
from .inkling2_checkpoint import _ScaledExpertRows
from .inkling2_layers import inkling2_advance_bank, inkling2_empty_bank, run_inkling2_core
from .inkling2_text import inkling2_step_mask
from .llama import _window_mask


@dataclass
class _ResidualBank:
    blocks: Tensor


def _run_layer(layer, hidden, blocks, messages, positions, window, mask=None):
    if mask is None and window is not None:
        mask = _window_mask(None, None, 0, hidden.size(1), window, hidden, 0)
    additive, distance = inkling2_step_mask(hidden, 0, window, mask)
    return layer(
        hidden, blocks, messages, attention_mask=additive, relative_distance=distance, position_ids=positions,
    )


class _Inkling2Plan(_RoutedGatedPlan):
    def layer_windows(self, decoder):
        return decoder.layer_windows[:decoder.arch.num_hidden_layers]

    def layer_positions(self, decoder, position_ids, hidden):
        return position_ids

    def uses_checkpoint_projection(self, ref):
        return isinstance(ref, _ScaledExpertRows)

    def prepare_media(self, model, ids, media):
        if model.model.vision_tower.rotary.inv_freq.is_meta:
            model.initialize_runtime_buffers(ids.device)
        return super().prepare_media(model, ids, media)

    def initial_layer_inputs(self, model, hidden):
        return {"bank": _ResidualBank(inkling2_empty_bank(hidden))}

    def replay_phases(self, layer):
        attention_inputs = (
            ("self_attn.q_proj.linear", "self_attn.o_proj.gate_proj"),
            ("self_attn.k_proj.linear",),
            ("self_attn.v_proj.linear",),
        )
        return (
            _CalibrationPhase(attention_inputs),
            _CalibrationPhase((("self_attn.o_proj.linear",),)),
            *self.expert_phases(layer),
        )

    def replay(self, model, layer, hidden, positions, mask, *, bank):
        return _run_layer(layer, hidden, bank.blocks, None, positions, layer.self_attn.sliding_window, mask)

    def advance(self, model, layer, hidden, positions, mask, *, bank):
        result = self.replay(model, layer, hidden, positions, mask, bank=bank)
        bank.blocks = inkling2_advance_bank(layer, hidden, bank.blocks)
        return result


def _replay_core(replay, visit=None):
    decoder = replay.decoder
    for sample, (hidden, positions, inputs) in enumerate(zip(replay.hidden, replay.positions, replay.inputs, strict=True)):
        def run(layer, current, blocks, messages=None, cache_offset=0):
            if visit is not None:
                visit(layer.layer_idx, current, blocks, messages, positions)
            result = _run_layer(layer, current, blocks, messages, positions, layer.self_attn.sliding_window)
            return result, inkling2_advance_bank(layer, current, blocks)

        output, blocks = run_inkling2_core(decoder.text_backbone, decoder.arch, hidden, inputs["bank"].blocks, run)
        if visit is None:
            replay.hidden[sample] = output
            inputs["bank"].blocks = blocks


class _Inkling2LoopPlan(_Inkling2Plan):
    def is_sequential(self, model):
        decoder = getattr(model, "calibration_decoder", model)
        return decoder.arch.loop_num_passes == 1

    def calibrate(self, replay):
        decoder = replay.decoder
        if decoder.arch.loop_num_passes == 1:
            yield from super().calibrate(replay)
            return
        start, end = decoder.arch.loop_layer_index_start, decoder.arch.loop_layer_index_end
        yield from replay.sequential(0, start)
        message_input = decoder.text_backbone.message_input
        replay.load(message_input, self.layers.removesuffix(".layers") + ".message_input")
        phases = {index: replay.prepare_layer(index, lazy=True) for index in range(start, end)}
        records = {index: [] for index in phases}

        def capture(index, hidden, blocks, messages, positions):
            records[index].append((hidden, blocks, messages, positions))

        # Capture source activations for every visit from the same packed prefix.
        _replay_core(replay, capture)
        for index, layer_phases in phases.items():
            layer = replay.layers[index]
            contexts = records.pop(index)

            def run(hidden, visit):
                _, blocks, messages, positions = contexts[visit]
                return _run_layer(layer, hidden, blocks, messages, positions, layer.self_attn.sliding_window)

            yield from replay.fit(index, layer_phases, [item[0] for item in contexts], run)
            contexts.clear()

        # The suffix observes the final traversal of the packed core.
        _replay_core(replay)
        for index in phases:
            replay.layers[index] = nn.Identity()
        message_input.to_empty(device="meta")
        yield from replay.sequential(end, len(replay.layers))


def inkling2_calibration_plan(family):
    looped = family in ("inkling2_loop", "inkling2_loop_text")
    composite = family in ("inkling2", "inkling2_loop")
    backbone = "model.language_model" if composite else "model"
    plan = _Inkling2LoopPlan if looped else _Inkling2Plan
    return plan(
        layers=f"{backbone}.layers",
        input_embeddings=(f"{backbone}.embed_tokens.embed_norm",),
        extra_embeddings=("model.vision_tower",) if composite else (),
        prepared_media=composite,
    )
