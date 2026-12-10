# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Layerwise GPTQ replay through Kimi K3's attention residual blocks."""

from .calibration import _CalibrationPhase, _mla_projection_groups, _RoutedGatedPlan
from .mx import MxFp4Weight


class _KimiK3Plan(_RoutedGatedPlan):
    def attention_groups(self, layer):
        attn = layer.self_attn
        if not layer.linear:
            first, *low_rank = _mla_projection_groups(attn, "self_attn")
            return ((*first, "self_attn.g_proj"), *low_rank, ("self_attn.o_proj",))

        gates = (("f_a_proj", "f_b_proj"), ("g_proj",) if attn.full_gate_projection else ("g_a_proj", "g_b_proj"))
        first = ("q_proj", "k_proj", "v_proj", "b_proj", *(gate[0] for gate in gates))
        dependent = tuple(("self_attn." + gate[1],) for gate in gates if len(gate) == 2)
        return (tuple("self_attn." + name for name in first), *dependent, ("self_attn.o_proj",))

    def expert_phases(self, layer):
        return (
            _CalibrationPhase((("mlp.routed_expert_down_proj",),)),
            *super().expert_phases(layer),
            _CalibrationPhase((("mlp.routed_expert_up_proj",),)),
        )

    def uses_checkpoint_projection(self, ref):
        return isinstance(ref, MxFp4Weight)

    def prepare_media(self, model, ids, media):
        hidden, mask = model.prepare_media_inputs(ids, None, **media)
        if hidden is None:
            return None, None, {}
        return hidden, mask.long().cumsum(-1) - 1, {"media_mask": mask.bool()}

    def prepare_batches(self, data, model, decoder, embedding, encode_media):
        batches = super().prepare_batches(data, model, decoder, embedding, encode_media)
        unpadded = []
        for hidden, positions, extra in zip(*batches, strict=True):
            mask = extra.pop("media_mask", None)
            if mask is None or mask.all():
                unpadded.append((hidden, positions, extra))
                continue
            # Unequal media expansions add batch padding even for unpadded token IDs.
            # Replay those samples separately so padding never contributes to a Gram matrix.
            for row, row_positions, valid in zip(hidden, positions, mask, strict=True):
                row = row[valid].unsqueeze(0)
                unpadded.append((row, row_positions[valid].unsqueeze(0), self.initial_layer_inputs(model, row)))
        hidden, positions, extra = zip(*unpadded, strict=True)
        return list(hidden), list(positions), list(extra)

    def initial_layer_inputs(self, model, hidden):
        return {"blocks": []}

    def replay(self, model, layer, hidden, positions, mask, *, blocks):
        return self.advance(model, layer, hidden, positions, mask, blocks=blocks.copy())

    def advance(self, model, layer, hidden, positions, mask, *, blocks):
        return model.calibration_decoder.run_layer(layer, hidden, blocks, mask, None, None)


KIMI_K3_CALIBRATION = _KimiK3Plan(
    layers="language_model.model.layers",
    shared_path="mlp.shared_experts",
    extra_embeddings=("vision_tower", "mm_projector"),
    prepared_media=True,
)
