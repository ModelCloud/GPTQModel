# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Layerwise GPTQ calibration of standalone decoders on CPU."""

import math
from collections import deque
from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import dataclass, replace
from functools import cache

import torch
from torch import nn

from .model_nodes import inherit_module_node
from .awq_quantize import _awq_affine_qparams, _awq_bound_affine_codes
from .checkpoint import checkpoint_float_dtype
from .gemma_ple_config import GemmaPleConfig
from .gptq import GPTQLinear, _pack_last, quantize_gptq_weight
from .llama import _window_mask
from .qwen3_vl_ops import add_deepstack
from .visual_tokens import OVIS2_PROMPT_SENTINELS


def _inverse_factor(hessian, damp_percent, desc_act):
    """Factor the observed Gram matrix, consuming its diagonal for damping."""
    if not math.isfinite(damp_percent) or damp_percent <= 0:
        raise ValueError("damp_percent must be positive and finite")
    if not torch.isfinite(hessian).all():
        raise ValueError("Non-finite calibration Hessian")
    diag = hessian.diagonal()
    dead = diag == 0
    order = torch.argsort(diag, descending=True, stable=True) if desc_act else torch.arange(len(diag))
    diag[dead] = 1
    diag.add_(diag.mean() * damp_percent)
    if desc_act:
        hessian = hessian[order][:, order]
    lower, info = torch.linalg.cholesky_ex(hessian)
    del hessian, diag
    if info.item():
        raise ValueError("Calibration Hessian is not positive definite; increase damp_percent")
    inverse = torch.cholesky_inverse(lower)
    del lower
    return torch.linalg.cholesky(inverse, upper=True), order, dead


def _quantize_projection(weight, factor, order, dead, group_size, checkpoint_format):
    outputs, inputs = weight.shape
    group = inputs if group_size == -1 else group_size
    if inputs % 8 or outputs % 8 or group < 1 or inputs % group:
        raise ValueError("Calibrated INT4 GPTQ requires aligned projection and group dimensions")
    work = weight[:, order].float()
    work[:, dead[order]] = 0
    # Fit the group grid in checkpoint precision. Every feedback step must
    # reconstruct from the scale that the inference kernel will actually read.
    scales, zeros, repair = _awq_affine_qparams(work.to(weight.dtype).reshape(-1, group), 4)
    scales = scales.reshape(outputs, -1)
    zeros = zeros.reshape(outputs, -1)
    codes = torch.empty(outputs, inputs, dtype=torch.uint8)
    for start in range(0, inputs, 128):
        end = min(inputs, start + 128)
        block = work[:, start:end]
        errors = torch.empty_like(block)
        for i in range(start, end):
            j = i - start
            scale = scales[:, i // group].float()
            zero = zeros[:, i // group].float()
            code = (block[:, j] / scale).round().add_(zero).clamp_(0, 15)
            if repair:
                code = _awq_bound_affine_codes(code.to(weight.dtype), zero, scale, 15).float()
            decoded = (code - zero) * scale
            errors[:, j] = (block[:, j] - decoded) / factor[i, i]
            codes[:, order[i]] = code.to(torch.uint8)
            block[:, j:].addr_(errors[:, j], factor[i, i:end], alpha=-1)
        if end < inputs:
            work[:, end:].addmm_(errors, factor[start:end, end:], alpha=-1)
        if not torch.isfinite(errors).all():
            raise ValueError("Non-finite GPTQ error feedback")
    logical_zeros = zeros.T.int()
    stored_zeros = (logical_zeros - 1) & 15 if checkpoint_format == "gptq" else logical_zeros
    group_map = torch.empty(inputs, dtype=torch.int32)
    group_map[order] = torch.arange(inputs, dtype=torch.int32) // group
    return {
        "qweight": _pack_last(codes).T.contiguous(),
        "qzeros": _pack_last(stored_zeros).contiguous(),
        "scales": scales.T.contiguous(),
        "g_idx": group_map,
    }


def _hidden_batches(data, decoder, embedding, plan, *, media_options=None, encode_media=None):
    batches = []
    positions = []
    media_inputs = []
    for sample in data:
        media, mask = {}, None
        if isinstance(sample, Mapping):
            if media_options is None:
                raise ValueError("Calibration samples for this model must be token-ID sequences or matrices")
            media = dict(sample)
            sample = media.pop("input_ids", None)
            if sample is None:
                raise ValueError("Prepared calibration rows require input_ids")
            mask = media.pop("attention_mask", None)
            unknown = media.keys() - media_options
            if unknown:
                raise ValueError(f"Unsupported calibration processor inputs {sorted(unknown)}")
        ids = torch.as_tensor(sample, device="cpu")
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        if ids.ndim != 2 or not ids.numel() or ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("Calibration samples must be nonempty unpadded token-ID sequences or matrices")
        outside = ids[(ids < 0) | (ids >= embedding.size(0))]
        sentinels = getattr(decoder, "media_sentinels", plan.media_sentinels)
        if outside.numel() and (
            not media or not sentinels or not torch.isin(outside, ids.new_tensor(sentinels)).all()
        ):
            raise ValueError("Calibration token ID is outside model vocabulary")
        if mask is not None:
            mask = torch.as_tensor(mask, device=ids.device)
            if mask.ndim == 1:
                mask = mask.unsqueeze(0)
            if mask.shape != ids.shape or not (mask == 1).all():
                raise ValueError("Prepared calibration rows must be unpadded and attention_mask must match input_ids")
        ids = ids.long()
        hidden, position_ids, layer_inputs = encode_media(ids, media) if media else (None, None, {})
        if position_ids is None:
            position_ids = torch.arange(ids.size(1), device=ids.device)[None]
        batches.append(plan.prepare_embeddings(decoder, ids, hidden, position_ids))
        positions.append(position_ids)
        media_inputs.append(layer_inputs)
    if not batches:
        raise ValueError("At least one calibration sample is required")
    return batches, positions, media_inputs


_GRAM_BUDGET = 128 << 20


class _ProjectionStats:
    def __init__(self):
        self.gram = None
        self.tokens = 0

    def record(self, module, args):
        width = module.in_features
        x = args[0].reshape(-1, width).float()
        if self.gram is None:
            self.gram = torch.zeros((width, width), dtype=torch.float32)
        self.gram.addmm_(x.T, x)
        self.tokens += x.size(0)


def _bounded_groups(layer, groups):
    chunk, used = [], 0
    for group in groups:
        size = 4 * layer.get_submodule(group[0]).in_features**2
        if chunk and used + size > _GRAM_BUDGET:
            yield chunk
            chunk, used = [], 0
        chunk.append(group)
        used += size
    if chunk:
        yield chunk


def _collect_stats(layer, groups, hidden, run):
    stats = deque(_ProjectionStats() for _ in groups)
    hooks = [
        layer.get_submodule(group[0]).register_forward_pre_hook(projection.record)
        for group, projection in zip(groups, stats, strict=True)
    ]
    try:
        for sample, x in enumerate(hidden):
            run(x, sample)
    finally:
        for hook in hooks:
            hook.remove()
    return stats


def _phase_fits(layer, phase, hidden, run, damp_percent, desc_act):
    for chunk in _bounded_groups(layer, phase.groups):
        stats = _collect_stats(layer, chunk, hidden, run)
        for group in chunk:
            captured = stats.popleft()
            if not captured.tokens and not phase.expert:
                raise ValueError("Calibration did not observe a projection input")
            fit = _inverse_factor(captured.gram.div_(captured.tokens), damp_percent, desc_act) if captured.tokens else None
            del captured
            yield group, fit
            del fit


_GROUPS = (
    ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    ("self_attn.o_proj",),
    ("mlp.gate_proj", "mlp.up_proj"),
    ("mlp.down_proj",),
)
_GATED_EXPERT_GROUPS = (("gate_proj", "up_proj"), ("down_proj",))


@dataclass(frozen=True)
class _CalibrationPhase:
    groups: tuple[tuple[str, ...], ...]
    expert: bool = False


@dataclass(frozen=True)
class CalibrationPlan:
    groups: tuple[tuple[str, ...], ...] = _GROUPS
    layers: str = "model.layers"
    extra_embeddings: tuple[str, ...] = ()
    prepared_media: bool = False
    media_sentinels: tuple[int, ...] = ()
    input_embeddings: tuple[str, ...] = ()

    def is_sequential(self, model):
        return True

    def layer_windows(self, decoder):
        return decoder.layer_windows[::getattr(decoder, "layer_repetitions", 1)]

    def layer_positions(self, decoder, position_ids, hidden):
        return decoder.rotary_embeddings(position_ids, hidden.dtype)

    def uses_checkpoint_projection(self, ref):
        return False

    def calibrate(self, replay):
        return replay.sequential(0, len(replay.layers))

    def layer_groups(self, layer):
        return self.groups

    def replay_phases(self, layer):
        return tuple(_CalibrationPhase((group,)) for group in self.layer_groups(layer))

    def layer_inputs(self, layer):
        return ()

    def prepare_media(self, model, ids, media):
        pixels = media.pop("pixel_values", None)
        return model.media_embeddings(ids, pixels, **media), None, {}

    def prepare_embeddings(self, decoder, ids, hidden, positions):
        if hidden is None:
            hidden = decoder.embed(ids)
        return decoder.add_position_embeddings(decoder.prepare_embeddings(hidden), positions)

    def embedding_modules(self, model):
        return self.extra_embeddings

    def prepare_batches(self, data, model, decoder, embedding, encode_media):
        hidden, positions, media_inputs = _hidden_batches(
            data, decoder, embedding, self,
            media_options=model.processor_options if self.prepared_media else None, encode_media=encode_media,
        )
        layer_inputs = [
            self.initial_layer_inputs(model, sample) | media
            for sample, media in zip(hidden, media_inputs, strict=True)
        ]
        return hidden, positions, layer_inputs

    def initial_layer_inputs(self, model, hidden):
        return getattr(model, "initial_layer_inputs", dict)()

    def replay(self, model, layer, hidden, positions, mask, **layer_inputs):
        return layer(hidden, positions, mask, None, **layer_inputs)

    def advance(self, model, layer, hidden, positions, mask, **layer_inputs):
        """Run the final packed pass and advance any sample-local state."""
        return self.replay(model, layer, hidden, positions, mask, **layer_inputs)

    def projection_keys(self, model):
        return {
            f"{self.layers}.{i}.{path}.weight"
            for i, layer in enumerate(model.get_submodule(self.layers))
            for phase in self.replay_phases(layer)
            for group in phase.groups
            for path in group
        }


class _MusicgenPlan(CalibrationPlan):
    def embedding_modules(self, model):
        decoder = model.model.decoder
        books = tuple(f"model.decoder.embed_tokens.{i}" for i in range(1, len(decoder.embed_tokens)))
        return (*books, "model.decoder.embed_positions") if hasattr(decoder, "embed_positions") else books

    def layer_groups(self, layer):
        attention = (_GROUPS[0], ("self_attn.out_proj",))
        cross = (("encoder_attn.q_proj",), ("encoder_attn.k_proj", "encoder_attn.v_proj"), ("encoder_attn.out_proj",))
        return (*attention, *(cross if hasattr(layer, "encoder_attn") else ()), ("fc1",), ("fc2",))

    def prepare_batches(self, data, model, decoder, embedding, encode_media):
        hidden, layer_inputs = [], []
        books = model.codebook_config.codebooks
        vocab = model.codebook_config.vocab
        for sample in data:
            options = dict(sample) if isinstance(sample, Mapping) else {"input_ids": sample}
            tokens = options.pop("input_ids", None)
            source = options.pop("encoder_hidden_states", None)
            if tokens is None or options:
                raise ValueError("MusicGen calibration requires input_ids and accepts unpadded encoder_hidden_states")
            ids = torch.as_tensor(tokens, device="cpu")
            if ids.ndim == 2:
                ids = ids.unsqueeze(0)
            if ids.ndim != 3 or ids.size(1) != books or not ids.numel() or ids.dtype not in (torch.int32, torch.int64):
                raise ValueError("MusicGen calibration expects [batch, codebooks, length] integer decoder inputs")
            if ids.min() < 0 or ids.max() > vocab:
                raise ValueError("MusicGen calibration codebook ID is outside the decoder vocabulary")
            if source is not None:
                source = torch.as_tensor(source, device="cpu", dtype=embedding.dtype)
                shape = (ids.size(0), embedding.size(1))
                if source.ndim != 3 or (source.size(0), source.size(2)) != shape or not source.size(1):
                    raise ValueError("MusicGen calibration conditioning must match the codebook batch and hidden size")
                if not torch.isfinite(source).all():
                    raise ValueError("MusicGen calibration conditioning must be finite")
            activations, _, source, _ = model.prepare_decoder_inputs(ids, None, None, source, None, 0)
            hidden.append(activations)
            layer_inputs.append({"source": source})
        if not hidden:
            raise ValueError("At least one calibration sample is required")
        if not model.melody and not any(row["source"] is not None for row in layer_inputs):
            raise ValueError("MusicGen calibration requires at least one prepared encoder_hidden_states sample")
        return hidden, [None] * len(hidden), layer_inputs

@dataclass(frozen=True)
class _RoutedGatedPlan(CalibrationPlan):
    routed_path: str = "mlp"
    shared_path: str | None = None
    shared_groups: tuple[tuple[str, ...], ...] = _GATED_EXPERT_GROUPS
    expert_path: str = "experts"
    expert_groups: tuple[tuple[str, ...], ...] = _GATED_EXPERT_GROUPS

    def attention_groups(self, layer):
        return self.groups[:2]

    def layer_groups(self, layer):
        return (*self.attention_groups(layer), *self.groups[2:])

    def replay_phases(self, layer):
        routed = layer.get_submodule(self.routed_path)
        if not hasattr(routed, "experts"):
            return super().replay_phases(layer)
        return (
            *(_CalibrationPhase((group,)) for group in self.attention_groups(layer)),
            *self.expert_phases(layer),
        )

    def expert_phases(self, layer):
        expert_path = f"{self.routed_path}.{self.expert_path}" if self.routed_path else self.expert_path
        experts = tuple(f"{expert_path}.{i}" for i in range(len(layer.get_submodule(expert_path))))
        phases = tuple(
            _CalibrationPhase(
                tuple(tuple(f"{expert}.{projection}" for projection in group) for expert in experts),
                expert=True,
            )
            for group in self.expert_groups
        )
        if self.shared_path is not None:
            parent, _, name = self.shared_path.rpartition(".")
            shared = getattr(layer.get_submodule(parent), name, None)
            if shared is not None and any(value.numel() for value in shared.state_dict().values()):
                phases += tuple(
                    _CalibrationPhase((tuple(f"{self.shared_path}.{projection}" for projection in group),))
                    for group in self.shared_groups
                )
        return phases


class _Gemma4Plan(_RoutedGatedPlan):
    def attention_groups(self, layer):
        qkv = ("self_attn.q_proj", "self_attn.k_proj")
        if hasattr(layer.self_attn, "v_proj"):
            qkv += ("self_attn.v_proj",)
        return (qkv, ("self_attn.o_proj",))

    def replay(self, model, layer, hidden, rotations, mask):
        return layer(hidden, rotations[layer.self_attn.kind], mask, None, {}, None)


class _DiffusionGemmaPlan(_Gemma4Plan):
    def layer_inputs(self, layer):
        return (f"model.encoder.language_model.layers.{layer.self_attn.index}",)

    def replay(self, model, layer, hidden, rotations, mask, **layer_inputs):
        encoder = model.get_submodule(self.layer_inputs(layer)[0])
        return layer(hidden, rotations[layer.self_attn.kind], mask, None, encoder.layer_scalar)


class _NemotronDiffusionPlan(CalibrationPlan):
    def prepare_media(self, model, ids, media):
        if model.model.vision_tower.rotary_emb.inv_freq.is_meta:
            model.initialize_runtime_buffers(ids.device)
        return super().prepare_media(model, ids, media)

    def replay(self, model, layer, hidden, rotations, mask):
        if model.default_diffusion:
            mask = model._bidirectional_mask(hidden, hidden.size(1))
        return super().replay(model, layer, hidden, rotations, mask)


class _MiniMax01Plan(_RoutedGatedPlan):
    def attention_groups(self, layer):
        if layer.lightning:
            return (("self_attn.qkv_proj", "self_attn.output_gate"), ("self_attn.out_proj",))
        return super().attention_groups(layer)

    def replay(self, model, layer, hidden, rotations, mask):
        return model.run_layer(layer, hidden, rotations, mask, None, None)


class _MiniMaxM3Plan(_RoutedGatedPlan):
    def attention_groups(self, layer):
        inputs, output = super().attention_groups(layer)
        if hasattr(layer.self_attn, "indexer"):
            inputs += ("self_attn.indexer.q_proj", "self_attn.indexer.k_proj")
        return inputs, output


class _K2HorizonPlan(_RoutedGatedPlan):
    def replay_phases(self, layer):
        attention = layer.self_attn
        input_group = ["self_attn.q_proj", "self_attn.k_proj"]
        if hasattr(attention, "v_proj"):
            input_group.append("self_attn.v_proj")
        if hasattr(attention, "gate_proj"):
            input_group.append("self_attn.gate_proj")
        phases = (_CalibrationPhase((tuple(input_group),)),)
        if hasattr(attention, "v_experts"):
            values = tuple((f"self_attn.v_experts.{i}",) for i in range(len(attention.v_experts)))
            phases += (_CalibrationPhase(values, expert=True),)
        return (*phases, _CalibrationPhase((("self_attn.o_proj",),)), *super().replay_phases(layer)[2:])


class _KolibriPlan(_RoutedGatedPlan):
    def attention_groups(self, layer):
        first, output = super().attention_groups(layer)
        return (first if hasattr(layer.self_attn, "k_proj") else first[:1]), output

    def initial_layer_inputs(self, model, hidden):
        return {"state": model.initial_layer_state(hidden)}

    def replay(self, model, layer, hidden, positions, mask, *, state):
        return model.run_layer(layer, hidden, positions, mask, None, state, commit=False)

    def advance(self, model, layer, hidden, positions, mask, *, state):
        return model.run_layer(layer, hidden, positions, mask, None, state)


class _JetMoePlan(CalibrationPlan):
    def replay_phases(self, layer):
        phases = [_CalibrationPhase((("self_attention.kv_proj",),))]
        for path in ("self_attention.experts", "mlp"):
            pair = layer.get_submodule(path)
            for name in ("input_linear", "output_linear"):
                groups = tuple((f"{path}.{name}.{i}.linear",) for i in range(len(getattr(pair, name))))
                phases.append(_CalibrationPhase(groups, expert=True))
        return tuple(phases)


class _RicursivePlan(CalibrationPlan):
    def initial_layer_inputs(self, model, hidden):
        return {"value_residual": hidden} if model.config["use_valres"] else {}

    def layer_groups(self, layer):
        common = self.groups[0]
        separate_value = hasattr(layer.self_attn, "value_res_lambda")
        if separate_value:
            common = common[:2]
        if hasattr(layer.self_attn, "g_proj"):
            common = (*common, "self_attn.g_proj")
        value_group = (("self_attn.v_proj",),) if separate_value else ()
        return (common, *value_group, *self.groups[1:])


def _mla_projection_groups(attention, path):
    indexer = getattr(attention, "indexer", None)
    packed_index = indexer is not None and indexer.pack_projections
    index_key = (f"{path}.indexer.wk",) if packed_index else ()
    index_query = (f"{path}.indexer.wq_b",) if packed_index else ()
    if hasattr(attention, "q_proj"):
        query_input, query_expansion = f"{path}.q_proj", ()
    else:
        query_input = f"{path}.q_a_proj"
        query_expansion = ((f"{path}.{attention.query_expansion_name}", *index_query),)
    return (query_input, f"{path}.kv_a_proj_with_mqa", *index_key), *query_expansion, (f"{path}.kv_b_proj",)


class _MlaPlan(_RoutedGatedPlan):
    def attention_groups(self, layer):
        if hasattr(layer.self_attn, "k_proj"):
            return super().attention_groups(layer)
        return (*_mla_projection_groups(layer.self_attn, "self_attn"), self.groups[1])


class _RaonPlan(_RoutedGatedPlan):
    def attention_groups(self, layer):
        if layer.is_rda:
            groups = (
                ("q_proj", "k_proj", "v_proj", "g_proj", "b_proj", "rda_w_proj", "f_a_proj"),
                ("f_b_proj",),
            )
        else:
            first = ("q_a_proj", "kv_a_proj_with_mqa")
            groups = ((*first, "g_proj") if layer.self_attn.use_output_gate else first, ("q_b_proj",), ("kv_b_proj",))
        return tuple(tuple(f"self_attn.{name}" for name in group) for group in (*groups, ("o_proj",)))

    def replay_phases(self, layer):
        if layer.is_moe:
            return super().replay_phases(layer)
        return CalibrationPlan.replay_phases(self, layer)

    def replay(self, model, layer, hidden, positions, mask):
        return model.run_layer(layer, hidden, model.default_effort_alpha, mask, None, None)


class _Dots3NotePlan(_MlaPlan):
    def attention_groups(self, layer):
        first, *following = super().attention_groups(layer)
        return ((*first, "self_attn.g_proj"), *following)

    def replay(self, model, layer, hidden, rotations, mask):
        return super().replay(model, layer, hidden, rotations[layer.self_attn.kind], mask)


class _LongcatPlan(_RoutedGatedPlan):
    def replay_phases(self, layer):
        phases = []
        for i, attention in enumerate(layer.self_attn):
            prefix, dense = f"self_attn.{i}", f"mlps.{i}"
            groups = (
                *_mla_projection_groups(attention, prefix), (f"{prefix}.o_proj",),
                (f"{dense}.gate_proj", f"{dense}.up_proj"), (f"{dense}.down_proj",),
            )
            phases.extend(_CalibrationPhase((group,)) for group in groups)
        return (*phases, *self.expert_phases(layer))


class _MellumPlan(_RoutedGatedPlan):
    def replay(self, model, layer, hidden, rotations, mask):
        return super().replay(model, layer, hidden, model.rotary_for_layer(layer, rotations), mask)


class _OlmoHybridPlan(CalibrationPlan):
    def layer_groups(self, layer):
        if hasattr(layer, "linear_attn"):
            return (
                ("linear_attn.q_proj", "linear_attn.k_proj", "linear_attn.v_proj", "linear_attn.g_proj"),
                ("linear_attn.o_proj",),
                *self.groups[2:],
            )
        return self.groups


class _DeciPlan(CalibrationPlan):
    def layer_groups(self, layer):
        groups = []
        for name, replacement, full in (
            ("self_attn", "linear_attn", _GROUPS[:2]),
            ("mlp", "linear_mlp", _GROUPS[2:]),
        ):
            module = getattr(layer, name, None)
            if module is not None:
                groups.extend(((f"{name}.{replacement}",),) if hasattr(module, replacement) else full)
        return groups


class _HybridPlan(CalibrationPlan):
    def replay(self, model, layer, hidden, positions, mask):
        return layer(hidden, positions, mask, None, None)


class _HybridRoutedPlan(_RoutedGatedPlan, _HybridPlan):
    pass


class _InklingPlan(_RoutedGatedPlan):
    def replay(self, model, layer, hidden, positions, mask):
        return layer(hidden, positions, mask, None)


class _GatedDeltaPlan(_HybridRoutedPlan):
    def attention_groups(self, layer):
        if hasattr(layer, "linear_attn"):
            inputs = ("in_proj_qkvz",) if layer.linear_attn.combined_projections else ("in_proj_qkv", "in_proj_z")
            return (tuple(f"linear_attn.{name}" for name in inputs), ("linear_attn.out_proj",))
        return super().attention_groups(layer)


class _QwenHybridPlan(_GatedDeltaPlan):
    def replay(self, model, layer, hidden, positions, mask):
        decoder = getattr(model, "calibration_decoder", model)
        if not getattr(decoder, "causal_full_attention", True):
            mask = decoder.full_attention_mask(hidden.size(1), 0, hidden.device)
        return super().replay(model, layer, hidden, positions, mask)

    def prepare_embeddings(self, decoder, ids, hidden, positions):
        return decoder.get_input_embeddings()(ids) if hidden is None else hidden


class _QwenVLMediaPlan(CalibrationPlan):
    def prepare_media(self, model, ids, media):
        hidden, positions = model.calibration_media(ids, **media)
        return hidden, positions, {}


class _Qwen35MediaPlan(_QwenHybridPlan, _QwenVLMediaPlan):
    pass


class _MiniCPMOPlan(CalibrationPlan):
    def embedding_modules(self, model):
        return tuple(name for name in self.extra_embeddings if getattr(model, name, None) is not None)


class _QwenOmniPlan(_RoutedGatedPlan):
    def prepare_media(self, model, ids, media):
        hidden, positions, _, layer_inputs = model._prepare_media(ids, None, **media)
        return hidden, positions, layer_inputs

    def replay(self, model, layer, hidden, positions, mask, **layer_inputs):
        return super().replay(model, layer, hidden, positions, mask)

    def advance(self, model, layer, hidden, positions, mask, *, visual_pos_masks=None, deepstack_visual_embeds=()):
        hidden = self.replay(model, layer, hidden, positions, mask)
        return add_deepstack(hidden, layer.self_attn.index, visual_pos_masks, deepstack_visual_embeds)


class _AgnesPlan(_Qwen35MediaPlan):
    def layer_groups(self, layer):
        if layer.linear:
            attention = (("delta_attn.in_proj_qkv", "delta_attn.in_proj_z"), ("delta_attn.out_proj",))
        else:
            attention = tuple(tuple(name.replace("self_attn", "global_attn") for name in group) for group in _GROUPS[:2])
        mlp_inputs, output = _GROUPS[2:]
        if layer.mlp.parallel_ffn is None:
            return [*attention, mlp_inputs, output]
        inputs = (*mlp_inputs, "mlp.parallel_ffn.gate_proj", "mlp.parallel_ffn.up_proj")
        return [*attention, inputs, output, ("mlp.parallel_ffn.down_proj",)]


class _LfmPlan(_HybridPlan):
    def layer_groups(self, layer):
        if hasattr(layer, "conv"):
            operator = (("conv.in_proj",), ("conv.out_proj",))
        else:
            operator = (_GROUPS[0], (f"self_attn.{layer.self_attn.output_projection_name}",))
        return (*operator, ("feed_forward.w1", "feed_forward.w3"), ("feed_forward.w2",))


class _ReformerPlan(CalibrationPlan):
    def layer_groups(self, layer):
        attention = layer.attention.self_attention
        projections = ("query_key", "value") if attention.kind == "lsh" else ("query", "key", "value")
        return (
            tuple("attention.self_attention." + path for path in projections),
            ("attention.output.dense",),
            ("feed_forward.dense.dense",),
            ("feed_forward.output.dense",),
        )

    def replay(self, model, layer, hidden, positions, mask):
        length = hidden.size(1)
        padded = length + model.reformer.padding_length(length)
        active = torch.arange(padded, device=hidden.device) < length
        seed = model.config["lsh_hash"].seed
        return layer(hidden, active.expand(hidden.size(0), -1), hash_seed=0 if seed is None else seed)


class _GriffinPlan(_HybridPlan):
    def layer_groups(self, layer):
        if layer.recurrent:
            operators = (("temporal_block.linear_x", "temporal_block.linear_y"), ("temporal_block.linear_out",))
        else:
            operators = (("temporal_block.q_proj", "temporal_block.k_proj", "temporal_block.v_proj"), ("temporal_block.o_proj",))
        return (*operators, ("mlp_block.gate_proj", "mlp_block.up_proj"), ("mlp_block.down_proj",))


class _DecisionTrajectoryPlan(CalibrationPlan):
    def prepare_batches(self, data, model, decoder, embedding, encode_media):
        batches = []
        fields = ("states", "actions", "returns_to_go", "timesteps")
        for sample in data:
            if not isinstance(sample, Mapping) or not set(fields).issubset(sample):
                raise ValueError("Decision Transformer calibration requires prepared trajectory tensors")
            values = [torch.as_tensor(sample[name], device="cpu") for name in fields]
            mask = sample.get("attention_mask")
            mask = torch.as_tensor(mask, device="cpu") if mask is not None else None
            if values[-1].ndim == 1:
                values = [value.unsqueeze(0) for value in values]
                mask = mask.unsqueeze(0) if mask is not None else None
            hidden, mask = model.trajectory_embeddings(*values, mask)
            hidden = (hidden,) if mask is None else tuple(
                row[keep.bool()].unsqueeze(0) for row, keep in zip(hidden, mask, strict=True) if keep.any()
            )
            for row in hidden:
                row = decoder.add_position_embeddings(row, torch.zeros((1, row.size(1)), dtype=torch.long))
                batches.append(row)
        if not batches:
            raise ValueError("Decision Transformer calibration requires at least one unmasked timestep")
        return batches, [None] * len(batches), [{} for _ in batches]


class _PanguPlan(CalibrationPlan):
    def layer_groups(self, layer):
        if layer.top_query:
            q, k, v = self.groups[0]
            return ((q,), (k, v), *self.groups[1:])
        return self.groups

    def layer_inputs(self, layer):
        return ("transformer.wqe", "transformer.ln_f") if layer.top_query else ()

    def replay(self, model, layer, hidden, positions, mask):
        return model.run_block(layer, hidden, positions, mask, None)


_GATED = CalibrationPlan()
_ROUTED_GATED = _RoutedGatedPlan()
_GRANITE_ROUTED = _RoutedGatedPlan(
    routed_path="block_sparse_moe", shared_path="shared_mlp",
    shared_groups=(("input_linear",), ("output_linear",)),
)
_TWO_PROJECTION = CalibrationPlan((*_GROUPS[:2], ("mlp.up_proj",), _GROUPS[3]))
_FUSED_ATTENTION = (("self_attention.query_key_value",), ("self_attention.dense",))
_FUSED_MLP = (("mlp.dense_h_to_4h",), ("mlp.dense_4h_to_h",))
_NEOX = CalibrationPlan((("attention.query_key_value",), ("attention.dense",), *_FUSED_MLP), "gpt_neox.layers")
_NESTED_ATTENTION = (
    ("attn.attention.q_proj", "attn.attention.k_proj", "attn.attention.v_proj"),
    ("attn.attention.out_proj",),
)
_GPTJ_MLP = (("mlp.fc_in",), ("mlp.fc_out",))
_GPT2 = CalibrationPlan(
    (("attn.c_attn",), ("attn.c_proj",), ("mlp.c_fc",), ("mlp.c_proj",)),
    "transformer.h", ("transformer.wpe",),
)
_FALCON = CalibrationPlan((*_FUSED_ATTENTION, *_FUSED_MLP), "transformer.h")
_CALIBRATION_PLANS = dict.fromkeys((
    "diffllama", "doge", "dream", "emu3", "emu3_text_model", "glm", "glm4",
    "cohere", "cohere2", "cohere_compass_text", "cwm", "gemma", "gemma2", "gemma3_text", "granite", "granite_swa", "helium",
    "ernie4_5", "exaone4", "exaone4_5_text", "minicpm",
    "hunyuan_v1_dense", "hyperclovax", "instella", "internlm", "internlm3", "iquestcoder",
    "marin", "mimo", "ministral", "ministral3", "mistral", "mobilellm", "olmo",
    "olmo2", "olmo3", "qwen2", "qwen3", "seed_oss", "smollm3", "stablelm", "stablelm_epoch", "vaultgemma", "xverse", "yi",
    "brumby",
), _GATED)
_CALIBRATION_PLANS["llama"] = replace(_GATED, groups=(("self_attn.q", "self_attn.k", "self_attn.v"), *_GROUPS[1:]))
_CALIBRATION_PLANS.update(dict.fromkeys(("qwen2_vl_text", "qwen2_5_vl_text"), CalibrationPlan(layers="layers")))
_CALIBRATION_PLANS["molmo3"] = replace(_GATED, layers="model.language_model.layers")
_CALIBRATION_PLANS["mage_vl"] = replace(
    _GATED, layers="model.language_model.layers", extra_embeddings=("model.visual",), prepared_media=True,
)
_CALIBRATION_PLANS["muse_glimmer"] = CalibrationPlan(
    ((*_GROUPS[0], "self_attn.gate_proj"), *_GROUPS[1:]), layers="model.language_model.layers",
    extra_embeddings=("model.vision_tower", "model.vision_adapter", "model.vision_projection"), prepared_media=True,
)
_CALIBRATION_PLANS.update(dict.fromkeys(("deci", "nemotron-nas"), _DeciPlan()))
_CALIBRATION_PLANS.update(dict.fromkeys(("lfm2", "lfm3"), _LfmPlan()))
_CALIBRATION_PLANS.update(dict.fromkeys(("apertus", "apertus1p5_text", "arcee", "jais2", "nemotron"), _TWO_PROJECTION))
_CALIBRATION_PLANS["apertus1p5"] = replace(
    _TWO_PROJECTION, layers="model.language_model.layers",
    extra_embeddings=("model.vision_tokenizer", "model.audio_tokenizer"), prepared_media=True,
)
_CALIBRATION_PLANS.update(dict.fromkeys(("mimo_v2_flash", "mixtral", "olmoe", "phimoe", "qwen3_moe"), _ROUTED_GATED))
_CALIBRATION_PLANS.update(dict.fromkeys(("dbrx", "dbrx_converted"), _RoutedGatedPlan(
    (
        ("norm_attn_norm.attn.q_proj", "norm_attn_norm.attn.k_proj", "norm_attn_norm.attn.v_proj"),
        ("norm_attn_norm.attn.out_proj",),
    ),
    layers="transformer.blocks", routed_path="ffn", expert_path="experts.mlp", expert_groups=(("w1", "v1"), ("w2",)),
)))
_CALIBRATION_PLANS["interns1"] = replace(
    _ROUTED_GATED, layers="model.language_model.layers",
    extra_embeddings=("model.vision_tower", "model.multi_modal_projector"), prepared_media=True,
)
_CALIBRATION_PLANS["qwen3_omni_moe"] = _QwenOmniPlan(
    layers="model.language_model.layers", extra_embeddings=("model.visual", "model.audio_tower"), prepared_media=True,
)
_CALIBRATION_PLANS["minimax"] = _MiniMax01Plan(shared_path="shared_mlp")
_CALIBRATION_PLANS["minimax_m3_vl"] = _MiniMaxM3Plan(
    layers="model.language_model.layers", shared_path="mlp.shared_experts", prepared_media=True,
    extra_embeddings=("model.vision_tower", "model.multi_modal_projector", "model.patch_merge_mlp"),
)
_CALIBRATION_PLANS["diffusion_gemma"] = _DiffusionGemmaPlan(
    layers="model.decoder.layers", routed_path="", shared_path="mlp",
)
_CALIBRATION_PLANS["nemotron_labs_diffusion"] = _NemotronDiffusionPlan()
_CALIBRATION_PLANS["nemotron_labs_diffusion_vlm"] = _NemotronDiffusionPlan(
    extra_embeddings=("model.vision_tower", "model.multi_modal_projector"), prepared_media=True,
)
_CALIBRATION_PLANS["llada2_moe"] = _RoutedGatedPlan(
    (("attention.query_key_value",), ("attention.dense",), *_GROUPS[2:]), shared_path="mlp.shared_experts",
)
_CALIBRATION_PLANS["moshi"] = CalibrationPlan(
    (
        ("self_attn.q_proj.linear", "self_attn.k_proj.linear", "self_attn.v_proj.linear"),
        ("self_attn.o_proj.linear",), ("mlp.fc1",), ("mlp.fc2",),
    ),
    prepared_media=True,
)
_CALIBRATION_PLANS.update(dict.fromkeys(
    ("musicgen_decoder", "musicgen_melody_decoder"), _MusicgenPlan(layers="model.decoder.layers"),
))
_CALIBRATION_PLANS["mimo_v2"] = _RoutedGatedPlan((("self_attn.qkv_proj",), *_GROUPS[1:]))
_CALIBRATION_PLANS["raon1_mini"] = _RaonPlan(routed_path="moe", shared_path="moe.shared_experts")
_CALIBRATION_PLANS["spark2_5"] = CalibrationPlan((("self_attn.qkv",), ("self_attn.out_proj",), *_GROUPS[2:]))
_CALIBRATION_PLANS.update(dict.fromkeys(("flint", "qwen2_moe"), _RoutedGatedPlan(shared_path="mlp.shared_expert")))
_QWEN_HYBRID = _QwenHybridPlan(shared_path="mlp.shared_expert")
_CALIBRATION_PLANS.update(dict.fromkeys(("qwen3_next", "qwen3_5_text", "qwen3_5_moe_text"), _QWEN_HYBRID))
_CALIBRATION_PLANS.update({
    model_type: replace(
        plan, layers="llm.model.layers", prepared_media=True, media_sentinels=OVIS2_PROMPT_SENTINELS,
        extra_embeddings=("visual_tokenizer.vit.vision_model.embeddings",
                          "visual_tokenizer.vit.vision_model.encoder", "visual_tokenizer.head", "vte"),
    )
    for model_type, plan in (("ovis2_5", _GATED), ("ovis2_6_moe", _ROUTED_GATED), ("ovis2_6_next", _QWEN_HYBRID))
})
_CALIBRATION_PLANS.update(dict.fromkeys(("qwen2_vl", "qwen2_5_vl"), _QwenVLMediaPlan(
    layers="model.language_model.layers", extra_embeddings=("model.visual",), prepared_media=True,
)))
_CALIBRATION_PLANS.update(dict.fromkeys(("qwen3_5", "qwen3_5_moe", "intern_s2_preview"), _Qwen35MediaPlan(
    shared_path="mlp.shared_expert", layers="model.language_model.layers",
    extra_embeddings=("model.visual",), prepared_media=True,
)))
_CALIBRATION_PLANS["zdtaichu5_0"] = _Qwen35MediaPlan(
    layers="model.language_model.layers", extra_embeddings=("vision_model", "mlp1"), prepared_media=True,
)
_CALIBRATION_PLANS["agnes"] = _AgnesPlan(
    layers="model.language_model.layers", extra_embeddings=("model.visual",), prepared_media=True,
)
_CALIBRATION_PLANS["minicpmv4_6"] = replace(
    _QWEN_HYBRID, layers="model.language_model.layers",
    extra_embeddings=("model.vision_tower", "model.merger"), prepared_media=True,
)
_CALIBRATION_PLANS["inkling_text"] = _InklingPlan(
    ((*_GROUPS[0], "self_attn.r_proj"), *_GROUPS[1:]), extra_embeddings=("model.embed_tokens.embed_norm",),
)
_CALIBRATION_PLANS["inkling_mm_model"] = replace(
    _CALIBRATION_PLANS["inkling_text"], layers="model.language_model.layers",
    extra_embeddings=("model.language_model.embed_tokens.embed_norm",),
)
_CALIBRATION_PLANS["llava_onevision1_5"] = replace(
    _CALIBRATION_PLANS["qwen3"], layers="model.language_model.layers", extra_embeddings=("model.visual",),
    prepared_media=True,
)
_CALIBRATION_PLANS["minicpmv"] = replace(
    _GATED, layers="llm.model.layers", extra_embeddings=("vpm", "resampler"), prepared_media=True,
)
_CALIBRATION_PLANS["minicpmo"] = _MiniCPMOPlan(
    layers="llm.model.layers", extra_embeddings=("vpm", "resampler", "apm", "audio_projection_layer"),
    prepared_media=True,
)
_CALIBRATION_PLANS.update(dict.fromkeys(("granitemoe", "granitemoeshared", "granitemoe_swa"), _GRANITE_ROUTED))
_CALIBRATION_PLANS["longcat_flash"] = _LongcatPlan()
_CALIBRATION_PLANS["dots3_note"] = _Dots3NotePlan(layers="model.language_model.layers", shared_path="mlp.shared_experts")
_CALIBRATION_PLANS["dots3_note_text"] = _Dots3NotePlan(shared_path="mlp.shared_experts")
_CALIBRATION_PLANS["kimi_k25"] = _MlaPlan(
    layers="model.language_model.layers", shared_path="mlp.shared_experts", prepared_media=True,
    extra_embeddings=("model.vision_tower", "model.mm_projector"),
)
_CALIBRATION_PLANS["deepseek_vl_v2"] = _MlaPlan(
    layers="language.model.layers", shared_path="mlp.shared_experts",
    extra_embeddings=("vision", "projector", "image_newline", "view_seperator"), prepared_media=True,
)
_CALIBRATION_PLANS["reformer"] = _ReformerPlan(
    layers="reformer.encoder.layers", extra_embeddings=("reformer.embeddings.position_embeddings",),
)
_CALIBRATION_PLANS.update(dict.fromkeys(
    ("kolibri1", "kolibri1_1"), _KolibriPlan(shared_path="mlp.shared_experts"),
))
_CALIBRATION_PLANS.update(dict.fromkeys(
    ("cohere2_moe", "dots1", "glm4_moe", "hy_v3", "klear", "param2moe", "sarvam_moe", "solar_open"),
    _RoutedGatedPlan(shared_path="mlp.shared_experts"),
))
_CALIBRATION_PLANS.update(dict.fromkeys(
    ("axk2", "deepseek_v2", "deepseek_v3", "glm_moe_dsa", "kimi_k2", "minicpm3", "sarvam_mla", "xing4_0", "youtu"),
    _MlaPlan(shared_path="mlp.shared_experts"),
))
_CALIBRATION_PLANS.update(dict.fromkeys(("falcon", "refinedweb", "refinedwebmodel"), _FALCON))
_CALIBRATION_PLANS.update(dict.fromkeys(("gpt2", "gpt-sw3", "gpt_bigcode"), _GPT2))
_CALIBRATION_PLANS["decision_transformer"] = _DecisionTrajectoryPlan(
    _GPT2.groups, "encoder.h",
    ("encoder.wpe", "embed_return", "embed_state", "embed_action", "embed_ln"),
)
_CALIBRATION_PLANS.update({
    "k2_horizon": _K2HorizonPlan(shared_path="mlp.shared_experts"),
    "baichuan": CalibrationPlan((("self_attn.W_pack",), *_GROUPS[1:])),
    "bloom": CalibrationPlan(
        _FALCON.groups, _FALCON.layers, ("transformer.word_embeddings_layernorm",),
    ),
    "codegen": CalibrationPlan(
        (("attn.qkv_proj",), ("attn.out_proj",), *_GPTJ_MLP),
        "transformer.h",
    ),
    "ctrl": CalibrationPlan((
        ("multi_head_attention.Wq", "multi_head_attention.Wk", "multi_head_attention.Wv"),
        ("multi_head_attention.dense",), ("ffn.0",), ("ffn.2",),
    ), "transformer.h"),
    "exaone": CalibrationPlan(
        (*_NESTED_ATTENTION, ("mlp.c_fc_0", "mlp.c_fc_1"), ("mlp.c_proj",)),
        "transformer.h",
    ),
    "gpt_neo": CalibrationPlan((*_NESTED_ATTENTION, *_GPT2.groups[2:]), _GPT2.layers, _GPT2.extra_embeddings),
    "gpt_pangu": _PanguPlan(
        (("attn.q_proj", "attn.k_proj", "attn.v_proj"), *_GPT2.groups[1:]), _GPT2.layers, _GPT2.extra_embeddings,
    ),
    "gpt_neox": _NEOX,
    "gpt_neox_japanese": CalibrationPlan(_NEOX.groups, "gpt_neox_japanese.layers"),
    "gptj": CalibrationPlan(
        (("attn.q_proj", "attn.k_proj", "attn.v_proj"), ("attn.out_proj",), *_GPTJ_MLP),
        "transformer.h",
    ),
    "minicpm5_moe": _RoutedGatedPlan(
        (("self_attn.q_gate_proj", "self_attn.k_proj", "self_attn.v_proj"), *_GROUPS[1:]),
        shared_path="mlp.shared_experts",
    ),
    "mpt": CalibrationPlan((("attn.Wqkv",), ("attn.out_proj",), ("ffn.up_proj",), ("ffn.down_proj",)), "transformer.blocks"),
    "mellum": _MellumPlan(),
    "lara_mini": _GatedDeltaPlan(shared_path="mlp.shared_expert"),
    "olmo_hybrid": _OlmoHybridPlan(),
    "nanochat": CalibrationPlan((*_GROUPS[:2], ("mlp.fc1",), ("mlp.fc2",))),
    "modernbert-decoder": CalibrationPlan(
        (("attn.q_proj", "attn.k_proj", "attn.v_proj"), ("attn.Wo",), ("mlp.Wi",), ("mlp.Wo",)),
        extra_embeddings=("model.embeddings.norm",),
    ),
    "openai-gpt": CalibrationPlan(_GPT2.groups, _GPT2.layers, ("transformer.positions_embed",)),
    "opt": CalibrationPlan(
        (_GROUPS[0], ("self_attn.out_proj",), ("fc1",), ("fc2",)),
        "model.decoder.layers", ("model.decoder.project_in", "model.decoder.embed_positions"),
    ),
    "persimmon": CalibrationPlan((("self_attn.query_key_value",), ("self_attn.dense",), *_FUSED_MLP)),
    "phi": CalibrationPlan(((*_GROUPS[0], "mlp.fc1"), ("self_attn.dense",), ("mlp.fc2",))),
    "internlm2": CalibrationPlan((("attention.wqkv",), ("attention.wo",), ("feed_forward.w1", "feed_forward.w3"), ("feed_forward.w2",))),
    "jetmoe": _JetMoePlan(),
    "phi3": CalibrationPlan((("self_attn.qkv",), *_GROUPS[1:])),
    "recurrent_gemma": _GriffinPlan(),
    "ricursive": _RicursivePlan(),
    "starcoder2": CalibrationPlan((*_GROUPS[:2], ("mlp.c_fc",), ("mlp.c_proj",))),
    "telechat": CalibrationPlan(
        (("self_attention.query", "self_attention.key_value"), ("self_attention.dense",), *_GROUPS[2:]),
        "transformer.h", ("transformer.word_embeddings_layernorm",),
    ),
})


_CALIBRATION_PLANS["qwen_drive"] = _CALIBRATION_PLANS["qwen3_5"]


def calibration_plan(model_type, *, config=None):
    if not isinstance(model_type, str):
        return None
    family = model_type.lower()
    if family in ("inkling2", "inkling2_loop", "inkling2_text", "inkling2_loop_text"):
        from .inkling2_calibration import inkling2_calibration_plan

        return inkling2_calibration_plan(family)
    if family in ("gemma4", "gemma4_text"):
        config = config or {}
        text = config.get("text_config") if family == "gemma4" else config
        if config and (
            not isinstance(text, dict) or not text.get("enable_moe_block")
            or text.get("kv_shared_layers") or GemmaPleConfig.from_config(text, "ple").embed_dim
        ):
            return None
        layers = "model.language_model.layers" if family == "gemma4" else "model.layers"
        return _Gemma4Plan(layers=layers, routed_path="", shared_path="mlp")
    if family == "jev":
        text = (config or {}).get("text_config")
        backbone = text.get("model_type") if isinstance(text, dict) else None
        if backbone == "gemma4":
            plan = calibration_plan("gemma4", config=text)
            return replace(plan, layers=f"backbone.{plan.layers}") if plan is not None else None
        if backbone == "qwen3_5":
            return replace(
                _CALIBRATION_PLANS["qwen3_5"], layers="backbone.model.language_model.layers",
                extra_embeddings=("backbone.model.visual",),
            )
        return replace(_QWEN_HYBRID, layers="backbone.model.layers")
    if family == "kimi_k3":
        from .kimi_k3_calibration import KIMI_K3_CALIBRATION

        return KIMI_K3_CALIBRATION
    if family == "sensenova_loop":
        from .sensenova_loop_calibration import SENSENOVA_LOOP_PLAN

        return SENSENOVA_LOOP_PLAN
    return _CALIBRATION_PLANS.get(family)


def _read_parameter(slot, key, index, dtype, keep_in_fp32):
    tensor = index.refs[key].load()
    if tensor.is_floating_point():
        tensor = tensor.to(checkpoint_float_dtype(key, dtype, keep_in_fp32))
    if not torch.isfinite(tensor).all():
        raise ValueError(f"Non-finite dense checkpoint tensor: {key}")
    return nn.Parameter(tensor, requires_grad=False) if isinstance(slot, nn.Parameter) else tensor


def _load_parameters(module, prefix, index, dtype, keep_in_fp32):
    for name, slot in module.state_dict(keep_vars=True).items():
        key = f"{prefix}.{name}"
        path, _, leaf = name.rpartition(".")
        target = module.get_submodule(path)
        setattr(target, leaf, _read_parameter(slot, key, index, dtype, keep_in_fp32))


@torch.no_grad()
def calibrated_decoder_tensors(
    model, index, calibration_data, plan, *, group_size, checkpoint_format, damp_percent, desc_act,
):
    """Yield packed decoder weights after sequential GPTQ calibration on unpadded rows."""
    decoder = getattr(model, "calibration_decoder", model)
    embedding_key = getattr(model, "calibration_embedding_key", None) or getattr(
        model, "tied_embedding_key", "model.embed_tokens.weight",
    )
    embed = index.refs.get(embedding_key) or index.refs[getattr(model, "tied_head_key", "lm_head.weight")]
    embedding = embed.load()
    replay_dtype = embedding.dtype
    keep_in_fp32 = frozenset(getattr(model, "keep_in_fp32", ()))
    embedding_module = model.get_submodule(embedding_key.removesuffix(".weight"))
    with ExitStack() as restore:
        restore.callback(setattr, embedding_module, "weight", embedding_module.weight)
        embedding_module.weight = nn.Parameter(embedding, requires_grad=False)

        additional_embeddings = tuple(plan.embedding_modules(model))

        @cache
        def load_embeddings(names):
            for key in names:
                prefix, _, name = key.rpartition(".")
                owner = model.get_submodule(prefix)
                slot = getattr(owner, name)
                if isinstance(slot, nn.Module):
                    restore.callback(slot.to_empty, device="meta")
                    _load_parameters(slot, key, index, replay_dtype, keep_in_fp32)
                else:
                    restore.callback(setattr, owner, name, slot)
                    setattr(owner, name, _read_parameter(slot, key, index, replay_dtype, keep_in_fp32))

        def encode_media(ids, media):
            load_embeddings(additional_embeddings)
            media = {name: value.detach().cpu() if torch.is_tensor(value) else value for name, value in media.items()}
            return plan.prepare_media(model, ids, media)

        load_embeddings(plan.input_embeddings)
        if not plan.prepared_media:
            load_embeddings(additional_embeddings)
        hidden, positions, replay_inputs = plan.prepare_batches(calibration_data, model, decoder, embedding, encode_media)
    del embedding
    replay = _LayerwiseCalibration(
        model, decoder, index, plan, hidden, positions, replay_inputs, replay_dtype, keep_in_fp32,
        group_size, checkpoint_format, damp_percent, desc_act,
    )
    yield from plan.calibrate(replay)


class _CheckpointLinear(nn.Module):
    """Load a source projection only for its current replay operation."""

    def __init__(self, projection, ref):
        super().__init__()
        self.in_features = projection.in_features
        self.out_features = projection.out_features
        self.ref = ref
        self.bias = nn.Parameter(torch.empty(self.out_features, device="meta")) if projection.bias is not None else None

    def read_weight(self, dtype=None):
        weight = self.ref.load().to(dtype=dtype)
        if not torch.isfinite(weight).all():
            raise ValueError(f"Non-finite dense checkpoint tensor: {self.ref.name}")
        return weight

    def forward(self, activations):
        return torch.nn.functional.linear(activations, self.read_weight(activations.dtype), self.bias)


class _LayerwiseCalibration:
    def __init__(
        self, model, decoder, index, plan, hidden, positions, inputs, dtype, keep_in_fp32,
        group_size, checkpoint_format, damp_percent, desc_act,
    ):
        self.model, self.decoder = model, decoder
        self.index, self.plan = index, plan
        self.hidden, self.positions, self.inputs = hidden, positions, inputs
        self.dtype, self.keep_in_fp32 = dtype, keep_in_fp32
        self.group_size, self.checkpoint_format = group_size, checkpoint_format
        self.damp_percent, self.desc_act = damp_percent, desc_act
        self.layers = model.get_submodule(plan.layers)
        self.windows = plan.layer_windows(decoder)
        if len(self.layers) != len(self.windows):
            raise ValueError("Calibration windows must match the physical decoder layers")

    def load(self, module, prefix):
        _load_parameters(module, prefix, self.index, self.dtype, self.keep_in_fp32)

    def prepare_layer(self, index, *, lazy=False):
        layer = self.layers[index]
        prefix = f"{self.plan.layers}.{index}"
        phases = self.plan.replay_phases(layer)
        for phase in phases:
            for group in phase.groups:
                for path in group:
                    projection = layer.get_submodule(path)
                    ref = self.index.refs[f"{prefix}.{path}.weight"]
                    if lazy or self.plan.uses_checkpoint_projection(ref):
                        source = _CheckpointLinear(projection, ref)
                    else:
                        source = nn.Linear(
                            projection.in_features, projection.out_features,
                            bias=projection.bias is not None, device="meta",
                        )
                    layer.set_submodule(path, inherit_module_node(projection, source))
        self.load(layer, prefix)
        return phases

    def fit(self, index, phases, hidden, run):
        layer = self.layers[index]
        prefix = f"{self.plan.layers}.{index}"
        for phase in phases:
            for group, fit in _phase_fits(layer, phase, hidden, run, self.damp_percent, self.desc_act):
                for path in group:
                    dense = layer.get_submodule(path)
                    ref = self.index.refs[f"{prefix}.{path}.weight"]
                    # Replay in the embedding dtype and store scales in the source weight dtype.
                    if isinstance(dense, _CheckpointLinear):
                        source_weight = dense.read_weight()
                    else:
                        source_weight = dense.weight if ref.dtype == self.dtype else ref.load()
                    if fit is None:
                        # An expert with no routed rows has no Hessian.
                        values = quantize_gptq_weight(
                            source_weight, group_size=self.group_size, checkpoint_format=self.checkpoint_format,
                        )
                    else:
                        values = _quantize_projection(source_weight, *fit, self.group_size, self.checkpoint_format)
                    del source_weight
                    with torch.device("meta"):
                        packed = GPTQLinear(
                            dense.in_features, dense.out_features, self.group_size, dense.bias is not None,
                            checkpoint_format=self.checkpoint_format,
                        )
                    for name, value in values.items():
                        yield f"{prefix}.{path}.{name}", value
                        if name == "scales":
                            packed.set_scales(value)
                        else:
                            setattr(packed, name, value)
                    packed.bias = dense.bias
                    layer.set_submodule(path, inherit_module_node(dense, packed))
                    del values, packed, dense
                del fit

    def step(self, index, hidden, sample, *, advance=False):
        layer, window = self.layers[index], self.windows[index]
        position_ids = self.positions[sample]
        positions = self.plan.layer_positions(self.decoder, position_ids, hidden) if position_ids is not None else None
        mask = None if window is None else _window_mask(
            None, None, 0, hidden.size(1), window, hidden, index,
        )
        replay = self.plan.advance if advance else self.plan.replay
        return replay(self.model, layer, hidden, positions, mask, **self.inputs[sample])

    def sequential(self, start, stop):
        for index in range(start, stop):
            layer = self.layers[index]
            phases = self.prepare_layer(index)
            extra = tuple((path, self.model.get_submodule(path)) for path in self.plan.layer_inputs(layer))
            for path, module in extra:
                self.load(module, path)

            def run(hidden, sample, *, advance=False):
                return self.step(index, hidden, sample, advance=advance)

            yield from self.fit(index, phases, self.hidden, run)
            for sample, hidden in enumerate(self.hidden):
                self.hidden[sample] = run(hidden, sample, advance=True)
            self.layers[index] = nn.Identity()
            for _, module in extra:
                module.to_empty(device="meta")

    def repeated(self, start, stop, traverse, replay_layer):
        """Capture each visit on the dense core, pack physical layers once, then replay the packed core."""
        phases = {index: self.prepare_layer(index, lazy=True) for index in range(start, stop)}
        records = {index: [] for index in phases}

        def capture(index, hidden, *context):
            records[index].append((hidden, context))

        traverse(capture)
        for index, layer_phases in phases.items():
            layer = self.layers[index]
            visits = records.pop(index)

            def run(hidden, visit):
                return replay_layer(layer, hidden, *visits[visit][1])

            yield from self.fit(index, layer_phases, [hidden for hidden, _ in visits], run)
            visits.clear()
        traverse()
        for index in phases:
            self.layers[index] = nn.Identity()
