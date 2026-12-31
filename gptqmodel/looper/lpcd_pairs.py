# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Bounded native/replay captures for alternating LPCD."""

import copy
import inspect
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import Lock, local

import torch
from torch import nn
from torch.nn import functional as F

from ..models.ports.native.dense_mlp import ActivatedGatedMLP
from ..quantization.lpcd import (
    GPTQGrid,
    alternating_projection,
    attn_context,
    attn_heads,
    attn_logits,
    attn_masked_squared_error,
    attn_probabilities,
)
from ..utils.logger import setup_logger
from .loop_processor import active_padding_mask
from .residual_capture import ResidualCapture


PAIR_CAPTURE_STATE_KEY = "lpcd_pair_capture"
PAIRS = {
    "qk": ("self_attn.q", "self_attn.k"),
    "vo": ("self_attn.v", "self_attn.out"),
    "ud": ("mlp.up", "mlp.down"),
}
log = setup_logger()


@dataclass
class AttnRows:
    cosine: torch.Tensor | None
    sine: torch.Tensor | None
    allowed: torch.Tensor
    bias: torch.Tensor
    q: torch.Tensor | None
    k: torch.Tensor | None
    positions: torch.Tensor | None


@dataclass
class ScopeRows:
    inputs: torch.Tensor
    keep: torch.Tensor
    residual: torch.Tensor
    target: torch.Tensor | None
    attn: AttnRows | None = None


@dataclass(frozen=True)
class Projection:
    name: str
    rows: slice | torch.Tensor = field(default_factory=lambda: slice(None))


def _attn_layout(layer):
    attn = getattr(layer, "self_attn", None)
    return getattr(getattr(attn, "forward", None), "lpcd_gqa", None)


def _residual_paths(layer):
    declare = getattr(layer.forward, "lpcd_residual_paths", None)
    return declare(layer) if declare is not None else {}


def _projections(layer, layout):
    refs = {name: Projection(name) for names in PAIRS.values() for name in names}
    refs["mlp.gate"] = Projection("mlp.gate")
    if layout is not None and layout.fused_qkv is not None:
        attn = layer.self_attn
        q_width = attn.out.in_features
        fused = f"self_attn.{layout.fused_qkv}"
        fused_width = layer.get_submodule(fused).out_features
        qk_end = (q_width + fused_width) // 2
        for name, start, end in (("q", 0, q_width), ("k", q_width, qk_end), ("v", qk_end, fused_width)):
            refs[f"self_attn.{name}"] = Projection(fused, slice(start, end))
    if layout is not None and layout.gated_query:
        attn = layer.self_attn
        rows = torch.arange(attn.q.out_features).reshape(-1, 2, attn.head_dim)
        refs["self_attn.q"] = Projection("self_attn.q", rows[:, 0].flatten())
        refs["self_attn.gate"] = Projection("self_attn.q", rows[:, 1].flatten())
    return refs


def available_pairs(layer, subset, config):
    if layer.training:
        return ()
    layout = _attn_layout(layer)
    paths = _residual_paths(layer)
    mlp = getattr(layer, "mlp", None)
    supports = {
        "qk": layout is not None,
        "vo": layout is not None and "self_attn.out" in paths and paths["self_attn.out"].multiplier != 0,
        "ud": (isinstance(mlp, ActivatedGatedMLP) or getattr(mlp, "lpcd_split_gate_up", False))
        and "mlp.down" in paths and paths["mlp.down"].multiplier != 0,
    }
    refs = _projections(layer, layout)
    return tuple(
        mode for mode in config.pair_modes if supports[mode]
        and all(
            (key := refs[name].name) in subset and isinstance(subset[key].module, nn.Linear)
            for name in PAIRS[mode]
        )
    )


def _capture_tensor(value, device="cpu"):
    return value.detach().to(device=device, dtype=torch.float32, copy=True)


def _sample_tokens(values, row, tokens, *, unbatched_dims):
    if values is None:
        return None
    if values.ndim == unbatched_dims:
        return values[tokens]
    return values[min(row, values.shape[0] - 1), tokens]


def _attn_mask(mask, padding, row, tokens, window, causal):
    indices = torch.arange(tokens.stop - tokens.start)
    distance = indices[:, None] - indices
    allowed = (distance >= 0) if causal else torch.ones_like(distance, dtype=torch.bool)
    if window is not None:
        allowed &= (distance < window) if causal else (distance.abs() < window)
    if padding is not None:
        allowed &= padding[tokens].unsqueeze(0)
    bias = torch.zeros_like(allowed, dtype=torch.float32)
    if isinstance(mask, torch.Tensor) and mask.ndim == 4:
        query_tokens = slice(None) if mask.shape[-2] == 1 else tokens
        sample = mask[min(row, mask.shape[0] - 1), :, query_tokens, tokens].cpu()
        if sample.shape[-1] != allowed.shape[-1] or sample.shape[-2] not in (1, allowed.shape[-2]):
            raise ValueError("LPCD requires square calibration attention without a populated past cache.")
        if sample.dtype == torch.bool:
            allowed = allowed & sample
        else:
            allowed = allowed & torch.isfinite(sample) & (sample > -1e4)
            bias = sample.float()
    return allowed, bias


class PairCapture:
    def __init__(self, config, modes, *, teacher):
        self.config = config
        self.modes = modes
        self.teacher = teacher
        self.attn = {}
        self.mlp = {}
        self._residuals = ResidualCapture()
        self._projection_outputs = local()
        self._lock = Lock()

    def install(self, processor, layer, handles):
        self.paths = _residual_paths(layer)
        self.layout = _attn_layout(layer)
        self.projections = _projections(layer, self.layout)
        attn = "qk" in self.modes or "vo" in self.modes
        targets = []
        if "vo" in self.modes:
            targets.append(self.paths["self_attn.out"])
        if "ud" in self.modes:
            targets.append(self.paths["mlp.down"])
        self._residuals.install(layer, handles, targets)
        if attn:
            # Only the dense pass needs the pre-normalization Q and K outputs.
            if self.teacher and "qk" in self.modes:
                names = {self.projections[name].name for name in PAIRS["qk"]}
                for name in sorted(names):
                    def record(_module, _args, output, name=name):
                        batch = processor.current_batch_index()
                        if batch is not None and batch < self.config.gd_batches:
                            setattr(self._projection_outputs, name, output)
                    handles.append(layer.get_submodule(name).register_forward_hook(record))
            handles.append(layer.self_attn.register_forward_hook(
                self._hook(processor, self.paths.get("self_attn.out"), attn=True), with_kwargs=True
            ))
        if "ud" in self.modes:
            handles.append(layer.mlp.register_forward_hook(
                self._hook(processor, self.paths["mlp.down"], attn=False), with_kwargs=True
            ))
        handles.append(layer.register_forward_hook(self._clear_projection_refs, always_call=True))

    def _clear_projection_refs(self, _module, _args, _output):
        self._projection_outputs.__dict__.clear()

    def projection_names(self, mode):
        return {self.projections[name].name for name in PAIRS[mode]}

    def _qk_rows(self, name, row, tokens):
        projection = self.projections[f"self_attn.{name}"]
        values = getattr(self._projection_outputs, projection.name, None)
        return _capture_tensor(values[row, tokens][..., projection.rows]) if values is not None else None

    def _hook(self, processor, path, *, attn):
        def capture(module, args, kwargs, output):
            batch = processor.current_batch_index()
            if batch is None or batch >= self.config.gd_batches:
                return
            inputs = args[0] if args else kwargs.get("hidden_states", kwargs.get("x"))
            if inputs.ndim != 3:
                raise ValueError("LPCD pairs require a batched token-by-feature branch input.")
            with_residual = not attn or "vo" in self.modes
            residual = self._residuals.take(path) if with_residual else None
            if attn:
                bound = inspect.signature(module.forward).bind_partial(*args, **kwargs).arguments
                rotary = bound.get("position_embeddings")
                rotary_enabled = self.layout.rotary_enabled
                cos, sin = rotary if rotary is not None and (rotary_enabled is None or rotary_enabled(module)) else (None, None)
                mask = bound.get("attention_mask")
                positions = bound.get("position_ids", bound.get("kwargs", {}).get("position_ids"))
                window = self.layout.window(module) if self.layout.window else getattr(module, "sliding_window", None)
                branch = output[0]
            else:
                branch = output
            keep = getattr(getattr(processor, "_mask_tls", None), "value", None)
            padding = active_padding_mask(processor)
            gathered = {}
            for row in range(inputs.shape[0]):
                pad_row = padding[row].cpu().bool() if padding is not None else None
                selected = (
                    keep[row].cpu().bool() if keep is not None else torch.ones(inputs.shape[1], dtype=torch.bool)
                )
                non_padding = (pad_row if pad_row is not None else selected).nonzero(as_tuple=True)[0]
                if not non_padding.numel():
                    continue
                start = int(non_padding[0])
                tokens = slice(start, min(inputs.shape[1], start + self.config.gd_tokens))
                selected = selected[tokens]
                if not bool(selected.any()):
                    continue
                present = None
                if attn:
                    allowed, bias = _attn_mask(mask, pad_row, row, tokens, window, getattr(module, "is_causal", True))
                    cosine = _sample_tokens(cos, row, tokens, unbatched_dims=2)
                    sine = _sample_tokens(sin, row, tokens, unbatched_dims=2)
                    position_ids = _sample_tokens(positions, row, tokens, unbatched_dims=1)
                    present = AttnRows(
                        _capture_tensor(cosine) if cosine is not None else None,
                        _capture_tensor(sine) if sine is not None else None,
                        allowed, bias, self._qk_rows("q", row, tokens), self._qk_rows("k", row, tokens),
                        position_ids.detach().to(device="cpu", copy=True) if position_ids is not None else None,
                    )
                delta = (
                    _capture_tensor(residual[row, tokens]) / path.multiplier
                    if residual is not None else torch.zeros(())
                )
                target = _capture_tensor(branch[row, tokens]) if self.teacher and with_residual else None
                gathered[(batch, row)] = ScopeRows(
                    _capture_tensor(inputs[row, tokens]), selected, delta, target, present,
                )
            with self._lock:
                (self.attn if attn else self.mlp).update(gathered)
        return capture

    @contextmanager
    def installed(self, processor, layer):
        handles = []
        try:
            self.install(processor, layer, handles)
            yield
        finally:
            for handle in handles:
                handle.remove()


def _on_device(rows, device):
    attn = rows.attn
    local_attn = None if attn is None else AttnRows(
        *(_capture_tensor(item, device) if item is not None else None for item in (attn.cosine, attn.sine)),
        attn.allowed.to(device=device, copy=True),
        _capture_tensor(attn.bias, device),
        _capture_tensor(attn.q, device) if attn.q is not None else None,
        _capture_tensor(attn.k, device) if attn.k is not None else None,
        attn.positions.to(device=device, copy=True) if attn.positions is not None else None,
    )
    return ScopeRows(
        _capture_tensor(rows.inputs, device), rows.keep.to(device=device, copy=True),
        _capture_tensor(rows.residual, device), _capture_tensor(rows.target, device) if rows.target is not None else None,
        local_attn,
    )


def _paired_rows(teacher, replay, device):
    if teacher.keys() != replay.keys():
        raise ValueError("LPCD pairs require matching dense and replay calibration batches.")
    for key in sorted(teacher):
        dense, live = _on_device(teacher[key], device), _on_device(replay[key], device)
        if not torch.equal(dense.keep, live.keep) or dense.inputs.shape != live.inputs.shape:
            raise ValueError("LPCD pairs require matching dense and replay calibration rows.")
        if live.attn is not None and not torch.equal(dense.attn.allowed, live.attn.allowed):
            raise ValueError("LPCD pairs require matching dense and replay attention masks.")
        yield dense, live


def _projection_inputs(layer, processed, device, refs, names, refined):
    weights, biases, grids = {}, {}, {}
    for name in names:
        ref = refs[name]
        projection = layer.get_submodule(ref.name)
        named = processed.get(ref.name)
        if named is not None:
            named.stream_sync()
        state = named.state if named is not None else {}
        weights[name] = _capture_tensor(state.get("pack_wq", projection.weight).detach()[ref.rows], device)
        biases[name] = _capture_tensor(projection.bias.detach()[ref.rows], device) if projection.bias is not None else None
        if name in refined:
            groups = state["q_g_idx"].to(device=device, dtype=torch.long)
            scales = _capture_tensor(state["q_scales"][ref.rows], device)[:, groups]
            zeros = _capture_tensor(state["q_zeros"][ref.rows], device)[:, groups]
            grids[name] = GPTQGrid(scales, zeros, (1 << state["lpcd_pair_bits"]) - 1)
    return weights, biases, grids


def _attn_losses(mode, layer, weights, biases, pairs, device, layout, postprocess):
    attn = layer.self_attn
    norms = tuple(
        copy.deepcopy(norm).to(device=device, dtype=torch.float32).requires_grad_(False) if norm is not None else None
        for norm in (getattr(attn, "q_norm", None), getattr(attn, "k_norm", None))
    )
    head_dim, scaling = attn.head_dim, attn.scaling
    clip = attn.config.clip_qkv if layout.clip_qkv else None
    softcap = getattr(attn, "attn_logit_softcapping", None)

    def heads(q, k, rows):
        if clip is not None:
            q, k = q.clamp(-clip, clip), k.clamp(-clip, clip)
        return attn_heads(
            q, k, rows.cosine, rows.sine, head_dim, *norms,
            norm_layout=layout.norm_layout, interleaved=layout.interleaved,
            scale_queries=getattr(attn, "scale_queries", None), positions=rows.positions,
        )

    def scores(q, k, rows):
        query_heads, key_heads = heads(q, k, rows)
        return attn_logits(query_heads, key_heads, scaling, softcap)

    def projected(weight, inputs, name):
        return F.linear(inputs, weight[name], biases[name])

    def qk_loss(dense, live):
        selected = live.attn.allowed & live.keep[:, None]
        if not bool(selected.any()):
            return None
        target = scores(dense.attn.q, dense.attn.k, dense.attn)
        selected = selected.expand_as(target)
        count = int(selected.sum())

        def loss(current):
            query_heads, key_heads = heads(
                projected(current, live.inputs, "self_attn.q"),
                projected(current, live.inputs, "self_attn.k"), live.attn,
            )
            if softcap is None:
                return attn_masked_squared_error(
                    query_heads, key_heads, target, selected, scaling, count,
                )
            prediction = attn_logits(query_heads, key_heads, scaling, softcap)
            return (prediction - target).masked_fill(~selected, 0).square().sum() / count
        return loss

    def vo_loss(dense, live):
        fixed_scores = scores(
            projected(weights, live.inputs, "self_attn.q"),
            projected(weights, live.inputs, "self_attn.k"), live.attn,
        )
        probabilities = attn_probabilities(
            fixed_scores, live.attn.allowed, live.attn.bias, consume=True,
        )
        gate = projected(weights, live.inputs, "self_attn.gate").sigmoid() if layout.gated_query else None
        target = postprocess(dense.target[live.keep]) + dense.residual[live.keep] - live.residual[live.keep]

        def loss(current):
            values = projected(current, live.inputs, "self_attn.v")
            if clip is not None:
                values = values.clamp(-clip, clip)
            context = attn_context(probabilities, values, head_dim)
            if gate is not None:
                context = context * gate
            prediction = postprocess(projected(current, context[live.keep], "self_attn.out"))
            return (prediction - target).square().mean()
        return loss

    objective = qk_loss if mode == "qk" else vo_loss
    with torch.no_grad():
        return [loss for dense, live in pairs if (loss := objective(dense, live)) is not None]


def _mlp_losses(layer, weights, biases, pairs, postprocess):
    activation = layer.mlp.activation_fn if getattr(layer.mlp, "lpcd_split_gate_up", None) else layer.mlp.act_fn

    def build(dense, live):
        x = live.inputs[live.keep]
        gate = activation(F.linear(x, weights["mlp.gate"], biases["mlp.gate"]))
        target = postprocess(dense.target[live.keep]) + dense.residual[live.keep] - live.residual[live.keep]

        def loss(current):
            up = F.linear(x, current["mlp.up"], biases["mlp.up"])
            prediction = postprocess(F.linear(gate * up, current["mlp.down"], biases["mlp.down"]))
            return (prediction - target).square().mean()
        return loss

    with torch.no_grad():
        return [build(dense, live) for dense, live in pairs]


def refine_pairs(layer, processed, teacher, replay, config):
    if config.device == "auto":
        device = next(layer.parameters()).device
    else:
        device = torch.device(config.device)
    if device.type == "meta":
        device = torch.device("cpu")

    # The public quantization pipeline runs in InferenceMode. Construct normal
    # detached solver tensors inside this scope. Only accepted packets touch
    # live decoder projections.
    with torch.inference_mode(False), torch.enable_grad(), torch.autocast(device.type, enabled=False):
        changed = {}
        for mode in replay.modes:
            names = PAIRS[mode]
            refs = replay.projections
            path = replay.paths.get(names[-1])
            postprocess = nn.Identity()
            if mode != "qk" and path is not None and path.post_norm is not None:
                postprocess = copy.deepcopy(layer.get_submodule(path.post_norm))
                postprocess.to(device=device, dtype=torch.float32).requires_grad_(False)
            if mode == "ud":
                weights, biases, grids = _projection_inputs(layer, processed, device, refs, (*names, "mlp.gate"), names)
                pairs = _paired_rows(teacher.mlp, replay.mlp, device)
                losses = _mlp_losses(layer, weights, biases, pairs, postprocess)
            else:
                weight_names = tuple(dict.fromkeys((*names, *PAIRS["qk"])))
                if mode == "vo" and replay.layout.gated_query:
                    weight_names += ("self_attn.gate",)
                weights, biases, grids = _projection_inputs(layer, processed, device, refs, weight_names, names)
                weights.update({name: value for name, value in changed.items() if name in weights})
                pairs = _paired_rows(teacher.attn, replay.attn, device)
                losses = _attn_losses(mode, layer, weights, biases, pairs, device, replay.layout, postprocess)
            if not losses:
                continue
            accepts, baseline, final = alternating_projection(weights, grids, names, losses, config)
            for name in names:
                if name in accepts:
                    changed[name] = weights[name]
            log.info("LPCD %s mean squared reconstruction %.7g -> %.7g (%d accepted projections).",
                     mode.upper(), baseline, final, len(accepts))

    updated = {}
    for name, weight in changed.items():
        ref = replay.projections[name]
        if ref.name not in updated:
            named = processed[ref.name]
            updated[ref.name] = _capture_tensor(named.state.get("pack_wq", named.weight))
        updated[ref.name][ref.rows] = weight.detach().cpu()
    for name, weight in updated.items():
        named = processed[name]
        named.state["pack_wq"] = weight
        named.weight.data = weight.to(device=named.weight.device, dtype=named.weight.dtype)
    return bool(changed)
