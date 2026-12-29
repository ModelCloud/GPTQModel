# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

import logging
from importlib import import_module
from typing import Dict, Iterable, List, Tuple

import torch
import torch.nn as nn

from gptqmodel._rocm_env import running_on_rocm
from gptqmodel.quantization.awq.modules.act import ScaledActivation
from gptqmodel.quantization.awq.utils.module import get_op_by_name, set_op_by_name
from gptqmodel.quantization.norm_tuning import resolve_gain_offset
from gptqmodel.utils.device import get_device
from gptqmodel.utils.device import resolve_module_exec_device as _resolve_module_exec_device
from gptqmodel.utils.model import move_to
from gptqmodel_torch.activations import GELUActivation, GELUTanh, NewGELUActivation


log = logging.getLogger(__name__)

class UnresolvableGainOffset(RuntimeError):
    """The norm's gain parameterization could not be measured on the live module."""


# Fold sources: framework modules plus the vendored Transformers 5.23 norm and
# activation classes that definitions load (never ``transformers.models``).
_VENDORED_FOLD_NORMS = (
    ("llama", "LlamaRMSNorm"),
    ("gemma", "GemmaRMSNorm"),
    ("gemma2", "Gemma2RMSNorm"),
    ("gemma4", "Gemma4RMSNorm"),
    ("cohere", "CohereLayerNorm"),
    ("cohere2", "Cohere2LayerNorm"),
    ("cohere_compass", "CohereCompassLayerNorm"),
    ("cohere2_moe", "Cohere2MoeLayerNorm"),
)
_VENDORED_FOLD_ACTIVATIONS = (("bloom", "BloomGelu"),)


def _vendored(family, name):
    return getattr(import_module(f"gptqmodel.models.ports.native.{family}.modeling_{family}"), name)


allowed_norms = [nn.LayerNorm, *(_vendored(family, name) for family, name in _VENDORED_FOLD_NORMS)]
allowed_act_fns = [
    nn.GELU,
    NewGELUActivation,
    GELUTanh,
    GELUActivation,
    *(_vendored(family, name) for family, name in _VENDORED_FOLD_ACTIVATIONS),
]


def _is_fold_norm(module) -> bool:
    return isinstance(module, tuple(allowed_norms))


def _is_fold_activation(module) -> bool:
    return isinstance(module, tuple(allowed_act_fns))


def is_foldable_source(prev_op: nn.Module) -> bool:
    """Whether ``prev_op`` can absorb a consumer input scale without changing its output.

    A definition can still name a module the fold cannot use: a weightless norm
    (OLMo, HRM), a norm with an input-dependent gate (A.X-K2), a ``Conv1D``
    (GPT-2), or a HyperConnection. Those groups are skipped instead of raising
    in ``apply_scale``; the consumer then falls back to plain quantization.
    """

    if isinstance(prev_op, nn.Linear):
        return True
    if _is_fold_activation(prev_op):
        return True
    is_norm = _is_fold_norm(prev_op) or "rmsnorm" in str(
        prev_op.__class__
    ).lower()
    if not is_norm:
        return False
    weight = getattr(prev_op, "weight", None)
    return isinstance(weight, torch.Tensor) and weight.ndim == 1


def _is_norm_source(prev_op: nn.Module) -> bool:
    """Whether ``prev_op`` divides its output on the source device's own gain.

    A norm (RMSNorm/LayerNorm and the registered family aliases) owns a
    per-channel gain, so ``scale_ln_fcs`` can fold it locally and let each
    consumer apply the shared channel scale on its own device. Linear and
    activation sources reshape/concatenate the weight instead, so their
    consumers are co-located for the fold.
    """

    if _is_fold_norm(prev_op):
        return True
    return "rmsnorm" in str(prev_op.__class__).lower()


def _norm_gain_offset(ln: nn.Module) -> float:
    """Resolve whether ``ln`` applies ``weight`` or ``1 + weight``.

    The semantics are measured from the live module, not selected from a class
    list, so Gemma 3, Qwen3.5, Qwen3-Next and future offset-gain norms are
    folded correctly. When the probe cannot decide, the scale is not folded:
    source text cannot distinguish a foldable post-gain from a norm that scales
    before normalizing, and guessing produced silently corrupted layers.
    """
    try:
        return resolve_gain_offset(ln)
    except Exception as exc:  # noqa: BLE001 - report the module, not the raw error
        raise UnresolvableGainOffset(
            f"AWQ: could not resolve the gain parameterization of "
            f"{type(ln).__name__} ({id(ln)}): {exc}"
        ) from exc


def _release_rocm_layer_cache(module: nn.Module) -> None:
    """Return AWQ's freed per-layer scratch to the driver on ROCm.

    AWQ's clip search pre-allocates a ``scratch_prod`` buffer per clip-eligible
    module sized from the GPU MSE budget (256 MiB by default). PyTorch rounds
    those 255 MiB requests up to 256 MiB segments. Under a configured
    ``max_split_size_mb:256`` - the ROCm default until #5072 - the allocator
    refuses to serve any request below 256 MiB from a free block of at least
    that size (see ``get_free_block``'s "Do not return an oversized block for a
    large request"). Consecutive modules then cannot reuse each other's
    segments: Qwen3-0.6B adds four 256 MiB plus one 250 MiB segment per decoder
    layer, and the reserved cache grows by ~1 GiB per layer while active memory
    stays flat. The default no longer pins the cap, but a caller can, and this
    release bounds that case too. ``garbage_collection_threshold`` does not
    help because it is inert without a memory fraction.

    ``apply_clip`` runs once per AWQ layer, after the clip search has released
    all of those scratch tensors and before the next layer allocates its own.
    Releasing the unused cache here keeps reserved memory flat. CUDA is not
    touched, so its allocator keeps its cache and pays no extra ``cudaMalloc``.
    """

    if not running_on_rocm():
        return
    try:
        if not torch.cuda.is_available():
            return
        device = _resolve_module_exec_device(module)
        if device.type != "cuda":
            # Offloaded layers keep their weights on the host while the search
            # scratch still lives on the quantization device.
            device = torch.device("cuda", torch.cuda.current_device())
        with torch.cuda.device(device):
            torch.cuda.empty_cache()
    except Exception:  # pragma: no cover - cleanup must never fail a run
        log.debug("AWQ: ROCm per-layer cache release failed", exc_info=True)


@torch.inference_mode()
def apply_clip(module, clip_list: Tuple[str, torch.Tensor]):
    # One layer boundary: the clip-search scratch is already freed here and the
    # next layer has not allocated yet. See _release_rocm_layer_cache.
    _release_rocm_layer_cache(module)
    for name, max_val in clip_list:
        layer: nn.Linear = get_op_by_name(module, name)
        original_device = get_device(layer)
        target_device = _resolve_module_exec_device(layer)
        move_to(layer, device=target_device)
        max_val = max_val.to(layer.weight.device)
        # Clamp the live weight in place instead of allocating a full-weight
        # result plane beside it.
        weight = layer.weight.data
        if _can_use_triton_clip(weight, max_val):
            try:
                from ..modules.triton.gemm import awq_clip_triton
            except ImportError:
                _clip_in_place(weight, max_val)
            else:
                awq_clip_triton(weight, max_val)
        else:
            _clip_in_place(weight, max_val)
        move_to(layer, device=original_device)


def _can_use_triton_clip(weight: torch.Tensor, max_val: torch.Tensor) -> bool:
    """Use the Triton clamp only for large contiguous CUDA weights with bounds."""

    if weight.device.type != "cuda" or weight.numel() < (1 << 20):
        return False
    if weight.dtype != max_val.dtype or weight.dtype not in (
        torch.float16, torch.bfloat16, torch.float32,
    ):
        return False
    if weight.ndim != 2 or max_val.ndim != 3 or max_val.shape[2] != 1:
        return False
    if not weight.is_contiguous() or not max_val.is_contiguous():
        return False
    rows, groups = max_val.shape[:2]
    return rows * groups > 0 and weight.numel() % (rows * groups) == 0


def _clip_in_place(weight: torch.Tensor, max_val: torch.Tensor) -> None:
    """Torch fallback: clamp the live weight without a full result plane."""

    weight_view = weight.reshape(*max_val.shape[:2], -1)
    weight_view.clamp_(-max_val, max_val)
    if weight_view.data_ptr() != weight.data_ptr():
        weight.copy_(weight_view.reshape(weight.shape))


@torch.inference_mode()
def scale_input_columns(consumer: nn.Module, scales: torch.Tensor) -> None:
    """Multiply the input columns of one non-quantized consumer of a scaled norm.

    ``scale_ln_fcs`` divides a norm by ``s`` and multiplies the quantized
    consumers' input columns by ``s``. Every other module that reads the same
    normed hidden state - a MoE router, ``shared_expert_gate``, or any other
    declared non-quantized linear consumer - has to receive the same ``s`` or
    its output changes. Routers are usually a small ``nn.Module`` that owns a
    plain ``weight`` of shape ``[experts, hidden]`` and applies it as a linear
    map (``Qwen3MoeTopKRouter``, ``DeepseekV2TopkRouter``, ...), so the scale is
    applied to the parameter rather than to a module class.
    """

    weight = getattr(consumer, "weight", None)
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
        raise TypeError(
            f"AWQ: cannot absorb a norm scale into {type(consumer).__name__}: "
            "it has no 2-D `weight`"
        )
    if weight.shape[1] != scales.numel():
        raise ValueError(
            f"AWQ: cannot absorb a {scales.numel()}-wide norm scale into "
            f"{type(consumer).__name__} with weight {tuple(weight.shape)}"
        )
    weight.mul_(scales.to(device=weight.device, dtype=weight.dtype).view(1, -1))


def apply_scale(module, scales_list, input_feat_dict=None, consumer_map=None):
    """Apply every searched scale group of one layer.

    ``consumer_map`` maps a ``prev_op`` name to the layer-relative names of
    non-quantized modules that read that norm's output (MoE router,
    ``shared_expert_gate``). Those consumers must receive the product of every
    scale folded into the same norm, because each group divides the norm again.
    """

    # Sibling captures (q/k/v, gate/up) can be backed by one host tensor, and a
    # tensor reached by two groups restarts from the captured value before the
    # second division. Only the last applied group's scale survives, so record
    # one pending division per capture object and apply it once after the
    # groups finish. This avoids cloning the full capture to restore it.
    pending_feature_scales: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}

    # {prev_op_name: product of the scales folded into it during this call}
    applied_norm_scales = {}
    for group_index, (prev_op_name, layer_names, scales, _) in enumerate(scales_list):
        prev_op = get_op_by_name(module, prev_op_name)
        if not is_foldable_source(prev_op):
            # A weightless norm, a gated norm, Conv1D, or a HyperConnection has
            # no plain gain to divide. Skipping keeps the layer quantized plainly
            # instead of mutating a tensor that does not represent the source.
            log.warning(
                "AWQ: skipping scale group %s -> %s: %s is not a foldable scale source",
                prev_op_name,
                layer_names,
                type(prev_op).__name__,
            )
            continue
        layers = [get_op_by_name(module, name) for name in layer_names]

        # A norm-anchored group does not have to be co-located: `scale_ln_fcs`
        # divides the norm on its own device and multiplies every consumer on
        # that consumer's device. `VramStrategy.BALANCED` relies on this, since
        # its routed experts live on every device of the MoE pool and copying a
        # whole expert family onto one device can exhaust it (#5104).
        co_locate_layers = not _is_norm_source(prev_op)

        original_prev_device = get_device(prev_op)
        original_layer_devices = [get_device(layer) for layer in layers]
        if co_locate_layers:
            target_device = _resolve_module_exec_device(layers[0] if layers else prev_op)
            for layer in layers:
                move_to(layer, device=target_device)
        else:
            target_device = _resolve_module_exec_device(prev_op)
        move_to(prev_op, device=target_device)
        scales = scales.to(target_device)

        try:
            if (
                isinstance(prev_op, nn.Linear)
                and isinstance(layers, list)
                and isinstance(layers[0], nn.Linear)
            ):
                scale_fc_fcs(prev_op, layers, scales)

            elif isinstance(prev_op, nn.Linear):
                assert len(layers) == 1
                scale_fc_fc(prev_op, layers[0], scales)

            elif _is_norm_source(prev_op):
                # `scale_ln_fcs` renormalises the per-channel scale for
                # offset-gain norms (see its docstring). The captured input
                # features and the non-quantized consumers must use the same
                # effective scale as the folded weights, so take it back.
                scales = scale_ln_fcs(prev_op, layers, scales)

            elif _is_fold_activation(prev_op):
                new_module = ScaledActivation(prev_op, scales)
                set_op_by_name(module, prev_op_name, new_module)
                scale_gelu_fc(prev_op, layers[0], scales)

            else:
                raise NotImplementedError(f"prev_op {type(prev_op)} not supported yet!")
        except UnresolvableGainOffset as exc:
            log.warning(
                "AWQ: skipping scale group %s -> %s: %s",
                prev_op_name,
                layer_names,
                exc,
            )
            move_to(prev_op, device=original_prev_device)
            if co_locate_layers:
                for layer, original_device in zip(layers, original_layer_devices):
                    move_to(layer, device=original_device)
            continue

        if consumer_map and prev_op_name in consumer_map:
            folded = scales.detach().to(device=target_device, dtype=torch.float32)
            previous = applied_norm_scales.get(prev_op_name)
            applied_norm_scales[prev_op_name] = folded if previous is None else previous * folded

        # apply the scaling to input feat if given; prepare it for clipping
        if input_feat_dict is not None:
            for layer_name in layer_names:
                # Skip the modules that are not quantized
                if layer_name in input_feat_dict:
                    inp = input_feat_dict[layer_name]
                    if inp is None or inp.numel() == 0:
                        # A starved member captured no rows: there is nothing to
                        # divide. Its weights were still multiplied by the
                        # folded scale, which is what keeps the layer equivalent
                        # to the unscaled one (#4675).
                        continue
                    pending_feature_scales[id(inp)] = (inp, scales)

        move_to(prev_op, device=original_prev_device)
        if co_locate_layers:
            for layer, original_device in zip(layers, original_layer_devices):
                move_to(layer, device=original_device)

    for inp, scales in pending_feature_scales.values():
        inp.div_(scales.view(1, -1).to(inp.device))

    # A norm that was divided by `s` no longer emits the tensor its non-quantized
    # consumers were trained on. Fold the accumulated scale into those consumers
    # so routing and the shared-expert gate keep their original inputs.
    for prev_op_name, total_scales in applied_norm_scales.items():
        for consumer_name in consumer_map[prev_op_name]:
            consumer = get_op_by_name(module, consumer_name)
            original_device = get_device(consumer)
            move_to(consumer, device=_resolve_module_exec_device(consumer))
            try:
                scale_input_columns(consumer, total_scales)
            finally:
                move_to(consumer, device=original_device)


def _require_foldable_scales(scales: torch.Tensor, operation: str) -> None:
    """Reject a scale that would corrupt the fold before any weight is changed.

    Dividing by zero writes ``inf`` into the source and zero into every
    consumer, while a non-finite scale poisons the whole group. The post-fold
    check runs after the in-place update, so this guard has to run first.
    ``assert`` cannot carry this check because ``python -O`` removes it.
    """

    if not bool(torch.isfinite(scales).all()):
        raise ValueError(
            f"AWQ: {operation} received non-finite channel scales; the fold was not applied."
        )
    if bool((scales == 0).any()):
        raise ValueError(
            f"AWQ: {operation} received zero channel scales; the fold was not applied."
        )


_FINITE_CHECK_TILE_ELEMENTS = 4 * 1024 * 1024


def _parameter_is_finite(parameter: torch.Tensor) -> bool:
    """Check finiteness without a full parameter-sized FP32/bool temporary.

    ``torch.isfinite`` on a half-precision CUDA parameter promotes the whole
    tensor to FP32 before writing a bool mask. Scanning dim-0 tiles keeps the
    transient bounded while accumulating the verdict on the parameter's device
    so the loop does not synchronize once per tile.
    """

    if parameter.numel() <= _FINITE_CHECK_TILE_ELEMENTS:
        return bool(torch.isfinite(parameter).all())
    rows = parameter.shape[0]
    row_elements = parameter.numel() // rows
    step = max(1, _FINITE_CHECK_TILE_ELEMENTS // row_elements)
    finite = torch.ones((), dtype=torch.bool, device=parameter.device)
    for start in range(0, rows, step):
        tile = parameter[start : start + step]
        finite.logical_and_(torch.isfinite(tile).all())
    return bool(finite)


def _require_finite_fold(modules: Iterable[nn.Module], operation: str) -> None:
    """Fail loudly if an in-place fold overflowed a parameter to ``inf``/``NaN``."""

    for module in modules:
        for parameter in module.parameters():
            if not _parameter_is_finite(parameter):
                raise ValueError(
                    f"AWQ: {operation} produced a non-finite parameter in "
                    f"{type(module).__name__}; the fold overflowed."
                )


@torch.inference_mode()
def scale_ln_fcs(ln: nn.Linear, fcs: List[nn.Linear], scales: torch.Tensor) -> torch.Tensor:
    if not isinstance(fcs, list):
        fcs = [fcs]

    scales = scales.to(ln.weight.device)
    _require_foldable_scales(scales, "scale_ln_fcs")

    # Offset-gain norms (Gemma, Gemma 2/3, Qwen3.5, Qwen3-Next, ...) multiply
    # the output by (1 + weight) instead of weight. Resolve that semantics from
    # the live module and fold in float32 so the stored fp16/bf16 gain does not
    # absorb the rounding of the intermediate `1 + weight` value.
    gain_offset = _norm_gain_offset(ln)
    if gain_offset != 0.0:
        # A uniform factor on `s` is an exact gauge of per-group symmetric
        # quantisation: dividing every channel by the same constant and
        # multiplying the consumers by it leaves the block output unchanged.
        # Offset-gain folds must use that gauge because `(1 + w) / s - 1`
        # approaches `-1` as `s` grows, and `1 + w'` is no longer representable
        # in bf16 (Gemma-3 MLP scales reach ~1e3, where the round trip loses
        # ~26% and the "neutral" fold changes the model). Renormalising by the
        # peak keeps `max(s) <= 1`; plain-gain norms store `w / s`, which stays
        # representable and is left untouched.
        peak = scales.max()
        if peak > 1:
            scales = scales / peak
        # The gauge renormalisation divides again: a finite input grid can
        # still underflow a channel to zero.
        _require_foldable_scales(scales, "scale_ln_fcs")
        folded = ln.weight.detach().to(torch.float32, copy=True)
        folded.add_(gain_offset).div_(scales.to(torch.float32)).sub_(gain_offset)
        ln.weight.copy_(folded.to(ln.weight.dtype))
    else:
        ln.weight.div_(scales)

    if hasattr(ln, "bias") and ln.bias is not None:
        ln.bias.div_(scales)

    # A group can span several devices: `VramStrategy.BALANCED` splits the
    # routed experts of one norm-anchored MoE group across the MoE pool
    # (#5104). The channel scale is one tensor, but each consumer applies it on
    # its own device, so the fold never has to co-locate (and copy) the group.
    for fc in fcs:
        fc.weight.mul_(scales.to(device=fc.weight.device).view(1, -1))

    _require_finite_fold([ln, *fcs], "scale_ln_fcs")

    return scales


@torch.inference_mode()
def scale_fc_fc(fc1: nn.Linear, fc2: nn.Linear, scales: torch.Tensor):
    assert isinstance(fc1, nn.Linear)
    assert isinstance(fc2, nn.Linear)

    scales = scales.to(fc1.weight.device)
    _require_foldable_scales(scales, "scale_fc_fc")

    fc1.weight[-scales.size(0) :].div_(scales.view(-1, 1))
    if fc1.bias is not None:
        fc1.bias.div_(scales.view(-1))

    fc2.weight.mul_(scales.to(device=fc2.weight.device).view(1, -1))

    _require_finite_fold([fc1, fc2], "scale_fc_fc")


@torch.inference_mode()
def scale_fc_fcs(fc1: nn.Linear, fcs: List[nn.Linear], scales: torch.Tensor):
    if not isinstance(fcs, list):
        fcs = [fcs]

    scales = scales.to(fc1.weight.device)
    _require_foldable_scales(scales, "scale_fc_fcs")

    fc1.weight[-scales.size(0) :].div_(scales.view(-1, 1))
    if fc1.bias is not None:
        fc1.bias.div_(scales.view(-1))

    for fc in fcs:
        fc.weight.mul_(scales.to(device=fc.weight.device).view(1, -1))

    _require_finite_fold([fc1, *fcs], "scale_fc_fcs")


@torch.inference_mode()
def scale_gelu_fc(gelu: allowed_act_fns, fc: nn.Linear, scales: torch.Tensor):
    assert _is_fold_activation(gelu)
    assert isinstance(fc, nn.Linear)

    _require_foldable_scales(scales, "scale_gelu_fc")
    fc.weight.mul_(scales.view(1, -1).to(fc.weight.device))

    _require_finite_fold([fc], "scale_gelu_fc")
