# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Post-quantization normalization tuning (norm-only knowledge distillation).

Only the parameters of the selected normalization modules are trained so the
quantized model's next-token distribution matches an unquantized teacher.
Every packed quantized tensor is left untouched, so the result is a drop-in
checkpoint for any kernel that can run the source checkpoint.
Related method: Norm Tweaking, https://arxiv.org/abs/2309.02784.

The tuner is parameterization-driven: a handler probes each selected module to
learn how its parameters produce the effective normalization, so families such
as Gemma-style ``1 + weight`` gains and LayerNorm weight+bias pairs train with
the same loop instead of class-name special cases.
"""

from __future__ import annotations

import copy
import random
import time
from collections import OrderedDict
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import chain
from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from ..utils.logger import setup_logger
from .config import FORMAT, NormConfig, NormType, normalize_norm_types


log = setup_logger()

# Probe with small, known gains so this bound only absorbs serving-dtype
# rounding. It must not grow with the checkpoint's gain or bias magnitude.
_PROBE_TOLERANCE = 0.05
# A repeated optimizer step may overlap the retained target with Adam scratch.
_TEACHER_TARGET_MAX_BYTES = 16 * 1024**2
# Total FP32 scratch allowed per token chunk in the KL loss and its backward.
# Each chunk holds at most two full-vocabulary planes; the row count adapts to
# the vocabulary width so larger vocabularies use fewer rows.
_NORM_SCRATCH_BYTES = 16 * 1024**2


@dataclass(frozen=True)
class NormParam:
    """One trainable normalization parameter resolved from a live module."""

    module: str
    kind: str
    param: nn.Parameter
    # Effective normalization value is ``param + offset`` (0.0 for plain gains).
    offset: float
    # Regularization scale: the mean absolute effective value of the parameter.
    scale: float

    @property
    def label(self) -> str:
        return f"{self.module}.{self.kind}"


def _module_device(module: nn.Module) -> torch.device:
    for tensor in module.parameters():
        return tensor.device
    for tensor in module.buffers():
        return tensor.device
    return torch.device("cpu")


def _logits(model: nn.Module, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    return model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits


def _row_chunk_size(vocab: int, element_size: int) -> int:
    """Rows per bounded chunk for two FP32-equivalent planes of ``vocab``."""
    row_bytes = max(1, int(vocab)) * max(4, int(element_size)) * 2
    return max(1, _NORM_SCRATCH_BYTES // row_bytes)


def _flat_rows(tensor: torch.Tensor) -> Optional[torch.Tensor]:
    """Zero-copy flattened rows when contiguous, otherwise ``None``."""
    if tensor.is_contiguous():
        return tensor.view(-1, tensor.shape[-1])
    return None


def _flat_leading(tensor: torch.Tensor) -> Optional[torch.Tensor]:
    """Zero-copy flattened leading dimensions when contiguous, else ``None``."""
    if tensor.is_contiguous():
        return tensor.view(-1)
    return None


def _chunk(
    tensor: torch.Tensor,
    flat: Optional[torch.Tensor],
    lead_shape: tuple[int, ...],
    start: int,
    stop: int,
    total_rows: int,
) -> torch.Tensor:
    """Rows ``[start, stop)`` of a leading-dimension tensor, without a full copy."""
    if start == 0 and stop == total_rows:
        return tensor
    if flat is not None:
        return flat[start:stop]
    indices = torch.unravel_index(torch.arange(start, stop, device=tensor.device), lead_shape)
    return tensor[indices]


def _log_softmax_fp32(logits: torch.Tensor, device: Optional[torch.device] = None) -> torch.Tensor:
    """Bitwise-identical FP32 log-softmax with bounded transient planes.

    Matches ``logits.float().log_softmax(-1)`` and moves the result to
    ``device`` (default: the source device). The direct path already has only
    the required output plane; casts and cross-device copies are chunked so
    their transient planes stay bounded by ``_NORM_SCRATCH_BYTES``.
    """
    target_device = logits.device if device is None else device
    if logits.dtype == torch.float32 and target_device == logits.device:
        return F.log_softmax(logits, dim=-1)

    vocab = logits.shape[-1]
    lead_shape = tuple(logits.shape[:-1])
    n_rows = logits.numel() // vocab if vocab else 0
    result = torch.empty(logits.shape, dtype=torch.float32, device=target_device)
    if n_rows == 0:
        return result

    rows = _row_chunk_size(vocab, 4)
    source_flat = _flat_rows(logits)
    result_flat = result.view(-1, vocab)
    for start in range(0, n_rows, rows):
        stop = min(start + rows, n_rows)
        chunk = _chunk(logits, source_flat, lead_shape, start, stop, n_rows)
        result_flat[start:stop].copy_(F.log_softmax(chunk.float(), dim=-1).reshape(stop - start, vocab))
    return result


class _TokenKLDivergence(torch.autograd.Function):
    @staticmethod
    def forward(ctx, student_logits, teacher_log_probs, valid):
        vocab = student_logits.shape[-1]
        lead_shape = tuple(student_logits.shape[:-1])
        teacher_log_probs = teacher_log_probs.expand(student_logits.shape)
        valid = valid.expand(lead_shape)
        n_rows = student_logits.numel() // vocab if vocab else 0
        rows = _row_chunk_size(vocab, teacher_log_probs.element_size())
        student_flat = _flat_rows(student_logits)
        teacher_flat = _flat_rows(teacher_log_probs)
        valid_flat = _flat_leading(valid)
        divergence = torch.empty(lead_shape, dtype=torch.float32, device=student_logits.device)
        divergence_flat = divergence.view(-1)
        for start in range(0, n_rows, rows):
            stop = min(start + rows, n_rows)
            student = _chunk(student_logits, student_flat, lead_shape, start, stop, n_rows)
            teacher = _chunk(teacher_log_probs, teacher_flat, lead_shape, start, stop, n_rows)
            mask = _chunk(valid, valid_flat, lead_shape, start, stop, n_rows)
            student_log_probs = F.log_softmax(student.float(), dim=-1)
            term = teacher - student_log_probs
            del student_log_probs
            term.mul_(teacher.exp())
            chunk_divergence = term.sum(-1)
            chunk_divergence.masked_fill_(~mask, 0)
            divergence_flat[start:stop] = chunk_divergence.reshape(-1)
        ctx.save_for_backward(student_logits, teacher_log_probs, valid)
        ctx.logit_dtype = student_logits.dtype
        return divergence

    @staticmethod
    def backward(ctx, grad_tokens):
        student_logits, teacher_log_probs, valid = ctx.saved_tensors
        vocab = student_logits.shape[-1]
        lead_shape = tuple(student_logits.shape[:-1])
        teacher_log_probs = teacher_log_probs.expand(student_logits.shape)
        valid = valid.expand(lead_shape)
        n_rows = student_logits.numel() // vocab if vocab else 0
        rows = _row_chunk_size(vocab, teacher_log_probs.element_size())
        student_flat = _flat_rows(student_logits)
        teacher_flat = _flat_rows(teacher_log_probs)
        valid_flat = _flat_leading(valid)
        token_flat = _flat_leading(grad_tokens)
        grad_logits = torch.empty(student_logits.shape, dtype=ctx.logit_dtype, device=student_logits.device)
        grad_flat = grad_logits.view(-1, vocab) if n_rows else None
        # Differentiate the two normalized distributions directly. Subtracting
        # their probabilities gives an exact zero for equal logits.
        for start in range(0, n_rows, rows):
            stop = min(start + rows, n_rows)
            student = _chunk(student_logits, student_flat, lead_shape, start, stop, n_rows)
            teacher = _chunk(teacher_log_probs, teacher_flat, lead_shape, start, stop, n_rows)
            mask = _chunk(valid, valid_flat, lead_shape, start, stop, n_rows)
            token_grad = _chunk(grad_tokens, token_flat, lead_shape, start, stop, n_rows)
            grad = F.log_softmax(student.float(), dim=-1).exp_()
            grad.sub_(teacher.exp())
            grad.mul_(token_grad.unsqueeze(-1)).masked_fill_(~mask.unsqueeze(-1), 0)
            grad_flat[start:stop].copy_(grad.reshape(stop - start, vocab))
        return grad_logits, None, None


def norm_type_of(module: nn.Module) -> Optional[NormType]:
    """Normalization family of ``module``, or ``None`` when it is not a norm.

    Definitions tag norm modules with ``:norm``; this classifies the live
    module so ``NormConfig.types`` can filter what actually gets trained.
    """
    if isinstance(module, nn.RMSNorm):
        return NormType.RMSNORM
    if isinstance(module, nn.LayerNorm):
        return NormType.LAYERNORM
    name = type(module).__name__
    if name.endswith("RMSNorm"):
        return NormType.RMSNORM
    if name.endswith("LayerNorm"):
        return NormType.LAYERNORM
    return None


def _probe_gain_offset(module: nn.Module, name: str) -> float:
    """Return the gain offset applied by ``module``: ``0.0`` for ``weight``.

    Evaluate both hypotheses on a private copy at two small stored gains.
    This avoids dividing by zero-valued probe coordinates, cancellation from
    large biases, and ambiguous rounding of large checkpoint gains. Recheck
    every instance: the same class can configure plain or offset gains.
    """
    weight = getattr(module, "weight", None)
    if not isinstance(weight, nn.Parameter) or not weight.is_floating_point():
        raise ValueError(f"Norm tuning: `{name}` ({type(module).__name__}) has no floating point `weight`.")

    if weight.ndim == 0 or weight.numel() == 0:
        raise ValueError(f"Norm tuning: `{name}` has an empty or scalar gain shape.")
    if not bool(torch.isfinite(weight).all()):
        raise ValueError(f"Norm tuning: `{name}.weight` contains non-finite values.")

    cls = type(module)
    # Alternating signs also work for odd widths. Normalize over the complete
    # affine shape, as nn.LayerNorm/nn.RMSNorm do, and account for the live eps.
    probe = ((torch.arange(weight.numel(), device=weight.device) % 2) * 2 - 1).to(weight.dtype)
    probe = probe.reshape(weight.shape)
    probe = torch.stack((probe, -probe))
    axes = tuple(range(-weight.ndim, 0))
    unit = probe.float()
    if norm_type_of(module) == NormType.LAYERNORM:
        unit = unit - unit.mean(dim=axes, keepdim=True)
    eps = getattr(module, "eps", getattr(module, "variance_epsilon", 0.0))
    if eps is None:
        eps = torch.finfo(weight.dtype).eps
    unit = unit * torch.rsqrt(unit.square().mean(dim=axes, keepdim=True) + eps)
    finite_checks = [torch.isfinite(unit).all()]
    offset_errors = {0.0: [], 1.0: []}
    with torch.no_grad():
        try:
            candidate = copy.deepcopy(module).eval()
            if getattr(candidate, "bias", None) is not None:
                candidate.bias.zero_()
        except Exception as exc:  # noqa: BLE001 - report the module, not the raw error
            raise ValueError(
                f"Norm tuning: cannot probe `{name}` ({cls.__name__}) to resolve its gain parameterization: {exc}"
            ) from exc
        for gain in (-0.5, 0.5):
            candidate.weight.fill_(gain)
            try:
                output = candidate(probe)
            except Exception as exc:  # noqa: BLE001
                raise ValueError(
                    f"Norm tuning: cannot probe `{name}` ({cls.__name__}) to resolve its gain parameterization: {exc}"
                ) from exc
            if not isinstance(output, torch.Tensor):
                raise ValueError(f"Norm tuning: `{name}` ({cls.__name__}) did not return a tensor for the gain probe.")
            if output.shape != probe.shape:
                raise ValueError(
                    f"Norm tuning: `{name}` ({cls.__name__}) returned shape {tuple(output.shape)} for a "
                    f"{tuple(probe.shape)} gain probe."
                )
            finite_checks.append(torch.isfinite(output).all())
            for offset, errors in offset_errors.items():
                errors.append((output.float() - (gain + offset) * unit).abs().max())

    # Copy all scalar measurements together before deciding on the host.
    (
        finite_unit,
        finite_low,
        finite_high,
        plain_low,
        plain_high,
        shifted_low,
        shifted_high,
    ) = torch.stack([*finite_checks, *offset_errors[0.0], *offset_errors[1.0]]).tolist()
    if not (finite_unit and finite_low and finite_high):
        raise ValueError(f"Norm tuning: `{name}` ({cls.__name__}) produced non-finite gain probe values.")
    errors = {0.0: max(plain_low, plain_high), 1.0: max(shifted_low, shifted_high)}
    matches = [offset for offset, error in errors.items() if error <= _PROBE_TOLERANCE]
    if len(matches) != 1:
        raise ValueError(
            f"Norm tuning: `{name}` ({cls.__name__}) has an unrecognized gain parameterization or an ambiguous "
            "probe; cannot distinguish `weight` from `1 + weight`. Exclude it with `NormConfig.skip`."
        )

    return matches[0]


def resolve_gain_offset(module: nn.Module, name: Optional[str] = None) -> float:
    """Return the additive gain offset applied by ``module``.

    ``0.0`` means the module multiplies by ``weight``; ``1.0`` means it
    multiplies by ``1 + weight`` (Gemma/Qwen3.5/Qwen3-Next style). The value is
    measured from the module's own forward pass rather than inferred from its
    class name, so new model definitions with the same semantics are handled
    without extending a registry. ``name`` is only used in error messages.
    """
    return _probe_gain_offset(module, name or type(module).__name__)


def resolve_norm_params(
    model: nn.Module,
    module_names: Sequence[str],
    skip: Sequence[str] = (),
    types: Any = None,
) -> List[NormParam]:
    """Resolve the trainable parameters of every selected normalization module."""
    requested = normalize_norm_types(types)
    resolved: List[NormParam] = []
    resolved_names = set()
    for name in module_names:
        if any(name.endswith(suffix) for suffix in skip):
            continue
        try:
            module = model.get_submodule(name)
        except AttributeError as exc:
            raise ValueError(f"Norm tuning: `{name}` is not a module of this model.") from exc
        family = norm_type_of(module)
        if family is None:
            raise ValueError(
                f"Norm tuning: `{name}` ({type(module).__name__}) is not a supported normalization module."
            )
        if family not in requested:
            continue
        # A repeated name would train the same parameter twice and double-count
        # its regularization term.
        if name in resolved_names:
            continue

        weight = getattr(module, "weight", None)
        if not isinstance(weight, nn.Parameter) or not weight.is_floating_point():
            raise ValueError(f"Norm tuning: `{name}.weight` is not a floating point trainable gain.")
        bias = getattr(module, "bias", None)
        if isinstance(bias, nn.Parameter):
            if not bias.is_floating_point():
                raise ValueError(f"Norm tuning: `{name}.bias` is not a floating point trainable parameter.")
            if bias.shape != weight.shape:
                raise ValueError(
                    f"Norm tuning: `{name}.bias` shape {tuple(bias.shape)} does not match "
                    f"`{name}.weight` shape {tuple(weight.shape)}."
                )
            if not bool(torch.isfinite(bias).all()):
                raise ValueError(f"Norm tuning: `{name}.bias` contains non-finite values.")
        offset = _probe_gain_offset(module, name)
        # The regularization scale is the mean absolute effective gain, so
        # `1 + weight` norms are not pinned by a near-zero stored gain.
        gains = (weight.detach().float() + offset).abs()
        gain_scale = float(gains.mean().clamp_min(1e-6))
        if gain_scale == float("inf"):
            # A power-of-two bound on the count keeps the FP32 sum finite.
            # Use the ordinary reduction whenever it can represent the sum.
            divisor = 2.0 ** (gains.numel() - 1).bit_length()
            gain_scale = float((gains / divisor).mean() * divisor)
        resolved.append(NormParam(module=name, kind="weight", param=weight, offset=offset, scale=gain_scale))

        if isinstance(bias, nn.Parameter):
            # A zero-initialized bias has no scale of its own; share the gain's
            # scale so the pull toward the checkpoint value stays meaningful.
            resolved.append(NormParam(module=name, kind="bias", param=bias, offset=0.0, scale=gain_scale))
        resolved_names.add(name)
    if not resolved:
        raise ValueError(
            "Norm tuning: no normalization modules selected; tag them with `:norm` in the model definition "
            "or widen `NormConfig.types`."
        )
    return resolved


def validate_tuning_model(model: nn.Module) -> None:
    """Reject packing/offload state before changing gains, modes or caches.

    Packing produces checkpoint-format zero points, while eval-mode TorchLinear
    consumes v2 zero points. The checkpoint loader owns that conversion. Fresh
    quantization can also leave meta or inference tensors behind; do not mutate
    their storage/ownership here merely to make backward possible.
    """
    from ..nn_modules.qlinear.torch import TorchLinear

    recovery = "Save the quantized model, then reload it with `backend=BACKEND.TORCH` before norm tuning."
    for name, tensor in model.named_parameters():
        if tensor.is_meta or torch.is_inference(tensor):
            raise ValueError(f"Norm tuning: `{name}` is an offloaded/meta or inference tensor. {recovery}")
    for name, tensor in model.named_buffers():
        if tensor.is_meta:
            raise ValueError(f"Norm tuning: `{name}` is an offloaded/meta tensor. {recovery}")
    for name, module in model.named_modules():
        # Native v2/planar modules need no conversion and may retain the default
        # qzero_format marker (1); it records conversion, not the export format.
        if isinstance(module, TorchLinear) and module.format == FORMAT.GPTQ and module.qzero_format() != 2:
            raise ValueError(f"Norm tuning: `{name}` has checkpoint-format GPTQ-v1 zero points. {recovery}")


def _prepare_runtime_for_tuning(model: nn.Module) -> list[tuple[nn.Module, bool, int]]:
    """Drop inference-only quantized linear caches before enabling autograd."""
    from ..nn_modules.qlinear.torch import TorchLinear

    states = []
    for module in model.modules():
        if not isinstance(module, TorchLinear):
            continue
        states.append(
            (
                module,
                module._streaming_enabled,
                module._stream_tile_cols,
            )
        )
        module.clear_weight_cache()
        module.enable_streaming(False)
    return states


def _restore_runtime_after_tuning(states) -> None:
    for module, streaming_enabled, tile_cols in states:
        module.enable_streaming(streaming_enabled, tile_cols=tile_cols)


def _training_mode_snapshot(*roots: nn.Module) -> list[tuple[nn.Module, bool]]:
    """Order each parent before its children, including shared descendants."""
    modes = []
    seen = set()

    def visit(module: nn.Module) -> None:
        if module in seen:
            return
        seen.add(module)
        for child in module.children():
            visit(child)
        modes.append((module, module.training))

    for root in roots:
        visit(root)
    return modes[::-1]


def tune_norm_params(
    model: nn.Module,
    teacher: nn.Module,
    batches: List[Dict[str, torch.Tensor]],
    module_names: List[str],
    config: NormConfig,
) -> Dict[str, Any]:
    """Distill ``teacher`` logits into ``model`` by training only the selected norm parameters.

    ``model`` must run with a kernel that supports autograd through its
    quantized linears (e.g. ``BACKEND.TORCH``). Parameters are optimized as FP32
    master copies and written back in their native dtype after every step.
    """
    if not batches:
        raise ValueError("Norm tuning requires calibration data.")

    validate_tuning_model(model)
    runtime_states = _prepare_runtime_for_tuning(model)
    trainable = {param: param.requires_grad for param in model.parameters()}
    training_modes = _training_mode_snapshot(model, teacher)
    # Kernels such as TorchQuantLinear switch packed layouts in train mode;
    # stay in eval mode, autograd still flows through the dequantized matmuls.
    params: List[nn.Parameter] = []
    try:
        with torch.inference_mode(False), torch.enable_grad(), ExitStack() as autocast_context:
            # The probe and live forwards use their established model dtypes.
            # Autocasting either side would change the distillation target.
            device_types = {
                tensor.device.type
                for tensor in chain(
                    trainable,
                    model.buffers(),
                    teacher.parameters(),
                    teacher.buffers(),
                )
            }
            for device_type in device_types:
                if torch.amp.is_autocast_available(device_type) and torch.is_autocast_enabled(device_type):
                    autocast_context.enter_context(torch.autocast(device_type, enabled=False))
            entries = resolve_norm_params(model, module_names, config.skip, config.types)
            names = []
            for entry in entries:
                if entry.module not in names:
                    names.append(entry.module)
            # Keep all module paths for persistence, but optimize tied tensors
            # only once. Otherwise the second alias consumes a cleared grad.
            unique = {}
            for entry in entries:
                previous = unique.get(entry.param)
                if previous is not None and (previous.offset, previous.scale) != (entry.offset, entry.scale):
                    raise ValueError(f"Norm tuning: `{entry.label}` shares a parameter with incompatible gain scales.")
                unique.setdefault(entry.param, entry)
            train_entries = list(unique.values())
            params = [entry.param for entry in train_entries]
            for param in params:
                param.grad = None
            base = [param.detach().float().clone() for param in params]
            scales = [entry.scale for entry in train_entries]
            master = [b.clone().requires_grad_(True) for b in base]
            optimizer = torch.optim.Adam(master, lr=config.lr)
            regularized = config.reg != 0
            if not regularized:
                # Adam clears these buffers in place between steps.
                for m in master:
                    m.grad = torch.zeros_like(m)

            model.eval()
            teacher.eval()
            for param in model.parameters():
                param.requires_grad_(False)
            for param in params:
                param.requires_grad_(True)

            rng = random.Random(config.seed)
            batch_schedule = [rng.randrange(len(batches)) for _ in range(config.steps)]
            # Snapshot every selected tensor before the first forward. Cloning
            # also clears inference-tensor status inherited from the caller.
            safe_batches = {
                index: {
                    key: value.detach().clone() if isinstance(value, torch.Tensor) else value
                    for key, value in batches[index].items()
                }
                for index in dict.fromkeys(batch_schedule)
            }
            student_device = _module_device(model.get_input_embeddings())
            teacher_device = _module_device(teacher.get_input_embeddings())
            log_every = max(1, config.steps // 10)
            history = []
            skipped = 0
            start = time.time()
            from ..models.ports.native.auto import NativeModelBase

            reuse_target = isinstance(teacher, NativeModelBase) and teacher is not model
            share_inputs = reuse_target and teacher_device == student_device
            targets: OrderedDict[int, torch.Tensor] = OrderedDict()
            target_bytes = 0
            for step, batch_index in enumerate(batch_schedule, 1):
                batch = safe_batches[batch_index]
                input_ids = batch["input_ids"]
                attention_mask = batch.get("attention_mask")
                if attention_mask is None:
                    attention_mask = torch.ones_like(input_ids)
                target = targets.get(batch_index)
                if target is not None:
                    targets.move_to_end(batch_index)
                else:
                    with torch.no_grad():
                        # Package-owned teachers on the student device read the staged batch.
                        if share_inputs:
                            input_ids = input_ids.to(student_device)
                            attention_mask = attention_mask.to(student_device)
                        target = _log_softmax_fp32(
                            _logits(teacher, input_ids.to(teacher_device), attention_mask.to(teacher_device)),
                            device=student_device,
                        )
                    if reuse_target and target.nbytes <= _TEACHER_TARGET_MAX_BYTES:
                        while targets and target_bytes + target.nbytes > _TEACHER_TARGET_MAX_BYTES:
                            _, evicted = targets.popitem(last=False)
                            target_bytes -= evicted.nbytes
                            del evicted
                        targets[batch_index] = target
                        target_bytes += target.nbytes
                student_mask = attention_mask.to(student_device)
                mask = student_mask.float()
                student_logits = _logits(model, input_ids.to(student_device), student_mask)
                if target.shape != student_logits.shape:
                    raise ValueError(
                        "Norm tuning: teacher and student logits must have the same shape, "
                        f"got {tuple(target.shape)} and {tuple(student_logits.shape)}."
                    )
                token_kl = _TokenKLDivergence.apply(student_logits, target, mask != 0)
                kl = (token_kl * mask).sum() / mask.sum().clamp_min(1.0)
                kl.backward()
                del student_logits, target, token_kl

                report_step = step == 1 or step % log_every == 0 or step == config.steps
                if regularized or report_step:
                    with torch.set_grad_enabled(regularized):
                        penalty = sum(
                            (((m - b) / s).square().mean()).to(kl.device) for m, b, s in zip(master, base, scales)
                        )
                    if regularized:
                        (config.reg * penalty).backward()

                if step == 1:
                    missing = [entry.label for entry, param in zip(train_entries, params) if param.grad is None]
                    if missing:
                        raise RuntimeError(
                            f"Norm tuning: no gradient reached {missing[:3]}. Load the quantized model with a "
                            "kernel that supports autograd, e.g. `backend=BACKEND.TORCH`."
                        )

                finite = True
                finite_by_device = {}
                for m, param in zip(master, params):
                    if param.grad is None or m.grad is None:
                        finite = False
                        continue
                    m.grad.add_(param.grad.detach().float().to(m.device))
                    finite_by_device.setdefault(m.device, []).append(torch.isfinite(m.grad).all())
                    param.grad = None
                if finite:
                    # Use one host decision per device for the whole parameter group.
                    for flags in finite_by_device.values():
                        if not torch.stack(flags).all():
                            finite = False
                            break
                if finite:
                    optimizer.step()
                    with torch.no_grad():
                        for m, param in zip(master, params):
                            param.copy_(m.to(param.dtype))
                else:
                    skipped += 1
                optimizer.zero_grad(set_to_none=False)

                if report_step:
                    entry = {"step": step, "kl": float(kl.detach()), "penalty": float(penalty.detach())}
                    history.append(entry)
                    log.info(
                        f"Norm tuning: step {step}/{config.steps} kl={entry['kl']:.5f} "
                        f"penalty={entry['penalty']:.5f} ({time.time() - start:.1f}s)"
                    )
    finally:
        for param in params:
            param.grad = None
        for param, flag in trainable.items():
            param.requires_grad_(flag)
        for module, training in training_modes:
            if type(module).train is nn.Module.train:
                module.training = training
            elif module.training != training:
                # Preserve custom transitions such as quantized kernel layout switches.
                module.train(training)
        _restore_runtime_after_tuning(runtime_states)

    if skipped:
        log.warn(f"Norm tuning: skipped {skipped} step(s) with non-finite gradients.")
    return {
        "modules": names,
        "types": [norm_type.value for norm_type in config.types],
        "params": [entry.label for entry in entries],
        "steps": config.steps,
        "skipped_steps": skipped,
        "history": history,
    }


__all__ = [
    "NormParam",
    "norm_type_of",
    "resolve_gain_offset",
    "resolve_norm_params",
    "tune_norm_params",
    "validate_tuning_model",
]
