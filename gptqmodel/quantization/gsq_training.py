# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

import math
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from gptqmodel.quantization.config import OffloadConfig
from gptqmodel_torch.attention_keys import resolve_post_attn_layernorm
from gptqmodel_torch.linalg._gpu_dispatch import linalg_dispatch


_RELAXATION_CHUNK_BYTES = 16 * 1024 * 1024
_OPTIMIZER_CHUNK_BYTES = 16 * 1024 * 1024


def _relaxation_chunk_rows(rows, columns, choices):
    """Rows per eager relaxation chunk, bounding one candidate plane to 16 MiB."""
    per_row = max(1, choices * columns * 4)
    return max(1, min(rows, _RELAXATION_CHUNK_BYTES // per_row))


def sampling_schedule(step, total_steps, *, temperature=(2., .5), multiplier=(10., 50.)):
    """Author training loop's linear per-update schedules, including endpoints.

    A single update uses the initial values; upstream divides by zero in that
    corner case. Reject invalid counters rather than extrapolating silently.
    """
    if (isinstance(step, bool) or isinstance(total_steps, bool)
            or not isinstance(step, int) or not isinstance(total_steps, int)
            or total_steps < 1 or not 0 <= step < total_steps):
        raise ValueError('GSQ schedule requires 0 <= step < positive total_steps')
    if any(not math.isfinite(v) or v <= 0 for pair in (temperature, multiplier) for v in pair):
        raise ValueError('GSQ sampling endpoints must be finite and positive')
    fraction = step / max(total_steps - 1, 1)
    return tuple(pair[0] + (pair[1]-pair[0])*fraction for pair in (temperature, multiplier))


def relaxed_scalar_weights(logits, scales, candidates, group_index, *, uniform, temperature, multiplier,
                           initial=None, contiguous_group_size=None, valid=None):
    """Differentiable author-form scalar relaxation with explicit random draws.

    Explicit draws permit matched-noise gradient comparisons without disturbing
    global RNG state. Candidates have [choices,out,in] geometry; scales [out,group].
    ``valid`` optionally carries the per-candidate mask so the module does not
    have to materialize a full masked copy of ``logits``.

    ``contiguous_group_size`` enables the segment-sum scale gradient. Supply it
    only when ``group_index`` is exactly ``arange(in)//contiguous_group_size``
    and that size divides ``in``; otherwise the scatter-add path runs. Both
    paths sum the same terms, but the scatter-add collides on every element of
    a contiguous map and costs more than a third of stage CUDA time.
    """
    if not math.isfinite(temperature) or temperature <= 0 or not math.isfinite(multiplier) or multiplier <= 0:
        raise ValueError('GSQ temperature and multiplier must be finite and positive')
    if uniform.shape != logits.shape or candidates.shape != logits.shape:
        raise ValueError('GSQ logits, candidates and uniform draws must have identical shapes')
    if valid is not None and (
            valid.shape != logits.shape or valid.dtype != torch.bool
            or valid.device != logits.device):
        raise ValueError('GSQ valid mask must be a bool tensor matching the logits')
    if not torch.isfinite(uniform).all() or (uniform < 0).any() or (uniform > 1).any():
        raise ValueError('GSQ uniform draws must be finite in [0,1]')
    if contiguous_group_size is not None:
        columns = logits.shape[-1]
        if (isinstance(contiguous_group_size, bool) or not isinstance(contiguous_group_size, int)
                or contiguous_group_size <= 0 or columns % contiguous_group_size
                or group_index.numel() != columns
                or scales.shape != (logits.shape[-2], columns//contiguous_group_size)):
            raise ValueError('GSQ contiguous group size must evenly tile the input columns')
        if not torch.equal(
            group_index,
            torch.arange(columns, device=group_index.device, dtype=group_index.dtype)
            //contiguous_group_size,
        ):
            raise ValueError('GSQ contiguous group size requires an arange group map')
    return _ScalarRelaxation.apply(logits, scales, candidates, group_index, uniform,
                                   temperature, multiplier, initial, contiguous_group_size, valid)


class _ScalarRelaxation(torch.autograd.Function):
    """Explicit author-order first derivative; draws are owned by the caller."""

    @staticmethod
    def _compute_dtype(dtype):
        """Widen half precision for the exponent and its gradient.

        The sampling multiplier reaches hundreds. A float16 `logits * multiplier`
        overflows to `inf` and softmax then returns NaN, which turns a finite
        stage into a nonfinite update. Float32 and float64 keep their own dtype
        so the exact-precision oracle is unchanged.
        """

        return torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype

    @staticmethod
    def forward(ctx, logits, scales, candidates, group_index, uniform, temperature, multiplier,
                initial, contiguous_group_size=None, valid=None):
        rows, columns = logits.shape[-2:]
        choices = logits.shape[0]
        effective_dtype = candidates.dtype if initial is None else logits.dtype
        compute_dtype = _ScalarRelaxation._compute_dtype(effective_dtype)
        probability = torch.empty(logits.shape, dtype=candidates.dtype, device=logits.device)
        expected_dtype = (
            torch.promote_types(candidates.dtype, initial.dtype)
            if initial is not None else candidates.dtype
        )
        expected = torch.empty((rows, columns), dtype=expected_dtype, device=logits.device)
        chunk_rows = _relaxation_chunk_rows(rows, columns, choices)
        for start in range(0, rows, chunk_rows):
            stop = min(rows, start + chunk_rows)
            # Keep the Gumbel chain in the uniform dtype and reuse one bounded
            # scratch plane instead of allocating a full tensor per operation.
            noise = uniform[:, start:stop].clone()
            noise.add_(1e-8)
            noise.log_()
            noise.neg_()
            noise.add_(1e-8)
            noise.log_()
            noise.neg_()
            if noise.dtype == torch.float16:
                # Both 1e-8 terms round to zero in half. Restore the FP32
                # endpoint values while preserving interior draws bit for bit.
                noise.clamp_(-math.log(-math.log(1e-8) + 1e-8), -math.log(1e-8))
            chunk_logits = logits[:, start:stop]
            if valid is not None:
                chunk_logits = chunk_logits.masked_fill(~valid[:, start:stop], -torch.inf)
            if initial is None:
                noise = noise.to(candidates.dtype)
                effective_logits = chunk_logits.to(candidates.dtype)
            else:
                effective_logits = chunk_logits
            scaled = effective_logits.to(dtype=compute_dtype, copy=True)
            scaled.mul_(multiplier)
            scaled.add_(noise.to(compute_dtype))
            scaled.div_(temperature)
            chunk_probability = scaled.softmax(0).to(candidates.dtype)
            probability[:, start:stop].copy_(chunk_probability)
            chunk_expected = (chunk_probability * candidates[:, start:stop]).sum(0)
            if initial is not None:
                chunk_expected = initial[start:stop] + chunk_expected
            expected[start:stop].copy_(chunk_expected)
        output = torch.empty_like(expected)
        for start in range(0, rows, chunk_rows):
            stop = min(rows, start + chunk_rows)
            scale = scales[start:stop][:, group_index].to(expected.dtype)
            output[start:stop].copy_(expected[start:stop] * scale)
        ctx.save_for_backward(probability, candidates, group_index, scales, expected)
        ctx.temperature, ctx.multiplier, ctx.logit_dtype = temperature, multiplier, logits.dtype
        ctx.contiguous_group_size = contiguous_group_size
        return output

    @staticmethod
    def backward(ctx, grad_output):
        probability, candidates, groups, scales, expected = ctx.saved_tensors
        rows, columns = expected.shape
        choices = probability.shape[0]
        logit_gradient = torch.empty(
            probability.shape, dtype=ctx.logit_dtype, device=probability.device,
        )
        scale_gradient = torch.empty_like(scales)
        compute_dtype = _ScalarRelaxation._compute_dtype(expected.dtype)
        chunk_rows = _relaxation_chunk_rows(rows, columns, choices)
        for start in range(0, rows, chunk_rows):
            stop = min(rows, start + chunk_rows)
            chunk_length = stop - start
            grad = grad_output[start:stop]
            contribution = (grad * expected[start:stop]).to(scales.dtype)
            if ctx.contiguous_group_size is None:
                chunk_scales = torch.zeros_like(scales[start:stop])
                chunk_scales.scatter_add_(
                    1, groups.unsqueeze(0).expand_as(contribution), contribution,
                )
            else:
                # A contiguous group map makes scatter_add_ a collision-heavy
                # segment sum. Reshape so the reduction is one contiguous kernel.
                chunk_scales = contribution.view(
                    chunk_length, scales.shape[1], ctx.contiguous_group_size,
                ).sum(-1)
            scale_gradient[start:stop].copy_(chunk_scales)
            output_gradient = (
                grad.to(compute_dtype) * scales[start:stop][:, groups].to(compute_dtype)
            )
            categorical = candidates[:, start:stop].to(dtype=compute_dtype, copy=True)
            categorical.mul_(output_gradient.unsqueeze(0))
            chunk_probability = probability[:, start:stop].to(compute_dtype)
            dot = (categorical * chunk_probability).sum(0, keepdim=True)
            categorical.sub_(dot)
            categorical.mul_(chunk_probability)
            categorical.mul_(ctx.multiplier)
            categorical.div_(ctx.temperature)
            logit_gradient[:, start:stop].copy_(categorical)
        return (logit_gradient, scale_gradient,
                None, None, None, None, None, None, None, None)


class GSQLion(torch.optim.Optimizer):
    """Lion update used by staged GSQ, with ordinary per-group weight decay.

    Matches lion-pytorch's default (non-Triton, decoupled_weight_decay=False)
    behavior. Scales belong in a separate group with zero weight decay.
    """

    def __init__(self, params, lr=1e-4, betas=(.9, .99), weight_decay=0.):
        if not math.isfinite(lr) or lr <= 0 or len(betas) != 2 or any(not 0 <= b <= 1 for b in betas):
            raise ValueError('GSQ Lion requires positive learning rate and two betas in [0,1]')
        if not math.isfinite(weight_decay) or weight_decay < 0:
            raise ValueError('GSQ Lion requires finite nonnegative weight decay')
        super().__init__(params, {'lr': lr, 'betas': betas, 'weight_decay': weight_decay})

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = group['betas']
            for parameter in group['params']:
                gradient = parameter.grad
                if gradient is None:
                    continue
                if gradient.is_sparse:
                    raise ValueError('GSQ Lion requires dense gradients')
                state = self.state[parameter]
                if 'exp_avg' not in state:
                    state['exp_avg'] = torch.zeros_like(parameter)
                momentum = state['exp_avg']
                decay = 1-group['lr']*group['weight_decay']
                chunk = max(1, _OPTIMIZER_CHUNK_BYTES // parameter.element_size())
                if (parameter.numel() > chunk
                        and parameter.is_contiguous()
                        and momentum.is_contiguous() and gradient.is_contiguous()):
                    # Lion needs a temporary copy of momentum to compute the
                    # update direction. Bound that copy to a 16 MiB slice and
                    # apply the same elementwise arithmetic to parameter and
                    # momentum slices, preserving every operation in order.
                    flat_parameter = parameter.view(-1)
                    flat_momentum = momentum.view(-1)
                    flat_gradient = gradient.view(-1)
                    for start in range(0, parameter.numel(), chunk):
                        stop = min(start+chunk, parameter.numel())
                        direction = (
                            flat_momentum[start:stop].clone().mul_(beta1)
                            .add(flat_gradient[start:stop], alpha=1-beta1).sign_()
                        )
                        flat_parameter[start:stop].mul_(decay)
                        flat_parameter[start:stop].add_(direction, alpha=-group['lr'])
                        flat_momentum[start:stop].mul_(beta2)
                        flat_momentum[start:stop].add_(
                            flat_gradient[start:stop], alpha=1-beta2,
                        )
                else:
                    direction = momentum.clone().mul_(beta1).add(gradient, alpha=1-beta1).sign_()
                    parameter.mul_(decay)
                    parameter.add_(direction, alpha=-group['lr'])
                    momentum.mul_(beta2).add_(gradient, alpha=1-beta2)
        return loss


LLAMA_STAGED_PROJECTIONS = ('self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj',
                            'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj')


def staged_projection_names(layer):
    """Resolve the seven staged projections to the names ``layer`` registers.

    Package-native Llama uses ``q/k/v/out`` and ``gate/up/down`` while
    Hugging Face checkpoints keep the legacy ``*_proj`` names. The legacy
    spelling is retained as a fallback so a malformed layer still fails at the
    original lookup instead of producing a misleading missing-role error.
    """
    from gptqmodel_torch.attention_keys import PROJECTION_ROLE_NAMES, resolve_projection_name

    attn = layer.self_attn
    mlp = layer.mlp
    names = []
    for role in ("q", "k", "v", "out"):
        names.append(
            f"self_attn.{resolve_projection_name(attn, role) or PROJECTION_ROLE_NAMES[role][-1]}"
        )
    for role in ("gate", "up", "down"):
        names.append(
            f"mlp.{resolve_projection_name(mlp, role) or PROJECTION_ROLE_NAMES[role][-1]}"
        )
    return tuple(names)


def resolve_projection_bits(bits, projections=LLAMA_STAGED_PROJECTIONS):
    """Normalize a uniform width or per-projection width map to ``{projection: bits}``.

    Non-uniform bit allocation (the output of a budget-constrained search such
    as RCO) is only actionable if a single block can be exported at different
    widths per projection, so this accepts either a single width applied to the
    supplied projections or an explicit mapping. Every requested projection
    must be known and every width must be on the staged scalar grid. The default
    preserves the Llama seven-projection public contract; model-driven callers
    pass the declared inventory from ``module_tree``.
    """
    if isinstance(bits, dict):
        unknown = set(bits)-set(projections)
        if unknown:
            raise ValueError(f'Unsupported staged GSQ projections for per-projection bits: {sorted(unknown)}')
        resolved = {}
        for name in projections:
            value = bits.get(name)
            if value is None:
                raise ValueError(f'Per-projection bits must cover {name}')
            if isinstance(value, bool) or not isinstance(value, int) or value not in (2, 3, 4):
                raise ValueError('Staged scalar GSQ supports W2/W3/W4 per projection')
            resolved[name] = value
        return resolved
    if isinstance(bits, bool) or not isinstance(bits, int) or bits not in (2, 3, 4):
        raise ValueError('Staged model quantization supports W2/W3/W4')
    return dict.fromkeys(projections, bits)


def projection_bits_for_budget(param_counts, targets, *, low=2, high=3):
    """Greedy per-projection widths that hit a target average bit width exactly.

    ``targets`` are fractional budgets such as the paper's 2.37 and 2.62 bits
    per parameter. Everything starts at ``low`` and projections are promoted to
    ``high`` largest-first until the parameter-weighted average reaches the
    target. With equal-width projections this reproduces the paper's ``16 *
    (target - 2)`` promoted layers exactly.
    """
    if not param_counts:
        raise ValueError('A budget schedule requires nonempty parameter counts')
    total = sum(param_counts.values())
    if total <= 0:
        raise ValueError('A budget schedule requires positive parameter counts')
    plan = {}
    for target in targets:
        if not (low <= target <= high):
            raise ValueError(f'Target {target} is outside the W{low}/W{high} interpolation range')
        remaining = (target-low)*total
        widths = dict.fromkeys(param_counts, low)
        for name, count in sorted(param_counts.items(), key=lambda item: (-item[1], item[0])):
            if count > remaining:
                # This block is too large for what is left; a smaller block may
                # still fit, so keep scanning instead of abandoning the budget.
                continue
            widths[name] = high
            remaining -= count
        plan[target] = widths
    return plan


def scalar_training_candidates(weight, scales, group_size, *, bits, std=.01, strength=6., noise,
                               logits_dtype=None):
    """Prepare the pinned author's W2 or W3/W4 initialization with explicit noise.

    ``weight`` is the already quantized initializer, not the dense teacher.
    Returned candidates are unscaled; invalid local shifts must stay masked.
    """
    if bits not in (2, 3, 4) or isinstance(bits, bool):
        raise ValueError('Staged scalar GSQ currently requires W2, W3 or W4')
    if (weight.ndim != 2 or not weight.is_floating_point() or not torch.isfinite(weight).all()
            or isinstance(group_size, bool) or not isinstance(group_size, int) or group_size <= 0):
        raise ValueError('GSQ initializer requires finite rank-2 weights and positive group size')
    rows, columns = weight.shape
    groups = torch.arange(columns, device=weight.device) // group_size
    if (scales.shape != (rows, (columns+group_size-1)//group_size) or scales.device != weight.device
            or not torch.isfinite(scales).all() or (scales == 0).any()):
        raise ValueError('GSQ initializer requires matching nonzero finite scales')
    choices = 4 if bits == 2 else 5
    if (noise.shape != (choices, rows, columns) or noise.device != weight.device
            or not torch.isfinite(noise).all()):
        raise ValueError('GSQ initializer noise must match candidate geometry and be finite')
    if logits_dtype is not None and not isinstance(logits_dtype, torch.dtype):
        raise TypeError('GSQ initializer logits dtype must be a torch dtype')
    with torch.no_grad():
        if bits == 2:
            levels = torch.arange(-2, 2, dtype=weight.dtype, device=weight.device)
            candidates = levels[:, None, None].expand(4, rows, columns)
            valid = torch.ones_like(candidates, dtype=torch.bool)
            initial_dtype = torch.promote_types(weight.dtype, scales.dtype)
            prior_dtype = torch.promote_types(initial_dtype, candidates.dtype)
            work_dtype = torch.promote_types(noise.dtype, prior_dtype)
            target_dtype = work_dtype if logits_dtype is None else logits_dtype
            logits = torch.empty_like(noise, dtype=target_dtype)
            chunk_rows = _relaxation_chunk_rows(rows, columns, choices)
            for start in range(0, rows, chunk_rows):
                stop = min(rows, start + chunk_rows)
                chunk_initial = (
                    weight[start:stop] / scales[start:stop][:, groups]
                )
                prior = torch.empty(
                    (4, stop-start, columns), dtype=prior_dtype, device=weight.device,
                )
                for choice in range(4):
                    torch.sub(chunk_initial, levels[choice], out=prior[choice])
                    prior[choice].square_()
                    prior[choice].mul_(-.5)
                prior.sub_(prior.mean(0, keepdim=True))
                prior.mul_(strength)
                prior = noise[:, start:stop] + prior
                prior.mul_(std)
                logits[:, start:stop].copy_(prior)
            stored_initial = None
        else:
            candidates = torch.empty(
                (5, rows, columns), dtype=torch.promote_types(weight.dtype, scales.dtype),
                device=weight.device,
            )
            valid = torch.empty(candidates.shape, dtype=torch.bool, device=candidates.device)
            stored_initial = torch.empty_like(weight, dtype=candidates.dtype)
            shifts = torch.arange(-2, 3, dtype=weight.dtype, device=weight.device)
            low, high = -(2**(bits-1)), 2**(bits-1)-1
            prior_dtype = weight.dtype
            work_dtype = torch.promote_types(noise.dtype, prior_dtype)
            target_dtype = work_dtype if logits_dtype is None else logits_dtype
            logits = torch.empty_like(noise, dtype=target_dtype)
            prior_values = -.5*shifts.square()
            chunk_rows = _relaxation_chunk_rows(rows, columns, choices)
            for start in range(0, rows, chunk_rows):
                stop = min(rows, start + chunk_rows)
                chunk_initial = weight[start:stop] / scales[start:stop][:, groups]
                stored_initial[start:stop].copy_(chunk_initial)
                chunk_candidates = chunk_initial.unsqueeze(0) + shifts[:, None, None]
                candidates[:, start:stop].copy_(chunk_candidates)
                chunk_valid = torch.empty(
                    chunk_candidates.shape, dtype=torch.bool, device=weight.device,
                )
                for choice in range(5):
                    chunk_valid[choice].copy_(chunk_candidates[choice] >= low)
                    chunk_valid[choice].logical_and_(chunk_candidates[choice] <= high)
                if not chunk_valid.any(0).all():
                    raise ValueError('GSQ initializer is outside the signed scalar grid')
                valid[:, start:stop].copy_(chunk_valid)
                weighted = torch.zeros(
                    (stop-start, columns), dtype=prior_values.dtype, device=weight.device,
                )
                for choice in range(5):
                    weighted.add_(prior_values[choice] * chunk_valid[choice])
                mean = weighted / chunk_valid.sum(0)
                for choice in range(5):
                    prior = prior_values[choice] - mean
                    prior.mul_(strength)
                    prior = noise[choice, start:stop] + prior
                    prior.mul_(std)
                    logits[choice, start:stop].copy_(prior)
    return {'candidates': candidates.detach(), 'valid': valid, 'group_index': groups,
            'logits': logits.detach(), 'scales': scales.float().detach().clone(),
            'initial': stored_initial}


class GSQScalarTrainingModule(torch.nn.Module):
    """Trainable scalar assignments and group scales for staged reconstruction.

    This module owns weights only; the caller supplies the actual attention or
    block objective. No per-projection hard-loss guard substitutes for that loss.
    """

    def __init__(self, weight, scales, group_size, *, bits, noise, std=.01, strength=6., logits_dtype=None):
        super().__init__()
        self.group_size = group_size
        target_dtype = logits_dtype or weight.dtype
        prepared = scalar_training_candidates(weight, scales, group_size, bits=bits,
                                               noise=noise, std=std, strength=strength,
                                               logits_dtype=target_dtype)
        self.register_buffer('initial', prepared['initial'])
        self.logits = torch.nn.Parameter(prepared['logits'])
        self.scales = torch.nn.Parameter(prepared['scales'])
        for name in ('candidates', 'valid', 'group_index'):
            self.register_buffer(name, prepared[name])

    def forward(self, *, uniform, temperature, multiplier, trusted_uniform=False):
        if trusted_uniform:
            from .gsq_cuda_relaxation import cuda_relaxed_scalar_weights

            fast = cuda_relaxed_scalar_weights(
                self.logits, self.scales, self.initial, self.valid, uniform,
                self.group_size, temperature, multiplier)
            if fast is not None:
                return fast
        candidates = self.candidates
        if self.initial is not None:
            candidates = torch.arange(-2, 3, device=candidates.device, dtype=candidates.dtype)[:, None, None]
            candidates = candidates.expand_as(self.candidates)
        # group_index is built as arange(columns)//group_size, so the scale
        # gradient can reduce as a segment sum instead of a colliding scatter.
        contiguous = (
            self.group_size
            if self.group_index.shape[0] == self.candidates.shape[-1]
            and self.group_index.shape[0] % self.group_size == 0 else None
        )
        return relaxed_scalar_weights(self.logits, self.scales, candidates, self.group_index,
                                      uniform=uniform, temperature=temperature, multiplier=multiplier,
                                      initial=self.initial, contiguous_group_size=contiguous,
                                      valid=self.valid)

    @torch.no_grad()
    def hard_weight(self):
        rows, columns = self.logits.shape[-2:]
        choices = self.logits.shape[0]
        output = torch.empty(
            (rows, columns), dtype=self.candidates.dtype, device=self.logits.device,
        )
        per_row = max(1, choices * columns * self.logits.element_size())
        chunk_rows = max(1, min(rows, _RELAXATION_CHUNK_BYTES // per_row))
        for start in range(0, rows, chunk_rows):
            stop = min(rows, start+chunk_rows)
            selected = self.logits[:, start:stop].masked_fill(
                ~self.valid[:, start:stop], -torch.inf,
            ).argmax(0, keepdim=True)
            assignments = self.candidates[:, start:stop].gather(0, selected).squeeze(0)
            scales = self.scales[start:stop][:, self.group_index].to(assignments.dtype)
            output[start:stop].copy_(assignments * scales)
        return output

    def optimizer_groups(self, *, assignment_lr, scale_lr, weight_decay):
        return [{'params': [self.logits], 'lr': assignment_lr, 'weight_decay': weight_decay},
                {'params': [self.scales], 'lr': scale_lr, 'weight_decay': 0.}]


def _stage_mse_loss(student, teacher):
    """Mean squared error reduced in FP32.

    An FP16 residual of a few hundred already squares past the dtype maximum,
    so a low-precision reduction turns a finite reconstruction into `inf` and
    poisons the stage update. Only the reduction is widened; the forward stays
    in the model dtype.
    """

    return torch.nn.functional.mse_loss(student.float(), teacher.float())


def reconstruction_stage_loss(module, args, kwargs, *, student_weights, teacher_weights=None, output_select=None,
                              output_mask=None, activation_checkpointing=False):
    """Evaluate an actual stage with differentiable weight substitutions.

    The caller chooses the stage module/output (linear, attention-to-MLP, or
    complete block) and supplies saved teacher attention weights when needed.
    Dense parameters are detached for both paths; only supplied student weights
    receive gradients. Functional substitution restores module state on errors.
    """
    parameters = {name: value.detach() for name, value in module.named_parameters()}
    buffers = {name: value.detach().clone() for name, value in module.named_buffers()}
    teacher_weights = {} if teacher_weights is None else teacher_weights
    for replacements in (student_weights, teacher_weights):
        for name, value in replacements.items():
            if name not in parameters or value.shape != parameters[name].shape:
                raise ValueError(f'GSQ stage replacement does not match parameter {name}')
    def match_parameter(name, value):
        parameter = parameters[name]
        if value.device != parameter.device or value.dtype != parameter.dtype:
            return value.to(device=parameter.device, dtype=parameter.dtype)
        return value

    teacher_state = {**parameters, **{name: match_parameter(name, value.detach())
                                      for name, value in teacher_weights.items()}}
    with torch.no_grad():
        teacher = torch.func.functional_call(module, (teacher_state, buffers), args, kwargs)
        teacher = teacher if output_select is None else output_select(teacher)
    student_state = {**parameters, **{name: match_parameter(name, value) for name, value in student_weights.items()}}
    student = _student_forward(module, student_state, buffers, args, kwargs, activation_checkpointing)
    student = student if output_select is None else output_select(student)
    if not isinstance(student, torch.Tensor) or not isinstance(teacher, torch.Tensor):
        raise ValueError('GSQ stage requires tensor outputs or an output selector')
    if output_mask is not None:
        if (not isinstance(output_mask, torch.Tensor) or output_mask.dtype != torch.bool
                or output_mask.shape != student.shape[:-1] or output_mask.device != student.device
                or not output_mask.any()):
            raise ValueError('GSQ output mask must select valid tokens with an aligned boolean tensor')
        # Select before subtraction: excluded padding cannot affect the loss
        # denominator or introduce nonfinite arithmetic into reconstruction.
        student, teacher = student[output_mask], teacher[output_mask]
    return _stage_mse_loss(student, teacher)


def _student_forward(module, state, buffers, args, kwargs, activation_checkpointing):
    if not activation_checkpointing or not torch.is_grad_enabled():
        return torch.func.functional_call(module, (state, buffers), args, kwargs)
    from torch.utils.checkpoint import checkpoint

    names = tuple(state)

    def forward(*values):
        return torch.func.functional_call(module, (dict(zip(names, values)), buffers), args, kwargs)

    return checkpoint(forward, *state.values(), use_reentrant=False)


def reconstruction_stage_student_loss(module, args, kwargs, *, student_weights,
                                      teacher, output_mask=None, activation_checkpointing=False):
    """Evaluate only the trainable path against an exact cached teacher output."""
    parameters = {name: value.detach() for name, value in module.named_parameters()}
    buffers = {name: value.detach().clone() for name, value in module.named_buffers()}
    for name, value in student_weights.items():
        if name not in parameters or value.shape != parameters[name].shape:
            raise ValueError(f'GSQ stage replacement does not match parameter {name}')
    student_state = {**parameters}
    for name, value in student_weights.items():
        parameter = parameters[name]
        student_state[name] = value.to(
            device=parameter.device, dtype=parameter.dtype,
        ) if value.device != parameter.device or value.dtype != parameter.dtype else value
    student = _student_forward(module, student_state, buffers, args, kwargs, activation_checkpointing)
    if not isinstance(student, torch.Tensor) or not isinstance(teacher, torch.Tensor):
        raise TypeError('GSQ cached stage requires tensor student and teacher outputs')
    if student.shape != teacher.shape or student.device != teacher.device:
        raise ValueError('GSQ cached teacher output does not match the student stage')
    if output_mask is not None:
        if (not isinstance(output_mask, torch.Tensor) or output_mask.dtype != torch.bool
                or output_mask.shape != student.shape[:-1] or output_mask.device != student.device
                or not output_mask.any()):
            raise ValueError('GSQ output mask must select valid tokens with an aligned boolean tensor')
        student, teacher = student[output_mask], teacher[output_mask]
    return _stage_mse_loss(student, teacher)


def reconstruction_cached_llama_mlp_loss(layer, batch, student_weights, *, activation_checkpointing=False):
    """Train only the changing MLP against an exact fixed-block cache."""
    residual, teacher = batch
    from .gsq_cuda_relaxation import cuda_rms_norm

    norm = resolve_post_attn_layernorm(layer)
    norm_input = cuda_rms_norm(residual, norm.weight, norm.variance_epsilon)
    if norm_input is None:
        norm_input = norm(residual)
    from gptqmodel_torch.attention_keys import PROJECTION_ROLE_NAMES, resolve_projection_name

    names = tuple(
        resolve_projection_name(layer.mlp, role) or PROJECTION_ROLE_NAMES[role][-1]
        for role in ("gate", "up", "down")
    )
    if set(student_weights) != {f'mlp.{name}.weight' for name in names}:
        raise ValueError('GSQ cached MLP replacement does not match the layer')
    projections = [getattr(layer.mlp, name) for name in names]
    weights = []
    for name, projection in zip(names, projections):
        value = student_weights[f'mlp.{name}.weight']
        if value.shape != projection.weight.shape:
            raise ValueError('GSQ cached MLP replacement shape differs')
        weights.append(value.to(device=projection.weight.device, dtype=projection.weight.dtype))
    def forward(inputs, gate_weight, up_weight, down_weight):
        gate = torch.nn.functional.linear(inputs, gate_weight, projections[0].bias)
        up = torch.nn.functional.linear(inputs, up_weight, projections[1].bias)
        hidden = layer.mlp.act_fn(gate)*up
        return residual + torch.nn.functional.linear(hidden, down_weight, projections[2].bias)

    if activation_checkpointing and torch.is_grad_enabled():
        from torch.utils.checkpoint import checkpoint

        student = checkpoint(forward, norm_input, *weights, use_reentrant=False)
    else:
        student = forward(norm_input, *weights)
    if student.shape != teacher.shape or student.device != teacher.device:
        raise ValueError('GSQ cached MLP target does not match the student')
    return _stage_mse_loss(student, teacher)


def cache_llama_stage_targets(stage, batches, teacher_weights, *, mode, directory, cache_device='cpu'):
    """Precompute fixed teacher results with the original microbatch geometry."""
    if mode not in ('attention', 'mlp'):
        raise ValueError('Invalid GSQ fixed-target cache mode')
    directory = None if directory is None else Path(directory)
    parameters = {name: value.detach() for name, value in stage.named_parameters()}
    for name, value in teacher_weights.items():
        if name not in parameters or value.shape != parameters[name].shape:
            raise ValueError('GSQ fixed-target teacher replacement does not match the stage')
        parameter = parameters[name]
        parameters[name] = value.detach().to(device=parameter.device, dtype=parameter.dtype)
    attn = LlamaGSQAttnStage(stage) if mode == 'mlp' else None
    files = []
    with torch.no_grad():
        for batch_index in range(len(batches)):
            microbatch_files = []
            packed_batch = []
            for microbatch_index, ((inputs, kwargs, mask), _) in enumerate(batches[batch_index]):
                if mask is not None:
                    raise ValueError('GSQ fixed-target cache requires complete fixed-length documents')
                buffers = {name: value.detach().clone() for name, value in stage.named_buffers()}
                teacher = torch.func.functional_call(stage, (parameters, buffers), (inputs,), kwargs)
                if mode == 'attention':
                    payload = teacher.detach().to(cache_device)
                    path = payload if directory is None else directory/f'{batch_index:05d}-{microbatch_index:03d}.pt'
                    if directory is not None:
                        torch.save(payload, path)
                    microbatch_files.append(path)
                else:
                    residual = attn(inputs, **kwargs)
                    payload = torch.stack((residual, teacher)).detach().to(cache_device)
                    packed_batch.append(payload)
            if mode == 'attention':
                files.append(tuple(microbatch_files))
            else:
                path = tuple(packed_batch) if directory is None else directory/f'{batch_index:05d}.pt'
                if directory is not None:
                    same_shape = all(item.shape == packed_batch[0].shape for item in packed_batch)
                    torch.save(torch.stack(packed_batch) if same_shape else tuple(packed_batch), path)
                files.append(path)
    return files


def train_stage_update(quantizers, optimizer, microbatches, objective, *, generator,
                       temperature, multiplier, uniforms=None, static_gradients=False,
                       distributed=None):
    """One accumulated staged update; objective(batch, weights) returns mean MSE.

    Microbatches are (batch, element_count) pairs. Counts describe reconstructed
    output elements, so partial batches contribute proportionally. Unlike the
    pinned author's floor-division loop, no remainder is silently discarded.
    """
    microbatches = list(microbatches)
    if not microbatches or any(isinstance(count, bool) or not isinstance(count, int) or count <= 0
                              for _, count in microbatches):
        raise ValueError('GSQ accumulation requires positive output element counts')
    total = sum(count for _, count in microbatches)
    optimizer.zero_grad(set_to_none=not static_gradients)
    reported = None
    finite = torch.ones((), dtype=torch.bool, device=next(iter(quantizers.values())).logits.device)
    try:
        for microbatch_index, (batch, count) in enumerate(microbatches):
            weights = {}
            for name, quantizer in quantizers.items():
                uniform = (
                    uniforms[microbatch_index][name]
                    if uniforms is not None else torch.rand(
                        quantizer.logits.shape, dtype=quantizer.logits.dtype,
                        device=quantizer.logits.device, generator=generator,
                    )
                )
                weights[name] = quantizer(
                    uniform=uniform, temperature=temperature,
                    multiplier=multiplier, trusted_uniform=uniforms is None,
                )
            loss = objective(batch, weights)
            if loss.ndim != 0:
                raise ValueError('GSQ stage objective must be a scalar')
            finite.logical_and_(torch.isfinite(loss))
            fraction = count/total
            (loss*fraction).backward()
            contribution = loss.detach()*fraction
            reported = contribution if reported is None else reported+contribution
        if distributed is not None:
            reported = distributed.reduce_update(optimizer, reported, total)
        gradients = [
            parameter.grad
            for group in optimizer.param_groups
            for parameter in group['params']
            if parameter.grad is not None
        ]
        if gradients and all(
            gradient.is_cuda and gradient.dtype in (torch.float16, torch.float32)
            and not gradient.is_sparse
            for gradient in gradients
        ):
            # GSQ's logits and scales are dense CUDA tensors. The AMP
            # multi-tensor primitive checks the whole list in one pass; an
            # inverse scale of one leaves every gradient byte unchanged.
            state = getattr(optimizer, '_gsq_finite_state', None)
            if state is None or state[0].device != finite.device:
                state = (
                    torch.zeros((), dtype=torch.float32, device=finite.device),
                    torch.ones((), dtype=torch.float32, device=finite.device),
                )
                optimizer._gsq_finite_state = state
            found_inf, inverse_scale = state
            found_inf.zero_()
            torch._amp_foreach_non_finite_check_and_unscale_(
                gradients, found_inf, inverse_scale,
            )
            finite.logical_and_(found_inf == 0)
        else:
            for gradient in gradients:
                finite.logical_and_(torch.isfinite(gradient).all())
        # A device-side assert poisons the CUDA context: every later operation
        # on that device fails, so a bad training step becomes unrecoverable.
        # Read the accumulated flag once and raise a Python error instead.
        if distributed is not None:
            distributed.check_finite(finite)
        elif not bool(finite):
            raise RuntimeError('GSQ stage objective or gradient is nonfinite')
        optimizer.step()
    except Exception:
        optimizer.zero_grad(set_to_none=True)
        raise
    return reported


def _hard_stage_weights(quantizers, *, dtype=None):
    """Materialize one reusable set of deterministic hard stage weights."""
    weights = {
        name: (
            quantizer.hard_weight_for_evaluation()
            if hasattr(quantizer, "hard_weight_for_evaluation")
            else quantizer.hard_weight()
        )
        for name, quantizer in quantizers.items()
    }
    return (
        weights if dtype is None else
        {name: value.to(dtype) for name, value in weights.items()}
    )


def evaluate_hard_stage(quantizers, batches, objective, *, weights=None, distributed=None):
    """Measure deterministic hard assignments over the complete stage dataset."""
    import logging
    import time

    # Candidate banks validate every serialized payload when they are built.
    # Their training-only materializer can therefore avoid repeating the much
    # more expensive pack/unpack legality audit at every held-out checkpoint.
    # Public/export materialization deliberately continues to use hard_weight.
    if weights is None:
        weights = _hard_stage_weights(quantizers)
    elif set(weights) != set(quantizers):
        raise ValueError('GSQ hard stage weights do not match quantizers')
    losses = []
    counts = []
    elements = 0
    progress_at = time.monotonic()+60
    for batch_index in range(len(batches)):
        for batch, count in batches[batch_index]:
            loss = objective(batch, weights)
            if loss.ndim != 0:
                raise ValueError('GSQ hard stage objective must be a finite scalar')
            losses.append(loss.detach())
            counts.append(count)
            elements += count
        if time.monotonic() >= progress_at:
            logging.getLogger(__name__).info(
                'GSQ hard-stage evaluation batches=%d/%d',
                batch_index+1,
                len(batches),
            )
            progress_at = time.monotonic()+60
    if not elements:
        raise ValueError('GSQ hard stage evaluation requires output elements')
    # Transfer all scalar losses together. Converting every microbatch loss to
    # ``float`` above would serialize the CUDA stream once per microbatch. The
    # CPU weighted sum retains the historical binary64 operation order.
    loss_values = torch.stack(losses).cpu().tolist()
    if distributed is None and not all(math.isfinite(value) for value in loss_values):
        raise ValueError('GSQ hard stage objective must be a finite scalar')
    value = sum(value*count for value, count in zip(loss_values, counts))/elements
    return value if distributed is None else distributed.mean_loss(value, elements)


class LlamaGSQAttnStage(torch.nn.Module):
    """Llama author objective: residual plus attention, before post-attention norm."""

    def __init__(self, decoder_layer):
        super().__init__()
        self.input_layernorm = decoder_layer.input_layernorm
        self.self_attn = decoder_layer.self_attn

    def forward(self, hidden_states, **kwargs):
        if kwargs.get('use_cache', False) or kwargs.get('cache') is not None:
            raise ValueError('GSQ reconstruction requires cache-free attention')
        output, _ = self.self_attn(self.input_layernorm(hidden_states), **kwargs)
        return hidden_states+output


class LlamaGSQMLPStage(torch.nn.Module):
    """Llama MLP objective beginning at the fixed post-attention residual."""

    def __init__(self, decoder_layer):
        super().__init__()
        self.post_attn_layernorm = resolve_post_attn_layernorm(decoder_layer)
        self.mlp = decoder_layer.mlp

    def forward(self, hidden_states):
        return hidden_states + self.mlp(self.post_attn_layernorm(hidden_states))


def stage_learning_rate(step, total_steps, *, base_lr, warmup_steps=0, min_lr=0., decay='linear'):
    """Pinned author's scheduler, applied before the corresponding Lion update."""
    if total_steps < 1 or not 0 <= step < total_steps or not 0 <= warmup_steps < total_steps:
        raise ValueError('GSQ learning-rate schedule has invalid step or warmup bounds')
    if decay not in ('linear', 'cosine', 'constant') or not 0 <= min_lr <= 1:
        raise ValueError('GSQ learning-rate decay or minimum fraction is invalid')
    if step < warmup_steps:
        return base_lr*(min_lr+(1-min_lr)*step/warmup_steps)
    if decay == 'constant':
        return base_lr
    remaining = total_steps-1-warmup_steps
    fraction = (step-warmup_steps)/remaining if remaining else 1.
    factor = 1-fraction if decay == 'linear' else .5*(1+math.cos(math.pi*fraction))
    return base_lr*(min_lr+(1-min_lr)*factor)


def fit_reconstruction_stage(quantizers, batches, objective, *, epochs, seed=7,
                             assignment_lr=2e-4, scale_lr=1e-4, weight_decay=1., betas=(.9, .95),
                             temperature=(2., .5), multiplier=(10., 50.), warmup_steps=0,
                             min_lr=0., decay='linear', optimizer='lion',
                             validation_batches=None, restore_best=None,
                             fp32_tail_epochs=0, validation_start_epoch=0,
                             export_weights=True,
                             reuse_best_hard_weights=False,
                             hard_weight_dtype=None, distributed=None):
    """Train one stage with an optional held-out guard and hard-weight export.

    Each batch contains (microbatch, output_element_count) entries. The caller
    owns capture, teacher state and stage ordering. When validation batches are
    supplied, hard checkpoints are selected only on that disjoint objective.
    Epochs shuffle whole batches, as in the author trainer, using private RNG.
    ``validation_start_epoch`` can defer per-epoch hard checkpoints while the
    initial held-out baseline remains eligible for restoration.
    ``export_weights=False`` avoids a redundant dense materialization when the
    caller exports the quantizer's legal payload directly.
    """
    if not quantizers or not batches or isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise ValueError('GSQ stage fitting requires quantizers, batches and positive epochs')
    if restore_best is None:
        # Auto: the held-out guard is free whenever the caller already captured
        # validation batches, so select the best epoch instead of blindly keeping
        # the last one. Callers without held-out data keep the previous contract.
        restore_best = bool(validation_batches)
    elif not isinstance(restore_best, bool):
        raise TypeError('GSQ restore_best must be a boolean or None for automatic selection')
    if restore_best and not validation_batches:
        raise ValueError('GSQ restore_best requires nonempty held-out validation batches')
    if (isinstance(fp32_tail_epochs, bool) or not isinstance(fp32_tail_epochs, int)
            or not 0 <= fp32_tail_epochs <= epochs):
        raise ValueError('GSQ FP32 tail epochs must be an integer in [0, epochs]')
    if fp32_tail_epochs and any(not hasattr(quantizer, 'training_dtype')
                               for quantizer in quantizers.values()):
        raise ValueError('GSQ FP32 tail requires quantizers with a training dtype')
    if (isinstance(validation_start_epoch, bool)
            or not isinstance(validation_start_epoch, int)
            or not 0 <= validation_start_epoch < epochs):
        raise ValueError('GSQ validation start epoch must be an integer in [0, epochs)')
    if not isinstance(export_weights, bool):
        raise ValueError('GSQ export_weights must be boolean')
    if not isinstance(reuse_best_hard_weights, bool):
        raise TypeError('GSQ best hard-weight reuse control must be boolean')
    if hard_weight_dtype is not None and not isinstance(hard_weight_dtype, torch.dtype):
        raise TypeError('GSQ hard-weight dtype must be a torch dtype or None')
    import time

    started = time.perf_counter()
    if distributed is not None:
        distributed.sync_quantizers(quantizers)
    initial_hard_weights = _hard_stage_weights(
        quantizers, dtype=hard_weight_dtype,
    )
    hard_loss_before = evaluate_hard_stage(
        quantizers, batches, objective, weights=initial_hard_weights, distributed=distributed,
    )
    validation_hard_loss_before = (
        evaluate_hard_stage(
            quantizers, validation_batches, objective,
            weights=initial_hard_weights, distributed=distributed,
        )
        if validation_batches else None
    )
    best_hard_weights = (
        initial_hard_weights
        if restore_best and reuse_best_hard_weights else None
    )
    if best_hard_weights is None:
        del initial_hard_weights

    def parameter_snapshot(snapshot=None):
        if snapshot is not None:
            for quantizer_name, quantizer in quantizers.items():
                parameters = dict(quantizer.named_parameters())
                target = snapshot[quantizer_name]
                if parameters.keys() != target.keys():
                    raise RuntimeError('GSQ parameter snapshot structure changed during training')
                for parameter_name, parameter in parameters.items():
                    target[parameter_name].copy_(parameter.detach())
            return snapshot
        return {
            quantizer_name: {
                parameter_name: parameter.detach().clone()
                for parameter_name, parameter in quantizer.named_parameters()
            }
            for quantizer_name, quantizer in quantizers.items()
        }

    best_validation_loss = validation_hard_loss_before
    best_epoch = -1
    best_parameters = parameter_snapshot() if restore_best else None
    groups = []
    for quantizer in quantizers.values():
        groups.extend(quantizer.optimizer_groups(assignment_lr=assignment_lr, scale_lr=scale_lr,
                                                weight_decay=weight_decay))
    if optimizer not in ('lion', 'adamw'):
        raise ValueError('GSQ optimizer must be lion or adamw')
    optimizer = (GSQLion(groups, betas=betas) if optimizer == 'lion' else
                 torch.optim.AdamW(groups, betas=betas, eps=1e-8, foreach=False, fused=False))
    initial_lrs = [group['lr'] for group in optimizer.param_groups]
    device = next(iter(quantizers.values())).logits.device
    sampling_rng = torch.Generator(device=device).manual_seed(
        seed if distributed is None else distributed.seed(seed))
    shuffle_rng = torch.Generator().manual_seed(seed)
    total_steps = epochs*len(batches)
    history = []
    validation_history = []
    progress_at = time.monotonic()+60
    for epoch in range(epochs):
        if fp32_tail_epochs and epoch == epochs-fp32_tail_epochs:
            for quantizer in quantizers.values():
                quantizer.training_dtype = torch.float32
        from .gsq_batching import iter_gsq_training_batches

        order = torch.randperm(len(batches), generator=shuffle_rng).tolist()
        for index, microbatches in iter_gsq_training_batches(batches, order):
            step = len(history)
            tau, kappa = sampling_schedule(step, total_steps, temperature=temperature, multiplier=multiplier)
            learning_rates = [
                stage_learning_rate(
                    step, total_steps, base_lr=base_lr,
                    warmup_steps=warmup_steps, min_lr=min_lr, decay=decay,
                )
                for base_lr in initial_lrs
            ]
            for group, learning_rate in zip(optimizer.param_groups, learning_rates):
                group['lr'] = learning_rate
            loss = train_stage_update(
                quantizers, optimizer, microbatches, objective,
                generator=sampling_rng, temperature=tau, multiplier=kappa, distributed=distributed,
            )
            if step == 0 or (step+1) % 100 == 0 or step+1 == total_steps or time.monotonic() >= progress_at:
                import logging

                logging.getLogger(__name__).info("GSQ stage update %d/%d loss=%g", step+1, total_steps, loss)
                progress_at = time.monotonic()+60
            history.append({
                'epoch': epoch, 'step': step, 'batch': index,
                'loss': loss,
                'temperature': tau, 'multiplier': kappa,
                'learning_rates': learning_rates,
            })
        if validation_batches and epoch >= validation_start_epoch:
            materialize_checkpoint_weights = (
                hard_weight_dtype is not None
                or (restore_best and reuse_best_hard_weights)
            )
            checkpoint_weights = (
                _hard_stage_weights(quantizers, dtype=hard_weight_dtype)
                if materialize_checkpoint_weights else None
            )
            validation_loss = evaluate_hard_stage(
                quantizers, validation_batches, objective,
                weights=checkpoint_weights, distributed=distributed,
            )
            validation_history.append({'epoch': epoch, 'hard_loss': validation_loss})
            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                best_epoch = epoch
                if restore_best:
                    best_parameters = parameter_snapshot(best_parameters)
                    if reuse_best_hard_weights:
                        best_hard_weights = checkpoint_weights
    # Preserve the public CPU-scalar history with one device transfer instead
    # of one synchronizing scalar conversion per optimizer update.
    history_losses = torch.stack([entry['loss'] for entry in history]).cpu().tolist()
    for entry, loss in zip(history, history_losses):
        entry['loss'] = loss
    if restore_best:
        with torch.no_grad():
            for quantizer_name, quantizer in quantizers.items():
                parameters = dict(quantizer.named_parameters())
                for parameter_name, value in best_parameters[quantizer_name].items():
                    parameters[parameter_name].copy_(value)
    result = {'weights': (
                      {name: quantizer.hard_weight().detach().clone()
                       for name, quantizer in quantizers.items()}
                      if export_weights else None
                  ),
                  'scales': {name: quantizer.scales.detach().clone() for name, quantizer in quantizers.items()},
                  'history': history, 'hard_loss_before': hard_loss_before}
    final_hard_weights = (
        best_hard_weights
        if restore_best and reuse_best_hard_weights else
        _hard_stage_weights(quantizers, dtype=hard_weight_dtype)
    )
    result['hard_loss_after'] = evaluate_hard_stage(
        quantizers, batches, objective, weights=final_hard_weights, distributed=distributed,
    )
    result['hard_loss_delta'] = result['hard_loss_after']-hard_loss_before
    result['validation_history'] = validation_history
    result['validation_hard_loss_before'] = validation_hard_loss_before
    if not validation_batches:
        result['validation_hard_loss_after'] = None
    elif restore_best:
        result['validation_hard_loss_after'] = best_validation_loss
    else:
        result['validation_hard_loss_after'] = evaluate_hard_stage(
            quantizers, validation_batches, objective,
            weights=final_hard_weights, distributed=distributed,
        )
    del final_hard_weights
    result['best_validation_hard_loss'] = best_validation_loss
    result['best_validation_epoch'] = best_epoch
    result['restored_best_validation_checkpoint'] = bool(restore_best)
    result['fp32_tail_epochs'] = fp32_tail_epochs
    result['validation_start_epoch'] = validation_start_epoch
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    result['elapsed_seconds'] = time.perf_counter()-started
    return result


def fit_llama_stages(layer, initializers, batches, *, bits, group_size, epochs, seed=7,
                     qk_steps=2000, qk_damp_percent=.01, reinitialize_mlp=True, initializer='gptq',
                     batch_size=1, microbatch_size=1, affine_initializers=False,
                     initialization_batches=None, validation_batches=None, distributed=None,
                     target_cache='none', activation_checkpointing=False,
                     projections=None, attention_projections=None, mlp_projections=None,
                     **training):
    """Fit a dense decoder block in the staged GSQ author order.

    Batches are (hidden_states, attention_kwargs) pairs without padding. Caller
    owns GPTQ initialization, disjoint data preparation, packing and evaluation.
    The source layer is never mutated. Returns its fitted copy and stage records.
    """
    import copy

    if initializer not in ('gptq', 'rtn'):
        raise ValueError('Unknown staged GPTQ initializer')
    if affine_initializers and reinitialize_mlp:
        raise ValueError('Affine staged fitting must retain supplied MLP initialization, not replace it with GPTQ')
    for value in (batch_size, microbatch_size):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError('GSQ batch sizes must be positive integers')
    if microbatch_size > batch_size:
        raise ValueError('GSQ microbatch size exceeds optimizer batch size')
    if distributed is not None:
        if batch_size % distributed.world_size or microbatch_size > batch_size // distributed.world_size:
            raise ValueError('GSQ global batch must divide world size and local batch must fit a microbatch')
        batch_size //= distributed.world_size
    attention_implementation = layer.self_attn.config._attn_implementation
    if attention_implementation not in ('eager', 'sdpa'):
        raise ValueError('Staged GSQ requires eager or SDPA decoder attention')
    if target_cache not in ('none', 'cpu', 'device'):
        raise ValueError('GSQ target cache must be none, cpu or device')
    if target_cache != 'none' and attention_implementation != 'sdpa':
        raise ValueError('GSQ memory target caching requires SDPA')
    device = next(layer.parameters()).device
    if attention_implementation == 'sdpa':
        for source in (batches, initialization_batches, validation_batches):
            if source is None:
                continue
            fixed_length = getattr(source, 'fixed_sequence_length', None)
            lengths = {fixed_length} if fixed_length is not None else {hidden.shape[1] for hidden, _ in source}
            has_attention_mask = getattr(source, 'has_attention_mask', None)
            if has_attention_mask is None:
                has_attention_mask = any(kwargs.get('attention_mask') is not None for _, kwargs in source)
            if len(lengths) != 1 or has_attention_mask:
                raise ValueError('SDPA staged GSQ requires equal-length documents without explicit attention masks')
    if projections is None and attention_projections is None and mlp_projections is None:
        names = staged_projection_names(layer)
        attention_projections = names[:4]
        mlp_projections = names[4:]
    else:
        names = tuple(projections or staged_projection_names(layer))
        if attention_projections is None:
            attention_projections = names[:4]
        if mlp_projections is None:
            mlp_projections = names[len(attention_projections):]
        attention_projections = tuple(attention_projections)
        mlp_projections = tuple(mlp_projections)
        if not attention_projections or not mlp_projections:
            raise ValueError('Staged GSQ requires nonempty attention and MLP projection groups')
        grouped = tuple(attention_projections) + tuple(mlp_projections)
        if set(grouped) != set(names):
            raise ValueError('Staged GSQ projection groups must partition the declared inventory exactly')
    if set(initializers) != set(names) or not batches:
        raise ValueError('Dense-decoder GSQ requires an initializer for every declared projection and nonempty batches')
    width = resolve_projection_bits(bits, names)
    initializers = dict(initializers)
    initialization_batches = batches if initialization_batches is None else initialization_batches
    fitted = copy.deepcopy(layer).eval()
    records = {}

    def quantizer(name):
        nbits = width[name]
        # Training parameters stay in FP32 even when the model is FP16/BF16.
        # The sampling multiplier reaches hundreds and the backward scales the
        # logit gradient by `multiplier / temperature`; storing either in a
        # half-precision dtype overflows to inf/NaN on real Llama stages.
        # Q/K already used FP32 for this reason; every projection needs it for
        # a half-precision model to finish staged training.
        if affine_initializers:
            codes, scales, zeros = initializers[name]
            weight = codes.to(scales.dtype)
        else:
            weight, scales = initializers[name]
        count = 4 if nbits == 2 else 5
        rng = torch.Generator(device=weight.device).manual_seed(seed)
        noise = torch.randn((count, *weight.shape), dtype=weight.dtype, device=weight.device, generator=rng)
        if affine_initializers:
            from .gsq_training_affine import GSQAffineTrainingModule

            return GSQAffineTrainingModule(codes, scales, zeros, group_size, bits=nbits, noise=noise,
                                           logits_dtype=torch.float32)
        return GSQScalarTrainingModule(weight, scales, group_size, bits=nbits, noise=noise,
                                       logits_dtype=torch.float32)

    def run(stage_name, stage, selected, stage_batches, teacher=None, validation_stage_batches=None):
        quantizers = {name+'.weight': quantizer(name) for name in selected}
        from .gsq_batching import CachedLlamaStageBatches

        def disk_source(source):
            documents = getattr(source, 'documents', None)
            return getattr(getattr(documents, 'capture', None), 'directory', None)

        cache_targets = (attention_implementation == 'sdpa' and (target_cache != 'none' or
                         (disk_source(stage_batches) is not None and (validation_stage_batches is None or
                          disk_source(validation_stage_batches) is not None))))
        with ExitStack() as stack:
            if cache_targets:
                def cached(source, label):
                    directory = None
                    if target_cache == 'none':
                        parent = Path(disk_source(source)).parent
                        directory = stack.enter_context(TemporaryDirectory(
                            prefix=f'gsq-{stage_name}-{label}-', dir=parent))
                    files = cache_llama_stage_targets(stage, source, teacher, mode=stage_name,
                                                      directory=directory,
                                                      cache_device=device if target_cache == 'device' else 'cpu')
                    return CachedLlamaStageBatches(source, files, mode=stage_name, device=device)

                stage_batches = cached(stage_batches, 'train')
                if validation_stage_batches is not None:
                    validation_stage_batches = cached(validation_stage_batches, 'validation')

            def objective(batch, weights):
                checkpoint_options = {'activation_checkpointing': True} if activation_checkpointing else {}
                if cache_targets:
                    if stage_name == 'attention':
                        inputs, kwargs, mask, target = batch
                        return reconstruction_stage_student_loss(
                            stage, (inputs,), kwargs, student_weights=weights,
                            teacher=target, output_mask=mask, **checkpoint_options)
                    return reconstruction_cached_llama_mlp_loss(
                        stage, batch, weights, **checkpoint_options)
                inputs, kwargs, mask = batch
                return reconstruction_stage_loss(stage, (inputs,), kwargs, student_weights=weights,
                                                 teacher_weights=teacher, output_mask=mask,
                                                 **checkpoint_options)
            if training.get('restore_best') is True and not validation_stage_batches:
                raise ValueError(
                    'Staged GSQ restore_best=True requires held-out validation batches for every '
                    'reconstruction stage; supply validation_documents, leave restore_best unset '
                    'for automatic selection, or disable restore_best')
            result = fit_reconstruction_stage(quantizers, stage_batches, objective,
                                              epochs=epochs, seed=seed,
                                              validation_batches=validation_stage_batches,
                                              distributed=distributed, **training)
        if affine_initializers:
            result['zeros'] = {name: quant.zeros.detach().clone() for name, quant in quantizers.items()}
            result['codes'] = {name: quant.hard_codes().detach().clone() for name, quant in quantizers.items()}
        with torch.no_grad():
            for name in selected:
                fitted.get_submodule(name).weight.copy_(result['weights'][name+'.weight'])
        records[stage_name] = result

    # Keep names consistent with the containing block for functional replacement.
    qk_inputs = (initialization_batches.iter_hidden_batches()
                 if hasattr(initialization_batches, 'iter_hidden_batches') else
                 (hidden for hidden, _ in initialization_batches))
    def train_qk():
        factor, dead = prepare_qk_calibration_factor(
            qk_inputs, damp_percent=qk_damp_percent, device=device, transform=fitted.input_layernorm,
        )
        results = {}
        for name in attention_projections[:2]:
            projection = fitted.get_submodule(name)
            quant = quantizer(name)
            qk_option_names = (
                'assignment_lr', 'scale_lr', 'betas', 'weight_decay', 'temperature', 'multiplier', 'optimizer',
            )
            qk_options = {key: value for key, value in training.items() if key in qk_option_names}
            result = fit_qk_projection(
                quant, projection.weight, factor=factor, dead=dead, steps=qk_steps,
                damp_percent=qk_damp_percent, seed=seed, **qk_options,
            )
            if affine_initializers:
                result['zeros'] = {'weight': quant.zeros.detach().clone()}
                result['codes'] = {'weight': quant.hard_codes().detach().clone()}
            result['objective'] = 'prepared_qk_quadratic_sum'
            result['damp_percent'] = qk_damp_percent
            results[name] = result
        return results

    qk_results = train_qk() if distributed is None else distributed.primary_call(train_qk)
    for name, result in qk_results.items():
        projection = fitted.get_submodule(name)
        with torch.no_grad():
            projection.weight.copy_(result['weights']['weight'])
        records[name] = result
    def prepare_stage_batches(source):
        source_offloaded = getattr(source, 'offloaded', None)
        if source_offloaded is None:
            source_offloaded = any(hidden.device != device for hidden, _ in source)
        if batch_size == microbatch_size == 1 and not source_offloaded:
            return [[((hidden, kwargs, None), hidden.numel())] for hidden, kwargs in source]
        from .gsq_batching import llama_stage_batches

        # Materializing every staged microbatch up front costs one padded
        # hidden state, plus one T x T additive mask per microbatch when eager
        # attention is in use. At paper scale (4096 documents of 4096 tokens)
        # that is ~192 GB held simultaneously, which overruns device memory
        # when the capture lives on the GPU and host memory when it is
        # offloaded. Index the source one optimizer batch at a time instead:
        # collate_llama_documents sees the identical chunk, so every loss and
        # recorded metric is unchanged, while peak staging drops to a single
        # optimizer batch.
        return llama_stage_batches(
            source,
            batch_size=batch_size,
            microbatch_size=microbatch_size,
            device=device,
            implicit_causal=attention_implementation == 'sdpa',
            lazy=True,
        )
    staged_batches = prepare_stage_batches(batches)
    validation_stage_batches = prepare_stage_batches(validation_batches) if validation_batches else None
    # The reference trainer retains the original attention weights as the
    # reconstruction target. Its student uses fitted Q/K and learns V/O.
    dense_attn = {
        f'{name}.weight': layer.get_submodule(name).weight.detach()
        for name in attention_projections
    }
    run('attention', LlamaGSQAttnStage(fitted), attention_projections[2:], staged_batches,
        teacher=dense_attn, validation_stage_batches=validation_stage_batches)
    mlp_metadata = None
    if reinitialize_mlp:
        def refresh_mlp():
            return initialize_llama_gptq(fitted, initialization_batches,
                                         bits={name: width[name] for name in mlp_projections},
                                         group_size=group_size, damp_percent=qk_damp_percent,
                                         projections=mlp_projections, initializer=initializer)

        refreshed, mlp_metadata = (refresh_mlp() if distributed is None else
                                   distributed.primary_call(refresh_mlp))
        initializers.update(refreshed)
    # The block target also uses original dense attention and dense MLP;
    # the student uses fitted attention and learns the three MLP projections.
    run('mlp', fitted, mlp_projections, staged_batches, teacher=dense_attn,
        validation_stage_batches=validation_stage_batches)
    records['mlp']['initializer_timing'] = 'after_attention' if reinitialize_mlp else 'before_attention'
    records['mlp']['initializer_metadata'] = mlp_metadata
    return fitted, records


def initialize_llama_gptq(layer, batches, *, bits, group_size, damp_percent=.01, projections=None, initializer='gptq'):
    """Capture real projection inputs and prepare symmetric GPTQ stage seeds.

    This initializer uses this repository's GPTQ, not the author's fork. Its
    numerical parity must be assessed separately from GSQ training parity.
    """
    import copy
    import logging
    import time

    from .config import GPTQConfig
    from .gptq import GPTQ

    if not batches:
        raise ValueError('Staged Llama GPTQ requires W2/W3/W4 and calibration batches')
    if initializer not in ('gptq', 'rtn'):
        raise ValueError('Unknown staged GPTQ initializer')
    tasks, handles = {}, []
    names = staged_projection_names(layer)
    if projections is not None:
        if not projections or not set(projections).issubset(names):
            raise ValueError('Unsupported Llama GPTQ projection subset')
        names = tuple(projections)
    if isinstance(bits, dict):
        unknown = set(bits)-set(names)
        if unknown:
            raise ValueError(f'Unsupported projections for per-projection bits: {sorted(unknown)}')
        width = {}
        for name in names:
            value = bits.get(name)
            if isinstance(value, bool) or not isinstance(value, int) or value not in (2, 3, 4):
                raise ValueError('Staged Llama GPTQ requires W2/W3/W4 for every projection')
            width[name] = value
    else:
        if isinstance(bits, bool) or not isinstance(bits, int) or bits not in (2, 3, 4):
            raise ValueError('Staged Llama GPTQ requires W2/W3/W4 and calibration batches')
        width = dict.fromkeys(names, bits)
    if initializer == 'rtn':
        from .config import RTNConfig
        from .rtn import RTN

        initializers, metadata = {}, {}
        for name in names:
            nbits = width[name]
            # RTN only reads the selected projection and quantizes a private
            # FP32 working copy, so it can use the live source module. Copying
            # the whole decoder block here would keep a full duplicate resident
            # for no reason (#7913).
            module = layer.get_submodule(name)
            config = RTNConfig(
                bits=nbits,
                group_size=group_size,
                sym=True,
                desc_act=False,
                offload=OffloadConfig(enabled=False),
            )
            quantizer = RTN(module, config)
            weight, scales, zeros, groups, _, loss, damp, samples = quantizer.quantize()
            if not torch.all(zeros == 2**(nbits - 1)):
                raise ValueError('RTN initializer zero point does not match the signed GSQ grid')
            expected = torch.arange(weight.shape[1], device=groups.device) // group_size
            if not torch.equal(groups, expected.to(groups.dtype)):
                raise ValueError('RTN initializer grouping does not match contiguous GSQ groups')
            initializers[name] = (weight.detach().clone(), scales.detach().clone())
            metadata[name] = {'loss': loss, 'damp': damp, 'samples': samples}
        return initializers, metadata
    working = copy.deepcopy(layer).eval()
    try:
        for name in names:
            nbits = width[name]
            module = working.get_submodule(name)
            if initializer != 'gptq':
                raise ValueError('The public staged path currently requires a GPTQ initializer')
            config = GPTQConfig(bits=nbits, group_size=group_size, sym=True, desc_act=False,
                                damp_percent=damp_percent, gsq=None, act_group_aware=False,
                                offload=OffloadConfig(enabled=False))
            task = GPTQ(module, config)
            task.quantizer.configure(perchannel=True)
            tasks[name] = task

            def capture(_module, inputs, output, task=task):
                task.add_batch(inputs[0].detach(), output.detach())
            handles.append(module.register_forward_hook(capture))
        device = next(working.parameters()).device
        moved_metadata = {}

        def move(value):
            identity = id(value)
            if identity in moved_metadata:
                return moved_metadata[identity]
            if isinstance(value, torch.Tensor):
                result = value.detach().to(device)
            elif isinstance(value, tuple):
                result = tuple(move(item) for item in value)
            elif isinstance(value, list):
                result = [move(item) for item in value]
            elif isinstance(value, dict):
                result = {key: move(item) for key, item in value.items()}
            else:
                result = value
            moved_metadata[identity] = result
            return result

        with torch.no_grad():
            progress_at = time.monotonic()+60
            source = batches.iter_batches() if hasattr(batches, 'iter_batches') else batches
            for batch_index, (hidden, kwargs) in enumerate(source):
                moved_hidden = hidden.to(device, non_blocking=True)
                output = working(moved_hidden, **move(kwargs))
                del output, moved_hidden, hidden, kwargs
                if time.monotonic() >= progress_at:
                    logging.getLogger(__name__).info(
                        'GSQ GPTQ initialization projections=%s batches=%d/%d',
                        ','.join(names),
                        batch_index+1,
                        len(batches),
                    )
                    progress_at = time.monotonic()+60
        for handle in handles:
            handle.remove()
        handles.clear()
        initializers, metadata = {}, {}
        for name, task in tasks.items():
            weight, scales, zeros, groups, _, loss, damp, samples = task.quantize()
            if not torch.all(zeros == 2**(width[name]-1)):
                raise ValueError('GPTQ initializer zero point does not match the signed GSQ grid')
            expected = torch.arange(weight.shape[1], device=groups.device)//group_size
            if not torch.equal(groups, expected.to(groups.dtype)):
                raise ValueError('GPTQ initializer grouping does not match contiguous GSQ groups')
            initializers[name] = (weight.detach().clone(), scales.detach().clone())
            metadata[name] = {'loss': loss, 'damp': damp, 'samples': samples}
        return initializers, metadata
    finally:
        for handle in handles:
            handle.remove()
        for task in tasks.values():
            task.free()


def prepare_qk_calibration_factor(inputs, *, damp_percent=.01, device=None, transform=None):
    """Author Q/K metric: 2/sequence_count Gram, dead diagonal repair, damping."""
    if not math.isfinite(damp_percent) or damp_percent < 0:
        raise ValueError('GSQ Q/K factor requires inputs and nonnegative damping')
    import logging
    import time

    iterator = iter(inputs)
    try:
        first = next(iterator)
    except StopIteration as error:
        raise ValueError('GSQ Q/K factor requires inputs and nonnegative damping') from error
    width = first.shape[-1]
    device = first.device if device is None else torch.device(device)
    gram = torch.zeros(width, width, device=device, dtype=torch.float32)
    sequences = 0
    progress_at = time.monotonic()+60
    total = len(inputs) if hasattr(inputs, '__len__') else None
    input_index = 0
    while True:
        batch = first if input_index == 0 else next(iterator, None)
        if batch is None:
            break
        if batch.ndim != 3 or batch.shape[-1] != width or not torch.isfinite(batch).all():
            raise ValueError('GSQ Q/K inputs require finite [batch,tokens,in] geometry')
        batch = batch.detach().to(device, non_blocking=True)
        if transform is not None:
            with torch.no_grad():
                batch = transform(batch)
        flattened = batch.reshape(-1, width).float()
        gram.add_(flattened.T @ flattened)
        sequences += batch.shape[0]
        input_index += 1
        if time.monotonic() >= progress_at:
            logging.getLogger(__name__).info(
                'GSQ Q/K calibration inputs=%d/%s',
                input_index,
                total if total is not None else '?',
            )
            progress_at = time.monotonic()+60
        del batch, flattened
    if not sequences:
        raise ValueError('GSQ Q/K factor has no sequences')
    gram.mul_(2/sequences)
    dead = gram.diagonal() == 0
    gram.diagonal()[dead] = 1
    gram.diagonal().add_(damp_percent*gram.diagonal().mean())
    return linalg_dispatch("cholesky", gram), dead


def fit_qk_projection(quantizer, teacher, inputs=None, *, factor=None, dead=None, steps=2000,
                      damp_percent=.01, seed=7,
                      assignment_lr=1e-4, scale_lr=5e-5, betas=(.9, .95), weight_decay=1.,
                      temperature=(2., .05), multiplier=(100., 500.), optimizer='lion'):
    """Dedicated constant-LR Q/K training, using the prepared quadratic sum."""
    if factor is None or dead is None:
        factor, dead = prepare_qk_calibration_factor(inputs, damp_percent=damp_percent)
    target = teacher.detach().float().clone()
    target[:, dead] = 0

    def objective(_batch, weights):
        return ((target-weights['weight']) @ factor).square().sum()
    return fit_reconstruction_stage({'weight': quantizer}, [[(None, 1)]], objective, epochs=steps, seed=seed,
                                    assignment_lr=assignment_lr, scale_lr=scale_lr, betas=betas,
                                    weight_decay=weight_decay, temperature=temperature, multiplier=multiplier,
                                    decay='constant', optimizer=optimizer)


def pack_llama_staged_block(fitted, records, *, bits, group_size, projections=None, attention_projections=None):
    """Export a fitted Llama block to portable Torch GPTQ modules on CPU.

    This is a block export helper, not a complete checkpoint writer. Scale
    storage rounding is the existing TorchLinear contract and must be included
    in downstream replay/evaluation. ``bits`` is a uniform width or a
    per-projection width map, so one block can mix widths.
    """
    import copy

    from ..nn_modules.qlinear.torch import TorchLinear
    from ..utils.backend import BACKEND

    exported = copy.deepcopy(fitted).cpu()
    names = tuple(projections or staged_projection_names(fitted))
    attn = tuple(attention_projections or names[:4])
    width = resolve_projection_bits(bits, names)
    for name in names:
        nbits = width[name]
        stage = name if name in records else ('attention' if name in attn else 'mlp')
        key = 'weight' if stage == name else name+'.weight'
        scales = records[stage]['scales'][key].detach().cpu()
        if not torch.isfinite(scales).all() or (scales == 0).any():
            raise ValueError('Staged GPTQ export requires finite nonzero learned scales')
        linear = exported.get_submodule(name)
        groups = torch.arange(linear.in_features, dtype=torch.int32)//group_size
        packed = TorchLinear(bits=nbits, group_size=group_size, sym=True, desc_act=False,
                             in_features=linear.in_features, out_features=linear.out_features,
                             bias=linear.bias is not None, backend=BACKEND.TORCH)
        packed.pack_original(linear, scales, torch.full_like(scales, 2**(nbits-1)), groups)
        parent, leaf = name.rsplit('.', 1)
        setattr(exported.get_submodule(parent), leaf, packed)
    return exported


def quantize_llama_gsq_block(layer, batches, *, bits, group_size, gsq=None, pack=True,
                             initialization_batches=None, validation_batches=None, distributed=None,
                             target_cache='none', activation_checkpointing=False,
                             projections=None, attention_projections=None, mlp_projections=None):
    """Quantize one captured Llama block, optionally train GSQ, then export.

    The default performs ordinary GPTQ initialization. Enabled staged GSQ has
    a distinct serialized configuration and uses late MLP initialization. This
    entry point does not own full-model capture or checkpoint writing.
    """
    import copy

    from .gsq_training_config import GSQTrainingConfig

    if gsq is None:
        gsq = GSQTrainingConfig()
    elif isinstance(gsq, dict):
        gsq = GSQTrainingConfig(**gsq)
    if not isinstance(gsq, GSQTrainingConfig):
        raise TypeError('Staged GSQ requires GSQTrainingConfig, a dictionary or None')
    effective = gsq.to_dict()
    declared = tuple(projections or staged_projection_names(layer))
    width = resolve_projection_bits(bits, declared)
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size <= 0:
        raise ValueError('Staged scalar GSQ requires a positive contiguous group size')
    if not isinstance(pack, bool):
        raise TypeError('pack must be boolean')
    initialization_batches = batches if initialization_batches is None else initialization_batches
    def initialize():
        return initialize_llama_gptq(layer, initialization_batches, bits=width,
                                     group_size=group_size, damp_percent=gsq.damp_percent,
                                     initializer=gsq.initializer, projections=declared)

    initializers, metadata = initialize() if distributed is None else distributed.primary_call(initialize)
    if gsq.enabled:
        fitted, records = fit_llama_stages(layer, initializers, batches, bits=width, group_size=group_size,
                                           initialization_batches=initialization_batches,
                                           validation_batches=validation_batches, distributed=distributed,
                                           target_cache=target_cache, activation_checkpointing=activation_checkpointing,
                                           projections=declared,
                                           attention_projections=attention_projections,
                                           mlp_projections=mlp_projections,
                                           **gsq.training_kwargs())
    else:
        fitted = copy.deepcopy(layer).eval()
        with torch.no_grad():
            for name, (weight, _) in initializers.items():
                fitted.get_submodule(name).weight.copy_(weight)
        records = {name: {'scales': {'weight': scales}} for name, (_, scales) in initializers.items()}
    if pack:
        exported = pack_llama_staged_block(
            fitted, records, bits=width, group_size=group_size, projections=declared,
            attention_projections=attention_projections,
        )
    else:
        exported = fitted
    return exported, {'gsq_training': effective, 'bits': bits, 'group_size': group_size,
                          'projection_bits': width,
                          'packed': pack, 'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
                          'initializers': initializers, 'initializer_metadata': metadata, 'stages': records}
