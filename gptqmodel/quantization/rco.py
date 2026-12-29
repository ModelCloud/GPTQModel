# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

"""Riemannian budget-constrained optimization (RCO) for per-layer bit allocation.

GSQ produces ordinary scalar layers, so a model may mix widths across blocks.
Choosing that assignment is a multiple-choice knapsack problem: pick one option
per layer to minimize a non-decomposable objective (model loss after
compression) under an exact equality budget. The GSQ paper obtains its 2.37 and
2.62 bits-per-parameter Llama configurations this way (arXiv 2604.18556, Sec.
4.2 and Table 1, citing Helcig & Alistarh, arXiv 2605.00649).

This module is a dependency-free port of that method. The constraint surface is

    M = { alpha : C(alpha) = B },   C(alpha) = sum_i w_i * sum_k p_ik * c_k,

with ``p_i = softmax(alpha_i)`` over the width options of layer ``i``, ``w_i``
the layer's parameter count and ``c_k`` the cost (bits per parameter) of option
``k``. Rather than a penalty or a Lagrange multiplier, every update is kept on
``M`` exactly: the gradient is projected onto the tangent plane, a retraction
restores the budget by bisection, and Adam's first moment is transported onto
the rotated tangent plane.

References
----------
Helcig & Alistarh, "Model Compression with Exact Budget Constraints via
Riemannian Manifolds", arXiv 2605.00649, Secs. 2-3 (Prop. 1-3) and App. A.5.
"""

import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch


def budget_normal(alpha, costs, weights=None):
    """Normal vector ``dC/dalpha`` of the budget level surface.

    ``dC/dalpha_ik = w_i * p_ik * (c_k - E_i[c])``. The tangent space at
    ``alpha`` is the orthogonal complement of this direction.
    """
    probs = torch.softmax(alpha, dim=-1)
    expectation = (probs * costs).sum(dim=-1, keepdim=True)
    normal = probs * (costs - expectation)
    if weights is not None:
        normal = normal * weights.unsqueeze(-1)
    return normal


def expected_cost(alpha, costs, weights=None):
    """``C(alpha)``: parameter-weighted expected bits per parameter."""
    return float((torch.softmax(alpha, dim=-1) * costs).sum(dim=-1).mul(weights).sum())


def project_gradient(alpha, costs, weights=None):
    """Remove the budget-normal component of ``alpha.grad`` in place.

    Makes each optimizer step budget-preserving by construction. Returns
    ``(coefficient, raw_norm, projected_norm)`` for diagnostics.
    """
    with torch.no_grad():
        normal = budget_normal(alpha, costs, weights).flatten()
        gradient = alpha.grad.flatten()
        raw_norm = gradient.norm().item()
        coefficient = (gradient @ normal) / (normal @ normal + 1e-12)
        alpha.grad.sub_(coefficient * normal.view_as(alpha.grad))
        projected_norm = alpha.grad.norm().item()
    return coefficient.item(), raw_norm, projected_norm


def retraction(alpha, costs, target, weights=None, max_iter=60, tol=1e-6):
    """Shift ``alpha`` along ``costs`` until the budget equals ``target``.

    ``t -> C(alpha + t*costs)`` is monotone (Prop. 3), so bisection converges in
    ``O(log)`` steps. The bracket doubles outward until it contains the root.
    Modifies ``alpha`` in place and returns the achieved budget.
    """
    def cost_at(shift):
        with torch.no_grad():
            probs = torch.softmax(alpha + shift * costs, dim=-1)
            row = (probs * costs).sum(dim=-1)
            return float((row * weights).sum()) if weights is not None else float(row.sum())

    current = cost_at(0.0)
    if abs(current - target) < tol:
        return current

    low, high = -1.0, 1.0
    for _ in range(64):
        if cost_at(low) <= target <= cost_at(high):
            break
        if cost_at(high) < target:
            high *= 2.0
        if cost_at(low) > target:
            low *= 2.0
    else:
        raise RuntimeError('RCO retraction could not bracket the budget target')

    for _ in range(max_iter):
        mid = 0.5 * (low + high)
        if abs(cost_at(mid) - target) < tol:
            low = high = mid
            break
        if cost_at(mid) > target:
            high = mid
        else:
            low = mid
    with torch.no_grad():
        alpha.add_((0.5 * (low + high)) * costs)
    return cost_at(0.0)


def vector_transport(optimizer, alpha, costs, weights=None):
    """Transport Adam's first moment onto the rotated tangent plane.

    After retraction the tangent plane turns; the stored momentum keeps a small
    budget-normal component that would leak adaptive capacity into the
    constraint direction. Re-projecting removes it (a first-order approximation
    to parallel transport, App. A.5). The second moment is directionless and
    left untouched.
    """
    with torch.no_grad():
        normal = budget_normal(alpha, costs, weights).flatten()
        norm_sq = (normal @ normal).item() + 1e-12
        for group in optimizer.param_groups:
            for parameter in group['params']:
                state = optimizer.state.get(parameter)
                if not state or 'exp_avg' not in state:
                    continue
                momentum = state['exp_avg']
                coefficient = (momentum.flatten() @ normal) / norm_sq
                momentum.sub_(coefficient * normal.view_as(momentum))


def round_with_budget(probs, weights, costs, target, resolution=500):
    """Decode probabilities with the legacy probability-input API.

    Use ``budget_constrained_argmax`` with the original logits during search
    and final decoding. Once softmax underflows, probabilities cannot preserve
    the relative scores needed by a budget-constrained assignment.
    """
    return budget_constrained_argmax(torch.log(probs.clamp_min(1e-30)), weights,
                                     costs, target, resolution=resolution)


def budget_constrained_argmax(scores, weights, costs, target, resolution=500):
    """Maximize additive logit scores under the discretized budget (RCO Eq. 4).

    Accept raw perturbed logits during search and unperturbed logits for final
    decoding. Subtracting a row constant (including logsumexp) does not change
    the optimum, but clipping log-probabilities does. The DP may underspend:
    discrete feasibility is an inequality, unlike the continuous manifold.
    """
    if scores.ndim != 2 or not scores.is_floating_point() or not torch.isfinite(scores).all():
        raise ValueError('RCO scores must be finite floating [groups, options] logits')
    n_layers, n_options = scores.shape
    if not n_layers or not n_options:
        raise ValueError('RCO assignment requires nonempty groups and options')
    if weights.shape != (n_layers,) or costs.shape not in ((n_options,), (n_layers, n_options)):
        raise ValueError('RCO assignment requires per-group weights and per-option costs')

    budget = round(target * resolution)
    totals = float(weights.sum())
    if budget < 0 or not math.isfinite(totals) or totals <= 0:
        raise ValueError('RCO rounding requires a positive target and parameter total')

    # Compute the rounded unit costs on the caller's device, then read the
    # table on the host: the search calls this once per Gumbel draw, so a Python
    # loop over positions here would dominate the step time.
    unit_costs = torch.round(costs * weights[:, None] / totals * resolution).to(torch.long)
    gained = scores.detach().to(device="cpu", dtype=torch.float64)

    # The DP is a few hundred tiny host-side reductions, where Torch's CPU
    # dispatch and thread-pool overhead dominate. A compiled kernel runs the
    # whole table in one call; ``_budget_dp_torch`` is the exact fallback when
    # no C++ toolchain is available.
    assignment = _budget_dp(
        gained,
        unit_costs.detach().to(device="cpu", dtype=torch.long),
        budget,
        n_layers,
        n_options,
    )
    # Return on the caller's device: the search indexes this alongside the
    # probability tensors it keeps on the accelerator.
    return assignment.to(scores.device)


_RCO_DP_SOURCE = r"""
#include <torch/extension.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

torch::Tensor rco_dp(torch::Tensor gained, torch::Tensor steps, int64_t budget) {
    TORCH_CHECK(gained.device().is_cpu() && gained.scalar_type() == torch::kFloat64,
                "gained must be float64 CPU");
    TORCH_CHECK(steps.device().is_cpu() && steps.scalar_type() == torch::kInt64,
                "steps must be int64 CPU");
    TORCH_CHECK(gained.dim() == 2 && steps.sizes() == gained.sizes(),
                "gained and steps must be matching [layers, options]");

    const int64_t n_layers = gained.size(0);
    const int64_t n_options = gained.size(1);
    const int64_t width = budget + 1;
    const double* g = gained.data_ptr<double>();
    const int64_t* s = steps.data_ptr<int64_t>();
    const double neg_inf = -std::numeric_limits<double>::infinity();

    std::vector<double> table(width, neg_inf);
    std::vector<double> updated(width, neg_inf);
    std::vector<int64_t> choice(n_layers * width, 0);
    table[0] = 0.0;

    for (int64_t layer = 0; layer < n_layers; ++layer) {
        std::fill(updated.begin(), updated.end(), neg_inf);
        int64_t* row = choice.data() + layer * width;
        for (int64_t option = 0; option < n_options; ++option) {
            const int64_t step = s[layer * n_options + option];
            if (step > budget) {
                continue;
            }
            const double gain = g[layer * n_options + option];
            for (int64_t j = step; j < width; ++j) {
                const double best = table[j - step] + gain;
                if (best > updated[j]) {
                    updated[j] = best;
                    row[j] = option;
                }
            }
        }
        table.swap(updated);
    }

    // Pick the best objective over every feasible budget, matching argmax's
    // first-maximum tie-break.
    double best = neg_inf;
    int64_t position = -1;
    for (int64_t j = 0; j < width; ++j) {
        if (table[j] > best) {
            best = table[j];
            position = j;
        }
    }
    TORCH_CHECK(position >= 0 && std::isfinite(best),
                "RCO rounding found no feasible assignment under the budget");

    auto out = torch::zeros({n_layers}, torch::dtype(torch::kInt64));
    int64_t* o = out.data_ptr<int64_t>();
    for (int64_t layer = n_layers - 1; layer >= 0; --layer) {
        const int64_t option = choice[layer * width + position];
        o[layer] = option;
        position -= s[layer * n_options + option];
    }
    return out;
}
"""


@lru_cache(maxsize=1)
def _rco_dp_compiled():
    """Compile the DP once; return ``None`` when no C++ toolchain is available."""
    try:
        from torch.utils.cpp_extension import load_inline

        module = load_inline(
            name="gptqmodel_rco_dp",
            cpp_sources=_RCO_DP_SOURCE,
            functions=["rco_dp"],
            extra_cflags=["-O3"],
            verbose=False,
        )
    except Exception:
        return None
    return module.rco_dp


def _budget_dp(gained, unit_costs, budget, n_layers, n_options):
    """Solve the budget DP with the compiled kernel, else single-threaded Torch."""
    kernel = _rco_dp_compiled()
    if kernel is not None:
        try:
            # The kernel reads raw pointers, so hand it contiguous storage.
            return kernel(gained.contiguous(), unit_costs.contiguous(), budget)
        except Exception:
            pass
    steps = unit_costs.tolist()
    try:
        from ..utils.safe import threadpool_limits
    except Exception:
        return _budget_dp_torch(gained, steps, budget, n_layers, n_options)
    # Tiny tensors are dominated by thread-pool wake-ups; one thread is several
    # times faster here and preserves the compiled kernel's option ordering.
    with threadpool_limits(limits=1):
        return _budget_dp_torch(gained, steps, budget, n_layers, n_options)


def _budget_dp_torch(gained, steps, budget, n_layers, n_options):
    """Torch DP over the discretized budget (NumPy-free path).

    ``max(dim=0)`` returns the first maximal index, matching the NumPy loop
    where the earliest option wins a tie.
    """
    table = torch.full((budget + 1,), float("-inf"), dtype=torch.float64)
    table[0] = 0.0
    choice = torch.zeros((n_layers, budget + 1), dtype=torch.long)
    # One reused [options, budget] buffer: the per-option rows are written in
    # place, then a single ``max`` picks the best option per budget.
    candidates = torch.full((n_options, budget + 1), float("-inf"), dtype=torch.float64)
    for layer in range(n_layers):
        candidates.fill_(float("-inf"))
        for option in range(n_options):
            step = steps[layer][option]
            if step > budget:
                continue
            if step == 0:
                candidates[option] = table + gained[layer, option]
            else:
                # ``candidates[k, j]`` is the score of arriving at budget ``j``
                # through option ``k``. Infeasible entries stay -inf.
                candidates[option, step:] = table[:budget + 1 - step] + gained[layer, option]
        updated, best_option = candidates.max(dim=0)
        # ``choice`` records whichever option reaches the position at all, even
        # when that value is worse than the previous layer's entry. Only a layer
        # where no option lands keeps the initial ``0``.
        reached = torch.isfinite(updated)
        # Replace the table wholesale: a budget position that no option reaches
        # this layer must become infeasible, not keep an earlier value
        # (including the ``table[0] = 0`` seed).
        table = updated
        choice[layer] = torch.where(reached, best_option, choice[layer])

    if not torch.isfinite(table).any():
        raise RuntimeError('RCO rounding found no feasible assignment under the budget')
    position = int(torch.argmax(table))

    assignment = torch.zeros(n_layers, dtype=torch.long)
    for layer in range(n_layers - 1, -1, -1):
        option = int(choice[layer, position])
        assignment[layer] = option
        position -= steps[layer][option]
    return assignment


def achieved_bits(assignment, weights, costs):
    """Parameter-weighted bits per parameter of a discrete assignment.

    Reported as an FP64 value: this is the exact budget an exported plan claims,
    and accumulating hundreds of large parameter counts in FP32 can disagree
    with the FP64 check its consumer performs on load.
    """
    # The assignment comes back on the search device while the caller may hold
    # the cost vector on the host, so gather everything on the host.
    assignment = torch.as_tensor(assignment).detach().to(device="cpu", dtype=torch.long)
    costs = torch.as_tensor(costs).detach().to(device="cpu", dtype=torch.float64)
    weights = torch.as_tensor(weights).detach().to(device="cpu", dtype=torch.float64)
    if costs.ndim == 1:
        selected = costs[assignment]
    else:
        selected = costs[torch.arange(len(assignment)), assignment]
    return float((selected * weights).sum() / weights.sum())




class InterpolatedLlamaLayers:
    """Differentiable weight interpolation across per-layer width options.

    RCO needs the model's own loss as a function of the bit assignment, so each
    candidate width for a decoder block is materialized once and the live
    weights are expressed as

        W = (1 - sum_{k != ref} p_ik) * W_ref + sum_{k != ref} p_ik * W_k,

    with ``p_i = softmax(alpha_i)``. ``W_ref`` is the widest option, so it
    reproduces the reference implementation's baseline. The mix multiplies the
    stored candidates directly instead of precomputing ``W_k - W_ref`` deltas:
    a low-precision delta is lossy ("W_ref + delta" need not equal "W_k"), and
    two finite candidates can differ by more than the model dtype can hold.
    A one-hot assignment therefore reproduces the selected candidate exactly,
    and the gradient is evaluated from the exact candidates in a wide
    accumulator.
    """

    def __init__(self, model, layer_weights, weights, costs, *, control_device=None,
                 groups=None):
        """
        ``groups`` partitions the module names into independent decisions, each
        with one ``alpha`` row. The default gives every module its own group.
        Staged GSQ trains and exports one width per decoder block, so a caller
        that can only act on whole blocks passes the seven projections of each
        block as one group, and the budget is then enforced over exactly the
        units the checkpoint can express.
        """
        self.model = model
        self.layer_weights = layer_weights
        if control_device is None:
            control_device = next(model.parameters()).device
        elif isinstance(control_device, str) and control_device.lower() == 'auto':
            from ..utils.torch import auto_select_torch_device

            control_device = auto_select_torch_device()
        self.control_device = torch.device(control_device)
        # Every control tensor must live on the same device as ``alpha``: the
        # budget helpers combine them elementwise, and the database is built on
        # the host while the search runs on an accelerator.
        self.costs = costs.to(self.control_device)
        self.weights = weights.to(self.control_device)
        self.fraction = self.weights / self.weights.sum()
        self.names = list(layer_weights)
        if groups is None:
            groups = [[name] for name in self.names]
        else:
            groups = [list(group) for group in groups]
            flattened = [name for group in groups for name in group]
            if sorted(flattened) != sorted(self.names):
                raise ValueError('RCO groups must partition the interpolated modules exactly')
        self.groups = groups
        self._group_of = {name: index for index, group in enumerate(groups) for name in group}
        self.n_groups = len(groups)
        # Backwards-compatible alias: one group per module is one row per module.
        self.n_layers = self.n_groups
        self.n_options = len(costs)
        self.alpha = torch.zeros(self.n_groups, self.n_options, dtype=torch.float32,
                                 device=self.control_device, requires_grad=True)
        self._originals = {}
        self._probs_override = None

    def probabilities(self, index):
        """Probabilities for one group, honoring a straight-through override."""
        if self._probs_override is not None:
            return self._probs_override[index].to(self.control_device)
        return torch.softmax(self.alpha[index].to(self.control_device), dim=-1)

    def setup(self):
        """Replace live weights in place with the interpolation graph."""
        from torch import nn

        reference_index = self.n_options - 1
        for name in self.names:
            module = self.model.get_submodule(name)
            # Place options on the module's device: the database may be stored on
            # the host, while the live block is already on an accelerator.
            device = module.weight.device
            dtype = module.weight.dtype
            options = [option.to(dtype=dtype, device=device) for option in self.layer_weights[name]]
            self.layer_weights[name] = options
            reference = options[reference_index]
            self._originals[name] = reference
            # Reuse the stored reference candidate instead of cloning a second
            # full-size copy for the parametrized original weight. The mix reads
            # the same values and cleanup restores this parameter in place.
            module.weight = nn.Parameter(reference, requires_grad=False)
            nn.utils.parametrize.register_parametrization(
                module, 'weight', _WeightInterpolation(self, name))
        self.model.requires_grad_(False)
        return self

    def candidates(self, name):
        """Candidate weights for one module, stored in the module's dtype."""
        return self.layer_weights[name]

    def index_of(self, name):
        return self._group_of[name]

    def reference_index(self):
        return self.n_options - 1

    def set_probs(self, probs):
        """Freeze interpolation to explicit probabilities (straight-through)."""
        self._probs_override = probs

    def clear_probs(self):
        self._probs_override = None

    def current_bits(self):
        with torch.no_grad():
            probs = torch.softmax(self.alpha, dim=-1)
            return float((probs * self.costs).sum(dim=-1).mul(self.fraction).sum())

    def retract(self, target, **kwargs):
        return retraction(self.alpha, self.costs, target, self.fraction, **kwargs)

    def cleanup(self):
        """Detach the parametrizations and restore the reference weights."""
        from torch import nn

        for name in self.names:
            module = self.model.get_submodule(name)
            nn.utils.parametrize.remove_parametrizations(module, 'weight', leave_parametrized=False)
            with torch.no_grad():
                module.weight.copy_(self._originals[name].to(module.weight.dtype))
        self._probs_override = None


_INTERPOLATION_CHUNK_ELEMENTS = 8 * 1024 * 1024


def _interpolation_tiles(tensor):
    """Row slices that bound the wide interpolation scratch per candidate."""
    if tensor.ndim < 2 or tensor.numel() <= _INTERPOLATION_CHUNK_ELEMENTS:
        yield slice(None)
        return
    rows, columns = tensor.shape[0], tensor.numel() // tensor.shape[0]
    step = max(1, _INTERPOLATION_CHUNK_ELEMENTS // columns)
    for start in range(0, rows, step):
        yield slice(start, min(start + step, rows))


class _WeightMix(torch.autograd.Function):
    """Mix the stored candidates directly and differentiate against them.

    The forward value is a convex combination of the exact stored candidates in
    the module's dtype, so a one-hot probability vector reproduces the selected
    candidate bit for bit; no ``W_k - W_ref`` difference is ever formed, so two
    finite candidates cannot overflow into ``inf``/``nan``. Backward recomputes
    the wide dot products one candidate at a time from the stored values, so no
    wide copy of a candidate outlives its use.
    """

    @staticmethod
    def forward(ctx, probs, reference_index, reference, *candidates):
        work = reference.dtype
        # The reference weight absorbs the probability mass left over by the
        # other options. Every product uses the stored candidate itself, so an
        # exact 0/1 probability is an exact identity or an exact selection.
        complement = 1 - (torch.sum(probs) - probs[reference_index])
        ctx.save_for_backward(probs, reference, *candidates)
        ctx.reference_index = reference_index
        ctx.work_dtype = torch.float64 if work == torch.float64 else torch.float32
        # The in-place epilogue keeps one weight-sized temporary for the whole
        # mix; it never widens the weight.
        mixed = complement.to(work) * reference
        for index, candidate in enumerate(candidates):
            if index == reference_index:
                continue
            mixed.addcmul_(probs[index].to(work), candidate)
        return mixed

    @staticmethod
    def backward(ctx, grad_out):
        probs, reference, *candidates = ctx.saved_tensors
        work = ctx.work_dtype
        reference_index = ctx.reference_index
        needs = ctx.needs_input_grad
        grad_probs = grad_weight = None
        if needs[0]:
            with torch.no_grad():
                # Scalars only: ``grad_out.to(work)`` would materialize a full
                # wide copy of the activation gradient just to seed them.
                dot_reference = torch.zeros((), dtype=work, device=grad_out.device)
                dots = [None] * len(candidates)
                for tile in _interpolation_tiles(reference):
                    grad_row = grad_out[tile].to(work)
                    dot_reference = dot_reference + (grad_row * reference[tile].to(work)).sum()
                    for index, candidate in enumerate(candidates):
                        if index == reference_index:
                            continue
                        dot = (grad_row * candidate[tile].to(work)).sum()
                        dots[index] = dot if dots[index] is None else dots[index] + dot
                    del grad_row
                # The reference coefficient does not depend on ``p_ref``: it is
                # the mass of the other options, left over at weight ``W_ref``.
                # Every other candidate moves the base by -W_ref and adds +W_k,
                # which is the reference implementation's gradient.
                zero = dot_reference.new_zeros(())
                values = [zero if index == reference_index else dots[index] - dot_reference
                          for index in range(len(candidates))]
                grad_probs = torch.stack(values).to(probs.dtype)
        if needs[2]:
            complement = 1 - (torch.sum(probs) - probs[reference_index])
            # Only reached when the base weight itself is trainable; tile the
            # wide product so it cannot hold a second weight-sized buffer.
            grad_weight = torch.empty_like(reference)
            for tile in _interpolation_tiles(reference):
                grad_weight[tile] = (grad_out[tile].to(work)
                                     * complement.to(work)).to(reference.dtype)
        return (grad_probs, None, grad_weight) + (None,) * len(candidates)


class _WeightInterpolation(torch.nn.Module):
    """Parametrization applying the convex mix of the stored candidates."""

    def __init__(self, owner, name):
        super().__init__()
        self.owner = owner
        self.name = name

    def forward(self, weight):
        owner = self.owner
        probs = owner.probabilities(owner.index_of(self.name)).to(device=weight.device)
        return _WeightMix.apply(
            probs, owner.reference_index(), weight, *owner.candidates(self.name))

    def _apply(self, fn, recurse=True):
        # Candidates and the cleanup reference live on the owner, outside the
        # module tree, so a model device/dtype move must carry them along.
        owner = self.owner
        moved = [fn(candidate) for candidate in owner.candidates(self.name)]
        owner.layer_weights[self.name] = moved
        if self.name in owner._originals:
            owner._originals[self.name] = moved[owner.reference_index()]
        return self


class LlamaTeacherKL:
    """Mean-token KL from a frozen dense Llama teacher to the searched model.

    Construct before installing weight interpolation. Cache final teacher
    hidden states on the search device or disk, then reconstruct teacher
    distributions with the unchanged LM head. Checkpoint token chunks of the KL
    to bound vocabulary intermediates in both forward and backward; no
    full-corpus logits cache.
    Batches must contain fixed-length, unpadded token IDs. Every position is a
    next-token context, including the last. The caller owns the cache directory
    lifetime and must keep the embedding/output head outside the search.
    """

    def __init__(self, model, batches, directory, *, chunk_tokens=128, resident_cache=False):
        if model.training or not batches:
            raise ValueError('RCO teacher KL requires an eval model and nonempty batches')
        if isinstance(chunk_tokens, bool) or not isinstance(chunk_tokens, int) or chunk_tokens < 1:
            raise ValueError('RCO KL chunk_tokens must be a positive integer')
        self.model, self.batches = model, batches
        self.chunk_tokens = chunk_tokens
        self.resident_cache = resident_cache
        self._resident = []
        self.head = model.get_output_embeddings()
        if any(parameter.requires_grad for parameter in self.head.parameters()):
            raise ValueError('RCO teacher KL requires a frozen output head')
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.paths = []
        with torch.no_grad():
            for index, ids in enumerate(batches):
                if ids.ndim != 2 or ids.numel() == 0:
                    raise ValueError('RCO KL batches require nonempty [batch, tokens] IDs')
                hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
                if self.resident_cache:
                    self._resident.append(hidden.detach())
                    self.paths.append(None)
                else:
                    path = directory / f'{index:05d}.pt'
                    torch.save(hidden.detach().cpu(), path)
                    self.paths.append(path)

    def cleanup(self):
        """Release teacher scratch; the caller owns the cache directory."""
        self._resident.clear()
        self.paths.clear()

    def __call__(self, index):
        from torch.utils.checkpoint import checkpoint

        student = self.model.model(input_ids=self.batches[index], use_cache=False).last_hidden_state
        if self.resident_cache:
            reference = self._resident[index]
        else:
            reference = torch.load(self.paths[index], map_location='cpu', weights_only=True)
        if reference.shape != student.shape:
            raise ValueError('RCO teacher/student hidden shapes differ')
        student = student.reshape(-1, student.shape[-1])
        reference = reference.reshape_as(student)

        def chunk_loss(hidden, teacher_hidden):
            logits = self.head(hidden)
            # FP32 softmax for low-precision models; retain FP64 oracle inputs.
            dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
            log_student = torch.log_softmax(logits.to(dtype), dim=-1)
            with torch.no_grad():
                log_teacher = torch.log_softmax(self.head(teacher_hidden).to(dtype), dim=-1)
            return (log_teacher.exp() * (log_teacher - log_student)).sum()

        loss = student.new_zeros((), dtype=torch.float64 if student.dtype == torch.float64 else torch.float32)
        for start in range(0, len(student), self.chunk_tokens):
            stop = start + self.chunk_tokens
            target = reference[start:stop].to(device=student.device, dtype=student.dtype)
            loss = loss + checkpoint(chunk_loss, student[start:stop], target, use_reentrant=False)
        return loss / len(student)


def projected_gumbel_search(interpolated, batches, target, *, steps=200, lr=0.1,
                            tau_init=1.0, tau_min=0.01, gumbel_samples=1,
                            objective=None, log_every=25, batch_weights=None):
    """Run the projected Gumbel-STE search and return per-layer probabilities.

    Each step draws Gumbel noise at an exponentially annealed temperature, solves
    the budget-constrained knapsack for the hard assignment, and passes a
    straight-through gradient through the softmax of the same perturbed logits.
    The gradient is projected off the budget normal, Adam takes the step, the
    retraction restores the budget exactly and momentum is transported.
    Optional batch_weights make a partial final batch contribute by its token
    count; omitted weights retain the equal-batch behavior.
    """
    import torch.nn.functional as F

    if objective is None:
        raise ValueError('RCO search requires an objective callable')
    if not batches or steps < 1 or gumbel_samples < 1:
        raise ValueError('RCO search requires batches, positive steps and Gumbel samples')
    batch_weights = [1.] * len(batches) if batch_weights is None else list(batch_weights)
    if (len(batch_weights) != len(batches)
            or any(not math.isfinite(w) or w <= 0 for w in batch_weights)):
        raise ValueError('RCO batch weights must be finite, positive and match the batches')
    total_weight = sum(batch_weights)
    batch_fractions = [w / total_weight for w in batch_weights]
    optimizer = torch.optim.Adam([interpolated.alpha], lr=lr)
    history = []
    for step in range(steps):
        progress = step / max(steps - 1, 1)
        tau = max(tau_min, tau_init * (tau_min / tau_init) ** progress)
        optimizer.zero_grad()
        total = 0.0
        # Average the loss over every batch and Gumbel sample in the step, as
        # the reference implementation does. Summing instead would scale the
        # gradient by the batch count, making the configured learning rate
        # depend on how the corpus happens to be split.
        for _sample in range(gumbel_samples):
            uniform = torch.rand_like(interpolated.alpha).clamp(1e-20, 1 - 1e-20)
            noise = -torch.log(-torch.log(uniform) + 1e-20)
            # The hard assignment is identical across batches for a given draw,
            # because it depends only on the logits and the noise, so solve the
            # knapsack once. It is computed under ``no_grad``: the graph below
            # must be rebuilt per batch, since a second backward through a
            # retained logit graph would free the saved intermediates.
            with torch.no_grad():
                detached = (interpolated.alpha + noise) / tau
                hard = budget_constrained_argmax(detached, interpolated.weights,
                                                  interpolated.costs, target)
                onehot = F.one_hot(hard, interpolated.n_options).float()
            for batch, fraction in zip(batches, batch_fractions):
                noisy = (interpolated.alpha + noise) / tau
                soft = F.softmax(noisy, dim=-1)
                interpolated.set_probs(onehot - soft.detach() + soft)
                with torch.enable_grad():
                    loss = objective(batch)
                scale = fraction / gumbel_samples
                (loss * scale).backward()
                total += float(loss.detach()) * scale
        interpolated.clear_probs()
        project_gradient(interpolated.alpha, interpolated.costs, interpolated.fraction)
        optimizer.step()
        achieved = interpolated.retract(target)
        vector_transport(optimizer, interpolated.alpha, interpolated.costs, interpolated.fraction)
        history.append({'step': step, 'tau': tau,
                        'loss': total,
                        'budget': achieved, 'drift': abs(achieved - target)})
        if log_every and (step % log_every == 0 or step == steps - 1):
            print(f'  rco step {step+1:4d}/{steps} tau={tau:.4f} '
                  f'loss={history[-1]["loss"]:.6f} bits={achieved:.6f} '
                  f'drift={history[-1]["drift"]:.2e}', flush=True)
    return torch.softmax(interpolated.alpha, dim=-1).detach(), history

@dataclass(frozen=True)
class RCOBlock:
    """A decoder block and its declared allocatable, block-relative modules."""

    index: int
    path: str
    projections: tuple[str, ...]

    @property
    def names(self):
        return tuple(f'{self.path}.{name}' for name in self.projections)


def discover_blocks(model, *, model_definition=None, quantize_config=None):
    """Resolve RCO's inventory from the model definition, never from name heuristics.

    Prefer a loaded BaseQModel wrapper: its effective tree includes per-instance
    overrides. A bare Torch model requires its definition explicitly. The shared
    tree parser honors exclusion/capture tags, aliases and expert placeholders;
    the definition's layer/module hooks handle heterogeneous decoder blocks.
    Only declared, live Linear (or staged TorchLinear) leaves are allocatable.
    Non-strict definitions may omit alternatives in heterogeneous blocks. A
    missing required leaf, empty block or unsupported declared leaf is an error.
    """
    from ..models.base import BaseQModel
    from ..nn_modules.qlinear.torch import TorchLinear
    from .config import dynamic_get

    if isinstance(model, BaseQModel):
        definition = type(model)
        tree = model.effective_module_tree
        quantize_config = model.quantize_config if quantize_config is None else quantize_config
        model = model.model
    else:
        definition = model_definition
        if (not isinstance(definition, type) or not issubclass(definition, BaseQModel)
                or definition.module_tree is None):
            raise ValueError('RCO discovery requires an explicit model definition or a loaded BaseQModel wrapper')
        tree = definition._resolve_effective_module_tree(model, quantize_config)

    if not tree:
        raise ValueError('RCO discovery requires a nonempty model definition tree')
    embeddings = set()
    for getter in ('get_input_embeddings', 'get_output_embeddings'):
        method = getattr(model, getter, None)
        if callable(method):
            embeddings.add(id(method()))

    found = {}
    for variant in definition._iter_module_tree_variants(tree):
        if '#' not in variant:
            raise ValueError('RCO model definition must declare its decoder boundary with #')
        # Use the existing DSL parser with this variant, retaining the wrapper's
        # effective tree rather than the class's unmodified declaration.
        with definition._module_tree_context(variant):
            prefixes = definition.extract_layers_node()
            groups = definition.simple_layer_modules(model.config, quantize_config)
            declared = tuple(dict.fromkeys(name for group in groups for name in group))
            for prefix in prefixes:
                container = model.get_submodule(prefix)
                for local_index, (child, layer) in enumerate(container.named_children()):
                    path = f'{prefix}.{child}'
                    if not definition.should_quantize_layer(layer, path, local_index, quantize_config):
                        raise ValueError(f'RCO staged arms do not support a skipped decoder block: {path}')
                    projections = found.setdefault(path, [])
                    for name in declared:
                        try:
                            module = layer.get_submodule(name)
                        except AttributeError as exc:
                            if definition.layer_modules_strict:
                                raise ValueError(f'RCO declared projection is missing: {path}.{name}') from exc
                            continue  # optional leaf in a heterogeneous decoder
                        full_name = f'{path}.{name}'
                        if (id(module) in embeddings
                                or dynamic_get(getattr(quantize_config, 'dynamic', None), full_name) is False
                                or not definition.should_quantize_module(model, full_name, module, quantize_config)):
                            continue
                        if not isinstance(module, (torch.nn.Linear, TorchLinear)):
                            raise ValueError(f'RCO cannot restore declared projection {full_name}: {type(module).__name__}')
                        if name not in projections:
                            projections.append(name)
    if not found or any(not names for names in found.values()):
        raise ValueError('RCO model definition resolved no allocatable projections for one or more decoder blocks')
    return tuple(RCOBlock(index, path, tuple(sorted(names)))
                 for index, (path, names) in enumerate(found.items()))


def discover_projections(model, *, model_definition=None, quantize_config=None, exclude=()):
    """Return declared projection paths in decoder order, with exact exclusions."""
    excluded = set(exclude)
    return tuple(name for block in discover_blocks(
        model, model_definition=model_definition, quantize_config=quantize_config)
        for name in block.names if name not in excluded)


def block_of(name, blocks):
    """Look up a projection's decoder ordinal in a definition-derived inventory."""
    return next((block.index for block in blocks if name in block.names), None)
