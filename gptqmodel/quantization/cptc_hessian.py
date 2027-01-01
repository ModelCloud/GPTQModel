# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Two-sided partial-trace Hessian sketches for CPTC calibration."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn.functional import cross_entropy

from ..utils.logger import setup_logger
from ..utils.torch import as_torch_device, tf32_high_precision_guard


log = setup_logger()


_PANEL_WIDTH = 256

# Bound each transient contraction plane to a fixed byte budget. The persistent
# sketch matrices are the only token- or feature-sized storage that scales.
_DIRECT_SCRATCH_BYTES = 48 * 1024 * 1024
_GRAM_SCRATCH_BYTES = 8 * 1024 * 1024
_FALLBACK_SCRATCH_BYTES = 16 * 1024 * 1024


def _scratch_chunk_width(rows, columns, element_bytes, planes=1, budget=None):
    """Return a feature chunk width that keeps ``planes`` under the budget."""
    if rows <= 0 or columns <= 0:
        return max(1, columns)
    budget = _GRAM_SCRATCH_BYTES if budget is None else budget
    return max(1, min(columns, budget // max(1, rows * element_bytes * planes)))


def _chunked_vector_norm(tensor, dim, budget):
    """Per-column or per-row norm over a bounded slice of the other axis."""
    other = 1 - dim
    width = _scratch_chunk_width(
        tensor.shape[dim],
        tensor.shape[other],
        tensor.element_size(),
        budget=budget,
    )
    out = torch.empty(tensor.shape[other], dtype=tensor.dtype, device=tensor.device)
    for start in range(0, tensor.shape[other], width):
        stop = min(start + width, tensor.shape[other])
        index = [slice(None), slice(None)]
        index[other] = slice(start, stop)
        out[start:stop] = torch.linalg.vector_norm(tensor[tuple(index)], dim=dim)
    return out


def _retains_column_energy(rows, projected, gram, gram_rows):
    # A zero norm bound is trustworthy only for genuinely zero rows. Tiny
    # BF16 values can lose their entire squared norm in the FP32 token Gram.
    diagonal = gram.diagonal()
    reliable = ((diagonal >= torch.finfo(gram.dtype).tiny) | ~gram_rows.any(dim=1)).all()
    gram_sqrt = diagonal.sqrt()

    # The diagonal of the reassociated sketch is the squared gradient
    # norm for each feature. Compare it to an unsigned Cauchy-Schwarz
    # bound so signal in other features cannot hide a lost direction.
    tokens, features = rows.shape
    if features == 0:
        return torch.ones((), dtype=torch.bool, device=rows.device)
    eps = 32 * torch.finfo(rows.dtype).eps
    width = _scratch_chunk_width(
        tokens, features, rows.element_size(), planes=1, budget=_GRAM_SCRATCH_BYTES
    )
    energy = torch.empty(features, dtype=rows.dtype, device=rows.device)
    bound = torch.empty_like(energy)
    scratch = torch.empty((tokens, min(width, features)), dtype=rows.dtype, device=rows.device)
    for start in range(0, features, width):
        stop = min(start + width, features)
        count = stop - start
        chunk_rows = rows[:, start:stop]
        chunk_proj = projected[:, start:stop]
        buf = scratch[:, :count]
        torch.mul(chunk_rows, chunk_proj, out=buf)
        energy[start:stop] = buf.sum(dim=0)
        torch.abs(chunk_rows, out=buf)
        buf.mul_(gram_sqrt[:, None])
        bound[start:stop] = buf.sum(dim=0).square()
    return reliable & ((bound == 0) | (energy > eps * bound)).all()


def _retains_direct_energy(weight_gradient, input_norms, output_norms):
    """Compare both gradient axes against the contraction's unsigned norm bounds."""

    # Cauchy-Schwarz bounds each gradient feature by its operand's column
    # norm times the opposite operand's Frobenius norm. Use the square root
    # of the reassociated path's threshold because these are norms, not energies.
    margin = (32 * torch.finfo(weight_gradient.dtype).eps) ** 0.5
    input_bound = input_norms * (torch.linalg.vector_norm(output_norms) * margin)
    output_bound = output_norms * (torch.linalg.vector_norm(input_norms) * margin)
    input_gradient_norms = _chunked_vector_norm(weight_gradient, dim=0, budget=_DIRECT_SCRATCH_BYTES)
    output_gradient_norms = _chunked_vector_norm(weight_gradient, dim=1, budget=_DIRECT_SCRATCH_BYTES)
    retained_input = input_gradient_norms.isfinite() & ((input_bound == 0) | (input_gradient_norms > input_bound))
    retained_output = output_gradient_norms.isfinite() & ((output_bound == 0) | (output_gradient_norms > output_bound))
    return retained_input.all() & retained_output.all()


def _add_direct_gradient(sketch, x, dy):
    """Contract long captures in bounded token chunks."""
    tokens, k = x.shape
    n = dy.shape[1]
    rows = max(1, min(tokens, _DIRECT_SCRATCH_BYTES // max(1, (k + n) * 4)))
    x_norm_sq = torch.zeros(k, dtype=torch.float32, device=x.device)
    dy_norm_sq = torch.zeros(n, dtype=torch.float32, device=x.device)
    grad_weight = None
    for start in range(0, tokens, rows):
        stop = min(start + rows, tokens)
        # copy=True keeps the in-place square below off the caller's tensors.
        x_chunk = x[start:stop].to(dtype=torch.float32, copy=True)
        dy_chunk = dy[start:stop].to(dtype=torch.float32, copy=True)
        if grad_weight is None:
            grad_weight = dy_chunk.T @ x_chunk
        else:
            grad_weight.addmm_(dy_chunk.T, x_chunk)
        x_chunk.square_()
        x_norm_sq += x_chunk.sum(dim=0)
        del x_chunk
        dy_chunk.square_()
        dy_norm_sq += dy_chunk.sum(dim=0)
        del dy_chunk
    input_norms = x_norm_sq.sqrt()
    output_norms = dy_norm_sq.sqrt()
    if not _retains_direct_energy(grad_weight, input_norms, output_norms):
        return False
    sketch.input.addmm_(grad_weight.T, grad_weight)
    sketch.output.addmm_(grad_weight, grad_weight.T)
    return True


def _add_gram_gradient(sketch, x, dy):
    """Contract short captures through token grams in bounded feature chunks."""
    x_gram = x @ x.T
    dy_gram = dy @ dy.T
    input_projection = dy_gram @ x
    if not _retains_column_energy(x, input_projection, dy_gram, dy):
        return False
    output_projection = x_gram @ dy
    if not _retains_column_energy(dy, output_projection, x_gram, x):
        return False
    sketch.input.addmm_(x.T, input_projection)
    sketch.output.addmm_(dy.T, output_projection)
    return True


def _add_weight_gradient_panels(sketch, left, right):
    """Contract tokens in bounded FP64 chunks and accumulate a gradient panel."""
    tokens, left_width = left.shape
    right_width = right.shape[1]
    wide_device = left.device if left.device.type in ("cpu", "cuda") else torch.device("cpu")
    rows = max(1, min(tokens, _FALLBACK_SCRATCH_BYTES // max(1, (left_width + right_width) * 8)))
    for columns in left.split(_PANEL_WIDTH, dim=1):
        panel = None
        for start in range(0, tokens, rows):
            stop = min(start + rows, tokens)
            # Cast through FP32 to keep the previous downcast for FP64 inputs.
            left_chunk = columns[start:stop].float().to(device=wide_device, dtype=torch.float64)
            right_chunk = right[start:stop].float().to(device=wide_device, dtype=torch.float64)
            if panel is None:
                panel = left_chunk.T @ right_chunk
            else:
                panel.addmm_(left_chunk.T, right_chunk)
            del left_chunk, right_chunk
        if panel is None:
            panel = torch.zeros((columns.shape[1], right_width), dtype=torch.float64, device=wide_device)
        panel = panel.to(device=sketch.device, dtype=torch.float32)
        sketch.addmm_(panel.T, panel)
        del panel


@dataclass
class HessianSketch:
    input: torch.Tensor
    output: torch.Tensor

    @classmethod
    def empty(cls, k, n, device):
        return cls(torch.zeros((k, k), device=device, dtype=torch.float32),
                   torch.zeros((n, n), device=device, dtype=torch.float32))

    @torch.no_grad()
    def add(self, inputs, gradients):
        # A sequence's weight gradient is G = gradients.T @ inputs.
        # Sketch B accumulates G.T @ G and G @ G.T.
        with torch.autocast(device_type=self.input.device.type, enabled=False):
            for x, dy in zip(inputs, gradients, strict=True):
                if x.shape[0] == 0:
                    continue
                if x.shape[0] < min(x.shape[1], dy.shape[1]):
                    x_fp32, dy_fp32 = x.float(), dy.float()
                    retained = _add_gram_gradient(self, x_fp32, dy_fp32)
                    del x_fp32, dy_fp32
                else:
                    retained = _add_direct_gradient(self, x, dy)
                if retained:
                    continue

                # Keep FP64 contraction panels bounded. Accelerators without
                # native FP64 use the CPU and move only the computed FP32 panel.
                _add_weight_gradient_panels(self.input, dy, x)
                _add_weight_gradient_panels(self.output, x, dy)


def _capture_projection(name, sketch, statistics_mask, calls):
    def capture(module, args, output):
        inputs = args[0].detach()
        mask = statistics_mask()
        if name in calls:
            calls[name] = []
        else:
            calls[name] = None

        def accumulate(gradient):
            x = inputs.reshape(1, -1, inputs.shape[-1])
            dy = gradient.reshape(1, -1, gradient.shape[-1])
            if mask is not None:
                x, dy = x[:, mask], dy[:, mask]
            pending = calls[name]
            if pending is None:
                sketch.add(x, dy)
            else:
                pending.append((x, dy))

        output.register_hook(accumulate)

    return capture


@torch.inference_mode(False)
def collect_hessian_sketches(model, projections, batches, *, device, seed, exclude_token_ids=None):
    """Estimate partial traces of the model Fisher on a dense teacher."""
    if exclude_token_ids is not None:
        exclude_token_ids = tuple(exclude_token_ids)
    parameters = list(model.parameters())
    requires_grad = [p.requires_grad for p in parameters]
    handles = []
    sketches = {}
    calls = {}
    rng = torch.Generator(device=device).manual_seed(seed)
    training_modes = [(module, module.training) for module in model.modules()]
    samples = 0
    keep_statistics = None
    try:
        model.eval()
        model.requires_grad_(False)
        for name, module in projections.items():
            sketch = HessianSketch.empty(module.in_features, module.out_features, device)
            sketches[name] = sketch
            handles.append(module.register_forward_hook(_capture_projection(name, sketch, lambda: keep_statistics, calls)))
        handles.append(model.get_input_embeddings().register_forward_hook(
            lambda _module, _args, output: output.requires_grad_(True)
        ))
        with torch.inference_mode(False), torch.enable_grad(), tf32_high_precision_guard():
            for batch in batches:
                ids = batch["input_ids"].to(device)
                mask = batch.get("attention_mask")
                mask = mask.to(device).bool() if mask is not None else torch.ones_like(ids, dtype=torch.bool)
                if ids.ndim == 1:
                    ids = ids.unsqueeze(0)
                if mask.ndim == 1:
                    mask = mask.unsqueeze(0)
                if ids.ndim != 2 or mask.shape != ids.shape:
                    raise ValueError("CPTC expects matching token and mask vectors or batches")
                for tokens, keep in zip(ids.split(1), mask.split(1), strict=True):
                    # Preparer batches can include padding. Strip it per
                    # sequence so padding neither enters the model nor G.
                    tokens = tokens[keep][None, :]
                    if tokens.numel() == 0:
                        continue
                    if exclude_token_ids is not None:
                        flat_tokens = tokens.flatten()
                        keep_statistics = torch.ones_like(flat_tokens, dtype=torch.bool)
                        for token_id in exclude_token_ids:
                            keep_statistics &= flat_tokens != token_id
                    logits = model(input_ids=tokens, use_cache=False).logits.flatten(0, 1)
                    with torch.no_grad():
                        target = torch.cat([
                            torch.multinomial(part.float().softmax(-1), 1, generator=rng).flatten()
                            for part in logits.split(128)
                        ])
                    cross_entropy(logits.float(), target, reduction="sum").backward()
                    del logits
                    # Shared projections have one weight gradient per sequence.
                    # Include cross terms by contracting all calls together.
                    for name, pending in calls.items():
                        if pending:
                            sketches[name].add(
                                torch.cat([x for x, _ in pending], dim=1),
                                torch.cat([dy for _, dy in pending], dim=1),
                            )
                            pending.clear()
                    calls.clear()
                    samples += 1
                    if samples % 16 == 0:
                        log.info(f"CPTC: collected two-sided Hessian sketches for {samples} sequences")
        if samples == 0:
            raise ValueError("CPTC Hessian calibration requires at least one nonempty sequence")
        return sketches
    finally:
        for handle in handles:
            handle.remove()
        for parameter, old in zip(parameters, requires_grad, strict=True):
            parameter.requires_grad_(old)
        # A recursive train() call would overwrite intentionally mixed modes.
        for module, was_training in training_modes:
            module.training = was_training


@torch.inference_mode(False)
def collect_model_hessian_sketches(qmodel, batches, *, exclude_token_ids=None):
    from ..utils.model import get_layers_with_prefixes
    from ..utils.offload import materialize_remaining_meta_modules
    from .cptc_yaqa import validate_tile_shape

    model, config = qmodel.model, qmodel.quantize_config
    subsets = qmodel.simple_layer_modules(model.config, config)
    layers, paths = get_layers_with_prefixes(model, qmodel.extract_layers_node())
    projections = {}
    for path, layer in zip(paths, layers, strict=True):
        for subset in subsets:
            for relative in subset:
                name = f"{path}.{relative}"
                if config.dynamic_get(layer_name=name) is False:
                    continue
                try:
                    projection = layer.get_submodule(relative)
                except AttributeError:
                    # A tree can list both layouts of a conditional block: the
                    # routed-expert projections and the dense fallback. Only
                    # one exists on a given layer, so a missing branch is a
                    # spec that does not apply here, not an error.
                    continue
                if not qmodel.should_quantize_module(model, name, projection, config):
                    continue
                projections[name] = projection
    if config.lm_head and config.dynamic_get(layer_name=qmodel.lm_head) is not False:
        projections[qmodel.lm_head] = model.get_submodule(qmodel.lm_head)
    for name, projection in projections.items():
        if not isinstance(projection, torch.nn.Linear):
            raise ValueError(f"CPTC YAQA requires a linear projection at {name}")
        validate_tile_shape(projection.in_features, projection.out_features, config.block_size)

    device = as_torch_device(config.placement.device)
    materialize_remaining_meta_modules(qmodel)
    original_device = model.device
    try:
        model.to(device)
        return collect_hessian_sketches(
            model, projections, batches, device=device, seed=config.yaqa_seed,
            exclude_token_ids=exclude_token_ids,
        )
    finally:
        model.to(original_device)
