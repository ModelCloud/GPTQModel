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


def _add_weight_gradient_panels(sketch, left, right):
    """Contract the tokens first and accumulate a bounded gradient panel."""
    for columns in left.split(256, dim=1):
        panel = (columns.T @ right).to(device=sketch.device, dtype=torch.float32)
        sketch.addmm_(panel.T, panel)


def _retains_column_energy(rows, projected, gram):
    # The diagonal of the reassociated sketch is the squared gradient
    # norm for each feature. Compare it to an unsigned Cauchy-Schwarz
    # bound so signal in other features cannot hide a lost direction.
    energy = (rows * projected).sum(dim=0)
    bound = (rows.abs() * gram.diagonal().sqrt()[:, None]).sum(dim=0).square()
    return ((bound == 0) | (energy > (32 * torch.finfo(rows.dtype).eps) * bound)).all()


def _retains_direct_energy(weight_gradient, inputs, gradients):
    """Compare both gradient axes against the contraction's unsigned norm bounds."""

    # Cauchy-Schwarz bounds each gradient feature by its operand's column
    # norm times the opposite operand's Frobenius norm. Use the square root
    # of the reassociated path's threshold because these are norms, not energies.
    margin = (32 * torch.finfo(weight_gradient.dtype).eps) ** 0.5
    input_norms = torch.linalg.vector_norm(inputs, dim=0)
    output_norms = torch.linalg.vector_norm(gradients, dim=0)
    input_bound = input_norms * (torch.linalg.vector_norm(output_norms) * margin)
    output_bound = output_norms * (torch.linalg.vector_norm(input_norms) * margin)
    input_gradient_norms = torch.linalg.vector_norm(weight_gradient, dim=0)
    output_gradient_norms = torch.linalg.vector_norm(weight_gradient, dim=1)
    retained_input = input_gradient_norms.isfinite() & ((input_bound == 0) | (input_gradient_norms > input_bound))
    retained_output = output_gradient_norms.isfinite() & ((output_bound == 0) | (output_gradient_norms > output_bound))
    return retained_input.all() & retained_output.all()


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
                x, dy = x.float(), dy.float()
                if x.shape[0] < min(x.shape[1], dy.shape[1]):
                    x_gram, dy_gram = x @ x.T, dy @ dy.T
                    input_projection, output_projection = dy_gram @ x, x_gram @ dy
                    input_retained = _retains_column_energy(x, input_projection, dy_gram)
                    output_retained = _retains_column_energy(dy, output_projection, x_gram)
                    if input_retained & output_retained:
                        self.input.addmm_(x.T, input_projection)
                        self.output.addmm_(dy.T, output_projection)
                        continue
                else:
                    grad_weight = dy.T @ x
                    if _retains_direct_energy(grad_weight, x, dy):
                        self.input.addmm_(grad_weight.T, grad_weight)
                        self.output.addmm_(grad_weight, grad_weight.T)
                        del grad_weight
                        continue
                    del grad_weight

                # Keep FP64 contraction panels bounded. Accelerators without
                # native FP64 use the CPU and move only the computed FP32 panel.
                wide_device = x.device if x.device.type in ("cpu", "cuda") else torch.device("cpu")
                x = x.to(device=wide_device, dtype=torch.float64)
                dy = dy.to(device=wide_device, dtype=torch.float64)
                _add_weight_gradient_panels(self.input, dy, x)
                _add_weight_gradient_panels(self.output, x, dy)


def _capture_projection(sketch, statistics_mask):
    def capture(module, args, output):
        inputs = args[0].detach()
        mask = statistics_mask()

        def accumulate(gradient):
            x = inputs.reshape(1, -1, inputs.shape[-1])
            dy = gradient.reshape(1, -1, gradient.shape[-1])
            if mask is not None:
                x, dy = x[:, mask], dy[:, mask]
            sketch.add(x, dy)

        output.register_hook(accumulate)

    return capture


@torch.inference_mode(False)
def collect_hessian_sketches(model, projections, batches, *, device, seed, exclude_token_ids=None):
    """Estimate partial traces of the model Fisher on a dense teacher."""
    parameters = list(model.parameters())
    requires_grad = [p.requires_grad for p in parameters]
    handles = []
    sketches = {}
    rng = torch.Generator(device=device).manual_seed(seed)
    was_training = model.training
    samples = 0
    keep_statistics = None
    try:
        model.eval()
        model.requires_grad_(False)
        for name, module in projections.items():
            sketch = HessianSketch.empty(module.in_features, module.out_features, device)
            sketches[name] = sketch
            handles.append(module.register_forward_hook(_capture_projection(sketch, lambda: keep_statistics)))
        handles.append(model.get_input_embeddings().register_forward_hook(
            lambda _module, _args, output: output.requires_grad_(True)
        ))
        with torch.inference_mode(False), torch.enable_grad(), tf32_high_precision_guard():
            for batch in batches:
                ids = batch["input_ids"].to(device)
                mask = batch.get("attention_mask")
                mask = mask.to(device).bool() if mask is not None else torch.ones_like(ids, dtype=torch.bool)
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
        model.train(was_training)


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
