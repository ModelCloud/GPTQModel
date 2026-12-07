# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Layerwise GPTQ calibration of dense standalone Llama checkpoints on CPU."""

import math

import torch
from torch import nn

from .awq_quantize import _awq_affine_qparams, _awq_bound_affine_codes
from .gptq import GPTQLinear, _pack_last
from .llama import _rotary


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


def _hidden_batches(data, embedding):
    batches = []
    for sample in data:
        ids = torch.as_tensor(sample, device="cpu")
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        if ids.ndim != 2 or not ids.numel() or ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("Calibration samples must be nonempty unpadded token-ID sequences or matrices")
        if ids.min() < 0 or ids.max() >= embedding.size(0):
            raise ValueError("Calibration token ID is outside model vocabulary")
        batches.append(nn.functional.embedding(ids.long(), embedding))
    if not batches:
        raise ValueError("At least one calibration sample is required")
    return batches


def _collect_factor(first, hidden, run, damp_percent, desc_act):
    gram = torch.zeros((first.in_features, first.in_features), dtype=torch.float32)
    tokens = 0

    def record(module, args):
        nonlocal tokens
        x = args[0].reshape(-1, module.in_features).float()
        gram.addmm_(x.T, x)
        tokens += x.size(0)

    hook = first.register_forward_pre_hook(record)
    try:
        for x in hidden:
            run(x)
    finally:
        hook.remove()
    return _inverse_factor(gram.div_(tokens), damp_percent, desc_act)


_GROUPS = (
    ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    ("self_attn.o_proj",),
    ("mlp.gate_proj", "mlp.up_proj"),
    ("mlp.down_proj",),
)


@torch.no_grad()
def calibrated_llama_tensors(model, index, calibration_data, *, group_size, checkpoint_format, damp_percent, desc_act):
    """Yield packed weights after sequential GPTQ calibration on unpadded token batches."""
    if model.config["model_type"] != "llama" or checkpoint_format not in ("gptq", "gptq_v2"):
        raise ValueError("Calibration requires Llama and a GPTQ checkpoint format")
    embed = index.refs.get("model.embed_tokens.weight") or index.refs["lm_head.weight"]
    embedding = embed.load()
    replay_dtype = embedding.dtype
    hidden = _hidden_batches(calibration_data, embedding)
    del embedding
    for layer_idx, layer in enumerate(model.model.layers):
        prefix = f"model.layers.{layer_idx}."
        # All unprocessed projections are original dense weights. Processed
        # projections replay through the same packed kernel used on reload.
        for group in _GROUPS:
            for path in group:
                packed = layer.get_submodule(path)
                with torch.device("meta"):
                    dense = nn.Linear(packed.in_features, packed.out_features, bias=packed.bias is not None)
                layer.set_submodule(path, dense)
        for name, _ in layer.named_parameters():
            tensor = index.refs[prefix + name].load().to(replay_dtype)
            if not torch.isfinite(tensor).all():
                raise ValueError(f"Non-finite dense checkpoint tensor: {prefix}{name}")
            owner, _, leaf = name.rpartition(".")
            setattr(layer.get_submodule(owner), leaf, nn.Parameter(tensor, requires_grad=False))

        del tensor

        def run(x):
            pos = torch.arange(x.size(1))[None]
            rotations = _rotary(pos, model.head_dim, model.rope, x.dtype)
            return layer(x, rotations, None, None)

        for group in _GROUPS:
            first = layer.get_submodule(group[0])
            factor, order, dead = _collect_factor(first, hidden, run, damp_percent, desc_act)
            for path in group:
                dense = layer.get_submodule(path)
                ref = index.refs[prefix + path + ".weight"]
                # Match the loader's default embedding dtype during replay while
                # selecting and serializing scales in the source weight dtype.
                source_weight = dense.weight if ref.dtype == replay_dtype else ref.load()
                values = _quantize_projection(source_weight, factor, order, dead, group_size, checkpoint_format)
                del source_weight
                with torch.device("meta"):
                    packed = GPTQLinear(dense.in_features, dense.out_features, group_size,
                                        dense.bias is not None, checkpoint_format=checkpoint_format)
                for name, value in values.items():
                    yield prefix + path + "." + name, value
                    if name == "scales":
                        packed.set_scales(value)
                    else:
                        setattr(packed, name, value)
                packed.bias = dense.bias
                layer.set_submodule(path, packed)
            del factor, first, dense
        for i, x in enumerate(hidden):
            hidden[i] = run(x)
        # Release this block before materializing the next one.
        model.model.layers[layer_idx] = nn.Identity()
        del packed, values
