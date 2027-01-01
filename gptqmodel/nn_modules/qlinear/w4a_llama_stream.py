# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Scale-aware W4A activation stream across Llama decoder operators.

The model's registered parameters and module tree are retained. Only
inference forward methods for fully selected decoder layers are replaced.
"""

from __future__ import annotations

from functools import partial
from types import MethodType

import torch

from gptqmodel_torch.attention_keys import resolve_post_attn_layernorm, resolve_projection_name

from .w4a_activation import (
    _W4A_FULL_PLANE_BYTES,
    W4AActivation,
    _CalibratedNVFP4Scale,
    _row_chunk_size,
    pack_activation,
)
from .w4a_boundary import (
    NVFP4BoundaryQuantizer,
    layer_mlp_policy,
    norm_codes_fused,
    normalize_producer_scales,
    nvfp4_producer_specs,
    pack_boundary,
    validate_producer_scales,
)
from .w4a_floatx import W4AFP8Linear
from .w4a_nvfp4 import W4ANVFP4Linear


_ATTN_ROLES = ("q", "k", "v", "out")
_MLP_ROLES = ("gate", "up", "down")


def _resolve_projection_names(module, roles):
    names = tuple(resolve_projection_name(module, role) for role in roles)
    if None in names:
        missing = [role for role, name in zip(roles, names) if name is None]
        raise ValueError(f"W4A stream cannot resolve {type(module).__name__} projections: {missing}.")
    return names


def _projections(module, names):
    return tuple(getattr(module, name) for name in names)


def _refresh_headroom_consumers(layer: torch.nn.Module) -> None:
    """Re-point stored headroom consumer references at this layer's projections.

    ``_w4a_output_scale_consumers`` holds live modules rather than tensor views
    so that replacing an ``activation_global_scale`` buffer is still observed.
    A data-parallel replica copies ``__dict__`` shallowly, which leaves those
    references pointing at the original device's projections; re-resolving them
    from the layer keeps every replica on its own operands. Norms that own no
    headroom scale never receive the attribute and are skipped.
    """
    for norm, module in (
        (layer.input_layernorm, layer.self_attn),
        (resolve_post_attn_layernorm(layer), layer.mlp),
    ):
        if hasattr(norm, "_w4a_output_scale_consumers"):
            norm._w4a_output_scale_consumers = _projections(module, module._w4a_projection_names[:-1])


def _headroom_scale(recipe: str | None, consumer=None):
    if recipe not in {"nvidia_headroom", "least_squares_headroom"}:
        return None
    scale = getattr(consumer, "activation_global_scale", None)
    if scale is None:
        raise RuntimeError("An NVFP4 headroom boundary is missing its calibrated global scale.")
    return _CalibratedNVFP4Scale(scale)


def _as_stream(x: torch.Tensor | W4AActivation, mode: str, recipe: str | None, owner=None) -> W4AActivation:
    if isinstance(x, W4AActivation):
        if x.mode != mode or x.recipe != recipe:
            raise ValueError(
                f"W4A stream policy mismatch: expected mode={mode}, recipe={recipe}; "
                f"got mode={x.mode}, recipe={x.recipe}."
            )
        if x.rotation_applied:
            raise ValueError("A rotated W4A operand cannot cross a decoder-layer boundary.")
        return x
    return pack_boundary(owner, "input", x, mode, recipe=recipe, reference=x)


def _set_boundary_policy(owner, boundary: str, mode: str, recipe: str | None) -> None:
    """Record the activation transport policy for one producer boundary.

    A mixed-precision stream declares its policy per boundary rather than per
    model, so attention boundaries can carry FP8 while MLP boundaries carry
    NVFP4 over the same native GPTQ INT4 weights.
    """
    setattr(owner, f"_w4a_{boundary}_mode", mode)
    setattr(owner, f"_w4a_{boundary}_recipe", recipe)


def _boundary_policy(owner, boundary: str) -> tuple[str, str | None]:
    mode = getattr(owner, f"_w4a_{boundary}_mode", None)
    if mode is None:
        raise RuntimeError(f"W4A boundary {boundary!r} has no activation policy installed.")
    return mode, getattr(owner, f"_w4a_{boundary}_recipe", None)


def _decode(value: torch.Tensor | W4AActivation,
            dtype: torch.dtype | None = None) -> torch.Tensor:
    return value.decode(dtype) if isinstance(value, W4AActivation) else value


def _add_stream(left: W4AActivation,
                right: torch.Tensor | W4AActivation, *, owner=None, boundary="output") -> W4AActivation:
    if isinstance(right, W4AActivation):
        if (left.mode != right.mode or left.shape != right.shape
                or left.model_dtype != right.model_dtype):
            raise ValueError("W4A residual operands must have matching mode, shape, and model dtype.")
        if left.recipe != right.recipe:
            raise ValueError("W4A residual operands must use the same activation recipe.")
        if right.rotation_applied:
            raise ValueError("A rotated W4A operand may only be consumed by its Linear.")
    elif tuple(right.shape) != left.shape:
        raise ValueError("A dense W4A residual branch must match the encoded residual shape.")
    if left.rotation_applied:
        raise ValueError("A rotated W4A operand may only be consumed by its Linear.")
    # The residual stream is not a GEMM operand. Add the exact compute-dtype
    # values and re-pack only the hardware operand, so the running hidden state
    # never accumulates 4-bit rounding across a decoder stack.
    left_exact = left.exact(torch.float32)
    right_decoded = _decode(right, torch.float32)
    # The residual sum is owned by this call.  When one operand is already a
    # private FP32 plane, add into it rather than allocating a third full
    # plane beside a cast reference and a decoded branch.
    left_owned = left.reference is None or left.reference.dtype != torch.float32
    right_owned = isinstance(right, W4AActivation)
    can_reuse = not (
        torch.is_grad_enabled()
        and (left_exact.requires_grad or right_decoded.requires_grad)
    )
    if can_reuse and left_owned:
        if right_decoded.dtype in (torch.float16, torch.bfloat16, torch.float32):
            left_exact.add_(right_decoded)
        else:
            left_exact.add_(right_decoded.float())
        summed = left_exact
    elif can_reuse and right_owned and right_decoded.dtype == torch.float32:
        torch.add(left_exact, right_decoded, out=right_decoded)
        summed = right_decoded
    elif right_decoded.dtype in (torch.float16, torch.bfloat16):
        # Type promotion casts the model-dtype operand while adding, so the
        # addition never materializes a full FP32 copy of the branch.
        summed = left_exact + right_decoded
    else:
        summed = left_exact + right_decoded.float()
    mode, recipe = _boundary_policy(owner, boundary)
    return pack_boundary(owner, boundary, summed, mode, model_dtype=left.model_dtype, recipe=recipe,
                         reference=summed)


def _norm_forward(self, hidden_states: W4AActivation) -> W4AActivation:
    if not isinstance(hidden_states, W4AActivation):
        raise TypeError("W4A RMSNorm requires an encoded activation and its scales.")
    if hidden_states.rotation_applied:
        raise ValueError("RMSNorm cannot consume a projection-rotated W4A operand.")
    mode, recipe = _boundary_policy(self, "norm")
    x = hidden_states.exact(torch.float32)
    preserve_norm_codes = (
        getattr(self, "_w4a_preserve_norm_codes", False) and mode == "w4a_nvfp4"
        and hidden_states.mode == mode and hidden_states.recipe == recipe
    )
    reference = hidden_states.reference
    # `exact(float32)` returns the caller-visible reference when it is already
    # FP32, so only a freshly cast or decoded plane may be mutated in place.
    owned = (reference is None or reference.dtype != torch.float32)
    needs_grad = torch.is_grad_enabled() and (
        x.requires_grad or self.weight.requires_grad
    )
    if owned and not needs_grad and x.is_contiguous():
        width = x.shape[-1]
        rows = x.numel() // width
        flat = x.reshape(rows, width)
        bounded = rows * width * 4 > _W4A_FULL_PLANE_BYTES
        chunk = _row_chunk_size(width)
        if preserve_norm_codes:
            if bounded:
                inv_rms = torch.empty(rows, device=x.device, dtype=torch.float32)
                for start in range(0, rows, chunk):
                    stop = min(rows, start + chunk)
                    part = flat[start:stop]
                    variance = part.square().mean(dim=-1, keepdim=True)
                    inv_rms[start:stop] = torch.rsqrt(
                        variance + self.variance_epsilon
                    ).reshape(-1)
            else:
                variance = flat.square().mean(dim=-1, keepdim=True)
                inv_rms = torch.rsqrt(
                    variance + self.variance_epsilon
                ).reshape(-1)
            # The reciprocal RMS comes from the norm arithmetic on this device.
            # Keep that result and any nonfinite inputs in the tensor path.
            return hidden_states._rescale_tokens(inv_rms, validate_finiteness=False)
        if bounded:
            # Normalize and multiply in bounded row chunks, reusing the private
            # FP32 plane instead of allocating a second full-size product.
            for start in range(0, rows, chunk):
                stop = min(rows, start + chunk)
                part = flat[start:stop]
                variance = part.square().mean(dim=-1, keepdim=True)
                part.mul_(torch.rsqrt(variance + self.variance_epsilon))
        else:
            variance = flat.square().mean(dim=-1, keepdim=True)
            flat.mul_(torch.rsqrt(variance + self.variance_epsilon))
        flat.mul_(self.weight.float())
        y = x
    else:
        variance = x.square().mean(dim=-1, keepdim=True)
        inv_rms = torch.rsqrt(variance + self.variance_epsilon)
        # The token-rescale shortcut leaves the FP4 codes and hardware scales
        # untouched, so it is only valid when this norm reproduces the carrier it
        # consumed. Across a mode change the operand must be repacked.
        if preserve_norm_codes:
            # The reciprocal RMS comes from the norm arithmetic on this device.
            # Keep that result and any nonfinite inputs in the tensor path.
            return hidden_states._rescale_tokens(inv_rms.reshape(-1), validate_finiteness=False)
        y = x * inv_rms
        # Reuse the product buffer for the norm-weight multiply instead of
        # allocating a second full FP32 activation plane.
        y.mul_(self.weight.float())
    consumers = getattr(self, "_w4a_output_scale_consumers", (None,))
    return pack_activation(
        y, mode,
        global_scale=_headroom_scale(recipe, consumers[0]),
        model_dtype=hidden_states.model_dtype, recipe=recipe, reference=y,
    )


def _final_norm_forward(self, hidden_states: torch.Tensor | W4AActivation) -> torch.Tensor:
    """Consume the encoded final decoder output at the unquantized head edge."""
    is_carrier = isinstance(hidden_states, W4AActivation)
    if is_carrier:
        output_dtype = hidden_states.model_dtype
        source = hidden_states.reference
        if source is None:
            y = hidden_states.decode().float()
            variance = y.square().mean(dim=-1, keepdim=True)
            inv_rms = torch.rsqrt(variance + self.variance_epsilon)
            if y.requires_grad:
                y = y * inv_rms
            else:
                y.mul_(inv_rms)
            return self.weight * y.to(output_dtype)
        shape = tuple(hidden_states.shape)
        round_source = True
    else:
        output_dtype = hidden_states.dtype
        source = hidden_states
        shape = tuple(hidden_states.shape)
        round_source = False

    weight = self.weight
    needs_grad = torch.is_grad_enabled() and (
        source.requires_grad or weight.requires_grad
    )
    if needs_grad:
        y = (source.to(output_dtype) if round_source else source).float()
        variance = y.square().mean(dim=-1, keepdim=True)
        inv_rms = torch.rsqrt(variance + self.variance_epsilon)
        if y.requires_grad:
            y = y * inv_rms
        else:
            y.mul_(inv_rms)
        return weight * y.to(output_dtype)

    width = shape[-1]
    rows = source.numel() // width
    if rows * width * 4 <= _W4A_FULL_PLANE_BYTES or not source.is_contiguous():
        # Match `exact()` then `float()` without retaining both planes, and
        # release the FP32 plane before the output cast is multiplied.
        y = (source.to(output_dtype) if round_source else source).float()
        variance = y.square().mean(dim=-1, keepdim=True)
        inv_rms = torch.rsqrt(variance + self.variance_epsilon)
        y.mul_(inv_rms)
        cast = y.to(output_dtype)
        del y
        if weight.dtype == cast.dtype:
            cast.mul_(weight)
            return cast
        return weight * cast

    flat = source.reshape(rows, width)
    out_dtype = torch.promote_types(weight.dtype, output_dtype)
    out = torch.empty(shape, device=source.device, dtype=out_dtype)
    if rows:
        out_flat = out.reshape(rows, width)
        chunk = _row_chunk_size(width)
        for start in range(0, rows, chunk):
            stop = min(rows, start + chunk)
            part = flat[start:stop]
            y = (part.to(output_dtype) if round_source else part).float()
            variance = y.square().mean(dim=-1, keepdim=True)
            y.mul_(torch.rsqrt(variance + self.variance_epsilon))
            cast = y.to(output_dtype)
            if weight.dtype == cast.dtype:
                cast.mul_(weight)
            else:
                cast = weight * cast
            out_flat[start:stop].copy_(cast)
    return out


def _attn_forward(self, hidden_states: W4AActivation, position_embeddings=None,
                       attention_mask=None, cache=None, **kwargs):
    from gptqmodel.models.ports.native.llama.modeling_llama import (
        apply_rotary_pos_emb,
        eager_attn_forward,
    )

    if not isinstance(hidden_states, W4AActivation):
        raise TypeError("W4A attention requires an encoded activation and its scales.")
    if hidden_states.rotation_applied:
        raise ValueError("Attention cannot consume a projection-rotated W4A operand.")
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    q, k, v, out = _projections(self, self._w4a_projection_names)
    query_states = _decode(q(hidden_states)).view(hidden_shape).transpose(1, 2)
    key_states = _decode(k(hidden_states)).view(hidden_shape).transpose(1, 2)
    value_states = _decode(v(hidden_states)).view(hidden_shape).transpose(1, 2)
    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
    if cache is not None:
        key_states, value_states = cache.update(key_states, value_states, self.layer_idx)

    attn_interface = self.config.attention_plan.kernel or eager_attn_forward
    attn_output, attn_weights = attn_interface(
        self, query_states, key_states, value_states, attention_mask,
        dropout=0.0 if not self.training else self.attention_dropout,
        scaling=self.scaling, **kwargs,
    )
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    mode, recipe = _boundary_policy(self, "output")
    encoded = pack_boundary(
        self, "output", attn_output, mode, model_dtype=hidden_states.model_dtype,
        recipe=recipe,
        global_scale=_headroom_scale(recipe, out),
        reference=attn_output,
    )
    return out(encoded), attn_weights


def _mlp_forward(self, x: W4AActivation) -> W4AActivation:
    if not isinstance(x, W4AActivation):
        raise TypeError("W4A MLP requires an encoded activation and its scales.")
    gate, up, down = _projections(self, self._w4a_projection_names)
    product = self.act_fn(_decode(gate(x)))
    up_value = _decode(up(x))
    if product.requires_grad or up_value.requires_grad:
        product = product * up_value
    else:
        # Both operands are fresh projection outputs, so the act buffer can own
        # the product instead of allocating a second model-dtype plane.
        product.mul_(up_value)
    rotated = bool(down.online_full_had or down.online_partial_had)
    if rotated:
        product = down._apply_rotation_to_input(product)
    mode, recipe = _boundary_policy(self, "product")
    encoded = pack_boundary(
        self, "product", product, mode, model_dtype=x.model_dtype, recipe=recipe,
        global_scale=_headroom_scale(recipe, down),
        rotation_applied=rotated,
        reference=product,
    )
    return down(encoded)


def _layer_forward(self, hidden_states: torch.Tensor | W4AActivation,
                   attention_mask=None, position_ids=None, cache=None,
                   use_cache=False, position_embeddings=None, **kwargs) -> W4AActivation:
    if self._w4a_stream_require_input and not isinstance(hidden_states, W4AActivation):
        raise TypeError("A W4A decoder layer after another W4A layer must receive encoded activations and scales.")
    mode, recipe = _boundary_policy(self, "input")
    x = _as_stream(hidden_states, mode, recipe, owner=self)
    residual = x
    _refresh_headroom_consumers(self)
    x = self.input_layernorm(x)
    x, _ = self.self_attn(
        hidden_states=x, attention_mask=attention_mask, position_ids=position_ids,
        cache=cache, use_cache=use_cache,
        position_embeddings=position_embeddings, **kwargs,
    )
    x = _add_stream(residual, x, owner=self, boundary="attention_residual")
    residual = x
    x = resolve_post_attn_layernorm(self)(x)
    x = self.mlp(x)
    return _add_stream(residual, x, owner=self, boundary="output")


def _decode_input(_module, args):
    if args and isinstance(args[0], W4AActivation):
        return (args[0].exact(), *args[1:])
    return None


def _replicate_for_data_parallel(self):
    """Copy this module for one data-parallel replica with its own bindings.

    ``torch.nn.Module._replicate_for_data_parallel`` copies ``__dict__``
    shallowly, so a replica inherits the original's bound stream forwards and
    keeps running the original device's parameters. Re-bind every recorded
    forward to the replica here. Submodules are re-linked by
    ``torch.nn.parallel.replicate`` only after this returns, so anything read
    out of the module tree is resolved lazily per forward instead.
    """
    base = next(
        klass.__dict__["_replicate_for_data_parallel"]
        for klass in type(self).__mro__
        if "_replicate_for_data_parallel" in klass.__dict__
    )
    replica = base(self)
    for attr in getattr(self, "_w4a_bound_forward_attrs", ()):
        bound = getattr(self, attr, None)
        if isinstance(bound, MethodType):
            setattr(replica, attr, MethodType(bound.__func__, replica))
    return replica


def _track_bound_forward(module, attr: str) -> None:
    """Record an instance-level bound method and make replicas re-bind it."""
    attrs = list(getattr(module, "_w4a_bound_forward_attrs", ()))
    if attr not in attrs:
        attrs.append(attr)
    module._w4a_bound_forward_attrs = tuple(attrs)
    if "_replicate_for_data_parallel" not in module.__dict__:
        module._replicate_for_data_parallel = MethodType(_replicate_for_data_parallel, module)


def _bind_forward(module, function) -> None:
    bound = MethodType(function, module)
    # `transformers.modeling_layers.GradientCheckpointingLayer` wraps the
    # class-level `forward` at class-creation time. An instance-level
    # `forward` shadows that wrapper, so binding a decoder layer here would
    # silently disable activation checkpointing. Keep the same contract on
    # the replacement forward so a later `gradient_checkpointing_enable()`
    # still recomputes the layer during backward.
    if hasattr(module, "gradient_checkpointing"):
        def forward_with_checkpointing(self, *args, **kwargs):
            if self.gradient_checkpointing and self.training:
                # Mirror `GradientCheckpointingLayer.forward_with_checkpointing`
                # exactly, including the missing-function failure: a cache
                # writer must not append during the backward replay, so the
                # cache kwargs are cleared for this call. `kwargs` is the
                # call's own dict; the cache object itself is never mutated.
                # This instance binding is the outermost wrapper by
                # construction (it replaces `module.forward`), so the class
                # wrapper's `is_outermost` guard has nothing to defer to.
                if "use_cache" in kwargs and kwargs["use_cache"]:
                    kwargs["use_cache"] = False
                if not getattr(self, "_can_checkpoint_with_cache", False):
                    if "cache" in kwargs and kwargs["cache"] is not None:
                        kwargs["cache"] = None
                    if "layer_past" in kwargs and kwargs["layer_past"] is not None:
                        kwargs["layer_past"] = None
                return self._gradient_checkpointing_func(
                    partial(function, self, **kwargs), *args
                )
            return function(self, *args, **kwargs)

        bound = MethodType(forward_with_checkpointing, module)
    # The placement hook wraps `forward` and invokes `_placement_forward`.
    # Replacing only `forward` would be bypassed by that wrapper.
    if hasattr(module, "_placement_hook") and hasattr(module, "_placement_forward"):
        module._placement_forward = bound
        _track_bound_forward(module, "_placement_forward")
    else:
        module.forward = bound
        _track_bound_forward(module, "forward")


def install_w4a_llama_stream(model: torch.nn.Module, mode: str,
                             recipe: str | None = None,
                             global_scales: dict[str, float] | None = None,
                             attention_mode: str | None = None,
                             attention_recipe: str | None = None,
                             mlp_fp8_layers: tuple[int, ...] | None = None,
                             fused_norms: bool = False) -> None:
    """Install an encoded stream on complete W4A Llama decoder layers.

    ``mode``/``recipe`` describe the MLP operand. ``attention_mode`` defaults to
    ``mode``; a mixed-precision recipe passes ``attention_mode="w4afp8"`` so the
    attention projections carry FP8 while the MLP keeps NVFP4, which is the
    split NVIDIA's W4A4 model recipes use.

    ``mlp_fp8_layers`` names decoder layers whose MLP boundaries carry FP8
    instead of the wide-range operand. Per-layer precision selection is how
    ModelOpt keeps the few most sensitive blocks out of the 4-bit activation
    grid; every other layer keeps the stream default.

    ``fused_norms`` states that the rotation folded the RMSNorm weights into
    the projections and reset the norms to unit weights. Non-headroom NVFP4
    recipes can then reuse incoming codes and rescale the token multiplier.
    Headroom recipes always pack the normalized operand with its frozen scale.

    A partial decoder selection is rejected so its remaining projections
    cannot silently convert the stream back to ordinary BF16 tensors.
    """
    from ...quantization.activation_floatx import normalize_nvfp4_recipe

    attention_mode = attention_mode or mode
    if attention_mode not in {"w4afp8", "w4a_nvfp4"}:
        raise ValueError(f"Unsupported W4A attention activation mode: {attention_mode}.")
    if attention_recipe is None and attention_mode == "w4a_nvfp4":
        attention_recipe = recipe
    if attention_mode == "w4a_nvfp4":
        attention_recipe = normalize_nvfp4_recipe(attention_recipe)
    else:
        attention_recipe = None
    if mode not in {"w4afp8", "w4a_nvfp4"}:
        raise ValueError(f"Unsupported W4A activation stream mode: {mode}.")
    if mode == "w4a_nvfp4":
        from ...quantization.activation_floatx import normalize_nvfp4_recipe

        recipe = normalize_nvfp4_recipe(recipe)
    if global_scales is not None and mode != "w4a_nvfp4":
        raise ValueError("Calibrated producer scales require NVFP4")
    if mode == "w4afp8" and recipe is not None:
        raise ValueError("W4AFP8 does not use an NVFP4 scale recipe.")
    if mode == "w4a_nvfp4" and recipe not in {
        "nvidia", "nvidia_headroom", "four_six", "least_squares", "least_squares_headroom", "least_squares_grid"
    }:
        raise ValueError(
            "W4A NVFP4 requires an explicit `nvidia`, `nvidia_headroom`, "
            "`four_six`, `least_squares`, `least_squares_headroom`, or `least_squares_grid` recipe."
        )
    mlp_fp8_layers = tuple(mlp_fp8_layers or ())
    if len(set(mlp_fp8_layers)) != len(mlp_fp8_layers):
        raise ValueError("W4A per-layer MLP overrides must not repeat a decoder layer index.")
    if any(isinstance(index, bool) or not isinstance(index, int) or index < 0
           for index in mlp_fp8_layers):
        raise ValueError("W4A per-layer MLP overrides require non-negative decoder layer indices.")
    if mlp_fp8_layers and mode != "w4a_nvfp4":
        raise ValueError("A per-layer MLP override only refines an NVFP4 activation stream.")
    # Attention boundaries carry the narrow-range operand, the MLP boundaries
    # the wide-range one. Both may name the same policy for a uniform stream.
    fp8_mlp_layers = frozenset(mlp_fp8_layers)

    def mlp_policy(layer_index: int) -> tuple[str, str | None]:
        """Return the MLP transport policy for one decoder layer."""
        return layer_mlp_policy(layer_index, mode, recipe, fp8_mlp_layers)

    decoder = getattr(model, "model", None)
    layers = getattr(decoder, "layers", None)
    if layers is None or not layers or layers[0].__class__.__name__ != "LlamaDecoderLayer":
        raise ValueError("The W4A activation stream currently requires a Llama decoder model.")
    out_of_range = sorted(index for index in mlp_fp8_layers if index >= len(layers))
    if out_of_range:
        raise ValueError(f"W4A per-layer MLP overrides exceed the decoder depth: {out_of_range}")
    if global_scales is not None:
        global_scales = normalize_producer_scales(layers, global_scales)
    installed_mode = getattr(model, "_w4a_stream_mode", None)
    if installed_mode == mode:
        if (getattr(model, "_w4a_stream_recipe", None) != recipe
                or getattr(model, "_w4a_stream_attention_mode", None) != attention_mode
                or getattr(model, "_w4a_stream_attention_recipe", None) != attention_recipe
                or getattr(model, "_w4a_stream_mlp_fp8_layers", None) != mlp_fp8_layers
                or getattr(model, "_w4a_stream_fused_norms", None) != fused_norms
                or getattr(model, "_w4a_stream_global_scales", None) != global_scales):
            raise ValueError("A different W4A stream policy is already installed.")
    elif installed_mode is not None:
        raise ValueError("A different W4A activation stream is already installed.")

    selected = []
    projection_names = []
    headroom_norms = []
    for index, layer in enumerate(layers):
        attn_names = _resolve_projection_names(layer.self_attn, _ATTN_ROLES)
        mlp_names = _resolve_projection_names(layer.mlp, _MLP_ROLES)
        projection_names.append((attn_names, mlp_names))
        attn = _projections(layer.self_attn, attn_names)
        mlp = _projections(layer.mlp, mlp_names)
        modules = attn + mlp
        present = [isinstance(m, W4ANVFP4Linear) if mode == "w4a_nvfp4"
                   else isinstance(m, W4AFP8Linear) and not isinstance(m, W4ANVFP4Linear)
                   for m in modules]
        if any(present) and not all(present):
            raise ValueError("A W4A activation stream requires all seven projections in a selected Llama layer.")
        if all(present) and any(module.out_features % 128 for module in modules):
            raise ValueError("W4A activation transport requires every selected projection output width divisible by 128.")
        if all(present) and fused_norms:
            for norm in (layer.input_layernorm, resolve_post_attn_layernorm(layer)):
                if not norm_codes_fused(norm):
                    raise ValueError(
                        "NVFP4 RMSNorm code reuse requires RMSNorm weights fused into the "
                        "GPTQ projections."
                    )
        if all(present):
            layer_mlp_mode, layer_mlp_recipe = mlp_policy(index)
            # Validate every shared headroom operand before changing any
            # forwards or removing calibration replay. Reinstallation must
            # check the current buffers after a checkpoint replacement too.
            for norm, consumers, label, norm_mode, norm_recipe in (
                (layer.input_layernorm,
                 attn[:-1],
                 "Q/K/V", attention_mode, attention_recipe),
                (resolve_post_attn_layernorm(layer), mlp[:-1],
                 "gate/up", layer_mlp_mode, layer_mlp_recipe),
            ):
                if (norm_mode == "w4a_nvfp4"
                        and norm_recipe in {"nvidia_headroom", "least_squares_headroom"}):
                    scales = [consumer.activation_global_scale for consumer in consumers]
                    if not all(torch.equal(scales[0], value) for value in scales[1:]):
                        raise ValueError(f"Shared {label} NVFP4 carriers require identical calibrated scales.")
                    headroom_norms.append((norm, consumers))
        selected.append(all(present))
    if not any(selected):
        raise ValueError("No complete W4A decoder layer was found.")

    nvfp4_boundaries = []
    if mode == "w4a_nvfp4":
        # Only NVFP4 producers own a calibrated global scale; FP8 boundaries
        # pack dynamically, so a mixed stream needs a subset of the keys. The
        # subset follows the per-layer MLP policy, so a layer promoted to FP8
        # stops requiring an NVFP4 producer scale.
        nvfp4_boundaries = nvfp4_producer_specs(
            layers, selected, attention_mode=attention_mode, mode=mode, recipe=recipe,
            mlp_fp8_layers=fp8_mlp_layers,
        )
        validate_producer_scales(nvfp4_boundaries, global_scales)
    if installed_mode is not None:
        return
    for norm, consumers in headroom_norms:
        # Keep live consumers, not tensor views that become stale on .to() or
        # load_state_dict(assign=True). A plain tuple does not register the
        # projections a second time and deepcopy preserves the model links.
        norm._w4a_output_scale_consumers = consumers
    for owner, boundary, key in nvfp4_boundaries:
        index = int(key.split(".")[2])
        query_name = projection_names[index][0][0]
        device = layers[index].self_attn.get_submodule(query_name).qweight.device
        # The module remains movable; these copies are not saved as new
        # weight tensors. Metadata is the single serialization authority.
        owner.add_module(f"_w4a_{boundary}_quantizer", NVFP4BoundaryQuantizer(
            key, device, global_scales[key] if global_scales is not None else None,
        ))

    # Quantization installs the calibration replay on the dense model. Its
    # dtype-exit hooks live on decoder layers and the final norm, which the
    # packed-module replacement does not touch, so clear them before binding
    # the runtime stream or a runtime carrier reaches `_replay_exit`.
    from .w4a_llama_replay import uninstall_w4a_llama_replay

    uninstall_w4a_llama_replay(model)
    for index, (layer, enabled) in enumerate(zip(layers, selected)):
        if not enabled:
            continue
        layer_mlp_mode, layer_mlp_recipe = mlp_policy(index)
        attn_names, mlp_names = projection_names[index]
        for module, names, consumer_recipe in (
            (layer.self_attn, attn_names, attention_recipe),
            (layer.mlp, mlp_names, layer_mlp_recipe),
        ):
            module._w4a_projection_names = names
            for linear in _projections(module, names):
                linear._require_activation_stream = True
                linear._w4a_activation_recipe = consumer_recipe
        # Declare the transport policy at each producer boundary. Attention
        # boundaries may name a different mode than the MLP boundaries, which
        # is how a mixed FP8-attention / NVFP4-MLP stream is expressed.
        _set_boundary_policy(layer, "input", attention_mode, attention_recipe)
        _set_boundary_policy(layer, "attention_residual", layer_mlp_mode, layer_mlp_recipe)
        _set_boundary_policy(layer, "output", attention_mode, attention_recipe)
        _set_boundary_policy(layer.self_attn, "output", attention_mode, attention_recipe)
        _set_boundary_policy(layer.mlp, "product", layer_mlp_mode, layer_mlp_recipe)
        _set_boundary_policy(layer.input_layernorm, "norm", attention_mode, attention_recipe)
        post_attn_norm = resolve_post_attn_layernorm(layer)
        _set_boundary_policy(post_attn_norm, "norm", layer_mlp_mode, layer_mlp_recipe)
        layer._w4a_stream_mode = mode
        layer._w4a_stream_recipe = recipe
        layer._w4a_stream_require_input = index > 0 and selected[index - 1]
        attention_headroom = (
            attention_mode == "w4a_nvfp4"
            and attention_recipe in {"nvidia_headroom", "least_squares_headroom"}
        )
        mlp_headroom = (
            layer_mlp_mode == "w4a_nvfp4"
            and layer_mlp_recipe in {"nvidia_headroom", "least_squares_headroom"}
        )
        _bind_forward(layer, _layer_forward)
        _bind_forward(layer.self_attn, _attn_forward)
        _bind_forward(layer.mlp, _mlp_forward)
        # Headroom probes calibrate the normalized operand. Even fused norms
        # must pack that value with the frozen scale rather than reuse the
        # residual producer's dynamically scaled codes.
        layer.input_layernorm._w4a_preserve_norm_codes = (
            fused_norms and attention_mode == "w4a_nvfp4" and not attention_headroom
            and norm_codes_fused(layer.input_layernorm)
        )
        post_attn_norm._w4a_preserve_norm_codes = (
            fused_norms and layer_mlp_mode == "w4a_nvfp4" and not mlp_headroom
            and norm_codes_fused(post_attn_norm)
        )
        _bind_forward(layer.input_layernorm, _norm_forward)
        _bind_forward(post_attn_norm, _norm_forward)

    handles = []
    for layer, enabled in zip(layers, selected):
        if not enabled:
            handles.append(layer.register_forward_pre_hook(_decode_input))
    if selected[-1]:
        _bind_forward(decoder.norm, _final_norm_forward)
    else:
        handles.append(decoder.norm.register_forward_pre_hook(_decode_input))
    model._w4a_stream_handles = handles
    model._w4a_stream_mode = mode
    model._w4a_stream_recipe = recipe
    model._w4a_stream_attention_mode = attention_mode
    model._w4a_stream_attention_recipe = attention_recipe
    model._w4a_stream_mlp_fp8_layers = mlp_fp8_layers
    model._w4a_stream_fused_norms = fused_norms
    model._w4a_stream_global_scales = dict(global_scales) if global_scales is not None else None
