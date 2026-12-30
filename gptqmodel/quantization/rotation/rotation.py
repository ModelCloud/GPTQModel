# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

# Adapted from https://github.com/spcl/QuaRot/blob/main/fake_quant/rotation_utils.py
import typing

import torch

from gptqmodel_torch.linalg._gpu_dispatch import linalg_dispatch

from ...models.module_plan import ModulePlan
from ...utils.logger import setup_logger
from ...utils.model import get_module_by_name_prefix
from ...utils.tied_weights import snapshot_materialized_tied_weights
from ...utils.torch import torch_empty_cache
from .hadamard_utils import (
    apply_exact_had_to_linear,
    get_hadK,
    hadamard_supported,
    random_hadamard_matrix,
)


log = setup_logger()

# The model-wide rotation is fused into the saved weights, so it is part of the
# checkpoint, not a transient augmentation. Draw it from a private generator
# with a fixed default seed: the process-global RNG is shared with calibration
# and every other consumer, which made two identical quantization runs write
# different packed weights (#9689).
ROTATION_SEED = 0

_FUSE_WEIGHT_TILE_BYTES = 16 * 1024 * 1024
_ROTATION_WEIGHT_TILE_BYTES = 32 * 1024 * 1024


def resolve_head_dim(config) -> typing.Optional[int]:
    """Return the attention head width, honoring an explicit ``config.head_dim``.

    Transformers Llama (and its siblings) allow ``head_dim`` to differ from
    ``hidden_size // num_attention_heads``. Rotation must use the declared
    width, otherwise the V/O transforms reshape with the wrong chunk size.
    """

    head_dim = getattr(config, "head_dim", None)
    if isinstance(head_dim, int) and head_dim > 0:
        return head_dim

    hidden_size = getattr(config, "hidden_size", None)
    num_heads = getattr(config, "num_attention_heads", None)
    if (
        isinstance(hidden_size, int)
        and hidden_size > 0
        and isinstance(num_heads, int)
        and num_heads > 0
        and hidden_size % num_heads == 0
    ):
        return hidden_size // num_heads
    return None


def validate_rotation_dimensions(config, rotation: str) -> None:
    """Fail before any weight is modified when a rotated width has no exact Hadamard factor.

    ``rotate_model`` rotates embeddings, head, norms and attention in place
    before it reaches the MLP output, whose width is the only dimension that
    may lack a Hadamard transform. Checking here keeps a failed rotation from
    leaving a half-rotated model behind.
    """

    for dimension_name in ("hidden_size", "intermediate_size"):
        dimension = getattr(config, dimension_name, None)
        if not isinstance(dimension, int) or dimension <= 0:
            continue
        if not hadamard_supported(dimension):
            raise ValueError(
                f"rotation `{rotation}` is not supported for this model: "
                f"`{dimension_name}`={dimension} has no exact Hadamard transform "
                "(get_hadK requires a power-of-two width or a power-of-two multiple "
                "of one of 172, 156, 140, 108, 60, 52, 36, 28, 40, 20, 12). "
                "No weights were modified."
            )

    # The V/O transforms apply one exact Hadamard per attention head, which
    # needs a power-of-two width (``apply_exact_had_to_linear`` asserts it).
    head_dim = resolve_head_dim(config)
    if head_dim is not None and not (head_dim & (head_dim - 1) == 0):
        raise ValueError(
            f"rotation `{rotation}` is not supported for this model: "
            f"`head_dim`={head_dim} is not a power of two, so the per-head "
            "Hadamard transform cannot be applied. No weights were modified."
        )


def _validate_norm_fold(layernorm, linears, name):
    gain = layernorm.weight.detach()
    gain_min, gain_max = torch.aminmax(gain)
    max_gain = max(abs(float(gain_min)), abs(float(gain_max)))
    norm_bias = getattr(layernorm, "bias", None)
    for linear in linears:
        weight = linear.weight.detach()
        weight_min, weight_max = torch.aminmax(weight)
        max_weight = max(abs(float(weight_min)), abs(float(weight_max)))
        if not max_gain * max_weight <= torch.finfo(weight.dtype).max:
            # The conservative bound can overestimate when the largest gain
            # and weight use different columns or the value rounds inward.
            candidate = (weight.double() * gain.double()).to(weight.dtype)
            if not bool(torch.isfinite(candidate).all()):
                raise ValueError(f"Rotation norm fold for {name} is not representable in {weight.dtype}.")
        if norm_bias is not None:
            folded_bias = weight.double() @ norm_bias.detach().double()
            if linear.bias is not None:
                folded_bias.add_(linear.bias.detach().double())
            if not bool(torch.isfinite(folded_bias.to(weight.dtype)).all()):
                raise ValueError(f"Rotation norm fold bias for {name} is not representable in {weight.dtype}.")


def fuse_ln_linear(
        layernorm: torch.nn.Module, linear_layers: typing.Iterable[torch.nn.Linear]
) -> None:
    """
    fuse the linear operations in Layernorm into the adjacent linear blocks.
    """
    norm_gain = layernorm.weight.detach().double()
    norm_bias = (
        layernorm.bias.detach().double()
        if getattr(layernorm, "bias", None) is not None
        else None
    )
    for linear in linear_layers:
        linear_dtype = linear.weight.dtype
        weight = linear.weight.data
        in_features = weight.shape[1]
        out_features = weight.shape[0]
        out_weight = torch.empty_like(weight)
        out_bias = (
            torch.empty(out_features, dtype=linear_dtype, device=weight.device)
            if norm_bias is not None
            else None
        )
        # Row tiles keep the FP64 norm-fold plane bounded.  Each row's scale
        # and bias dot product are independent, so the result is bitwise
        # identical to the full-tensor formulation.
        tile_rows = max(1, _FUSE_WEIGHT_TILE_BYTES // max(1, in_features * 8))
        for start in range(0, out_features, tile_rows):
            stop = min(out_features, start + tile_rows)
            chunk = weight[start:stop].to(torch.float64, copy=True)
            if norm_bias is not None:
                folded_bias = torch.matmul(chunk, norm_bias)
                if linear.bias is not None:
                    folded_bias.add_(linear.bias.data[start:stop].double())
                else:
                    folded_bias.add_(torch.zeros_like(folded_bias))
                out_bias[start:stop].copy_(folded_bias)
            chunk.mul_(norm_gain)
            out_weight[start:stop].copy_(chunk)
        linear.weight.data = out_weight
        if norm_bias is not None:
            if linear.bias is None:
                linear.bias = torch.nn.Parameter(out_bias)
            else:
                linear.bias.data = out_bias


def reset_ln(ln):
    W_norm = ln.weight.data
    ln.weight.data = torch.ones_like(W_norm)


def _relative_roles(plan: ModulePlan, parent: str, role: str) -> list[str]:
    return list(plan.child_roles(parent, role))


def _resolve_role(layer, plan: ModulePlan, parent: str, role: str):
    names = _relative_roles(plan, parent, role)
    if len(names) != 1:
        raise ValueError(f"Rotation requires exactly one `:{role}` projection under {parent or '<layer>'}, found {names}")
    path = f"{parent}.{names[0]}" if parent else names[0]
    try:
        return layer.get_submodule(path)
    except AttributeError as exc:
        raise ValueError(f"Rotation declared `:{role}` module is missing: {path}") from exc


def _default_rotation_plan() -> ModulePlan:
    return ModulePlan.from_tree([
        "model", "layers", "#",
        {
            "input_layernorm": ("input_layernorm:!:norm",),
            "self_attn": ("q_proj:0:q", "k_proj:0:k", "v_proj:0:v", "o_proj:1:o"),
            "post_attn_layernorm": ("post_attn_layernorm:!:norm",),
            "mlp": ("gate_proj:0:gate", "up_proj:0:up", "down_proj:1:down"),
        },
    ])


def _rotation_parents(plan: ModulePlan):
    attn_parents = {
        spec.parent for spec in plan.specs
        if "q" in spec.roles and spec.parent and "." not in spec.parent
    }
    mlp_parents = {
        spec.parent for spec in plan.specs
        if "gate" in spec.roles and spec.parent and "." not in spec.parent
    }
    if len(attn_parents) != 1 or len(mlp_parents) != 1:
        raise ValueError("Rotation requires one declared attention parent and one MLP parent in module_tree")
    return next(iter(attn_parents)), next(iter(mlp_parents))


def fuse_layer_norms(model: torch.nn.Module, pre_lm_head_norm_module_name: str, layers_node: str, lm_head_name: str,
                     plan: ModulePlan = None, *, untie_output_head: bool = False):
    layers, layers_path = get_module_by_name_prefix(model, layers_node)
    plan = plan or _default_rotation_plan()
    norm_roles = tuple(spec.name for spec in plan.specs if not spec.parent and "norm" in spec.flags)
    if len(norm_roles) != 2:
        raise ValueError(f"Rotation requires two declared layer norms, found {list(norm_roles)}")
    input_norm, post_norm = norm_roles
    attn_parent, mlp_parent = _rotation_parents(plan)

    folds = []
    for index, layer in enumerate(layers):
        layer_path = f"{layers_path}.{index}"
        folds.append((
            layer.get_submodule(post_norm),
            tuple(_resolve_role(layer, plan, mlp_parent, role) for role in ("up", "gate")),
            f"{layer_path}.{post_norm}",
        ))
        folds.append((
            layer.get_submodule(input_norm),
            tuple(_resolve_role(layer, plan, attn_parent, role) for role in ("q", "k", "v")),
            f"{layer_path}.{input_norm}",
        ))
    pre_head_layernorm, _ = get_module_by_name_prefix(model, pre_lm_head_norm_module_name)
    lm_head, _ = get_module_by_name_prefix(model, lm_head_name)
    folds.append((pre_head_layernorm, (lm_head,), pre_lm_head_norm_module_name))

    # A failure in a later layer must leave earlier layers and tied endpoints intact.
    for norm, linears, name in folds:
        _validate_norm_fold(norm, linears, name)
    if untie_output_head and model.config.tie_word_embeddings:
        log.info("Rotation requires word embeddings to be untied. Untying.")
        model.config.tie_word_embeddings = False
        lm_head.weight = torch.nn.Parameter(lm_head.weight.detach().clone())
        snapshot_materialized_tied_weights(model)
    for norm, linears, _ in folds:
        fuse_ln_linear(norm, linears)
        reset_ln(norm)
    return model


def _rotation_device(device) -> torch.device:
    """Normalize ``None`` (the config default) to the CPU."""

    return torch.device("cpu") if device is None else torch.device(device)


def _rotation_generator(device) -> torch.Generator:
    """Return a deterministic generator for the model-wide rotation."""

    generator = torch.Generator(device=_rotation_device(device))
    generator.manual_seed(ROTATION_SEED)
    return generator


def random_orthogonal_matrix(size, device, *, generator=None):
    """
    Generate a random orthogonal matrix of the specified size.
    First, we generate a random matrix with entries from a standard distribution.
    Then, we use QR decomposition to obtain an orthogonal matrix.
    Finally, we multiply by a diagonal matrix with diag r to adjust the signs.

    Args:
    size (int): The size of the matrix (size x size).

    Returns:
    torch.Tensor: An orthogonal matrix of the specified size.
    """
    torch.cuda.empty_cache()
    if generator is None:
        generator = _rotation_generator(device)
    random_matrix = torch.randn(
        size, size, dtype=torch.float64, device=_rotation_device(device), generator=generator
    )
    q, r = linalg_dispatch("qr", random_matrix)
    q *= torch.sign(torch.diag(r)).unsqueeze(0)
    return q


def get_orthogonal_matrix(size, mode, device, *, seed: int = ROTATION_SEED):
    """Return the model-wide rotation matrix for ``mode``.

    ``seed`` only affects the random draw. ``hadamard`` keeps its fixed Walsh
    basis but draws its sign vector from the same private generator so it is
    reproducible too.
    """

    if mode == "random":
        generator = torch.Generator(device=_rotation_device(device))
        generator.manual_seed(int(seed))
        return random_orthogonal_matrix(size, device, generator=generator)
    elif mode == "hadamard":
        generator = torch.Generator().manual_seed(int(seed))
        return random_hadamard_matrix(size, device, generator=generator)
    else:
        raise ValueError(f"Unknown mode {mode}")


def get_embeddings(model, embedding_name: str = None) -> list[torch.nn.Module]:
    if embedding_name is not None:
        return [model.get_submodule(embedding_name)]
    getter = getattr(model, "get_input_embeddings", None)
    return [getter()] if callable(getter) else [model.model.embed_tokens]


def _rotate_weight_tiles(weight: torch.Tensor, Q: torch.Tensor, device, *, left: bool) -> torch.Tensor:
    """Return ``weight @ Q`` or ``Q.T @ weight`` in ``weight``'s dtype on CPU.

    Every output row (for ``weight @ Q``) or column (for ``Q.T @ weight``) is
    an independent dot product over the full input width, so streaming tiles
    changes neither the reduction axis nor the result order. Each tile stages
    at most two FP64 planes of ``_ROTATION_WEIGHT_TILE_BYTES``; the previous
    implementation materialized the full FP64 weight and full FP64 product.
    """
    dtype = weight.dtype
    out = torch.empty(weight.shape, dtype=dtype, device="cpu")
    if weight.numel() == 0:
        return out
    tile_bytes = _ROTATION_WEIGHT_TILE_BYTES
    if left:
        tile_cols = max(1, tile_bytes // max(1, weight.shape[0] * 16))
        for start in range(0, weight.shape[1], tile_cols):
            stop = min(weight.shape[1], start + tile_cols)
            block = weight[:, start:stop].to(
                device=device, dtype=torch.float64, memory_format=torch.contiguous_format
            )
            out[:, start:stop] = torch.matmul(Q.T, block).to(device="cpu", dtype=dtype)
    else:
        tile_rows = max(1, tile_bytes // max(1, weight.shape[1] * 16))
        for start in range(0, weight.shape[0], tile_rows):
            stop = min(weight.shape[0], start + tile_rows)
            block = weight[start:stop].to(
                device=device, dtype=torch.float64, memory_format=torch.contiguous_format
            )
            out[start:stop] = torch.matmul(block, Q).to(device="cpu", dtype=dtype)
    return out


def rotate_embeddings(model, Q, device, embedding_name: str = None) -> None:
    # Rotate the embeddings.
    for W in get_embeddings(model, embedding_name=embedding_name):
        W.weight.data = _rotate_weight_tiles(W.weight.data, Q, device, left=False)


def rotate_attn_inputs(layer, Q, device, plan: ModulePlan = None, attn_parent: str = None) -> None:
    # Rotate the WQ, WK and WV matrices of the self-attention layer.
    if plan is None or attn_parent is None:
        raise ValueError("Rotation requires an explicit attention parent from module_tree")
    inputs = [_resolve_role(layer, plan, attn_parent, role) for role in ("q", "k", "v")]
    for W in inputs:
        W.weight.data = _rotate_weight_tiles(W.weight.data, Q, device, left=False)


def rotate_attn_output(layer, Q, device, plan: ModulePlan = None, attn_parent: str = None) -> None:
    # Rotate output matrix of the self-attention layer.
    if plan is None or attn_parent is None:
        raise ValueError("Rotation requires an explicit attention parent from module_tree")
    W = _resolve_role(layer, plan, attn_parent, "o")
    W.weight.data = _rotate_weight_tiles(W.weight.data, Q, device, left=True)
    if W.bias is not None:
        b = W.bias.data.to(device=device, dtype=torch.float64)
        W.bias.data = torch.matmul(Q.T, b).to(device="cpu", dtype=W.weight.dtype)


def rotate_mlp_input(layer, Q, device, plan: ModulePlan = None, mlp_parent: str = None):
    # Rotate the MLP input weights.
    if plan is None or mlp_parent is None:
        raise ValueError("Rotation requires an explicit MLP parent from module_tree")
    mlp_inputs = [_resolve_role(layer, plan, mlp_parent, role) for role in ("up", "gate")]
    for W in mlp_inputs:
        W.weight.data = _rotate_weight_tiles(W.weight.data, Q, device, left=False)


def rotate_mlp_output(layer, Q, device, plan: ModulePlan = None, mlp_parent: str = None):
    # Rotate the MLP output weights and bias.
    if plan is None or mlp_parent is None:
        raise ValueError("Rotation requires an explicit MLP parent from module_tree")
    W = _resolve_role(layer, plan, mlp_parent, "down")
    dtype = W.weight.data.dtype
    W.weight.data = _rotate_weight_tiles(W.weight.data, Q, device, left=True)
    apply_exact_had_to_linear(W, had_dim=-1, output=False)  # apply exact (inverse) hadamard on the weights of mlp output

    # down_proj receives the elementwise SiLU*up activation, so the Hadamard
    # fused into the weight must be re-applied to the activation at both
    # calibration and inference time.
    W.online_full_had = True
    W.online_partial_had = False
    W.had_dim = -1
    had_K, K = get_hadK(W.in_features)
    W.had_K = None if had_K is None else had_K.to(W.weight)
    W.K = K

    if W.bias is not None:
        b = W.bias.data.to(device=device, dtype=torch.float64)
        W.bias.data = torch.matmul(Q.T, b).to(device="cpu", dtype=dtype)


def rotate_head(model, Q, device, lm_head_name) -> None:
    # Rotate the head.
    W, _ = get_module_by_name_prefix(model, lm_head_name)
    W.weight.data = _rotate_weight_tiles(W.weight.data, Q, device, left=False)


def rotate_ov_proj(layer, head_num, head_dim, plan: ModulePlan = None, attn_parent: str = None):
    if plan is None or attn_parent is None:
        raise ValueError("Rotation requires an explicit attention parent from module_tree")
    v_proj = _resolve_role(layer, plan, attn_parent, "v")
    o_proj = _resolve_role(layer, plan, attn_parent, "o")
    apply_exact_had_to_linear(v_proj, had_dim=head_dim, output=True)
    # apply_exact_had_to_linear(o_proj, had_dim=-1, output=False)
    apply_exact_had_to_linear(o_proj, had_dim=head_dim, output=False)


@torch.inference_mode()
def rotate_model(model: torch.nn.Module, rotate_mode: str, device: torch.device, lm_head_name: str,
                 layers_node: str, Q=None, plan: ModulePlan = None, embedding_name: str = None,
                 seed: int = ROTATION_SEED):
    Q = (
        get_orthogonal_matrix(
            model.config.hidden_size, rotate_mode, device, seed=seed
        )
        if Q is None
        else Q
    )
    config = model.config
    num_heads = config.num_attention_heads
    head_dim = resolve_head_dim(config)
    if head_dim is None:
        raise ValueError(
            "rotation requires `head_dim` or a divisible "
            "`hidden_size` / `num_attention_heads` pair"
        )

    rotate_embeddings(model, Q, device, embedding_name=embedding_name)
    rotate_head(model, Q, device, lm_head_name)
    torch_empty_cache()
    layers , _ = get_module_by_name_prefix(model, layers_node)
    plan = plan or _default_rotation_plan()
    attn_parent, mlp_parent = _rotation_parents(plan)
    for idx, layer in enumerate(log.pb(layers).title("Rotating")):
        rotate_attn_inputs(layer, Q, device, plan=plan, attn_parent=attn_parent)
        rotate_attn_output(layer, Q, device, plan=plan, attn_parent=attn_parent)
        rotate_mlp_input(layer, Q, device, plan=plan, mlp_parent=mlp_parent)
        rotate_mlp_output(layer, Q, device, plan=plan, mlp_parent=mlp_parent)
        rotate_ov_proj(layer, num_heads, head_dim, plan=plan, attn_parent=attn_parent)
    return model, Q
