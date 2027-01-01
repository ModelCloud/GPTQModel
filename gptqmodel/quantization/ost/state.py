# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Model discovery, WOMI initialization, effective weights and fusion.

The implementation follows the OSTQuant paper's equivalent transformation
pairs for the plain Llama/Qwen2 decoder:

* a global residual rotation ``R_res``;
* a per-layer value/output rotation ``R_ov`` per KV head;
* diagonal scalings ``S_norm_qkv``, ``S_norm_upgate``, ``S_qk``, ``S_ov`` and
  ``S_up_down``.

Every transform is fused into the source weights before the GPTQ solve, so the
exported checkpoint contains ordinary GPTQ tensors.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from gptqmodel_torch.attention_keys import PROJECTION_ROLE_NAMES, resolve_projection_name

from ...utils.metal_linalg import eigh as _metal_eigh
from ...utils.tied_weights import (
    capture_tied_weights_snapshot,
    restore_tied_weights_snapshot,
    snapshot_materialized_tied_weights,
)
from ..rotation.hadamard_utils import hadamard_supported, random_hadamard_matrix
from ..rotation.rotation import resolve_head_dim
from .fake_quant import fake_quantize_weight


_OUTER_CHUNK_ELEMENTS = 4 * 1024 * 1024
_LAYER_CHUNK_ELEMENTS = 4 * 1024 * 1024


def _expand_kv_vector(vector: torch.Tensor, kv_heads: int, groups: int, head_dim: int) -> torch.Tensor:
    """Repeat each KV head's per-channel value across its query groups."""

    return (
        vector.reshape(kv_heads, 1, head_dim)
        .expand(kv_heads, groups, head_dim)
        .reshape(kv_heads * groups * head_dim)
    )


def _random_orthogonal(
    size: int,
    generator: torch.Generator,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return a deterministic random orthogonal matrix.

    A normalized Hadamard matrix is used when the width has an exact factor in
    the rotation helpers; otherwise a QR of a Gaussian matrix provides the
    same orthogonality property without pretending a Hadamard exists.
    """

    if hadamard_supported(size):
        matrix = random_hadamard_matrix(size, generator.device, generator=generator)
    else:
        gaussian = torch.randn(size, size, generator=generator, dtype=torch.float64)
        matrix, upper = torch.linalg.qr(gaussian)
        diagonal = torch.diagonal(upper)
        signs = torch.where(diagonal < 0, -torch.ones_like(diagonal), torch.ones_like(diagonal))
        matrix = matrix * signs
    return matrix.to(device=device, dtype=dtype)


def _womi_matrix(
    rows: Iterable[torch.Tensor],
    *,
    width: int,
    generator: torch.Generator,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Weight Outlier Minimization Initialization.

    The eigenvectors of the row covariance are multiplied by a random
    orthogonal (Hadamard when available) matrix, which removes the weight's
    dominant outlier directions while keeping the transform orthogonal.
    """

    # The residual fit spans every decoder layer. Keep only source references
    # between the mean and covariance passes, widening one projection at a time.
    rows = [row.detach() for row in rows]
    total = sum(row.shape[0] for row in rows)
    if total <= 1:
        return _random_orthogonal(width, generator, device, dtype)
    mean = torch.zeros(width, dtype=torch.float32, device=device)
    for row in rows:
        mean.add_(row.sum(dim=0, dtype=torch.float32).to(device))
    mean.div_(total)
    covariance = torch.zeros(width, width, dtype=torch.float32, device=device)
    for row in rows:
        centered = row.to(device=device, dtype=torch.float32, copy=True)
        centered.sub_(mean)
        covariance.addmm_(centered.transpose(0, 1), centered)
        del centered
    covariance.div_(total - 1)
    eigenvalues, eigenvectors = _metal_eigh(covariance)
    del eigenvalues, covariance
    orthogonal = _random_orthogonal(width, generator, device, torch.float32)
    product = eigenvectors @ orthogonal
    del eigenvectors, orthogonal
    return product.to(dtype=dtype)


@dataclass
class OstLayer:
    """One decoder layer and its trainable OSTQuant parameters."""

    index: int
    path: str
    module: nn.Module
    q_proj: nn.Linear
    k_proj: nn.Linear
    v_proj: nn.Linear
    o_proj: nn.Linear
    gate_proj: nn.Linear
    up_proj: nn.Linear
    down_proj: nn.Linear
    input_layernorm: nn.Module
    post_attn_layernorm: nn.Module
    w_in: torch.Tensor
    w_post: torch.Tensor
    hidden_size: int
    intermediate_size: int
    attn_heads: int
    kv_heads: int
    kv_groups: int
    head_dim: int
    r_ov: torch.nn.Parameter
    s_norm_qkv: torch.nn.Parameter
    s_norm_upgate: torch.nn.Parameter
    s_qk: torch.nn.Parameter
    s_ov: torch.nn.Parameter
    s_up_down: torch.nn.Parameter

    @property
    def q_weight_name(self) -> str:
        return f"{self.path}.self_attn.{resolve_projection_name(self.module.self_attn, 'q')}.weight"

    @property
    def k_weight_name(self) -> str:
        return f"{self.path}.self_attn.{resolve_projection_name(self.module.self_attn, 'k')}.weight"

    @property
    def v_weight_name(self) -> str:
        return f"{self.path}.self_attn.{resolve_projection_name(self.module.self_attn, 'v')}.weight"

    @property
    def o_weight_name(self) -> str:
        return f"{self.path}.self_attn.{resolve_projection_name(self.module.self_attn, 'out')}.weight"

    @property
    def gate_weight_name(self) -> str:
        return f"{self.path}.mlp.{resolve_projection_name(self.module.mlp, 'gate')}.weight"

    @property
    def up_weight_name(self) -> str:
        return f"{self.path}.mlp.{resolve_projection_name(self.module.mlp, 'up')}.weight"

    @property
    def down_weight_name(self) -> str:
        return f"{self.path}.mlp.{resolve_projection_name(self.module.mlp, 'down')}.weight"


@dataclass
class OstState:
    """Whole-model state for one OSTQuant transformation stage."""

    model: nn.Module
    layers: List[OstLayer]
    r_res: torch.nn.Parameter
    hidden_size: int
    intermediate_size: int
    attn_heads: int
    kv_heads: int
    kv_groups: int
    head_dim: int
    embedding_name: str
    head_name: str
    final_norm_name: str
    embedding_weight_name: str
    head_weight_name: str
    final_norm_weight_name: str
    w_final: torch.Tensor
    dtype: torch.dtype
    device: torch.device
    bits: int
    group_size: int
    sym: bool
    lm_head: bool = False
    mse: float = 0.0
    grid_budget: Optional[int] = None

    def parameters(self) -> List[Tuple[str, torch.nn.Parameter]]:
        """Return every trainable parameter in a stable order."""

        pairs: List[Tuple[str, torch.nn.Parameter]] = [("r_res", self.r_res)]
        for layer in self.layers:
            pairs.extend(
                (
                    (f"{layer.path}.r_ov", layer.r_ov),
                    (f"{layer.path}.s_norm_qkv", layer.s_norm_qkv),
                    (f"{layer.path}.s_norm_upgate", layer.s_norm_upgate),
                    (f"{layer.path}.s_qk", layer.s_qk),
                    (f"{layer.path}.s_ov", layer.s_ov),
                    (f"{layer.path}.s_up_down", layer.s_up_down),
                )
            )
        return pairs


def _linear(module: nn.Module, name: str, owner: str) -> nn.Linear:
    layer = getattr(module, name, None)
    if not isinstance(layer, nn.Linear):
        raise ValueError(
            f"OSTQuant: {owner} has no `nn.Linear` `{name}`; only the plain "
            "Llama/Qwen2 decoder layout is supported."
        )
    return layer


def _norm(module: nn.Module, name: str, owner: str) -> nn.Module:
    layer = getattr(module, name, None)
    weight = getattr(layer, "weight", None)
    if layer is None or not isinstance(weight, torch.Tensor) or weight.dim() != 1:
        raise ValueError(
            f"OSTQuant: {owner} has no 1-D weighted `{name}` norm; only the plain "
            "Llama/Qwen2 decoder layout is supported."
        )
    return layer


def _parameter_names(model: nn.Module) -> Dict[str, torch.Tensor]:
    # `remove_duplicate=False` keeps the tied `lm_head.weight` entry so the
    # student forward can replace it independently of the embedding.
    return dict(model.named_parameters(remove_duplicate=False))


def build_ost_state(
    owner,
    *,
    device: torch.device,
    dtype: torch.dtype,
    seed: int,
    womi: bool,
    bits: int,
    group_size: int,
    sym: bool,
    lm_head: bool,
    mse: float = 0.0,
    grid_budget: Optional[int] = None,
) -> OstState:
    """Discover the supported decoder layout and build the trainable state."""

    model = owner.model
    if not isinstance(model, nn.Module):
        raise TypeError("OSTQuant: the owner does not expose a torch model.")

    layer_paths = owner.extract_layers_node()
    if isinstance(layer_paths, str):
        layer_paths = [layer_paths]
    layer_paths = [path for path in layer_paths or () if isinstance(path, str) and path]
    if len(layer_paths) != 1:
        raise ValueError(
            f"OSTQuant: expected exactly one decoder layer stack, got {layer_paths!r}."
        )
    layer_path = layer_paths[0]
    layers = model.get_submodule(layer_path)
    if not isinstance(layers, (nn.ModuleList, nn.Sequential)):
        raise ValueError(f"OSTQuant: `{layer_path}` is not a layer list.")

    embedding_name = owner.get_input_embeddings_name()
    head_name = owner.get_output_embeddings_name() or owner.lm_head
    final_norm_name = owner.pre_lm_head_norm_module
    if isinstance(final_norm_name, (list, tuple)):
        final_norm_name = final_norm_name[0] if final_norm_name else None
    for label, name in (
        ("input embedding", embedding_name),
        ("output head", head_name),
        ("pre-head norm", final_norm_name),
    ):
        if not isinstance(name, str) or not name:
            raise ValueError(f"OSTQuant: cannot resolve the {label} module.")
        try:
            model.get_submodule(name)
        except AttributeError as exc:
            raise ValueError(f"OSTQuant: cannot resolve the {label} module `{name}`.") from exc

    param_names = _parameter_names(model)
    embedding_weight_name = f"{embedding_name}.weight"
    head_weight_name = f"{head_name}.weight"
    final_norm_weight_name = f"{final_norm_name}.weight"
    for name in (embedding_weight_name, head_weight_name, final_norm_weight_name):
        if name not in param_names:
            raise ValueError(f"OSTQuant: model has no parameter `{name}`.")

    embedding_weight = param_names[embedding_weight_name]
    if embedding_weight.dim() != 2:
        raise ValueError("OSTQuant: the input embedding weight must be 2-D.")
    hidden_size = int(embedding_weight.shape[1])

    config = getattr(model, "config", None)
    head_dim = resolve_head_dim(config)
    if head_dim is None or head_dim <= 0 or head_dim % 2:
        raise ValueError("OSTQuant: expected a positive even rotary head width.")
    attn_heads = int(getattr(config, "num_attention_heads", 0) or 0)
    kv_heads = int(getattr(config, "num_key_value_heads", attn_heads) or attn_heads)
    if attn_heads <= 0 or kv_heads <= 0 or attn_heads % kv_heads != 0:
        raise ValueError(
            "OSTQuant: invalid attention head counts "
            f"(num_attention_heads={attn_heads}, num_key_value_heads={kv_heads})."
        )
    kv_groups = attn_heads // kv_heads
    if attn_heads * head_dim != hidden_size:
        raise ValueError(
            "OSTQuant: attention width does not match the embedding width "
            f"({attn_heads} x {head_dim} != {hidden_size})."
        )

    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))

    builder = _LayerBuilder(
        owner=owner,
        layer_path=layer_path,
        hidden_size=hidden_size,
        attn_heads=attn_heads,
        kv_heads=kv_heads,
        kv_groups=kv_groups,
        head_dim=head_dim,
        device=device,
        dtype=dtype,
        generator=generator,
        womi=womi,
    )
    ost_layers: List[OstLayer] = []
    for index, module in enumerate(layers):
        ost_layers.append(builder.build(index, module))
    if not ost_layers:
        raise ValueError("OSTQuant: the decoder layer stack is empty.")
    intermediate_size = ost_layers[0].intermediate_size
    for layer in ost_layers[1:]:
        if layer.intermediate_size != intermediate_size:
            raise ValueError("OSTQuant: decoder layers disagree on the MLP width.")

    if womi:
        residual_rows: List[torch.Tensor] = []
        for layer in ost_layers:
            residual_rows.extend(
                (
                    layer.q_proj.weight,
                    layer.k_proj.weight,
                    layer.v_proj.weight,
                    layer.up_proj.weight,
                    layer.gate_proj.weight,
                )
            )
        r_res = _womi_matrix(
            residual_rows,
            width=hidden_size,
            generator=generator,
            device=device,
            # Transform parameters stay FP32 even when the model runs in
            # BF16/FP16; the effective weights are cast at use time.
            dtype=torch.float32,
        )
    else:
        r_res = _random_orthogonal(hidden_size, generator, device, torch.float32)
    r_res = torch.nn.Parameter(r_res.contiguous(), requires_grad=True)

    final_norm = model.get_submodule(final_norm_name)
    w_final = final_norm.weight.detach().to(device=device, dtype=torch.float32).clone()
    if w_final.numel() != hidden_size:
        raise ValueError(
            f"OSTQuant: `{final_norm_name}.weight` has {w_final.numel()} values, "
            f"expected {hidden_size}."
        )

    return OstState(
        model=model,
        layers=ost_layers,
        r_res=r_res,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        attn_heads=attn_heads,
        kv_heads=kv_heads,
        kv_groups=kv_groups,
        head_dim=head_dim,
        embedding_name=embedding_name,
        head_name=head_name,
        final_norm_name=final_norm_name,
        embedding_weight_name=embedding_weight_name,
        head_weight_name=head_weight_name,
        final_norm_weight_name=final_norm_weight_name,
        w_final=w_final,
        dtype=dtype,
        device=device,
        bits=bits,
        group_size=group_size,
        sym=sym,
        mse=mse,
        grid_budget=grid_budget,
        lm_head=lm_head,
    )


class _LayerBuilder:
    """Construct one ``OstLayer`` without repeating the model-wide checks."""

    def __init__(
        self,
        *,
        owner,
        layer_path: str,
        hidden_size: int,
        attn_heads: int,
        kv_heads: int,
        kv_groups: int,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype,
        generator: torch.Generator,
        womi: bool,
    ) -> None:
        self.owner = owner
        self.layer_path = layer_path
        self.hidden_size = hidden_size
        self.attn_heads = attn_heads
        self.kv_heads = kv_heads
        self.kv_groups = kv_groups
        self.head_dim = head_dim
        self.device = device
        self.dtype = dtype
        self.generator = generator
        self.womi = womi

    def build(self, index: int, module: nn.Module) -> OstLayer:
        path = f"{self.layer_path}.{index}"
        attn = getattr(module, "self_attn", None)
        mlp = getattr(module, "mlp", None)
        if attn is None or mlp is None:
            raise ValueError(f"OSTQuant: `{path}` has no `self_attn`/`mlp`.")
        projections = {}
        for role in ("q", "k", "v", "out"):
            name = resolve_projection_name(attn, role) or PROJECTION_ROLE_NAMES[role][-1]
            projections[role] = _linear(attn, name, f"{path}.self_attn")
        for role in ("gate", "up", "down"):
            name = resolve_projection_name(mlp, role) or PROJECTION_ROLE_NAMES[role][-1]
            projections[role] = _linear(mlp, name, f"{path}.mlp")

        q_proj = projections["q"]
        k_proj = projections["k"]
        v_proj = projections["v"]
        o_proj = projections["out"]
        gate_proj = projections["gate"]
        up_proj = projections["up"]
        down_proj = projections["down"]

        if q_proj.in_features != self.hidden_size:
            raise ValueError(f"OSTQuant: `{path}` q_proj input width is not hidden_size.")
        if q_proj.out_features != self.attn_heads * self.head_dim:
            raise ValueError(f"OSTQuant: `{path}` q_proj output width is not attn_heads * head_dim.")
        for name, projection in (("k_proj", k_proj), ("v_proj", v_proj)):
            if projection.out_features != self.kv_heads * self.head_dim:
                raise ValueError(f"OSTQuant: `{path}` {name} output width is not kv_heads * head_dim.")
        if o_proj.in_features != self.attn_heads * self.head_dim:
            raise ValueError(f"OSTQuant: `{path}` o_proj input width is not attn_heads * head_dim.")
        if up_proj.out_features != gate_proj.out_features:
            raise ValueError(f"OSTQuant: `{path}` gate/up widths disagree.")
        if down_proj.in_features != up_proj.out_features:
            raise ValueError(f"OSTQuant: `{path}` down input width does not match up output.")

        input_norm = _norm(module, "input_layernorm", path)
        post_norm = _norm(module, "post_attn_layernorm", path)
        w_in = input_norm.weight.detach().to(device=self.device, dtype=torch.float32).clone()
        w_post = post_norm.weight.detach().to(device=self.device, dtype=torch.float32).clone()
        if w_in.numel() != self.hidden_size or w_post.numel() != self.hidden_size:
            raise ValueError(f"OSTQuant: `{path}` norm width is not hidden_size.")

        intermediate_size = int(up_proj.out_features)
        r_ov = self._init_r_ov(o_proj)
        ones = lambda size: torch.ones(size, device=self.device, dtype=torch.float32)  # noqa: E731
        layer = OstLayer(
            index=index,
            path=path,
            module=module,
            q_proj=q_proj,
            k_proj=k_proj,
            v_proj=v_proj,
            o_proj=o_proj,
            gate_proj=gate_proj,
            up_proj=up_proj,
            down_proj=down_proj,
            input_layernorm=input_norm,
            post_attn_layernorm=post_norm,
            w_in=w_in,
            w_post=w_post,
            hidden_size=self.hidden_size,
            intermediate_size=intermediate_size,
            attn_heads=self.attn_heads,
            kv_heads=self.kv_heads,
            kv_groups=self.kv_groups,
            head_dim=self.head_dim,
            r_ov=torch.nn.Parameter(r_ov, requires_grad=True),
            s_norm_qkv=torch.nn.Parameter(ones(self.hidden_size), requires_grad=True),
            s_norm_upgate=torch.nn.Parameter(ones(self.hidden_size), requires_grad=True),
            s_qk=torch.nn.Parameter(ones(self.kv_heads * (self.head_dim // 2)), requires_grad=True),
            s_ov=torch.nn.Parameter(ones(self.kv_heads * self.head_dim), requires_grad=True),
            s_up_down=torch.nn.Parameter(ones(intermediate_size), requires_grad=True),
        )
        return layer

    def _init_r_ov(self, o_proj: nn.Linear) -> torch.Tensor:
        if self.womi:
            # `R_ov` lives in the value/o_proj *input* space, whose width is
            # `attn_heads * head_dim` and is grouped as
            # [kv_head, query_group, head_dim]. Reshape the input dimension;
            # the output dimension is the residual width and has no head
            # structure.
            columns = o_proj.weight.detach().reshape(
                self.hidden_size, self.kv_heads, self.kv_groups, self.head_dim
            )
            matrices = []
            for kv_head in range(self.kv_heads):
                rows = columns[:, kv_head, :, :].reshape(-1, self.head_dim)
                matrices.append(
                    _womi_matrix(
                        [rows],
                        width=self.head_dim,
                        generator=self.generator,
                        device=self.device,
                        dtype=torch.float32,
                    )
                )
            return torch.stack(matrices, dim=0)
        return torch.stack(
            [
                _random_orthogonal(self.head_dim, self.generator, self.device, torch.float32)
                for _ in range(self.kv_heads)
            ],
            dim=0,
        )


def _expand_rotary_pair_scales(layer: OstLayer, scale: torch.Tensor) -> torch.Tensor:
    """Share one scale across the two channels mixed by Llama/Qwen2 RoPE."""

    half = scale.reshape(layer.kv_heads, layer.head_dim // 2)
    return torch.cat((half, half), dim=-1).reshape(-1)


def _chunk_bounds(length: int, stride: int, *, multiple: int = 1) -> List[Tuple[int, int]]:
    """Split one projection axis into bounded slices.

    ``stride`` is the number of elements per slice step along the other axis,
    so each slice holds at most ``_LAYER_CHUNK_ELEMENTS`` work-dtype elements.
    ``multiple`` aligns the slice length to a head or group boundary when the
    transform mixes entries within that boundary.
    """

    budget = max(1, _LAYER_CHUNK_ELEMENTS)
    step = max(1, budget // max(1, stride))
    if multiple > 1:
        step = max(multiple, (step // multiple) * multiple)
    return [(start, min(length, start + step)) for start in range(0, length, step)]


def _iter_layer_weight_tensors(
    layer: OstLayer,
    r_res: torch.Tensor,
    s_norm_qkv: torch.Tensor,
    s_norm_upgate: torch.Tensor,
    s_qk: torch.Tensor,
    s_ov: torch.Tensor,
    s_up_down: torch.Tensor,
    r_ov: torch.Tensor,
    *,
    fake_quant: bool,
    bits: int,
    group_size: int,
    sym: bool,
    mse: float = 0.0,
    grid_budget: Optional[int] = None,
    cast_to_storage: bool = True,
    destinations: Optional[Sequence[torch.Tensor]] = None,
) -> Iterable[torch.Tensor]:
    """Yield the fused (optionally fake-quantized) layer projections.

    The operation order matches the fusion code: fold the norm gain into the
    projection, apply the row/column scalings, rotate, then apply the remaining
    column scaling. Keeping one implementation for training and fusion is what
    makes the post-fusion equivalence check meaningful.

    Fusion consumes one projection at a time so it never retains a complete
    effective layer beside the storage parameters.

    Each projection is transformed in bounded row or column tiles. A caller
    that supplies ``destinations`` (fusion) writes each tile straight into the
    live parameter and never materializes a full work-dtype plane; training
    concatenates the storage-dtype tiles into the effective projection.
    """

    storage_dtype = layer.q_proj.weight.dtype
    dtype = _work_dtype(storage_dtype)
    if destinations is not None:
        destinations = tuple(destinations)
        if len(destinations) != 7:
            raise ValueError(
                f"OSTQuant: expected 7 projection destinations, got {len(destinations)}."
            )
        if fake_quant:
            raise ValueError(
                "OSTQuant: fake quantization cannot write directly to a destination."
            )
    r = r_res.to(dtype)
    w_in = layer.w_in.to(dtype)
    w_post = layer.w_post.to(dtype)
    s_norm_qkv = s_norm_qkv.to(dtype)
    s_norm_upgate = s_norm_upgate.to(dtype)
    s_qk = _expand_rotary_pair_scales(layer, s_qk.to(dtype))
    s_ov = s_ov.to(dtype)
    s_up_down = s_up_down.to(dtype)
    r_ov = r_ov.to(dtype)

    s_qk_expanded = _expand_kv_vector(
        s_qk, layer.kv_heads, layer.kv_groups, layer.head_dim
    )
    s_ov_expanded = _expand_kv_vector(
        s_ov, layer.kv_heads, layer.kv_groups, layer.head_dim
    )
    r_ov_groups = r_ov.repeat_interleave(layer.kv_groups, dim=0)

    cast_projection = fake_quant or cast_to_storage or destinations is not None

    def finish(weight: torch.Tensor) -> torch.Tensor:
        if fake_quant:
            weight = fake_quantize_weight(
                weight,
                bits=bits,
                group_size=group_size,
                sym=sym,
                mse=mse,
                grid_budget=grid_budget,
            )
        return weight

    def run_projection(
        source: torch.Tensor,
        axis: int,
        bounds: List[Tuple[int, int]],
        compute,
        destination: Optional[torch.Tensor],
    ) -> torch.Tensor:
        out_dtype = storage_dtype if cast_projection else dtype

        def cast(chunk: torch.Tensor) -> torch.Tensor:
            return chunk.to(storage_dtype) if cast_projection else chunk

        def write(target: torch.Tensor, chunk: torch.Tensor, start: int, end: int) -> None:
            if axis == 0:
                target[start:end].copy_(chunk)
            else:
                target[:, start:end].copy_(chunk)

        if destination is not None:
            for start, end in bounds:
                chunk = cast(compute(source, start, end))
                write(destination, chunk, start, end)
                del chunk
            return destination
        if not bounds:
            return source.new_empty(source.shape, dtype=out_dtype)
        if len(bounds) == 1:
            start, end = bounds[0]
            return cast(compute(source, start, end))
        # Fill one preallocated storage-dtype plane tile by tile. Holding the
        # tiles in a list and concatenating them would keep both the tile list
        # and the concatenated projection live at once.
        result = source.new_empty(source.shape, dtype=out_dtype)
        for start, end in bounds:
            chunk = cast(compute(source, start, end))
            write(result, chunk, start, end)
            del chunk
        return result

    def row_bounds(source: torch.Tensor, *, multiple: int = 1) -> List[Tuple[int, int]]:
        return _chunk_bounds(source.shape[0], source.shape[1], multiple=multiple)

    def column_bounds(source: torch.Tensor, *, multiple: int = 1) -> List[Tuple[int, int]]:
        return _chunk_bounds(source.shape[1], source.shape[0], multiple=multiple)

    projections = []

    def register(
        index: int,
        source: torch.Tensor,
        axis: int,
        bounds: List[Tuple[int, int]],
        compute,
    ) -> None:
        projections.append((index, source, axis, bounds, compute))

    q_bounds = row_bounds(layer.q_proj.weight)

    def q_chunk(source: torch.Tensor, start: int, end: int) -> torch.Tensor:
        chunk = source[start:end].to(dtype=dtype, copy=True)
        chunk.mul_(w_in)
        chunk.div_(s_qk_expanded[start:end].view(-1, 1))
        chunk = chunk @ r
        chunk.mul_(s_norm_qkv)
        return chunk

    register(0, layer.q_proj.weight, 0, q_bounds, q_chunk)

    k_bounds = row_bounds(layer.k_proj.weight)

    def k_chunk(source: torch.Tensor, start: int, end: int) -> torch.Tensor:
        chunk = source[start:end].to(dtype=dtype, copy=True)
        chunk.mul_(w_in)
        chunk.mul_(s_qk[start:end].view(-1, 1))
        chunk = chunk @ r
        chunk.mul_(s_norm_qkv)
        return chunk

    register(1, layer.k_proj.weight, 0, k_bounds, k_chunk)

    v_bounds = row_bounds(layer.v_proj.weight, multiple=layer.head_dim)

    def v_chunk(source: torch.Tensor, start: int, end: int) -> torch.Tensor:
        chunk = source[start:end].to(dtype=dtype, copy=True)
        chunk.mul_(w_in)
        chunk.div_(s_ov[start:end].view(-1, 1))
        chunk = chunk @ r
        chunk.mul_(s_norm_qkv)
        heads = (end - start) // layer.head_dim
        first = start // layer.head_dim
        chunk = chunk.reshape(heads, layer.head_dim, layer.hidden_size)
        chunk = torch.matmul(
            r_ov[first:first + heads].transpose(-1, -2), chunk
        ).reshape(end - start, layer.hidden_size)
        return chunk

    register(2, layer.v_proj.weight, 0, v_bounds, v_chunk)

    o_bounds = column_bounds(layer.o_proj.weight, multiple=layer.head_dim)

    def o_chunk(source: torch.Tensor, start: int, end: int) -> torch.Tensor:
        width = end - start
        chunk = source[:, start:end].to(dtype=dtype, copy=True).contiguous()
        chunk.mul_(s_ov_expanded[start:end].view(1, -1))
        groups = width // layer.head_dim
        first = start // layer.head_dim
        chunk = chunk.reshape(layer.hidden_size, groups, layer.head_dim)
        chunk = torch.einsum(
            "hgi,gij->hgj", chunk, r_ov_groups[first:first + groups]
        )
        chunk = chunk.reshape(layer.hidden_size, width)
        return r.transpose(0, 1) @ chunk

    register(3, layer.o_proj.weight, 1, o_bounds, o_chunk)

    gate_bounds = row_bounds(layer.gate_proj.weight)

    def gate_chunk(source: torch.Tensor, start: int, end: int) -> torch.Tensor:
        chunk = source[start:end].to(dtype=dtype, copy=True)
        chunk.mul_(w_post)
        chunk = chunk @ r
        chunk.mul_(s_norm_upgate)
        return chunk

    register(4, layer.gate_proj.weight, 0, gate_bounds, gate_chunk)

    up_bounds = row_bounds(layer.up_proj.weight)

    def up_chunk(source: torch.Tensor, start: int, end: int) -> torch.Tensor:
        chunk = source[start:end].to(dtype=dtype, copy=True)
        chunk.mul_(w_post)
        chunk.div_(s_up_down[start:end].view(-1, 1))
        chunk = chunk @ r
        chunk.mul_(s_norm_upgate)
        return chunk

    register(5, layer.up_proj.weight, 0, up_bounds, up_chunk)

    down_bounds = column_bounds(layer.down_proj.weight)

    def down_chunk(source: torch.Tensor, start: int, end: int) -> torch.Tensor:
        chunk = source[:, start:end].to(dtype=dtype, copy=True).contiguous()
        chunk.mul_(s_up_down[start:end].view(1, -1))
        return r.transpose(0, 1) @ chunk

    register(6, layer.down_proj.weight, 1, down_bounds, down_chunk)

    if destinations is not None:
        for index, source, axis, bounds, compute in projections:
            weight = run_projection(source, axis, bounds, compute, destinations[index])
            yield finish(weight)
            del weight
        return

    # Training holds all seven storage-dtype projections until functional_call
    # consumes the layer. Compute the largest projections first so the small
    # ones accumulate after the large working planes have been released, and
    # yield in canonical q/k/v/o/gate/up/down order.
    results: List[Optional[torch.Tensor]] = [None] * 7
    order = sorted(
        range(len(projections)),
        key=lambda position: projections[position][1].numel(),
        reverse=True,
    )
    for position in order:
        index, source, axis, bounds, compose = projections[position]
        weight = run_projection(source, axis, bounds, compose, None)
        results[index] = finish(weight)
        del weight
    for weight in results:
        yield weight


def _layer_weight_tensors(
    layer: OstLayer,
    r_res: torch.Tensor,
    s_norm_qkv: torch.Tensor,
    s_norm_upgate: torch.Tensor,
    s_qk: torch.Tensor,
    s_ov: torch.Tensor,
    s_up_down: torch.Tensor,
    r_ov: torch.Tensor,
    *,
    fake_quant: bool,
    bits: int,
    group_size: int,
    sym: bool,
    mse: float = 0.0,
    grid_budget: Optional[int] = None,
) -> Tuple[torch.Tensor, ...]:
    """Return the fused (optionally fake-quantized) layer projections."""

    return tuple(
        _iter_layer_weight_tensors(
            layer,
            r_res,
            s_norm_qkv,
            s_norm_upgate,
            s_qk,
            s_ov,
            s_up_down,
            r_ov,
            fake_quant=fake_quant,
            bits=bits,
            group_size=group_size,
            sym=sym,
            mse=mse,
            grid_budget=grid_budget,
        )
    )


def _layer_bias_tensors(
    layer: OstLayer,
    r_res: torch.Tensor,
) -> Dict[str, Optional[torch.Tensor]]:
    """Return the transformed projection biases for one layer."""

    dtype = _work_dtype(layer.q_proj.weight.dtype)
    r = r_res.to(dtype)
    s_qk = _expand_rotary_pair_scales(layer, layer.s_qk.to(dtype))
    s_ov = layer.s_ov.to(dtype)
    s_up_down = layer.s_up_down.to(dtype)
    r_ov = layer.r_ov.to(dtype)
    s_qk_expanded = _expand_kv_vector(
        s_qk, layer.kv_heads, layer.kv_groups, layer.head_dim
    )

    q_bias = _scale_rows(layer.q_proj.bias, 1.0 / s_qk_expanded, dtype)
    k_bias = _scale_rows(layer.k_proj.bias, s_qk, dtype)
    v_bias = _scale_rows(layer.v_proj.bias, 1.0 / s_ov, dtype)
    if v_bias is not None:
        v_bias = torch.matmul(
            v_bias.to(dtype).reshape(layer.kv_heads, 1, layer.head_dim), r_ov
        ).reshape(-1)
    o_bias = (
        None
        if layer.o_proj.bias is None
        else r.transpose(0, 1) @ layer.o_proj.bias.to(dtype)
    )
    up_bias = _scale_rows(layer.up_proj.bias, 1.0 / s_up_down, dtype)
    gate_bias = (
        None if layer.gate_proj.bias is None else layer.gate_proj.bias.to(dtype)
    )
    down_bias = (
        None
        if layer.down_proj.bias is None
        else r.transpose(0, 1) @ layer.down_proj.bias.to(dtype)
    )
    return {
        "q_bias": _to_bias_dtype(q_bias, layer.q_proj.bias),
        "k_bias": _to_bias_dtype(k_bias, layer.k_proj.bias),
        "v_bias": _to_bias_dtype(v_bias, layer.v_proj.bias),
        "o_bias": _to_bias_dtype(o_bias, layer.o_proj.bias),
        "up_bias": _to_bias_dtype(up_bias, layer.up_proj.bias),
        "gate_bias": _to_bias_dtype(gate_bias, layer.gate_proj.bias),
        "down_bias": _to_bias_dtype(down_bias, layer.down_proj.bias),
    }


def layer_effective_weights(
    layer: OstLayer,
    r_res: torch.Tensor,
    *,
    fake_quant: bool,
    bits: int,
    group_size: int,
    sym: bool,
    mse: float = 0.0,
    grid_budget: Optional[int] = None,
) -> Dict[str, Optional[torch.Tensor]]:
    """Return the fused projections and their biases for one layer."""

    weights = _layer_weight_tensors(
        layer,
        r_res,
        layer.s_norm_qkv,
        layer.s_norm_upgate,
        layer.s_qk,
        layer.s_ov,
        layer.s_up_down,
        layer.r_ov,
        fake_quant=fake_quant,
        bits=bits,
        group_size=group_size,
        sym=sym,
        mse=mse,
        grid_budget=grid_budget,
    )
    return {
        "q": weights[0],
        "k": weights[1],
        "v": weights[2],
        "o": weights[3],
        "gate": weights[4],
        "up": weights[5],
        "down": weights[6],
        **_layer_bias_tensors(layer, r_res),
    }


def _scale_rows(
    bias: Optional[torch.Tensor], scale: torch.Tensor, work_dtype: torch.dtype
) -> Optional[torch.Tensor]:
    if bias is None:
        return None
    return bias.to(work_dtype) * scale.to(work_dtype)


def _to_bias_dtype(
    value: Optional[torch.Tensor], bias: Optional[torch.Tensor]
) -> Optional[torch.Tensor]:
    if value is None or bias is None:
        return None
    return value.to(bias.dtype)


def _work_dtype(dtype: torch.dtype) -> torch.dtype:
    """Accumulate the fused transforms above the storage dtype.

    The source weights are BF16/FP16, but a chain of three matrix products at
    that precision compounds rounding and moves the fused logits away from the
    unquantized teacher. The existing rotation stage computes in double for the
    same reason; FP32 is the portable equivalent here (and the transform
    parameters are already FP32).
    """

    return torch.float64 if dtype == torch.float64 else torch.float32


def _rollback_snapshot(parameter: torch.nn.Parameter) -> torch.Tensor:
    """Copy one parameter to host memory for transactional rollback.

    Fusion overwrites the model in place and keeps every original tensor until
    the neutrality check passes. Holding those copies on the accelerator adds
    a second full model to the peak. The restore path copies each snapshot back
    to its parameter's device, so host storage is equivalent and lets large
    models fuse within the accelerator budget that the training pass needs.
    """

    return parameter.detach().to(device="cpu", copy=True)


def effective_layer_parameters(
    state: OstState,
    layer: OstLayer,
    *,
    fake_quant: bool,
    use_checkpoint: Optional[bool] = None,
) -> Dict[str, torch.Tensor]:
    """Build the parameter overrides for one decoder layer."""

    storage_dtype = state.dtype
    dtype = _work_dtype(storage_dtype)
    if use_checkpoint is None:
        use_checkpoint = torch.is_grad_enabled() and state.r_res.requires_grad
    if use_checkpoint:
        # Recompute the FP32 transform chain during backward instead of
        # retaining every intermediate. The chain is cheap relative to the
        # model forward, and without checkpointing a 1B model holds tens of
        # GiB of effective weights.
        weight_tensors = checkpoint(
            _layer_weight_tensors,
            layer,
            state.r_res,
            layer.s_norm_qkv,
            layer.s_norm_upgate,
            layer.s_qk,
            layer.s_ov,
            layer.s_up_down,
            layer.r_ov,
            fake_quant=fake_quant,
            bits=state.bits,
            group_size=state.group_size,
            sym=state.sym,
            mse=state.mse,
            grid_budget=state.grid_budget,
            use_reentrant=False,
        )
    else:
        weight_tensors = _layer_weight_tensors(
            layer,
            state.r_res,
            layer.s_norm_qkv,
            layer.s_norm_upgate,
            layer.s_qk,
            layer.s_ov,
            layer.s_up_down,
            layer.r_ov,
            fake_quant=fake_quant,
            bits=state.bits,
            group_size=state.group_size,
            sym=state.sym,
            mse=state.mse,
            grid_budget=state.grid_budget,
        )
    params: Dict[str, torch.Tensor] = {
        layer.q_weight_name: weight_tensors[0],
        layer.k_weight_name: weight_tensors[1],
        layer.v_weight_name: weight_tensors[2],
        layer.o_weight_name: weight_tensors[3],
        layer.gate_weight_name: weight_tensors[4],
        layer.up_weight_name: weight_tensors[5],
        layer.down_weight_name: weight_tensors[6],
    }
    biases = _layer_bias_tensors(layer, state.r_res)
    for module_name, key in (
        (f"self_attn.{resolve_projection_name(layer.module.self_attn, 'q')}", "q_bias"),
        (f"self_attn.{resolve_projection_name(layer.module.self_attn, 'k')}", "k_bias"),
        (f"self_attn.{resolve_projection_name(layer.module.self_attn, 'v')}", "v_bias"),
        (f"self_attn.{resolve_projection_name(layer.module.self_attn, 'out')}", "o_bias"),
        (f"mlp.{resolve_projection_name(layer.module.mlp, 'up')}", "up_bias"),
        (f"mlp.{resolve_projection_name(layer.module.mlp, 'gate')}", "gate_bias"),
        (f"mlp.{resolve_projection_name(layer.module.mlp, 'down')}", "down_bias"),
    ):
        bias = biases[key]
        if bias is not None:
            params[f"{layer.path}.{module_name}.bias"] = bias

    params[f"{layer.path}.input_layernorm.weight"] = (
        1.0 / layer.s_norm_qkv.to(dtype)
    ).to(storage_dtype)
    params[f"{layer.path}.post_attn_layernorm.weight"] = (
        1.0 / layer.s_norm_upgate.to(dtype)
    ).to(storage_dtype)
    return params


def _outer_chunk_rows(rows: int, columns: int) -> int:
    return max(1, min(rows, _OUTER_CHUNK_ELEMENTS // max(1, columns)))


def _transform_rows(
    source: torch.Tensor,
    *,
    dtype: torch.dtype,
    out_dtype: torch.dtype,
    r: torch.Tensor,
    scale: Optional[torch.Tensor] = None,
    fake_quant_args: Optional[Dict[str, object]] = None,
) -> torch.Tensor:
    rows, columns = source.shape
    chunk_rows = _outer_chunk_rows(rows, columns)
    chunk_copy = scale is not None
    if chunk_rows >= rows:
        chunk = source.to(device=source.device, dtype=dtype, copy=chunk_copy)
        if scale is not None:
            chunk.mul_(scale)
        transformed = chunk @ r
        if fake_quant_args is not None:
            return fake_quantize_weight(
                transformed.to(out_dtype), **fake_quant_args
            )
        if transformed.dtype != out_dtype:
            transformed = transformed.to(out_dtype)
        return transformed

    result = torch.empty_like(source, dtype=out_dtype)
    for start in range(0, rows, chunk_rows):
        end = min(rows, start + chunk_rows)
        chunk = source[start:end].to(
            device=source.device, dtype=dtype, copy=chunk_copy
        )
        if scale is not None:
            chunk.mul_(scale)
        transformed = chunk @ r
        if fake_quant_args is not None:
            transformed = fake_quantize_weight(
                transformed.to(out_dtype), **fake_quant_args
            )
        result[start:end].copy_(transformed)
        del chunk, transformed
    return result


def _rotate_rows_in_place(
    weight: torch.Tensor,
    *,
    dtype: torch.dtype,
    out_dtype: torch.dtype,
    r: torch.Tensor,
    scale: Optional[torch.Tensor] = None,
) -> None:
    rows, columns = weight.shape
    chunk_rows = _outer_chunk_rows(rows, columns)
    for start in range(0, rows, chunk_rows):
        end = min(rows, start + chunk_rows)
        chunk = weight[start:end].to(dtype=dtype, copy=scale is not None)
        if scale is not None:
            chunk.mul_(scale)
        rotated = chunk @ r
        if rotated.dtype != out_dtype:
            rotated = rotated.to(out_dtype)
        weight[start:end].copy_(rotated)
        del chunk, rotated


def effective_outer_parameters(
    state: OstState,
    *,
    fake_quant: bool,
    include_head: bool,
) -> Dict[str, torch.Tensor]:
    """Build the embedding, final-norm and LM-head overrides."""

    storage_dtype = state.dtype
    dtype = _work_dtype(storage_dtype)
    r = state.r_res.to(dtype)
    embedding = state.model.get_submodule(state.embedding_name).weight
    head = state.model.get_submodule(state.head_name).weight
    fake_quant_args = (
        {
            "bits": state.bits,
            "group_size": state.group_size,
            "sym": state.sym,
            "mse": state.mse,
            "grid_budget": state.grid_budget,
        }
        if fake_quant and include_head
        else None
    )
    head_weight = _transform_rows(
        head,
        dtype=dtype,
        out_dtype=storage_dtype,
        r=r,
        scale=state.w_final.to(dtype),
        fake_quant_args=fake_quant_args,
    )
    embedding_weight = _transform_rows(
        embedding, dtype=dtype, out_dtype=storage_dtype, r=r
    )
    return {
        state.embedding_weight_name: embedding_weight,
        state.final_norm_weight_name: torch.ones(
            state.hidden_size, dtype=storage_dtype, device=state.device
        ),
        state.head_weight_name: head_weight,
    }


def effective_parameters(
    state: OstState,
    *,
    fake_quant: bool,
    include_head: bool,
) -> Dict[str, torch.Tensor]:
    """Build the full parameter overrides for ``torch.func.functional_call``."""

    outer = effective_outer_parameters(state, fake_quant=fake_quant, include_head=include_head)
    params: Dict[str, torch.Tensor] = {
        state.embedding_weight_name: outer[state.embedding_weight_name]
    }
    for layer in state.layers:
        params.update(effective_layer_parameters(state, layer, fake_quant=fake_quant))
    params[state.final_norm_weight_name] = outer[state.final_norm_weight_name]
    params[state.head_weight_name] = outer[state.head_weight_name]
    return params


@contextmanager
def streamed_layer_parameters(state: OstState, *, fake_quant: bool):
    """Inject one decoder layer's effective weights at a time.

    The full override dict materializes every layer's effective weights and
    keeps them alive until backward, adding a full model copy to the peak.
    Wrapping each decoder layer in activation checkpointing and computing its
    overrides inside the checkpointed call keeps only the active layer
    materialized during both forward and backward.

    ``torch.func.functional_call`` calls ``module.forward`` dynamically, so the
    wrapper temporarily installs the original bound method while the layer runs
    and restores the wrapper afterwards, including when the call raises.
    """

    saved: List[Tuple[nn.Module, object]] = []
    try:
        for layer in state.layers:
            module = layer.module
            original = module.forward
            saved.append((module, original))

            def forward(*args, module=module, original=original, layer=layer, **kwargs):
                def run(*run_args, **run_kwargs):
                    params = effective_layer_parameters(
                        state, layer, fake_quant=fake_quant, use_checkpoint=False
                    )
                    prefix = f"{layer.path}."
                    params = {
                        name.removeprefix(prefix): value for name, value in params.items()
                    }
                    current = module.forward
                    module.forward = original
                    try:
                        return torch.func.functional_call(
                            module, params, args=run_args, kwargs=run_kwargs
                        )
                    finally:
                        module.forward = current

                return checkpoint(run, *args, use_reentrant=False, **kwargs)

            module.forward = forward
        yield
    finally:
        for module, original in saved:
            module.forward = original


def fuse_state(state: OstState, model: nn.Module) -> callable:
    """Fuse the transforms into ``model`` and return a rollback callable."""

    backups: List[Tuple[torch.nn.Parameter, torch.Tensor]] = []
    tied = bool(getattr(model.config, "tie_word_embeddings", False))
    embedding = model.get_submodule(state.embedding_name)
    head = model.get_submodule(state.head_name)
    original_head_weight = head.weight
    tied_parameter = tied and original_head_weight is embedding.weight
    tied_snapshot = capture_tied_weights_snapshot(model) if tied_parameter else None

    def backup(parameter: torch.nn.Parameter) -> None:
        if not any(existing is parameter for existing, _ in backups):
            backups.append((parameter, _rollback_snapshot(parameter)))

    for layer in state.layers:
        for module in (
            layer.q_proj,
            layer.k_proj,
            layer.v_proj,
            layer.o_proj,
            layer.gate_proj,
            layer.up_proj,
            layer.down_proj,
        ):
            backup(module.weight)
            if module.bias is not None:
                backup(module.bias)
        backup(layer.input_layernorm.weight)
        backup(layer.post_attn_layernorm.weight)
    backup(embedding.weight)
    backup(head.weight)
    final_norm = model.get_submodule(state.final_norm_name)
    backup(final_norm.weight)

    def rollback() -> None:
        with torch.no_grad():
            for parameter, value in backups:
                parameter.copy_(value)
            if tied_parameter:
                head.weight = original_head_weight
                model.config.tie_word_embeddings = True
                restore_tied_weights_snapshot(model, tied_snapshot)

    if tied_parameter:
        # Folding the final norm into the head requires an independent head
        # weight; a tied head would otherwise corrupt the embedding.
        head.weight = torch.nn.Parameter(
            original_head_weight.detach().clone(), requires_grad=original_head_weight.requires_grad,
        )
        model.config.tie_word_embeddings = False

    storage_dtype = state.dtype
    dtype = _work_dtype(storage_dtype)
    r = state.r_res.to(dtype)
    w_final = state.w_final.to(dtype)
    try:
        with torch.no_grad():
            _rotate_rows_in_place(
                embedding.weight, dtype=dtype, out_dtype=storage_dtype, r=r
            )
            for layer in state.layers:
                projections = (
                    ("q", layer.q_proj),
                    ("k", layer.k_proj),
                    ("v", layer.v_proj),
                    ("o", layer.o_proj),
                    ("gate", layer.gate_proj),
                    ("up", layer.up_proj),
                    ("down", layer.down_proj),
                )
                # Each tile is written straight into the live parameter, so
                # fusion never materializes a full work-dtype projection.
                weights = _iter_layer_weight_tensors(
                    layer,
                    state.r_res,
                    layer.s_norm_qkv,
                    layer.s_norm_upgate,
                    layer.s_qk,
                    layer.s_ov,
                    layer.s_up_down,
                    layer.r_ov,
                    fake_quant=False,
                    bits=state.bits,
                    group_size=state.group_size,
                    sym=state.sym,
                    mse=state.mse,
                    grid_budget=state.grid_budget,
                    destinations=tuple(module.weight for _, module in projections),
                )
                for (_, module), weight in zip(projections, weights, strict=True):
                    if weight is not module.weight:
                        module.weight.copy_(weight)
                    del weight
                biases = _layer_bias_tensors(layer, state.r_res)
                for projection, key in (
                    ("q_proj", "q_bias"),
                    ("k_proj", "k_bias"),
                    ("v_proj", "v_bias"),
                    ("o_proj", "o_bias"),
                    ("up_proj", "up_bias"),
                    ("gate_proj", "gate_bias"),
                    ("down_proj", "down_bias"),
                ):
                    module = getattr(layer, projection)
                    bias = biases[key]
                    if module.bias is not None and bias is not None:
                        module.bias.copy_(bias)
                layer.input_layernorm.weight.copy_(
                    (1.0 / layer.s_norm_qkv.to(dtype)).to(storage_dtype)
                )
                layer.post_attn_layernorm.weight.copy_(
                    (1.0 / layer.s_norm_upgate.to(dtype)).to(storage_dtype)
                )

            _rotate_rows_in_place(
                head.weight, dtype=dtype, out_dtype=storage_dtype, r=r, scale=w_final
            )
            final_norm.weight.fill_(1.0)
    except BaseException:
        rollback()
        raise
    if tied_parameter:
        # The fused model stores an independent head; keep the load-time
        # snapshot aligned with the live storage for writers and quantizers.
        snapshot_materialized_tied_weights(model)
    return rollback


__all__ = [
    "OstLayer",
    "OstState",
    "build_ost_state",
    "effective_layer_parameters",
    "effective_outer_parameters",
    "effective_parameters",
    "fuse_state",
    "layer_effective_weights",
    "streamed_layer_parameters",
]
