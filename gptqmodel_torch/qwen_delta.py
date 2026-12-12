# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Torch implementation of the chunked gated delta rule and stateful decoding."""


import functools

import torch
from torch import nn


TRIANGULAR_SOLVERS = ("auto", "cuda", "triton", "torch")


@functools.cache
def _cuda_unit_lower_solve():
    """Return the compiled CUDA/ROCm solve module, or ``None`` when it is missing."""

    try:
        from . import unit_lower_solve_cuda
    except ImportError:
        return None
    return unit_lower_solve_cuda


@functools.cache
def _triton_unit_lower_solve():
    """Return the Triton solve module, or ``None`` when Triton is not installed."""

    try:
        from . import unit_lower_solve_triton
    except ImportError:
        return None
    return unit_lower_solve_triton


def unit_lower_solve(system, rhs, solver="auto"):
    """``solve_triangular(system, rhs, upper=False, unitriangular=True)`` for the chunk rule.

    ``solver="auto"`` prefers the compiled CUDA/ROCm kernel in
    ``unit_lower_solve_cuda`` for FP32 operands on NVIDIA or AMD GPUs with a
    system of 16, 32 or 64 rows, then the Triton kernel in
    ``unit_lower_solve_triton``, and ``torch.linalg.solve_triangular`` otherwise
    (CPU, other dtypes or chunk sizes, a missing toolchain or Triton install, or
    inside ``torch.compile``). ``"cuda"`` requires the compiled kernel,
    ``"triton"`` requires Triton, and ``"torch"`` always uses
    ``torch.linalg.solve_triangular``.
    """

    if solver not in TRIANGULAR_SOLVERS:
        raise ValueError(f"solver must be one of {TRIANGULAR_SOLVERS}, got {solver!r}")
    compiling = torch.compiler.is_compiling()
    if solver in ("auto", "cuda"):
        native = _cuda_unit_lower_solve()
        usable = (
            native is not None
            and not compiling
            and native.unit_lower_solve_supported(system, rhs)
        )
        if usable and native.unit_lower_solve_available():
            return native.unit_lower_solve(system, rhs)
        if solver == "cuda":
            raise RuntimeError(
                "solver='cuda' needs FP32 operands on one CUDA/ROCm device with a 16, 32 or 64 row "
                "system and a buildable unit lower solve extension"
            )
    if solver in ("auto", "triton"):
        triton_solve = _triton_unit_lower_solve()
        if solver == "triton":
            if triton_solve is None:
                raise RuntimeError("solver='triton' needs the triton package")
            return triton_solve.unit_lower_solve(system, rhs)
        if (
            triton_solve is not None
            and not compiling
            and triton_solve.unit_lower_solve_supported(system, rhs)
        ):
            return triton_solve.unit_lower_solve(system, rhs)
    return torch.linalg.solve_triangular(system, rhs, upper=False, unitriangular=True)


def l2norm(x, dim=-1, eps=1e-6):
    return x * torch.rsqrt(x.square().sum(dim=dim, keepdim=True) + eps)


def _head_major(q, k, v, g, beta, normalize):
    q, k, v, g, beta = [x.transpose(1, 2).float() for x in (q, k, v, g, beta)]
    if normalize:
        q, k = l2norm(q), l2norm(k)
    return q, k, v, g, beta


def torch_chunk_gated_delta_rule(
    query,
    key,
    value,
    g,
    beta,
    chunk_size=64,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
    triangular_solver="auto",
    **kwargs,
):
    """Chunked gated delta rule; ``triangular_solver`` selects :func:`unit_lower_solve`'s path."""
    q, k, v, gate, rate = _head_major(query, key, value, g, beta, use_qk_l2norm_in_kernel)
    batch, heads, length, width = q.shape
    pad = (-length) % chunk_size

    def blocks(x):
        return nn.functional.pad(x, (0, 0, 0, pad)).reshape(batch, heads, -1, chunk_size, x.size(-1))

    q, k, v = map(blocks, (q, k, v))
    q = q * (width**-0.5)
    gate = blocks(gate[..., None]).squeeze(-1).cumsum(-1)
    rate = blocks(rate[..., None])
    weighted_key = k * rate
    decay = (gate[..., :, None] - gate[..., None, :]).tril().exp().tril()
    # Solve the within-chunk lower triangular delta-rule recurrence.
    lower = ((weighted_key @ k.transpose(-1, -2)) * decay).tril(-1)
    system = lower + torch.eye(chunk_size, device=q.device)
    corrections = unit_lower_solve(system, v * rate, triangular_solver)
    history_keys = unit_lower_solve(system, weighted_key * gate.exp().unsqueeze(-1), triangular_solver)
    state = initial_state
    if state is None:
        state = q.new_zeros(batch, heads, width, v.size(-1))
    outputs = []
    for block in range(q.size(2)):
        kb, qb, log_decay = k[:, :, block], q[:, :, block], gate[:, :, block]
        delta = corrections[:, :, block] - history_keys[:, :, block] @ state
        weights = ((qb @ kb.transpose(-1, -2)) * decay[:, :, block]).tril()
        outputs.append((qb * log_decay.exp()[..., None]) @ state + weights @ delta)
        last = log_decay[..., -1:]
        tail_keys = kb * (last - log_decay).exp()[..., None]
        state = state * last.exp()[..., None] + tail_keys.transpose(-1, -2) @ delta
    result = torch.cat(outputs, dim=2)[:, :, :length].transpose(1, 2).contiguous().to(query.dtype)
    return result, state if output_final_state else None


def torch_recurrent_gated_delta_rule(
    query, key, value, g, beta, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False, **kwargs
):
    q, k, v, gate, rate = _head_major(query, key, value, g, beta, use_qk_l2norm_in_kernel)
    output, state = recurrent_delta(q / (q.size(-1) ** 0.5), k, v, gate.unsqueeze(-1), rate, initial_state)
    return output.to(query.dtype), state if output_final_state else None


def recurrent_delta(q, k, v, log_decay, rate, state):
    """Advance a float32 delta-rule state with one decay per head or key channel.

    Projections are head-major [batch, heads, time, channels]. The state
    stores one [key channels, value channels] matrix per batch row and head.
    """
    if state is None:
        state = q.new_zeros(q.size(0), q.size(1), q.size(-1), v.size(-1))
    outputs = []
    for index in range(q.size(2)):
        key_column = k[:, :, index, :, None]
        state = state * log_decay[:, :, index, :, None].exp()
        residual = v[:, :, index] - (state * key_column).sum(-2)
        state = state + key_column * (residual * rate[:, :, index, None]).unsqueeze(-2)
        outputs.append((state * q[:, :, index, :, None]).sum(-2))
    return torch.stack(outputs, dim=1).contiguous(), state


class OffsetRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        self.eps = eps

    def forward(self, x):
        values = x.float()
        normalized = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + self.eps)
        return (normalized * (1.0 + self.weight.float())).to(x.dtype)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.eps}"


class GatedRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6, **kwargs):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states, gate):
        x = hidden_states.float()
        x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.variance_epsilon)
        # Round the normalized states before the learned scale and SiLU gate.
        scaled = x.to(hidden_states.dtype) * self.weight
        return (scaled * nn.functional.silu(gate.float())).to(hidden_states.dtype)


def apply_mask_to_padding_states(hidden_states, attention_mask):
    if attention_mask is None:
        return hidden_states
    return hidden_states * attention_mask[..., None].to(hidden_states)


class GatedDeltaNet(nn.Module):
    out_name = "out_proj"

    gated_norm_class = GatedRMSNorm
    combined_projections = False
    allow_neg_eigval = False

    def __init__(self, config, layer_idx, *, projection_factory=None):
        super().__init__()
        self.layer_idx = layer_idx
        self.delta_net = config.delta_net
        self.hidden_size = config.hidden_size

        def linear(name, inputs, outputs):
            if projection_factory is None:
                return nn.Linear(inputs, outputs, bias=False)
            return projection_factory(name, inputs, outputs)

        self._init_layers(config, linear)

    def _new_convolution(self):
        geometry = self.delta_net
        return nn.Conv1d(
            geometry.conv_dim,
            geometry.conv_dim,
            geometry.conv_kernel_dim,
            padding=geometry.conv_kernel_dim - 1,
            groups=geometry.conv_dim,
            bias=False,
        )

    def _init_layers(self, config, linear):
        geometry = self.delta_net
        self.conv1d = self._new_convolution()
        self.dt_bias = nn.Parameter(torch.ones(geometry.value_heads))
        self.A_log = nn.Parameter(self.sample_log_decay(self.dt_bias))

        if self.combined_projections:
            self.in_proj_qkvz = linear("in_proj_qkvz", self.hidden_size, geometry.conv_dim + geometry.value_dim)
            self.in_proj_ba = linear("in_proj_ba", self.hidden_size, geometry.value_heads * 2)
        self.norm = self.gated_norm_class(geometry.value_head_dim, config.rms_norm_eps)
        setattr(self, self.out_name, linear(self.out_name, geometry.value_dim, self.hidden_size))
        if not self.combined_projections:
            self.in_proj_qkv = linear("in_proj_qkv", self.hidden_size, geometry.conv_dim)
            self.in_proj_z = linear("in_proj_z", self.hidden_size, geometry.value_dim)
            self.in_proj_b = linear("in_proj_b", self.hidden_size, geometry.value_heads)
            self.in_proj_a = linear("in_proj_a", self.hidden_size, geometry.value_heads)

    @staticmethod
    def sample_log_decay(reference):
        rates = torch.empty_like(reference, dtype=torch.float32)
        # Sample in FP32 and exclude zero before taking the logarithm.
        rates.uniform_(torch.finfo(rates.dtype).eps, 16).log_()
        return rates.to(reference.dtype)

    def _project(self, x):
        geometry = self.delta_net
        shape = x.shape[:2]
        if self.combined_projections:
            group = geometry.head_groups
            v_size = geometry.value_head_dim * group
            q, k, v, z = (
                self.in_proj_qkvz(x)
                .view(*shape, geometry.key_heads, -1)
                .split([geometry.key_head_dim, geometry.key_head_dim, v_size, v_size], dim=-1)
            )
            b, a = self.in_proj_ba(x).reshape(*shape, geometry.key_heads, -1).chunk(2, dim=-1)
            return (
                torch.cat([item.flatten(-2) for item in (q, k, v)], dim=-1),
                z.reshape(*shape, geometry.value_heads, -1),
                b.flatten(-2),
                a.flatten(-2),
            )
        return (
            self.in_proj_qkv(x),
            self.in_proj_z(x).view(*shape, geometry.value_heads, -1),
            self.in_proj_b(x),
            self.in_proj_a(x),
        )

    def _quantized_history(self, cache, attention_mask, kwargs):
        return False

    @staticmethod
    def _prepare_delta_inputs(q, k):
        return q, k, True

    def forward(self, hidden_states, cache=None, attention_mask=None, *, cache_index=None, **kwargs):
        geometry = self.delta_net
        if cache is None:
            cache = kwargs.pop("cache_params", None)
        index = self.layer_idx if cache_index is None else cache_index
        batch, length = hidden_states.shape[:2]
        quant = self._quantized_history(cache, attention_mask, kwargs)
        x = apply_mask_to_padding_states(hidden_states, attention_mask)
        mixed, z, beta_logits, gate_logits = self._project(x)
        history = cache is not None and cache.has_previous_state(index, state_idx=0)
        state = cache.get_recurrent_state(index) if history and not quant else None
        conv_input = mixed.transpose(1, 2)
        if cache is not None:
            conv_input = cache.update_conv_state(conv_input, index, conv_kernel_size=geometry.conv_kernel_dim)
        if history and length == 1:
            conv = nn.functional.conv1d(conv_input, self.conv1d.weight, groups=geometry.conv_dim)
            conv = nn.functional.silu(conv[..., -length:])
        else:
            conv = nn.functional.silu(self.conv1d(conv_input)[..., : conv_input.size(-1)])[..., -length:]
        q, k, v = conv.transpose(1, 2).split(geometry.qkv_dims, -1)
        q, k = [t.reshape(batch, length, geometry.key_heads, geometry.key_head_dim) for t in (q, k)]
        v = v.reshape(batch, length, geometry.value_heads, geometry.value_head_dim)
        repeat = geometry.head_groups
        if repeat != 1:
            q, k = q.repeat_interleave(repeat, dim=2), k.repeat_interleave(repeat, dim=2)
        beta = beta_logits.sigmoid()
        if self.allow_neg_eigval:
            beta = beta * 2
        g = -self.A_log.float().exp() * nn.functional.softplus(gate_logits.float() + self.dt_bias.float())
        packed = None
        if quant:
            packed = cache.layers[index].leapquant_state(
                batch, geometry.value_heads, geometry.key_head_dim, geometry.value_head_dim, gate_dim=1, device=x.device
            )
        if packed is not None and history:
            normal_q = l2norm(q.float()) * geometry.key_head_dim**-0.5
            values = packed.prefill(normal_q, l2norm(k.float()), v, g.exp(), beta).to(q.dtype)
        else:
            kernel = torch_recurrent_gated_delta_rule if history and length == 1 else torch_chunk_gated_delta_rule
            q, k, normalize = self._prepare_delta_inputs(q, k)
            values, next_state = kernel(
                q,
                k,
                v,
                g=g,
                beta=beta,
                initial_state=state,
                use_qk_l2norm_in_kernel=normalize,
                output_final_state=cache is not None,
            )
            if cache is not None:
                cache.update_recurrent_state(next_state, index)
        return getattr(self, self.out_name)(
            self.norm(values.reshape(-1, geometry.value_head_dim), z.reshape(-1, geometry.value_head_dim)).reshape(batch, length, -1)
        )
