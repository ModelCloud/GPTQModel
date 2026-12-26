# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned Jet-Nemotron hybrid decoder.

The model alternates Jet gated-delta mixers, full attention and sliding-window
attention. Configuration and checkpoint spellings are normalized at the port
boundaries; this module consumes only canonical runtime fields.
"""

from dataclasses import replace

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.llama_layers import LlamaRMSNorm

from ..model_entry import TypedModelBase
from ..native.llama.modeling_llama import eager_attention_forward
from ..rotary import RotaryEmbedding
from ..runtime import (
    ALL_ATTENTION_FUNCTIONS,
    BaseModelOutputWithPast,
    CausalLMOutputWithPast,
    DynamicCache,
    DynamicLayer,
    DynamicSlidingWindowLayer,
    GenerationMixin,
    GradientCheckpointingLayer,
    LinearAttentionLayer,
    ModelBase,
    OutputRecorder,
    can_return_tuple,
    capture_outputs,
    create_causal_mask,
    create_sliding_window_causal_mask,
    merge_with_config_defaults,
    slice_logits_to_keep,
)
from ..runtime import initialization as init
from .checkpoint import weight_mapping
from .configuration_jet_nemotron import JetNemotronConfig


_TRITON_MM_KERNEL = None


def _triton_bf16_mm(a, b):
    """FP32-accumulated BF16 matrix multiplication for chunk state terms.

    The reference gated-delta chunk kernel evaluates its state products with
    BF16 tensor-core operands and an FP32 accumulator. CPU and Triton-less
    environments fall back to an FP32 matmul over BF16-rounded operands.
    """

    def fallback(left, right):
        return torch.matmul(
            left.to(torch.bfloat16).to(torch.float32),
            right.to(torch.bfloat16).to(torch.float32),
        )

    if a.device.type != "cuda" or a.numel() == 0 or b.numel() == 0:
        return fallback(a, b)
    try:
        import triton
        import triton.language as tl
    except ImportError:
        return fallback(a, b)

    global _TRITON_MM_KERNEL
    if _TRITON_MM_KERNEL is None:
        @triton.jit
        def kernel(
            A,
            B,
            C,
            M,
            N,
            K,
            stride_ab,
            stride_am,
            stride_ak,
            stride_bb,
            stride_bk,
            stride_bn,
            stride_cb,
            stride_cm,
            stride_cn,
            BM: tl.constexpr,
            BN: tl.constexpr,
            BK: tl.constexpr,
        ):
            pid_b = tl.program_id(0)
            pid_m = tl.program_id(1)
            pid_n = tl.program_id(2)
            offs_m = pid_m * BM + tl.arange(0, BM)
            offs_n = pid_n * BN + tl.arange(0, BN)
            acc = tl.zeros((BM, BN), dtype=tl.float32)
            for k0 in range(0, K, BK):
                offs_k = k0 + tl.arange(0, BK)
                a_tile = tl.load(
                    A
                    + pid_b * stride_ab
                    + offs_m[:, None] * stride_am
                    + offs_k[None, :] * stride_ak,
                    mask=(offs_m[:, None] < M) & (offs_k[None, :] < K),
                    other=0.0,
                )
                b_tile = tl.load(
                    B
                    + pid_b * stride_bb
                    + offs_k[:, None] * stride_bk
                    + offs_n[None, :] * stride_bn,
                    mask=(offs_k[:, None] < K) & (offs_n[None, :] < N),
                    other=0.0,
                )
                acc += tl.dot(a_tile, b_tile, out_dtype=tl.float32)
            tl.store(
                C
                + pid_b * stride_cb
                + offs_m[:, None] * stride_cm
                + offs_n[None, :] * stride_cn,
                acc,
                mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
            )

        _TRITON_MM_KERNEL = kernel

    kernel = _TRITON_MM_KERNEL
    lead = torch.broadcast_shapes(a.shape[:-2], b.shape[:-2])
    a = a.expand(*lead, a.shape[-2], a.shape[-1])
    b = b.expand(*lead, b.shape[-2], b.shape[-1])
    batch = 1
    for size in lead:
        batch *= size
    m, k = a.shape[-2], a.shape[-1]
    n = b.shape[-1]
    a = a.reshape(batch, m, k).contiguous().to(torch.bfloat16)
    b = b.reshape(batch, k, n).contiguous().to(torch.bfloat16)
    out = torch.empty(batch, m, n, device=a.device, dtype=torch.float32)
    block = 32
    grid = (batch, triton.cdiv(m, block), triton.cdiv(n, block))
    kernel[grid](
        a,
        b,
        out,
        m,
        n,
        k,
        a.stride(0),
        a.stride(1),
        a.stride(2),
        b.stride(0),
        b.stride(1),
        b.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        block,
        block,
        block,
    )
    return out.reshape(*lead, m, n)


def _bf16_round(tensor):
    return tensor.to(torch.bfloat16).to(torch.float32)


def _chunk_delta_rule(q, k, v, g, beta, initial_state, chunk_size=16):
    batch, length, heads, width = q.shape
    qf, kf, vf, gf, bf = (
        tensor.to(torch.float32).transpose(1, 2).contiguous()
        for tensor in (q, k, v, g, beta)
    )
    pad = (-length) % chunk_size
    if pad:
        def zeros4(tensor):
            return torch.zeros(
                batch, heads, pad, tensor.shape[-1], device=tensor.device, dtype=tensor.dtype
            )

        def zeros3(tensor):
            return torch.zeros(batch, heads, pad, device=tensor.device, dtype=tensor.dtype)

        qf, kf, vf = (torch.cat([tensor, zeros4(tensor)], dim=2) for tensor in (qf, kf, vf))
        gf, bf = (torch.cat([tensor, zeros3(tensor)], dim=2) for tensor in (gf, bf))
    blocks = (length + pad) // chunk_size

    def split4(tensor):
        return tensor.reshape(batch, heads, blocks, chunk_size, tensor.shape[-1])

    def split3(tensor):
        return tensor.reshape(batch, heads, blocks, chunk_size)

    qb, kb, vb = split4(qf), split4(kf), split4(vf)
    qb = qb * (width ** -0.5)
    gate = split3(gf).cumsum(-1)
    rate = split3(bf)[..., None]
    weighted_key = kb * rate
    decay = (gate[..., :, None] - gate[..., None, :]).tril().exp().tril()
    lower_dot = torch.matmul(weighted_key, kb.transpose(-1, -2))
    lower = (lower_dot * decay).tril(-1)
    gate_exp = gate.exp().unsqueeze(-1)
    system = lower + torch.eye(chunk_size, device=q.device, dtype=torch.float32)
    v_rate = vb * rate
    k_gate = weighted_key * gate_exp
    corrections = torch.linalg.solve_triangular(
        system, v_rate, upper=False, unitriangular=True
    )
    history_keys = torch.linalg.solve_triangular(
        system, k_gate, upper=False, unitriangular=True
    )
    state = initial_state
    outputs = []
    for block in range(blocks):
        qbi, kbi, logd = qb[:, :, block], kb[:, :, block], gate[:, :, block]
        history_state = _bf16_round(_triton_bf16_mm(history_keys[:, :, block], state))
        delta = corrections[:, :, block] - history_state
        qk_dot = torch.matmul(qbi, kbi.transpose(-1, -2))
        weights = (qk_dot * decay[:, :, block]).tril()
        logd_exp = logd.exp()
        qg = qbi * logd_exp.unsqueeze(-1)
        q_state = _triton_bf16_mm(qg, state)
        w_delta = torch.matmul(weights, delta)
        block_out = _bf16_round(q_state) + w_delta
        block_out = block_out - w_delta + _bf16_round(w_delta)
        outputs.append(block_out)
        last = logd[..., -1:]
        tail_decay = _bf16_round(last - logd).exp()
        tail = kbi * tail_decay.unsqueeze(-1)
        last_exp = _bf16_round(last.exp())
        state_decay = state * last_exp.unsqueeze(-1)
        state_add = torch.matmul(tail.transpose(-1, -2), delta)
        state = state_decay + state_add
    read = torch.cat(outputs, dim=2)[:, :, :length].transpose(1, 2)
    return read, state


class JetSlidingWindowLayer(DynamicSlidingWindowLayer):
    """Keep the newest W rotated keys and raw values, including the newest token."""

    def update(self, key_states, value_states, *args, **kwargs):
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        self.cumulative_length += key_states.shape[-2]
        full_key_states = torch.cat([self.keys, key_states], dim=-2)
        full_value_states = torch.cat([self.values, value_states], dim=-2)
        retained = self.sliding_window
        if not self.record_past:
            self.keys = full_key_states[:, :, -retained:, :]
            self.values = full_value_states[:, :, -retained:, :]
            return full_key_states, full_value_states
        self.keys = full_key_states
        self.values = full_value_states
        num_visible = max(retained - 1, 0) + key_states.shape[-2]
        return full_key_states[:, :, -num_visible:, :], full_value_states[:, :, -num_visible:, :]

    def crop(self, tokens_to_remove):
        if not self.is_initialized:
            super().crop(tokens_to_remove)
            return
        if tokens_to_remove > 0:
            raise RuntimeError("Sliding cache can only be cropped by passing a negative token count")
        remove = abs(tokens_to_remove)
        if remove == 0:
            self.keys = self.keys[:, :, -self.sliding_window:, :]
            self.values = self.values[:, :, -self.sliding_window:, :]
            return
        keep = max(self.sliding_window - remove, 0)
        self.keys = self.keys[:, :, -(keep + remove) : -remove, :]
        self.values = self.values[:, :, -(keep + remove) : -remove, :]
        self.cumulative_length -= remove


class JetNemotronCache(DynamicCache):
    """Hybrid cache with Jet conv/recurrent states and window-wide SWA retention."""

    def __init__(self, config):
        super().__init__(config=config)
        for index, layer_type in enumerate(config.layer_types):
            if layer_type == "sliding_attention":
                self.layers[index] = JetSlidingWindowLayer(sliding_window=config.sliding_window)
            elif layer_type == "linear_attention" and not isinstance(self.layers[index], LinearAttentionLayer):
                self.layers[index] = LinearAttentionLayer()
            elif layer_type == "full_attention" and not isinstance(self.layers[index], DynamicLayer):
                self.layers[index] = DynamicLayer()
            elif layer_type not in ("linear_attention", "full_attention", "sliding_attention"):
                raise ValueError(f"Unsupported Jet-Nemotron layer type: {layer_type}")


class JetNemotronRMSNorm(LlamaRMSNorm):
    def forward(self, hidden_states):
        values = hidden_states.to(torch.float32)
        variance = values.square().mean(-1, keepdim=True) + self.variance_epsilon
        return (values * torch.rsqrt(variance)).to(hidden_states.dtype) * self.weight


class JetNemotronRotaryEmbedding(RotaryEmbedding):
    output_dtype = torch.float32

    def compute_frequencies(self, device=None):
        frequencies, scale = super().compute_frequencies(device)
        # The released BF16 model stores the inverse-frequency buffer in BF16.
        return frequencies.to(torch.bfloat16).to(torch.float32), scale


class JetNemotronMLP(nn.Module):
    def __init__(self, config, layer_idx=None):
        super().__init__()
        self.layer_idx = layer_idx
        width, intermediate = config.hidden_size, config.intermediate_size
        self.gate = nn.Linear(width, intermediate, bias=False)
        self.up = nn.Linear(width, intermediate, bias=False)
        self.down = nn.Linear(intermediate, width, bias=False)

    def forward(self, hidden_states):
        return self.down(F.silu(self.gate(hidden_states)) * self.up(hidden_states))


def _rotate_half(x):
    left, right = x.chunk(2, dim=-1)
    return torch.cat((-right, left), dim=-1)


class JetNemotronAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        self.head_dim = config.head_dim
        self.num_key_value_groups = config.attention_heads // config.key_value_heads
        self.scaling = self.head_dim ** -0.5
        self.is_causal = True
        self.sliding_window = config.sliding_window if self.layer_type == "sliding_attention" else None
        self.q = nn.Linear(config.hidden_size, config.attention_heads * self.head_dim, bias=True)
        self.k = nn.Linear(config.hidden_size, config.key_value_heads * self.head_dim, bias=True)
        self.v = nn.Linear(config.hidden_size, config.key_value_heads * self.head_dim, bias=True)
        self.out = nn.Linear(config.attention_heads * self.head_dim, config.hidden_size, bias=False)

    def forward(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
        batch, length = hidden_states.shape[:2]
        q_proj = self.q(hidden_states)
        k_proj = self.k(hidden_states)
        v_proj = self.v(hidden_states)
        q = q_proj.view(batch, length, -1, self.head_dim).transpose(1, 2)
        k = k_proj.view(batch, length, -1, self.head_dim).transpose(1, 2)
        v = v_proj.view(batch, length, -1, self.head_dim).transpose(1, 2)
        cos, sin = position_embeddings
        cos = cos[:, None, :, :]
        sin = sin[:, None, :, :]
        q = (q.to(torch.float32) * cos + _rotate_half(q.to(torch.float32)) * sin).to(q.dtype)
        k = (k.to(torch.float32) * cos + _rotate_half(k.to(torch.float32)) * sin).to(k.dtype)
        if cache is not None:
            if self.layer_type == "sliding_attention":
                k, v = cache.update(k, v, self.layer_idx)
                keep = min(k.shape[-2], self.sliding_window - 1 + length)
                k, v = k[:, :, -keep:, :], v[:, :, -keep:, :]
            else:
                k, v = cache.update(k, v, self.layer_idx)
        attention = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )
        context, weights = attention(
            self,
            q,
            k,
            v,
            attention_mask,
            dropout=0.0,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            **kwargs,
        )
        projected = self.out(context.reshape(batch, length, -1).contiguous())
        return projected, weights


class JetNemotronDynamicConv(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.kernel_generator = nn.Module()
        self.kernel_generator.input = nn.Linear(
            config.hidden_size,
            config.jet_value_dim // config.jet_dconv_generator_reduction,
            bias=False,
        )
        self.kernel_generator.output = nn.Linear(
            config.jet_value_dim // config.jet_dconv_generator_reduction,
            config.jet_value_dim * config.jet_conv_size,
            bias=True,
        )


class JetNemotronGatedNorm(nn.Module):
    def __init__(self, width, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps


class JetNemotronMixer(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.num_heads = config.jet_num_heads
        self.head_dim = config.jet_head_dim
        self.value_head_dim = config.jet_value_head_dim
        self.value_dim = config.jet_value_dim
        self.conv_size = config.jet_conv_size
        self.norm_eps = config.jet_norm_eps
        self.q = nn.Linear(config.hidden_size, config.jet_key_dim, bias=False)
        self.k = nn.Linear(config.hidden_size, config.jet_key_dim, bias=False)
        self.v = nn.Linear(config.hidden_size, config.jet_value_dim, bias=False)
        self.gate = nn.Linear(config.hidden_size, config.jet_value_dim, bias=False)
        self.a = nn.Linear(config.hidden_size, config.jet_num_heads, bias=False)
        self.b = nn.Linear(config.hidden_size, config.jet_num_heads, bias=False)
        self.out = nn.Linear(config.jet_value_dim, config.hidden_size, bias=False)
        self.norm = JetNemotronGatedNorm(config.jet_value_head_dim, config.jet_norm_eps)
        self.A_log = nn.Parameter(torch.empty(config.jet_num_heads, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.ones(config.jet_num_heads, dtype=torch.float32))
        self.dynamic_conv1d = JetNemotronDynamicConv(config)

    def _conv_windows(self, previous, values):
        full = torch.cat([previous, values], dim=-1)
        windows = full.unfold(-1, self.conv_size, 1)
        return windows[..., 1 : values.shape[-1] + 1, :].permute(0, 2, 1, 3)

    def _conv_values(self, taps, windows):
        products = taps * windows
        if self.conv_size == 4:
            total = (products[..., 0] + products[..., 2]) + (products[..., 1] + products[..., 3])
        else:
            total = products.to(torch.float32).sum(-1)
        values = F.silu(total.to(torch.float32))
        values = values.to(torch.bfloat16).to(torch.float32)
        return values.view(
            products.shape[0], products.shape[1], self.num_heads, self.value_head_dim
        )

    def forward(self, hidden_states, attention_mask=None, cache=None, **kwargs):
        batch, length = hidden_states.shape[:2]
        q_raw = self.q(hidden_states).view(batch, length, self.num_heads, self.head_dim)
        k_raw = self.k(hidden_states).view(batch, length, self.num_heads, self.head_dim)
        v_raw = self.v(hidden_states).view(batch, length, self.value_dim)
        g = self.gate(hidden_states).view(batch, length, self.num_heads, self.value_head_dim)
        a = self.a(hidden_states).view(batch, length, self.num_heads)
        b = self.b(hidden_states).view(batch, length, self.num_heads)

        q = F.silu(q_raw).to(torch.float32)
        k = F.silu(k_raw).to(torch.float32)
        q = q / (q.square().sum(-1, keepdim=True).sqrt() + 1e-6)
        k = k / (k.square().sum(-1, keepdim=True).sqrt() + 1e-6)

        w1 = F.silu(self.dynamic_conv1d.kernel_generator.input(hidden_states))
        taps = self.dynamic_conv1d.kernel_generator.output(w1).view(
            batch, length, self.value_dim, self.conv_size
        )

        if attention_mask is None:
            mask = torch.ones((batch, length), dtype=torch.bool, device=hidden_states.device)
        else:
            mask = attention_mask[:, -length:] > 0
        values = v_raw * mask.to(v_raw.dtype)[..., None]

        previous_conv = None
        state = None
        if cache is not None:
            previous_conv = cache.get_conv_state(self.layer_idx)
            state = cache.get_recurrent_state(self.layer_idx)
        if previous_conv is None:
            previous_conv = torch.zeros(
                batch,
                self.value_dim,
                self.conv_size,
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
        windows = self._conv_windows(previous_conv, values.transpose(1, 2))
        values_conv = self._conv_values(taps, windows)

        if state is None:
            state = torch.zeros(
                batch,
                self.num_heads,
                self.head_dim,
                self.value_head_dim,
                dtype=torch.float32,
                device=hidden_states.device,
            )
        a_log = self.A_log.to(torch.float32)
        dt_bias = self.dt_bias.to(torch.float32)
        norm_weight = self.norm.weight.to(torch.float32)
        aexp = a_log.exp()
        log_decay = -aexp * F.softplus(a.to(torch.float32) + dt_bias)
        beta = torch.sigmoid(b).to(torch.float32)

        if self.config.jet_mode == "chunk" and length > 64 and bool(mask.all()):
            chunk_q = q.to(hidden_states.dtype).to(torch.float32)
            chunk_k = k.to(hidden_states.dtype).to(torch.float32)
            chunk_values = values_conv.to(hidden_states.dtype)
            chunk_decay = log_decay.to(hidden_states.dtype)
            chunk_beta = beta.to(hidden_states.dtype)
            read, state = _chunk_delta_rule(
                chunk_q, chunk_k, chunk_values, chunk_decay, chunk_beta, state
            )
            read = read.to(hidden_states.dtype).to(torch.float32)
            rms = read * torch.rsqrt(
                read.square().mean(-1, keepdim=True) + self.norm.eps
            )
            gated = rms * norm_weight * F.silu(g.to(torch.float32))
            gated = gated.to(hidden_states.dtype)
            if cache is not None:
                cache.update_conv_state(
                    values.transpose(1, 2), self.layer_idx, conv_kernel_size=self.conv_size
                )
                cache.update_recurrent_state(state, self.layer_idx)
            return self.out(gated.reshape(batch, length, self.value_dim))

        out = torch.zeros(
            batch, length, self.value_dim, dtype=hidden_states.dtype, device=hidden_states.device
        )
        scale = self.head_dim ** -0.5
        for batch_idx in range(batch):
            current = state[batch_idx]
            for token in range(length):
                if not mask[batch_idx, token]:
                    continue
                token_decay = torch.exp(log_decay[batch_idx, token])
                token_beta = beta[batch_idx, token]
                p = token_decay[:, None, None] * current
                pk = (p * k[batch_idx, token, :, :, None]).sum(-2)
                delta = values_conv[batch_idx, token] - pk
                current = p + token_beta[:, None, None] * (
                    k[batch_idx, token, :, :, None] * delta[:, None, :]
                )
                read_q = q[batch_idx, token] * scale
                read = (current * read_q[:, :, None]).sum(-2)
                read = read.to(hidden_states.dtype).to(torch.float32)
                rms = read * torch.rsqrt(
                    read.square().mean(-1, keepdim=True) + self.norm.eps
                )
                gsilu = F.silu(g[batch_idx, token].to(torch.float32))
                gated = rms * norm_weight * gsilu
                out[batch_idx, token] = gated.reshape(self.value_dim).to(hidden_states.dtype)
            state[batch_idx] = current

        if cache is not None:
            cache.update_conv_state(
                values.transpose(1, 2), self.layer_idx, conv_kernel_size=self.conv_size
            )
            cache.update_recurrent_state(state, self.layer_idx)
        return self.out(out)


class JetNemotronDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_type = config.layer_types[layer_idx]
        if self.layer_type == "linear_attention":
            self.self_attn = JetNemotronMixer(config, layer_idx)
        else:
            self.self_attn = JetNemotronAttention(config, layer_idx)
        self.mlp = JetNemotronMLP(config, layer_idx)
        self.input_layernorm = JetNemotronRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = JetNemotronRMSNorm(
            config.hidden_size, config.rms_norm_eps
        )

    def forward(self, hidden_states, **kwargs):
        residual = hidden_states
        mixed = self.self_attn(self.input_layernorm(hidden_states), **kwargs)
        if isinstance(mixed, tuple):
            mixed = mixed[0]
        hidden_states = residual + mixed
        mlp_out = self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states + mlp_out


class JetNemotronPreTrainedModel(TypedModelBase):
    config_class = JetNemotronConfig
    base_model_prefix = "model"
    _supports_sdpa = True
    _supports_flash_attn = True
    _supports_attention_backend = True
    _no_split_modules = ["JetNemotronDecoderLayer"]
    _keep_in_fp32_modules_strict = ["A_log", "dt_bias"]
    _can_record_outputs = {
        "hidden_states": JetNemotronDecoderLayer,
        "attentions": OutputRecorder(JetNemotronAttention, index=1),
    }

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, JetNemotronRotaryEmbedding):
            module.reset_frequencies()
        if isinstance(module, JetNemotronMixer):
            init.ones_(module.dt_bias)
            init.copy_(
                module.A_log,
                torch.log(
                    torch.arange(
                        1,
                        module.num_heads + 1,
                        device=module.A_log.device,
                        dtype=torch.float32,
                    )
                ),
            )
            init.ones_(module.norm.weight)


class JetNemotronModel(JetNemotronPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        padding_idx = (
            config.pad_token_id
            if config.pad_token_id is not None and 0 <= config.pad_token_id < config.vocab
            else None
        )
        self.token_embedding = nn.Embedding(config.vocab, config.hidden_size, padding_idx)
        self.layers = nn.ModuleList(
            JetNemotronDecoderLayer(config, i) for i in range(config.layers_hidden)
        )
        self.norm = JetNemotronRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = JetNemotronRotaryEmbedding(config)
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids and inputs_embeds")
        hidden_states = (
            self.token_embedding(input_ids) if inputs_embeds is None else inputs_embeds
        )
        if use_cache is None:
            use_cache = self.config.use_cache
        if use_cache and cache is None:
            cache = JetNemotronCache(self.config)
        past_length = 0 if cache is None else cache.get_seq_length()
        if position_ids is None:
            position_ids = (
                torch.arange(
                    past_length,
                    past_length + hidden_states.shape[1],
                    device=hidden_states.device,
                )
                .unsqueeze(0)
            )
        cos, sin = self.rotary_emb(hidden_states, position_ids)
        position_embeddings = (cos, sin)

        linear_mask = None
        if attention_mask is not None:
            linear_mask = attention_mask[:, -hidden_states.shape[1] :]
        masks = {}
        for layer_type in set(self.config.layer_types):
            if layer_type == "linear_attention":
                masks[layer_type] = linear_mask
            elif layer_type == "full_attention":
                masks[layer_type] = create_causal_mask(
                    self.config,
                    hidden_states,
                    attention_mask,
                    cache,
                    position_ids=position_ids,
                )
            elif layer_type == "sliding_attention":
                masks[layer_type] = create_sliding_window_causal_mask(
                    self.config,
                    hidden_states,
                    attention_mask,
                    cache,
                    position_ids=position_ids,
                )
            else:
                raise ValueError(f"Unsupported layer type: {layer_type}")

        for layer, layer_type in zip(self.layers, self.config.layer_types, strict=True):
            hidden_states = layer(
                hidden_states,
                attention_mask=masks[layer_type],
                position_embeddings=position_embeddings,
                cache=cache,
                **kwargs,
            )
        return BaseModelOutputWithPast(
            last_hidden_state=self.norm(hidden_states), cache=cache
        )


class JetNemotronForCausalLM(JetNemotronPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.token_embedding.weight"}

    def save(self, *args, save_original_format=False, **kwargs):
        return super().save(
            *args, save_original_format=save_original_format, **kwargs
        )

    def _load_checkpoint_weights(self, state_dict, checkpoint_files, load_config):
        conversions = [*weight_mapping(self.config), *(load_config.weight_mapping or ())]
        return ModelBase._load_checkpoint_weights(
            self,
            state_dict,
            checkpoint_files,
            replace(load_config, weight_mapping=conversions),
        )

    def __init__(self, config=None):
        super().__init__(config)
        self.model = JetNemotronModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self._tied_weights_keys = (
            {"lm_head.weight": "model.token_embedding.weight"}
            if config.tie_word_embeddings
            else {}
        )
        self.post_init()

    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        **kwargs,
    ):
        output = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
        hidden_states = slice_logits_to_keep(output.last_hidden_state, logits_to_keep)
        logits = self.lm_head(hidden_states)
        loss = None
        if labels is not None:
            loss = self.loss_function(
                logits=logits, labels=labels, vocab_size=self.config.vocab, **kwargs
            )
        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=output.cache,
            hidden_states=output.hidden_states,
            attentions=output.attentions,
        )


__all__ = [
    "JetNemotronAttention",
    "JetNemotronCache",
    "JetNemotronDecoderLayer",
    "JetNemotronForCausalLM",
    "JetNemotronMixer",
    "JetNemotronModel",
    "JetNemotronPreTrainedModel",
    "JetNemotronRotaryEmbedding",
]
