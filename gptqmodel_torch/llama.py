# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone PyTorch decoder inference with asymmetric AWQ GEMM projection weights."""

import math
from functools import partial
from importlib import import_module

import torch
from torch import nn
from torch.nn import functional as F

from .attention import split_heads
from .attention_keys import SPLIT_PROJECTION_ALIASES
from .awq import awq_linear
from .decode_dtype import decode_scale_properties, minimum_decode_dtype, range_safe_decode_dtype
from .dimensions import StandaloneConfigBoundary, embedding_rows
from .dispatch import DEFAULT_PREFIX_STATE_BYTES, ContinuousBatcher, ContinuousDispatch
from .forward_dtype_lock import ForwardDtypeLockMixin, require_no_forward
from .llama_layers import GatedMLP, LlamaRMSNorm
from .model_config import _positive_float as _positive_float
from .model_config import _positive_int, normalize_decoder_config
from .model_config import _rope_config as _rope_config
from .model_config import packed_group_size as packed_group_size
from .model_nodes import describe_text_model
from .nn import CUDA_PROJECTION_TILE_ROWS, fixed_row_projection, longrope_tables, rotary_cos_sin
from .nn import apply_rotary as _rotate
from .outputs import BackboneOutput, DecoderOutput
from .paged_kv import PagedKVConfig


def packed_linear(config, in_features, out_features, group_size, bias):
    """Construct a checkpoint projection, with no group size for dense backbones."""
    if group_size is None:
        return nn.Linear(in_features, out_features, bias=bias)
    quant = config["quantization_config"]
    row_tile_size = CUDA_PROJECTION_TILE_ROWS if config.get("model_type") in (
        "dory", "k2_horizon", "laguna", "mimo_v2", "mimo_v2_flash", "minicpm3", "minicpm5_moe", "zaya",
    ) else 0
    if str(quant.get("quant_method") or quant.get("method")).lower() == "gptq":
        from .gptq import GPTQLinear

        checkpoint_format = str(quant.get("checkpoint_format") or quant.get("format") or "gptq").lower()
        return GPTQLinear(
            in_features, out_features, group_size, bias, checkpoint_format=checkpoint_format, row_tile_size=row_tile_size,
        )
    return _AWQLinear(in_features, out_features, group_size, bias, row_tile_size=row_tile_size)


class _AWQLinear(ForwardDtypeLockMixin, nn.Module):
    def __init__(self, in_features, out_features, group_size, bias, *, row_tile_size=0):
        super().__init__()
        group = in_features if group_size == -1 else group_size
        if out_features % 8 or in_features % group:
            raise ValueError(
                f"Projection {in_features} x {out_features} cannot use this INT4 AWQ layout and group size"
            )
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.row_tile_size = row_tile_size
        self.register_buffer("qweight", torch.empty(in_features, out_features // 8, dtype=torch.int32))
        self.register_buffer("qzeros", torch.empty(in_features // group, out_features // 8, dtype=torch.int32))
        self.register_buffer("scales", torch.empty(in_features // group, out_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        self._scale_decode_properties = None

    def set_scales(self, scales, *, device):
        require_no_forward(self, "set scales")
        # Derive the properties before moving checkpoint tensors off the host.
        properties = decode_scale_properties(scales, 4)
        self.scales = scales.to(device=device)
        self._scale_decode_properties = properties

    def _apply(self, fn, recurse=True):
        dtype = self.scales.dtype
        was_meta = self.scales.is_meta
        result = super()._apply(fn, recurse=recurse)
        if self.scales.is_meta:
            self._scale_decode_properties = None
        elif self.scales.dtype != dtype or was_meta:
            self._scale_decode_properties = decode_scale_properties(self.scales, 4)
        return result

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs,
    ):
        has_scales = prefix + "scales" in state_dict
        if any(prefix + name in state_dict for name in ("scales", "qweight", "qzeros", "bias")):
            require_no_forward(self, "load checkpoint weights")
        if has_scales:
            self._scale_decode_properties = None
        previous_errors = len(error_msgs)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs,
        )
        if has_scales and len(error_msgs) == previous_errors and not self.scales.is_meta:
            # Copy loads preserve the destination dtype. Derive the metadata
            # from the actual registered buffer after the load finishes.
            self._scale_decode_properties = decode_scale_properties(self.scales, 4)

    def forward(self, x):
        decode_dtype = None
        if self._scale_decode_properties is not None:
            range_fits, exact = self._scale_decode_properties
            candidate = minimum_decode_dtype(self.scales.dtype, x.dtype, exact.__getitem__)
            decode_dtype = range_safe_decode_dtype(candidate, lambda dtype: range_fits.get(dtype, False))
        return awq_linear(
            x, self.qweight, self.qzeros, self.scales, bits=4, group_size=self.group_size, bias=self.bias,
            row_tile_size=self.row_tile_size, decode_dtype=decode_dtype,
        )


class _RMSNorm(LlamaRMSNorm):
    @property
    def eps(self):
        return self.variance_epsilon

    @eps.setter
    def eps(self, value):
        self.variance_epsilon = value


class _FixedRowRMSNorm(_RMSNorm):
    def forward(self, hidden):
        return fixed_row_projection(hidden, super().forward, CUDA_PROJECTION_TILE_ROWS)


def _rotary_inv_freq(head_dim, rope, device):
    exponent = torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim
    inv = 1.0 / rope["theta"] ** exponent
    if rope["type"] == "llama3":
        # Interpolate original and scaled frequencies across the medium wavelength band.
        cycles = rope["original_max_position_embeddings"] * inv / (2 * math.pi)
        bandwidth = rope["high_freq_factor"] - rope["low_freq_factor"]
        if bandwidth == 0:
            # Scout Instruct's two cutoffs coincide, giving a step instead of an interpolation band.
            smooth = (cycles >= rope["low_freq_factor"]).to(inv.dtype)
        else:
            smooth = ((cycles - rope["low_freq_factor"]) / bandwidth).clamp(0, 1)
        scaled = inv / rope["factor"]
        inv = scaled * (1 - smooth) + inv * smooth
    if rope["type"] == "yarn":
        scale = head_dim / (2 * math.log(rope["theta"]))
        lower = scale * math.log(rope["original"] / (2 * math.pi * rope["beta_fast"]))
        upper = scale * math.log(rope["original"] / (2 * math.pi * rope["beta_slow"]))
        if rope["truncate"]:
            lower, upper = math.floor(lower), math.ceil(upper)
        lower, upper = max(0, lower), min(head_dim - 1, upper)
        band = torch.arange(head_dim // 2, device=device)
        ramp = ((band - lower) / (upper - lower if upper != lower else 0.001)).clamp(0, 1)
        inv = inv * (1 - ramp) + (inv / rope["factor"]) * ramp
    return inv


def _rotary(position_ids, head_dim, rope, dtype, *, interleaved=False):
    inv = _rotary_inv_freq(head_dim, rope, position_ids.device)
    if rope["type"] == "linear":
        position_ids = position_ids.float() / rope["factor"]
    cos, sin = rotary_cos_sin(position_ids, inv, dtype, rope.get("attention_factor", 1.0), interleaved=interleaved)
    return cos.unsqueeze(1), sin.unsqueeze(1)


class _Attn(nn.Module):
    query_projection_name = "q"
    key_projection_name = "k"
    value_projection_name = "v"
    query_projection_multiplier = 1
    is_fused_qkv = False
    fused_projection_name = "fused_qkv"
    output_projection_name = "out"
    q_norm_name = "q_norm"
    k_norm_name = "k_norm"
    dense_values = True
    is_causal = True

    def __init__(self, config, index, heads, kv_heads, head_dim, group, *, value_head_dim=None, owns_kv=True):
        super().__init__()
        self.index = index
        self.head_dim = head_dim
        self.value_head_dim = head_dim if value_head_dim is None else value_head_dim
        self.scale = None
        self.repeats = heads // kv_heads
        width = config["hidden_size"]
        qwen2 = config["model_type"] in ("dream", "mimo", "qwen2", "qwen2_moe")
        bias = qwen2 or config.get("attention_bias", False)
        query_width = heads * head_dim * self.query_projection_multiplier
        key_width = kv_heads * head_dim
        value_width = kv_heads * self.value_head_dim
        if self.is_fused_qkv:
            self.fused_qkv_sizes = (query_width, key_width, value_width)
            self.add_module(self.fused_projection_name, packed_linear(config, width, sum(self.fused_qkv_sizes), group, bias))
        else:
            self.add_module(self.query_projection_name, packed_linear(config, width, query_width, group, bias))
            if owns_kv:
                self.add_module(self.key_projection_name, packed_linear(config, width, key_width, group, bias))
                if self.dense_values:
                    self.add_module(self.value_projection_name, packed_linear(config, width, value_width, group, bias))
        out_bias = config.get("attention_out_bias", False) if config["model_type"] in ("seed_oss", "recurrent_gemma") else (
            bias and not qwen2 and config["model_type"] not in (
                "helium", "stablelm", "glm", "glm4", "glm4_moe", "solar_open2", "mimo_v2", "mimo_v2_flash",
            )
        )
        self.add_module(self.output_projection_name, packed_linear(config, heads * self.value_head_dim, width, group, out_bias))
        self.per_head_qk_norm = config["model_type"] in (
            "qwen3", "qwen3_moe", "mellum", "apertus", "apertus1p5_text", "doge", "dots1", "lfm3", "flint", "klear", "hy_v3",
            "brumby",
        )
        if config["model_type"] in ("glm4_moe", "solar_open2"):
            self.per_head_qk_norm = config.get("use_qk_norm", False)
        if self.per_head_qk_norm:
            self._init_qk_norms(head_dim, config.get("rms_norm_eps", 1e-6))

    def _init_qk_norms(self, head_dim, eps):
        self.add_module(self.q_norm_name, _RMSNorm(head_dim, eps))
        self.add_module(self.k_norm_name, _RMSNorm(head_dim, eps))

    def project_qkv(self, hidden):
        if self.is_fused_qkv:
            return self._modules[self.fused_projection_name](hidden).split(self.fused_qkv_sizes, dim=-1)
        return self._modules[self.query_projection_name](hidden), self.k(hidden), self.v(hidden)

    def position_qk(self, q, k, rotations):
        if rotations is None:
            return q, k
        return _rotate(q, *rotations), _rotate(k, *rotations)

    def project_heads(self, x):
        return self.reshape_qkv_heads(*self.project_qkv(x))

    def reshape_qkv_heads(self, q, k, v):
        q, k = split_heads(q, self.head_dim), split_heads(k, self.head_dim)
        v = v.unflatten(-1, (k.size(-2), -1))
        if self.per_head_qk_norm:
            q = self._modules[self.q_norm_name](q)
            k = self._modules[self.k_norm_name](k)
        return q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

    def forward(self, x, rotations, mask, cache, *, cache_slot=None):
        return self.forward_projected(x, self.project_heads(x), rotations, mask, cache, cache_slot=cache_slot)

    def forward_projected(self, x, heads, rotations, mask, cache, *, cache_slot=None):
        q, k, v = heads
        cls = type(self)
        if (getattr(cache, "native", False) and q.size(2) == 1
                and cls.position_and_cache is _Attn.position_and_cache
                and cls.cached_kv is _Attn.cached_kv and cls.update_kv is _Attn.update_kv
                and cls.attn_context is _Attn.attn_context and cls.attend is _Attn.attend):
            q, k = self.position_qk(q, k, rotations)
            slot = self.index if cache_slot is None else cache_slot
            y = cache.attend(q, k, v, slot, mask, self.scale)
            if y is None:
                k, v = self.cached_kv(cache, k, v, rotations, cache_slot)
                y = self.attn_context(x, q, k, v, mask)
        else:
            q, k, v = self.position_and_cache(q, k, v, rotations, cache, cache_slot=cache_slot)
            y = self.attn_context(x, q, k, v, mask)
        return self.project_output(y.transpose(1, 2).reshape(*x.shape[:2], -1))

    def attn_context(self, x, q, k, v, mask):
        return self.attend(q, k, v, mask)

    def position_and_cache(self, q, k, v, rotations, cache, *, cache_slot=None):
        q, k = self.position_qk(q, k, rotations)
        k, v = self.cached_kv(cache, k, v, rotations, cache_slot)
        return q, k, v

    def cached_kv(self, cache, k, v, rotations, cache_slot):
        if cache is None:
            return k, v
        if cache_slot is not None:
            return cache.update(k, v, cache_slot)
        return self.update_kv(cache, k, v, rotations)

    def project_output(self, context):
        return self._modules[self.output_projection_name](context)

    def update_kv(self, cache, k, v, rotations):
        return cache.update(k, v, self.index)

    def attend(self, q, k, v, mask):
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=self.is_causal and mask is None and q.shape[2] > 1,
            scale=self.scale, enable_gqa=self.repeats != 1,
        )


class _CanonicalAttn(_Attn):
    query_projection_name = "q"
    key_projection_name = "k"
    value_projection_name = "v"

    def project_qkv(self, hidden):
        if self.is_fused_qkv:
            return self._modules[self.fused_projection_name](hidden).split(self.fused_qkv_sizes, dim=-1)
        return self.q(hidden), self.k(hidden), self.v(hidden)


class _ProjectedNormAttn(_Attn):
    """Apply RMSNorm across the projected Q/K channels before splitting into heads."""

    norm_class = _RMSNorm

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        eps = config.get("rms_norm_eps", 1e-5)
        self.q_norm = self.norm_class(heads * head_dim, eps)
        self.k_norm = self.norm_class(kv_heads * head_dim, eps)

    def project_qkv(self, x):
        q, k, v = super().project_qkv(x)
        return self.q_norm(q), self.k_norm(k), v


class _MLP(GatedMLP):
    activation = staticmethod(F.silu)
    def __init__(self, config, group, *, linear=None, post_activation_limit=None):
        super().__init__(
            config["hidden_size"], config["intermediate_size"], bias=config.get("mlp_bias", False),
            linear=linear or partial(packed_linear, config, group_size=group),
        )
        self.post_activation_limit = post_activation_limit

    def forward(self, x):
        return super().forward(x, self.activation, post_activation_limit=self.post_activation_limit)


class _Layer(nn.Module):
    attn_class = _Attn
    attn_name = "self_attn"
    mlp_class = _MLP
    mlp_name = "mlp"
    norm_class = _RMSNorm

    def __init__(self, config, index, heads, kv_heads, head_dim, group, *, mlp_class=None, attn_class=None):
        super().__init__()
        attn_class = self.attn_class if attn_class is None else attn_class
        self.add_module(self.attn_name, attn_class(config, index, heads, kv_heads, head_dim, group))
        self.add_module(self.mlp_name, (self.mlp_class if mlp_class is None else mlp_class)(config, group))
        width, epsilon = config["hidden_size"], config.get("rms_norm_eps", 1e-6)
        self.input_layernorm = self.norm_class(width, epsilon)
        self.post_attn_layernorm = self.norm_class(width, epsilon)

    def forward(self, x, rotations, mask, cache, **attn_inputs):
        attn = self._modules[self.attn_name]
        x = x + attn(self.input_layernorm(x), rotations, mask, cache, **attn_inputs)
        return x + self._modules[self.mlp_name](self.post_attn_layernorm(x))


class _AppendCache:
    def __init__(self, windows, *, first_layer=0):
        self.first_layer = first_layer
        self.layers = {}
        self.seen = 0
        self.windows = windows

    def get_seq_length(self, layer_idx=None):
        if layer_idx is not None and layer_idx not in self.layers:
            return 0
        return self.seen

    def preview(self, key, value, index):
        if index in self.layers:
            old_key, old_value = self.layers[index]
            key = torch.cat((old_key, key), dim=2)
            value = torch.cat((old_value, value), dim=2)
        return key, value

    def update(self, key, value, index):
        if index == self.first_layer:
            self.seen += key.size(2)
        key, value = self.preview(key, value, index)
        window = self.windows[index]
        if window is None:
            self.layers[index] = key, value
        else:
            # The next query needs at most window - 1 prior tokens. Clone the
            # tail so a long prompt's allocation can be released after prefill.
            start = max(0, key.size(2) - window + 1)
            self.layers[index] = key[:, :, start:].clone(), value[:, :, start:].clone()
        return key, value


def _window_mask(attention_mask, cache, offset, length, window, x, layer_idx, *, chunked=False):
    # Window distances use physical cache slots. RoPE position_ids can be
    # renumbered independently, for example when prompts contain left padding.
    starts = torch.arange(length, device=x.device)
    if getattr(cache, "is_paged_dispatch_cache", False):
        offsets = [req.position for req in cache.requests]
        queries = torch.tensor(offsets, device=x.device)[:, None] + starts
        end = max(offsets) + length
        mixed = getattr(cache, "layer_windows", None) is not None
        if mixed or getattr(cache, "sliding_window", None) is not None:
            first_keys = cache.key_offsets_for_layer(layer_idx) if mixed else cache.key_offsets
            key_count = max(pos - start for pos, start in zip(offsets, first_keys)) + length
            first = torch.tensor(first_keys, device=x.device)[:, None]
            keys = first + torch.arange(key_count, device=x.device)
            first_key = None  # Each row has its own physical start.
        else:
            first_key = 0
            keys = torch.arange(end, device=x.device)[None, :]
    else:
        queries = (starts + offset)[None, :]
        end = offset + length
        first_key = max(0, offset - window + 1) if isinstance(cache, _AppendCache) else 0
        keys = torch.arange(first_key, end, device=x.device)[None, :]
    distance = queries[:, :, None] - keys[:, None, :]
    allowed = ((distance >= 0) & (distance < window))[:, None, :, :]
    if chunked:
        padding = 0
        if attention_mask is not None and attention_mask.ndim == 2:
            padding = (attention_mask.cumsum(-1) == 0).sum(-1, keepdim=True)
        blocks = (queries - padding) // window
        allowed = allowed & (blocks[:, :, None] == ((keys - padding) // window)[:, None, :])[:, None]
    if attention_mask is None:
        return allowed
    if attention_mask.ndim not in (2, 4) or attention_mask.size(0) not in (1, x.size(0)):
        raise ValueError("Expected a 2-D padding mask or a 4-D attention mask matching the batch")
    if first_key is None and attention_mask.size(-1) == end:
        # A model-owned mask can cover absolute positions while the dispatcher
        # gathers only the visible span of each row's sliding KV.
        shape = (x.size(0), *attention_mask.shape[1:-1], keys.size(-1))
        indices = keys.view(x.size(0), *([1] * (attention_mask.ndim - 2)), -1).expand(shape)
        attention_mask = attention_mask.expand(x.size(0), *attention_mask.shape[1:]).gather(-1, indices)
    elif first_key is not None and attention_mask.size(-1) == end:
        attention_mask = attention_mask[..., first_key:]
    elif attention_mask.size(-1) != keys.size(-1):
        raise ValueError("attention_mask must cover the current and visible cached tokens")
    if attention_mask.ndim == 2:
        return allowed & attention_mask[:, None, None, :].bool()
    if attention_mask.size(-2) not in (1, length):
        raise ValueError("The 4-D attention mask must cover the current queries")
    if attention_mask.dtype == torch.bool:
        return allowed & attention_mask
    if not attention_mask.is_floating_point():
        raise ValueError("4-D attention masks must be boolean or additive floating-point masks")
    return attention_mask.masked_fill(~allowed, float("-inf"))


class _StandaloneDecoder(nn.Module, metaclass=StandaloneConfigBoundary):
    extra_input_tokens = 0
    family: str
    dispatch_model_masks = False
    final_norm_name = "norm"
    token_embedding_name = "token_embedding"
    lm_projection_name = "lm_head"
    layer_class = _Layer
    norm_class = _RMSNorm
    cache_class = _AppendCache
    dispatch_full_prefill = False
    chunked_attention = False
    backbone_only = False
    dense_projections = False
    accepts_input_ids = True
    layers_per_block = 1
    checkpoint_attn_aliases = None
    tied_embedding_key: str | None = None
    tied_head_key: str | None = None

    def __init__(self, config: dict, *, layer_builder=None):
        super().__init__()
        heads, kv_heads, self.head_dim, group, self.rope, self.layer_windows = normalize_decoder_config(
            config, self.family, dense_projections=self.dense_projections,
        )
        self.mixed_windows = len(set(self.layer_windows)) > 1
        self.window = None if self.mixed_windows else self.layer_windows[0]
        self.config = config.copy()
        backbone = self if self.backbone_only else nn.Module()
        width = config["hidden_size"]
        if self.accepts_input_ids:
            backbone.add_module(self.token_embedding_name, self._token_embedding(config))
        if layer_builder is None:
            backbone.layers = nn.ModuleList(
                self.layer_class(config, i, heads, kv_heads, self.head_dim, group)
                for i in range(config["layers_hidden"] // self.layers_per_block)
            )
            backbone.add_module(self.final_norm_name, self.norm_class(width, config.get("rms_norm_eps", 1e-6)))
        else:
            layer_builder(backbone, config, heads, kv_heads, self.head_dim, group)
        if not self.backbone_only:
            self.add_module("model", backbone)
            self.add_module(self.lm_projection_name, self._output_projection(config))
            self.tie_weights()
        self.eval()

    def _token_embedding(self, config):
        return nn.Embedding(config["vocab"] + self.extra_input_tokens, config["hidden_size"])

    @staticmethod
    def _output_projection(config):
        return nn.Linear(config["hidden_size"], config["vocab"], bias=False)

    @property
    def text_backbone(self):
        return self if self.backbone_only else self.model

    @property
    def token_embedding(self):
        backbone = self.text_backbone
        if backbone is self:
            try:
                return self._modules[self.token_embedding_name]
            except KeyError:
                raise AttributeError(self.token_embedding_name) from None
        return getattr(backbone, self.token_embedding_name)

    def tie_weights(self):
        if not self.backbone_only and self.config.get("tie_word_embeddings", False):
            getattr(self, self.lm_projection_name).weight = self.token_embedding.weight

    @property
    def _runtime_weight(self):
        if self.accepts_input_ids:
            return self.token_embedding.weight
        return getattr(self.text_backbone, self.final_norm_name).weight

    @property
    def device(self):
        return self._runtime_weight.device

    @property
    def dtype(self):
        return self._runtime_weight.dtype

    def embed(self, input_ids):
        return self.token_embedding(input_ids)

    def prepare_embeddings(self, hidden):
        return hidden

    def add_position_embeddings(self, hidden, position_ids):
        return hidden

    def project_logits(self, hidden):
        return getattr(self, self.lm_projection_name)(hidden)

    def validate_position_ids(self, position_ids, batch, length):
        if position_ids.ndim != 2 or position_ids.size(-1) != length or position_ids.size(0) not in (1, batch):
            raise ValueError("position_ids must match the input sequence and batch")

    def rotary_embeddings(self, position_ids, dtype):
        return _rotary(position_ids, self.head_dim, self.rope, dtype)

    def rotary_embeddings_for_step(self, position_ids, dtype, cache):
        return self.rotary_embeddings(position_ids, dtype)

    def forward(
        self,
        input_ids=None,
        position_ids=None,
        attention_mask=None,
        cache=None,
        use_cache=False,
        *,
        inputs_embeds=None,
        **layer_inputs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids or inputs_embeds")
        if input_ids is not None:
            if input_ids.ndim != 2 or not input_ids.size(1):
                raise ValueError("input_ids must be a nonempty matrix of token IDs")
            x = self.embed(input_ids)
        else:
            if (
                inputs_embeds.ndim != 3
                or not inputs_embeds.size(1)
                or inputs_embeds.size(-1) != self.config["hidden_size"]
            ):
                raise ValueError("inputs_embeds must have shape [batch, sequence, hidden_size]")
            x = inputs_embeds
        x = self.prepare_embeddings(x)
        if use_cache and cache is None:
            cache = self.cache_class(self.layer_windows)
        offset = cache.get_seq_length() if cache is not None else 0
        length = x.shape[1]
        timeline = torch.arange(length, device=x.device) + offset
        if position_ids is None:
            if getattr(cache, "is_paged_dispatch_cache", False):
                offsets = torch.tensor([req.position for req in cache.requests], device=x.device)
                position_ids = torch.arange(length, device=x.device) + offsets[:, None]
            else:
                position_ids = timeline[None, :]
        self.validate_position_ids(position_ids, x.size(0), length)
        x = self.add_position_embeddings(x, position_ids)
        rotations = self.rotary_embeddings_for_step(position_ids, x.dtype, cache)
        masks = {}
        for i, window in enumerate(self.layer_windows):
            if window in masks:
                continue
            mask = attention_mask
            if isinstance(mask, dict):
                # Vision-prefill masks already encode both causality and any
                # bidirectional image segments for each layer type.
                kind = "full_attention"
                if window is not None:
                    kind = "chunked_attention" if self.chunked_attention else "sliding_attention"
                mask = mask.get(kind)
                if getattr(cache, "is_paged_dispatch_cache", False):
                    starts = cache.key_offsets_for_layer(i)
                    keys = max(req.position - start for req, start in zip(cache.requests, starts)) + length
                else:
                    past = min(offset, window - 1) if window is not None and isinstance(cache, _AppendCache) else offset
                    keys = past + length
                if (
                    not isinstance(mask, torch.Tensor)
                    or mask.ndim != 4
                    or mask.size(0) not in (1, x.size(0))
                    or mask.size(1) not in (1, self.config["attention_heads"])
                    or mask.shape[-2:] != (length, keys)
                ):
                    raise ValueError(f"Expected a complete 4-D {kind} mask for the supplied queries")
                if mask.dtype != torch.bool and not mask.is_floating_point():
                    raise ValueError("A complete attention mask must be boolean or additive floating-point")
            elif window is not None:
                mask = _window_mask(mask, cache, offset, length, window, x, i, chunked=self.chunked_attention)
            else:
                mask = self.full_attn_mask(mask, offset, timeline, x)
            masks[window] = mask
        x = self.run_layers(x, input_ids, rotations, masks, cache, **layer_inputs)
        return self.finalize_layers(x, cache)

    def finalize_layers(self, hidden, cache):
        return self.decoder_output(getattr(self.text_backbone, self.final_norm_name)(hidden), cache)

    def full_attn_mask(self, mask, offset, timeline, hidden):
        length = hidden.size(1)
        if mask is None or mask.ndim == 2:
            if mask is not None and mask.shape != (hidden.size(0), offset + length):
                raise ValueError("2-D attention_mask must cover the current and all cached tokens")
            if mask is not None or (offset and length > 1):
                causal = torch.arange(offset + length, device=hidden.device) <= timeline[:, None]
                return causal if mask is None else self.padding_attn_mask(causal, mask, hidden.dtype)
        elif mask.ndim != 4:
            raise ValueError("attention_mask must be a 2-D padding mask or a 4-D attention mask")
        return mask

    def padding_attn_mask(self, causal, padding, dtype):
        return causal & padding[:, None, None, :].bool()

    def decoder_output(self, hidden, cache):
        if self.backbone_only:
            return BackboneOutput(hidden, cache)
        return DecoderOutput(self.project_logits(hidden), cache)

    def run_layers(self, x, input_ids, rotations, masks, cache):
        for layer, window in zip(self.text_backbone.layers, self.layer_windows):
            x = layer(x, rotations, masks[window], cache)
        return x

    def continuous_dispatch(
        self, *, page_size=16, max_batch_size=8, max_prefix_pages=256, max_prefix_state_bytes=DEFAULT_PREFIX_STATE_BYTES,
        kv_cache: PagedKVConfig | None = None,
    ):
        return ContinuousDispatch(self, kv_cache=kv_cache, **self._dispatch_settings(
            page_size=page_size, max_batch_size=max_batch_size, max_prefix_pages=max_prefix_pages,
            max_prefix_state_bytes=max_prefix_state_bytes,
        ))

    def _dispatch_settings(
        self, *, page_size=16, max_batch_size=8, max_prefix_pages=256, max_prefix_state_bytes=DEFAULT_PREFIX_STATE_BYTES,
    ):
        if self.training or self.device.type not in {"cuda", "cpu"}:
            raise ValueError("Continuous dispatch requires an evaluation-mode CPU or CUDA model")
        return {
            "device": self.device,
            "dtype": self.dtype,
            "vocab_size": embedding_rows(self.config) + self.extra_input_tokens,
            "layer_count": len(self.layer_windows),
            "page_size": page_size,
            "max_batch_size": max_batch_size,
            "max_prefix_pages": max_prefix_pages,
            "max_prefix_state_bytes": max_prefix_state_bytes,
            "full_prefill": self.dispatch_full_prefill,
            "model_masks": self.dispatch_model_masks,
            "sliding_window": self.window,
            "layer_windows": self.layer_windows if self.mixed_windows else None,
        }

    def continuous_batcher(self, **kwargs):
        return ContinuousBatcher(self.continuous_dispatch(**kwargs))


def _dynamic_ntk_frequencies(positions, head_dim, theta, factor, original_length, length):
    stretch = factor * length.float().clamp_min(original_length) / original_length - (factor - 1)
    base = theta * stretch.pow(head_dim / (head_dim - 2))
    exponent = torch.arange(0, head_dim, 2, device=positions.device, dtype=torch.float32) / head_dim
    return base.pow(exponent).reciprocal()


class _UnpaddedCausalMask:
    def padding_attn_mask(self, causal, padding, dtype):
        queries, keys = causal.shape
        if (queries == keys or queries == 1) and padding.bool().all():
            # Select the same SDPA path for paged and direct unpadded decoding.
            return None
        return super().padding_attn_mask(causal, padding, dtype)


class _ScaledRotaryDecoder(_StandaloneDecoder):
    """Decoder with request-local linear, dynamic NTK, or LongRoPE scaling."""

    include_cache_length = False

    def __init__(self, config):
        super().__init__(config)
        # Dynamic NTK derives all prompt key rotations from the complete prefill length.
        self.dispatch_full_prefill = self.rope["type"] == "dynamic"
        if self.dispatch_full_prefill:
            self.max_positions = _positive_int(config.get("max_position_embeddings", 2048), "max_position_embeddings")
            if self.head_dim <= 2:
                raise ValueError("Dynamic NTK requires a head dimension greater than two")
        if self.rope["type"] == "longrope":
            self.dispatch_full_prefill = self.rope["longrope"].factors[0] != self.rope["longrope"].factors[1]

    def rotary_embeddings(self, position_ids, dtype):
        return self.rotary_embeddings_for_step(position_ids, dtype, None)

    def rotary_embeddings_for_step(self, position_ids, dtype, cache):
        if self.rope["type"] == "longrope":
            last = (position_ids.amax(dim=-1, keepdim=True) if getattr(cache, "is_paged_dispatch_cache", False)
                    else position_ids.max())
            return longrope_tables(position_ids, last, self.head_dim, self.rope["longrope"], dtype)
        if self.rope["type"] != "dynamic":
            return super().rotary_embeddings(position_ids, dtype)
        if getattr(cache, "is_paged_dispatch_cache", False):
            length = position_ids.amax(dim=-1, keepdim=True).unsqueeze(-1) + 1
        else:
            length = position_ids.max() + 1
        if self.include_cache_length:
            if getattr(cache, "is_paged_dispatch_cache", False):
                past = torch.tensor([req.position for req in cache.requests], device=position_ids.device)[:, None, None]
            else:
                past = cache.get_seq_length() if cache is not None else 0
            length = torch.maximum(length, torch.as_tensor(past + position_ids.size(-1), device=length.device))
        inv_freq = _dynamic_ntk_frequencies(
            position_ids, self.head_dim, self.rope["theta"], self.rope["factor"], self.max_positions, length,
        )
        cos, sin = rotary_cos_sin(position_ids, inv_freq, dtype)
        return cos.unsqueeze(1), sin.unsqueeze(1)


class _LlamaLayer(_Layer):
    attn_class = _CanonicalAttn


class _LlamaBackbone(_ScaledRotaryDecoder):
    family = "llama"


class StandaloneLlama(_LlamaBackbone):
    """Llama causal decoder with canonical attention projection modules."""

    layer_class = _LlamaLayer
    checkpoint_attn_aliases = SPLIT_PROJECTION_ALIASES

    def __init__(self, config):
        super().__init__(config)
        describe_text_model(self)


class StandaloneMistral(_StandaloneDecoder):
    """Mistral causal decoder with sliding-window or full attention."""

    family = "mistral"


class StandaloneQwen2(_StandaloneDecoder):
    """Dense Qwen2 and Qwen2.5 decoder with per-layer full or sliding attention."""

    family = "qwen2"


class StandaloneQwen3(_StandaloneDecoder):
    """Dense Qwen3 causal decoder with per-head query and key normalization."""

    family = "qwen3"


class StandaloneMarin(StandaloneQwen3):
    """Accept the Marin registry alias using the publisher's Qwen3 layout."""

    def __init__(self, config):
        super().__init__({**config, "model_type": "qwen3"})
        self.config["model_type"] = "marin"


class StandaloneMiMo(StandaloneQwen2):
    """MiMo text decoding with the original Qwen2 projection layout."""

    family = "mimo"

    def __init__(self, config):
        count = config.get("nextn_predict_layers", 0)
        if type(count) is not int or count < 0:
            raise ValueError("num_nextn_predict_layers must be a nonnegative integer")
        if config.get("use_mrope"):
            raise ValueError("Standalone MiMo requires one-dimensional rotary positions")
        super().__init__(config)
        self.auxiliary_tensor_prefixes = tuple(f"model.mtp_layers.{index}." for index in range(count))


_DECODERS = {
    "zaya": (".zaya", "StandaloneZaya"),
    "kolibri1": (".kolibri", "StandaloneKolibri1"),
    "kolibri1_1": (".kolibri", "StandaloneKolibri1_1"),
    "flint": (".flint", "StandaloneFlint"),
    "lara_mini": (".lara_mini", "StandaloneLaraMini"),
    "k2_horizon": (".k2_horizon", "StandaloneK2Horizon"),
    "longcat_flash": (".longcat_flash", "StandaloneLongcatFlash"),
    "locateanything": (".locateanything", "StandaloneLocateAnything"),
    "longllama": (".longllama", "StandaloneLongLlama"),
    "aria": (".aria", "StandaloneAria"),
    "aria_text": (".aria", "StandaloneAriaText"),
    "bailing_moe": (".bailing", "StandaloneBailingMoe"),
    "bailing_hybrid": (".bailing_hybrid", "bailing_hybrid_decoder_class"),
    "gpt_oss": (".gpt_oss", "StandaloneGptOss"),
    "spark2_5": (".spark", "StandaloneSpark"),
    "ergo": (".ergo", "StandaloneErgo"),
    "exaone_moe": (".exaone", "StandaloneExaoneMoe"),
    "hunyuan_v1_dense": (".hunyuan", "StandaloneHunyuan"),
    "hunyuan_v1_moe": (".hunyuan", "StandaloneHunyuanMoe"),
    "ernie4_5": (".ernie45", "StandaloneErnie45"),
    "ernie4_5_moe": (".ernie45", "StandaloneErnie45Moe"),
    "ernie4_5_moe_vl": (".ernie45_vl", "StandaloneErnie45VL"),
    "ernie4_5_vl_moe": (".ernie45_vl", "StandaloneErnie45VL"),
    "llava_qwen2": (".fastvlm.model", "StandaloneLlavaQwen2"),
    "fuyu": (".fuyu", "StandaloneFuyu"),
    "afmoe": (".afmoe", "StandaloneAfmoe"),
    "apertus": (".apertus", "StandaloneApertus"),
    "agnes": (".agnes", "StandaloneAgnes"),
    "apertus1p5": (".apertus_media", "StandaloneApertus1p5"),
    "apertus1p5_text": (".apertus", "StandaloneApertus1p5Text"),
    "jais2": (".decoder_variants", "StandaloneJais2"),
    "bitnet": (".bitnet", "StandaloneBitNet"),
    "nanochat": (".decoder_variants", "StandaloneNanoChat"),
    "nanbeige": (".nanbeige", "StandaloneNanbeige"),
    "arcee": (".decoder_variants", "StandaloneArcee"),
    "whisper": (".whisper", "whisper_decoder_class"),
    "bart": (".bart", "StandaloneBart"),
    "musicgen_decoder": (".musicgen", "StandaloneMusicgen"),
    "musicgen_melody_decoder": (".musicgen", "StandaloneMusicgen"),
    "mvp": (".bart", "StandaloneMvp"),
    "trocr": (".bart", "StandaloneTrOCR"),
    "bigbird_pegasus": (".bart", "StandaloneBigBirdPegasus"),
    "prophetnet": (".prophetnet", "StandaloneProphetNet"),
    "blenderbot": (".bart", "StandaloneBlenderbot"),
    "blenderbot-small": (".bart", "StandaloneBlenderbotSmall"),
    "marian": (".bart", "StandaloneMarian"),
    "plbart": (".bart", "StandalonePLBart"),
    "mbart": (".bart", "StandaloneMBart"),
    "pegasus": (".bart", "StandalonePegasus"),
    "bert": (".bert", "StandaloneBert"),
    "big_bird": (".bert", "StandaloneBert"),
    "megatron-bert": (".bert", "StandaloneBert"),
    "rembert": (".bert", "StandaloneBert"),
    "roberta-prelayernorm": (".bert", "StandaloneBert"),
    "electra": (".bert", "StandaloneBert"),
    "roformer": (".bert", "StandaloneBert"),
    "roc_bert": (".bert", "StandaloneBert"),
    "xmod": (".bert", "StandaloneBert"),
    "git": (".git", "StandaloneGit"),
    "camembert": (".bert", "StandaloneBert"),
    "data2vec-text": (".bert", "StandaloneBert"),
    "roberta": (".bert", "StandaloneBert"),
    "xlm-roberta": (".bert", "StandaloneBert"),
    "xlm-roberta-xl": (".bert", "StandaloneBert"),
    "xlnet": (".xlnet", "StandaloneXLNet"),
    "xlm": (".xlm", "StandaloneXlm"),
    "bert-generation": (".bert", "StandaloneBert"),
    "biogpt": (".xglm", "StandaloneBioGPT"),
    "xglm": (".xglm","StandaloneXGLM"),
    "xverse": (".xverse", "StandaloneXverse"),
    "xing4_0": (".xing4_0", "StandaloneXing4"),
    "baichuan": (".baichuan", "StandaloneBaichuan"),
    "beam": (".beam", "StandaloneBeam"),
    "blt": (".blt", "StandaloneBlt"),
    "bloom": (".bloom", "StandaloneBloom"),
    "brumby": (".brumby", "StandaloneBrumby"),
    "hrm_text": (".hrm_text", "StandaloneHrmText"),
    "inkling2": (".inkling2_media", "StandaloneInkling2"),
    "inkling2_loop": (".inkling2_media", "StandaloneInkling2Loop"),
    "inkling2_text": (".inkling2_text", "StandaloneInkling2Text"),
    "inkling2_loop_text": (".inkling2_text", "StandaloneInkling2LoopText"),
    "molmo3": (".molmo3", "StandaloneMolmo3"),
    "diffllama": (".diffllama", "StandaloneDiffLlama"),
    "doge": (".doge", "StandaloneDoge"),
    "dots1": (".dots1", "StandaloneDots1"),
    "dots3_note": (".dots3_note", "StandaloneDots3Note"),
    "dots3_note_text": (".dots3_note", "StandaloneDots3NoteText"),
    "deepseek_v2": (".deepseek", "StandaloneDeepseekV2"),
    "deepseek_vl_v2": (".deepseek_vl2", "StandaloneDeepseekVLV2"),
    "axk1": (".axk1", "StandaloneAXK1"),
    "axk2": (".axk2", "StandaloneAXK2"),
    "deepseek_v3": (".deepseek", "StandaloneDeepseekV3"),
    "deepseek_v32": (".deepseek_v32", "StandaloneDeepseekV32"),
    "deepseek_v4": (".deepseek_v4", "StandaloneDeepseekV4"),
    "sarvam_moe": (".glm4_moe", "StandaloneSarvamMoE"),
    "param2moe": (".glm4_moe", "StandaloneParam2Moe"),
    "sensenova_loop": (".sensenova_loop", "StandaloneSenseNovaLoop"),
    "solar_open": (".glm4_moe", "StandaloneSolarOpen"),
    "sarvam_mla": (".deepseek", "StandaloneSarvamMLA"),
    "kimi_k2": (".deepseek", "StandaloneKimiK2"),
    "kimi_k25": (".kimi_k25", "StandaloneKimiK25"),
    "kimi_linear": (".kimi_linear", "StandaloneKimiLinear"),
    "kimi_k3": (".kimi_k3", "StandaloneKimiK3"),
    "raon1_mini": (".raon1_mini", "StandaloneRaon1Mini"),
    "laguna": (".laguna", "StandaloneLaguna"),
    "codegen": (".classic_gpt", "StandaloneCodeGen"),
    "ctrl": (".classic_gpt", "StandaloneCTRL"),
    "cpmant": (".cpmant", "StandaloneCpmAnt"),
    "cohere": (".cohere", "StandaloneCohere"),
    "chatglm": (".chatglm", "StandaloneChatGLM"),
    "hy_v3": (".hy_v3", "StandaloneHYV3"),
    "hy_v4": (".hy_v4", "StandaloneHYV4"),
    "hy_v4_vl": (".hy_v4_vl", "StandaloneHYV4VL"),
    "openvla": (".openvla", "StandaloneOpenVLA"),
    "mage_vl": (".mage_vl", "StandaloneMageVL"),
    "cwm": (".llama_variants", "StandaloneCwm"),
    "dory": (".dory", "StandaloneDory"),
    "ouro": (".ouro", "StandaloneOuro"),
    "iquest_q1": (".iquest_q1", "StandaloneIQuestQ1"),
    "iquestloopcoder": (".iquestloopcoder", "StandaloneIQuestLoopCoder"),
    "cohere2": (".cohere2", "StandaloneCohere2"),
    "cohere2_moe": (".cohere2_moe", "StandaloneCohere2Moe"),
    "cohere_compass": (".cohere_compass_vl", "StandaloneCohereCompass"),
    "cohere_compass_text": (".cohere_compass", "StandaloneCohereCompassText"),
    "dbrx": (".dbrx", "StandaloneDbrx"),
    "deepseek_vl": (".deepseek_vl", "StandaloneDeepseekVL"),
    "ernie": (".bert", "StandaloneBert"),
    "exaone": (".exaone", "StandaloneExaone"),
    "exaone4": (".exaone", "StandaloneExaone4"),
    "exaone4_5": (".exaone_vision", "StandaloneExaone45"),
    "exaone4_5_text": (".exaone", "StandaloneExaone4"),
    "gemma": (".gemma", "StandaloneGemma"),
    "gemma2": (".gemma", "StandaloneGemma2"),
    "gemma3": (".gemma3_vision", "StandaloneGemma3"),
    "gemma3_text": (".gemma", "StandaloneGemma3Text"),
    "gemma3n": (".gemma3n_composite", "StandaloneGemma3n"),
    "gemma3n_text": (".gemma3n", "StandaloneGemma3nText"),
    "gemma4_text": (".gemma4", "StandaloneGemma4Text"),
    "gemma4": (".gemma4_composite", "StandaloneGemma4"),
    "gemma4_unified": (".gemma4_unified", "StandaloneGemma4Unified"),
    "gemma4_unified_text": (".gemma4", "StandaloneGemma4UnifiedText"),
    "gpt-sw3": (".gpt2", "StandaloneGPT2"),
    "gpt_bigcode": (".classic_gpt", "StandaloneGPTBigCode"),
    "gpt_neo": (".classic_gpt", "StandaloneGPTNeo"),
    "gpt_pangu": (".classic_gpt", "StandalonePangu"),
    "gpt2": (".gpt2", "StandaloneGPT2"),
    "decision_transformer": (".decision_transformer", "StandaloneDecisionTransformer"),
    "gptj": (".gptj", "StandaloneGPTJ"),
    "falcon": (".falcon", "StandaloneFalcon"),
    "refinedWeb": (".falcon", "StandaloneFalcon"),
    "refinedWebModel": (".falcon", "StandaloneFalcon"),
    "nemotron_h": (".nemotron_h", "StandaloneNemotronH"),
    "nemotron_h_puzzle": (".nemotron_h", "StandaloneNemotronHPuzzle"),
    "nemotronh_nano_omni_reasoning_v3": (".nemotron_omni", "StandaloneNemotronOmni"),
    "jamba": (".jamba", "StandaloneJamba"),
    "jetmoe": (".jetmoe", "StandaloneJetMoe"),
    "zamba": (".zamba", "StandaloneZamba"),
    "zamba2": (".zamba2", "StandaloneZamba2"),
    "bamba": (".bamba", "StandaloneBamba"),
    "falcon_h1": (".falcon_h1", "StandaloneFalconH1"),
    "falcon_mamba": (".mamba", "StandaloneFalconMamba"),
    "gpt_neox": (".gpt_neox", "StandaloneGPTNeoX"),
    "gpt_neox_japanese": (".gpt_neox", "StandaloneGPTNeoXJapanese"),
    "granite": (".granite", "StandaloneGranite"),
    "granite_docling": (".granite_docling", "StandaloneGraniteDocling"),
    "granite_swa": (".granite", "StandaloneGraniteSWA"),
    "granitemoehybrid": (".granitemoehybrid", "StandaloneGraniteMoeHybrid"),
    "granitemoe": (".granitemoe", "StandaloneGraniteMoe"),
    "granitemoe_swa": (".granitemoe", "StandaloneGraniteMoeSWA"),
    "granitemoeshared": (".granitemoe", "StandaloneGraniteMoeShared"),
    "helium": (".native_dense", "StandaloneHelium"),
    "glm": (".glm", "StandaloneGlm"),
    "glm4_moe_lite": (".glm_mla", "StandaloneGlm4MoeLite"),
    "glm4_moe": (".glm4_moe", "StandaloneGlm4Moe"),
    "glm_moe_dsa": (".glm_moe_dsa", "StandaloneGlmMoeDsa"),
    "glm5_next": (".glm5_next", "StandaloneGlm5Next"),
    "glm4": (".glm", "StandaloneGlm4"),
    "glm4v": (".glm_vision", "StandaloneGlm4V"),
    "got_ocr2": (".got_ocr2", "StandaloneGotOcr2"),
    "hunyuan_vl": (".hunyuan_vl", "StandaloneHunyuanVL"),
    "deepseek_ocr2": (".deepseek_ocr2", "StandaloneDeepseekOcr2"),
    "unlimited_ocr": (".unlimited_ocr", "StandaloneUnlimitedOcr"),
    "unlimited-ocr": (".unlimited_ocr", "StandaloneUnlimitedOcr"),
    "glm4v_moe": (".glm_vision", "StandaloneGlm4VMoe"),
    "glm4v_moe_text": (".glm_vision", "StandaloneGlm4VMoeText"),
    "glm_ocr": (".glm_vision", "StandaloneGlmOcr"),
    "hyperclovax": (".decoder_variants", "StandaloneHyperCLOVAX"),
    "hymba": (".hymba", "StandaloneHymba"),
    "internlm3": (".llama_variants", "StandaloneInternLM3"),
    "internlm": (".internlm2", "StandaloneInternLM"),
    "internlm2": (".internlm2", "StandaloneInternLM2"),
    "deci": (".decilm", "deci_decoder"),
    "nemotron-nas": (".decilm_nas", "StandaloneNemotronNAS"),
    "Emu3": (".llama_variants", "StandaloneEmu3"),
    "emu3_text_model": (".llama_variants", "StandaloneEmu3"),
    "instella": (".instella", "StandaloneInstella"),
    "iquestcoder": (".llama_variants", "StandaloneIQuestCoder"),
    "klear": (".klear", "StandaloneKlear"),
    "lfm2_vl": (".lfm2_vl", "StandaloneLfm2Vl"),
    "lfm2": (".lfm2", "StandaloneLfm2"),
    "lfm2_moe": (".lfm2_moe", "StandaloneLfm2Moe"),
    "lfm3": (".lfm3", "StandaloneLfm3"),
    "lfm3_omni": (".lfm3_omni", "StandaloneLfm3Omni"),
    "lfm3_vl": (".lfm3_vl", "StandaloneLfm3Vl"),
    "muse_glimmer": (".muse_glimmer", "StandaloneMuseGlimmer"),
    "llama": StandaloneLlama,
    "llama4": (".llama4", "StandaloneLlama4"),
    "llama4_text": (".llama4", "StandaloneLlama4Text"),
    "llava": (".llava", "StandaloneLlava"),
    "llava_onevision1_5": (".llava_onevision15", "StandaloneLlavaOnevision15"),
    "mamba": (".mamba", "StandaloneMamba"),
    "mamba2": (".mamba2", "StandaloneMamba2"),
    "mimo": StandaloneMiMo,
    "mimo_v2_flash": (".mimo_v2_flash", "StandaloneMiMoV2Flash"),
    "mimo_v2": (".mimo_v2", "resolve_mimo_v2"),
    "minicpm": (".minicpm", "StandaloneMiniCPM"),
    "minicpm3": (".minicpm", "StandaloneMiniCPM3"),
    "minicpmv": (".minicpmv", "StandaloneMiniCPMV"),
    "minicpmo": (".minicpmo", "StandaloneMiniCPMO"),
    "minicpmv4_6": (".minicpmv46", "StandaloneMiniCPMV46"),
    "minicpm5_moe": (".minicpm5_moe", "StandaloneMiniCPM5MoE"),
    "mobilellm": (".mobilellm", "StandaloneMobileLLM"),
    "ministral": (".ministral3", "StandaloneMinistral"),
    "ministral3": (".ministral3", "StandaloneMinistral3"),
    "mistral": StandaloneMistral,
    "mistral3": (".mistral3", "StandaloneMistral3"),
    "mpt": (".mpt", "StandaloneMpt"),
    "moss": (".classic_gpt", "StandaloneMoss"),
    "mixtral": (".mixtral", "StandaloneMixtral"),
    "minimax": (".minimax01", "StandaloneMiniMax01"),
    "minimax_m2": (".minimax_m2", "StandaloneMiniMaxM2"),
    "minimax_m3_vl": (".minimax_m3_vl", "StandaloneMiniMaxM3VL"),
    "minimax_m3_vl_text": (".minimax_m3", "StandaloneMiniMaxM3Text"),
    "mllama": (".mllama", "StandaloneMllama"),
    "mllama_text_model": (".mllama", "StandaloneMllamaText"),
    "modernbert-decoder": (".modernbert_decoder", "StandaloneModernBertDecoder"),
    "nemotron": (".decoder_variants", "StandaloneNemotron"),
    "nemotron_labs_diffusion": (".nemotron_labs_diffusion", "StandaloneNemotronLabsDiffusion"),
    "nemotron_labs_diffusion_vlm": (".nemotron_labs_diffusion_vlm", "StandaloneNemotronLabsDiffusionVLM"),
    "olmo": (".olmo", "StandaloneOlmo"),
    "olmo2": (".olmo2", "StandaloneOlmo2"),
    "olmo3": (".olmo", "StandaloneOlmo3"),
    "olmo_hybrid": (".olmo_hybrid", "StandaloneOlmoHybrid"),
    "olmoe": (".olmoe", "StandaloneOlmoe"),
    "flex_olmo": (".olmo2", "StandaloneFlexOlmo"),
    "openai-gpt": (".classic_gpt", "StandaloneOpenAIGPT"),
    "opt": (".opt", "StandaloneOPT"),
    "ovis": (".ovis_legacy", "StandaloneLegacyOvis"),
    "ovis2": (".ovis_legacy", "StandaloneLegacyOvis"),
    "ovis2_5": (".ovis_navit", "StandaloneOvisNaViT"),
    "ovis2_6_moe": (".ovis_navit", "StandaloneOvisNaViT"),
    "ovis2_6_next": (".ovis_navit", "StandaloneOvisNaViT"),
    "persimmon": (".phi", "StandalonePersimmon"),
    "phi": (".phi", "StandalonePhi"),
    "phi3": (".phi3", "StandalonePhi3"),
    "phi4_multimodal": (".phi4_media", "StandalonePhi4Media"),
    "phi4mm": (".phi4_media", "StandalonePhi4Media"),
    "phimoe": (".phimoe", "StandalonePhimoe"),
    "grinmoe": (".phimoe", "StandaloneGrinMoe"),
    "qwen": (".qwen", "StandaloneQwen"),
    "qwen2": StandaloneQwen2,
    "qwen2_5_omni": (".qwen2_5_omni", "StandaloneQwen25Omni"),
    "qwen3_omni_moe": (".qwen3_omni", "StandaloneQwen3OmniMoe"),
    "qwen2_5_vl": (".qwen2_vl", "StandaloneQwen25VL"),
    "qwen2_audio": (".qwen2_audio", "StandaloneQwen2Audio"),
    "voxtral": (".voxtral", "StandaloneVoxtral"),
    "glmasr": (".glmasr", "StandaloneGlmAsr"),
    "omniasr": (".omniasr", "StandaloneOmniAsr"),
    "moss_transcribe_diarize": (".moss_transcribe_diarize", "StandaloneMossTranscribeDiarize"),
    "internvl": (".internvl", "StandaloneInternVL"),
    "interns1": (".internvl", "StandaloneInternS1"),
    "intern_s2_preview": (".qwen3_vl", "StandaloneInternS2Preview"),
    "inkling_mm_model": (".inkling_media", "StandaloneInklingMedia"),
    "inkling_text": (".inkling", "StandaloneInklingText"),
    "internvl_chat": (".internvl_chat", "StandaloneInternVLChat"),
    "qwen2_moe": (".qwen2_moe", "StandaloneQwen2Moe"),
    "qwen2_vl_text": (".qwen2_vl", "StandaloneQwenVLText"),
    "qwen2_5_vl_text": (".qwen2_vl", "StandaloneQwenVLText"),
    "qwen2_vl": (".qwen2_vl", "StandaloneQwen2VL"),
    "qwen3_5": (".qwen3_vl", "StandaloneQwen35VL"),
    "qwen3_5_moe": (".qwen3_vl", "StandaloneQwen35VLMoe"),
    "qwen_drive": (".qwen3_vl", "StandaloneQwenDrive"),
    "qwen3_vl_moe": (".qwen3_vl", "StandaloneQwen3VLMoe"),
    "zdtaichu5_0": (".taichu", "StandaloneTaichu"),
    "qwen3_vl": (".qwen3_vl", "StandaloneQwen3VL"),
    "qwen3": StandaloneQwen3,
    "marin": StandaloneMarin,
    "qwen3_moe": (".qwen3_moe", "StandaloneQwen3Moe"),
    "mellum": (".qwen3_moe", "StandaloneMellum"),
    "jev": (".jev", "StandaloneJev"),
    "qwen3_next": (".qwen_hybrid", "StandaloneQwenHybrid"),
    "qwen3_5_text": (".qwen_hybrid", "StandaloneQwenHybrid"),
    "qwen4": (".qwen3_vl", "qwen4_decoder_class"),
    "qwen4_dense": (".qwen3_vl", "qwen4_decoder_class"),
    "qwen4_exp": (".qwen3_vl", "qwen4_decoder_class"),
    "qwen4_moe": (".qwen3_vl", "qwen4_decoder_class"),
    "qwen4dense": (".qwen3_vl", "qwen4_decoder_class"),
    "qwen4moe": (".qwen3_vl", "qwen4_decoder_class"),
    "qwen4_moe_text": (".qwen4", "StandaloneQwen4"),
    "qwen4_exp_text": (".qwen4", "StandaloneQwen4"),
    "qwen4_text": (".qwen4", "StandaloneQwen4"),
    "qwen4_dense_text": (".qwen4", "StandaloneQwen4"),
    "qwen3_5_moe_text": (".qwen_hybrid", "StandaloneQwenHybrid"),
    "recurrent_gemma": (".recurrent_gemma", "StandaloneRecurrentGemma"),
    "reformer": (".reformer", "StandaloneReformer"),
    "ricursive": (".ricursive", "StandaloneRicursive"),
    "rwkv": (".rwkv", "StandaloneRWKV"),
    "seed_oss": (".native_dense", "StandaloneSeedOss"),
    "smollm3": (".smollm3", "StandaloneSmolLM3"),
    "smolvlm": (".smolvlm", "StandaloneSmolVLM"),
    "solar_open2": (".solar_open2", "StandaloneSolarOpen2"),
    "stablelm": (".native_dense", "StandaloneStableLm"),
    "stablelm_epoch": (".native_dense", "StandaloneStableLmEpoch"),
    "starcoder2": (".starcoder2", "StandaloneStarcoder2"),
    "telechat": (".telechat", "StandaloneTelechat"),
    "vaultgemma": (".decoder_variants", "StandaloneVaultGemma"),
    "xlstm": (".xlstm", "StandaloneXLSTM"),
    "youtu": (".deepseek", "StandaloneYoutu"),
    "yi": (".yi", "StandaloneYi"),
    "deepseek_v41": (".deepseek_v41.model", "StandaloneDeepseekV41"),
    "diffusion_gemma": (".diffusion_gemma", "StandaloneDiffusionGemma"),
    "dream": (".dream", "StandaloneDream"),
    "llada2_moe": (".llada", "StandaloneLlada2"),
    "moshi": (".moshi", "StandaloneMoshi"),
}


_RW_MODEL_TYPES = {"refinedweb": "refinedWeb", "refinedwebmodel": "refinedWebModel"}


def supported_model_types():
    """Return registered checkpoint model types without importing their implementations."""
    return tuple(_DECODERS)


def decoder_class(config, *, required_family=None):
    """Resolve a trusted local implementation for the checkpoint model type."""
    family = config.get("model_type") if isinstance(config, dict) else None
    if isinstance(family, str):
        family = _RW_MODEL_TYPES.get(family.casefold(), family)
    if isinstance(required_family, str):
        required_family = _RW_MODEL_TYPES.get(required_family.casefold(), required_family)
    if family in ("Dream", "Yi"):
        family = family.lower()
    if required_family is not None and family != required_family:
        raise ValueError(f"Expected model_type={required_family!r}, found {family!r}")
    entry = _DECODERS.get(family) if isinstance(family, str) else None
    if entry is None:
        raise ValueError(f"Unsupported standalone decoder model_type={family!r}")
    if isinstance(entry, tuple):
        module, name = entry
        entry = getattr(import_module(module, package=__package__), name)
    # Some checkpoint families publish multiple generation heads under one model type.
    return entry if isinstance(entry, type) else entry(config)
