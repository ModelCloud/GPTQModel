# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Mamba and FalconMamba selective state-space language models."""

import torch
from torch import nn
from torch.nn import functional as F

from .dimensions import StandaloneConfigBoundary
from .dispatch import DEFAULT_PREFIX_STATE_BYTES, ContinuousBatcher, ContinuousDispatch
from .llama import _positive_float, _positive_int, _RMSNorm, packed_group_size, packed_linear
from .nn import rms_norm
from .norm import pre_norm_residual, scan_precision
from .outputs import DecoderOutput


class _StateCache:
    def __init__(self):
        self.convolution = {}
        self.recurrent = {}
        self.length = 0

    def get_seq_length(self):
        return self.length

    def get_conv_state(self, index):
        return self.convolution.get(index)

    def update_conv_state(self, signal, index, *, conv_kernel_size):
        previous = self.convolution.get(index)
        joined = signal if previous is None else torch.cat((previous, signal), dim=-1)
        self.convolution[index] = F.pad(
            joined[..., -conv_kernel_size:], (max(0, conv_kernel_size - joined.size(-1)), 0)
        )
        return joined

    def get_recurrent_state(self, index):
        return self.recurrent.get(index)

    def update_recurrent_state(self, state, index):
        self.recurrent[index] = state


def causal_depthwise(conv, signal, cache, index):
    return causal_convolution(conv, conv.kernel_size[0], signal, cache, index)


def causal_convolution(convolve, kernel_size, signal, cache, index):
    joined = signal if cache is None else cache.update_conv_state(signal, index, conv_kernel_size=kernel_size)
    return convolve(joined)[..., joined.size(-1) - signal.size(-1) : joined.size(-1)]


def _convolve(conv, signal, mask, cache, index):
    filtered = causal_depthwise(conv, signal.transpose(1, 2), cache, index)
    signal = F.silu(filtered).transpose(1, 2)
    if mask is not None:
        signal = signal * mask
    return signal


def selective_scan(signal, dt, b, c, a_log, direct, previous):
    """Scan per-channel states with optional head dimensions between time and channels."""
    spectrum = -a_log.float().exp()
    state = previous if previous is not None else dt.new_zeros(dt.size(0), *spectrum.shape)
    outputs = []
    for i in range(signal.size(1)):
        delta = dt[:, i, ..., None]
        drive = delta * b[:, i].unsqueeze(-2).float() * signal[:, i, ..., None].float()
        state = (delta * spectrum).exp() * state + drive
        outputs.append((state @ c[:, i, ..., None].float()).squeeze(-1))
    return torch.stack(outputs, dim=1) + direct.float() * signal, state


class _Mixer(nn.Module):
    def __init__(self, config, index, group):
        super().__init__()
        self.index = index
        size = config["hidden_size"]
        width = config["intermediate_size"]
        self.kernel = config["conv_kernel"]
        self.rank = config["time_step_rank"]
        self.states = config["state_size"]
        self.rms_eps = config["mixer_rms_eps"] if config["model_type"] == "falcon_mamba" else None
        self.in_proj = packed_linear(config, size, 2 * width, group, config["use_bias"])
        self.conv1d = nn.Conv1d(
            width, width, self.kernel, groups=width, padding=self.kernel - 1, bias=config["use_conv_bias"]
        )
        self.x_proj = packed_linear(config, width, self.rank + 2 * self.states, group, False)
        self.dt_proj = nn.Linear(self.rank, width)
        self.out_proj = packed_linear(config, width, size, group, config["use_bias"])
        self.A_log = nn.Parameter(torch.empty(width, self.states))
        self.D = nn.Parameter(torch.empty(width))

    def discretize(self, step, b, c):
        if self.rms_eps is not None:
            step, b, c = (rms_norm(value, self.rms_eps) for value in (step, b, c))
        dt = F.softplus(F.linear(step, self.dt_proj.weight).float() + self.dt_proj.bias.float())
        return dt, b, c

    def forward(self, hidden, mask, cache):
        if mask is not None:
            hidden = hidden * mask
        signal, gate = self.in_proj(hidden).chunk(2, dim=-1)
        signal = _convolve(self.conv1d, signal, mask, cache, self.index)
        step, b, c = self.x_proj(signal.contiguous()).split((self.rank, self.states, self.states), dim=-1)
        dt, b, c = self.discretize(step, b, c)
        previous = cache.get_recurrent_state(self.index) if cache is not None else None
        with scan_precision(signal):
            scanned, state = selective_scan(signal, dt, b, c, self.A_log, self.D, previous)
        if cache is not None:
            cache.update_recurrent_state(state, self.index)
        return self.out_proj((scanned * F.silu(gate)).to(hidden.dtype))


class _Block(nn.Module):
    def __init__(self, config, index, group, mixer):
        super().__init__()
        self.norm = _RMSNorm(config["hidden_size"], config["layer_norm_epsilon"])
        self.mixer = mixer(config, index, group)
        self.residual_in_fp32 = config["residual_in_fp32"]

    def forward(self, hidden, mask, cache):
        signal, residual = pre_norm_residual(hidden, self.norm, self.residual_in_fp32)
        return residual + self.mixer(signal, mask, cache)


class StandaloneMamba(nn.Module, metaclass=StandaloneConfigBoundary):
    mixer = _Mixer
    defaults = {}
    family = "mamba"
    architecture = "MambaForCausalLM"
    tied_embedding_key = "backbone.embeddings.weight"
    keep_in_fp32 = ("A_log",)

    def __init__(self, config):
        super().__init__()
        if config.get("model_type") != self.family or (
            config.get("architectures") and config["architectures"] != [self.architecture]
        ):
            raise ValueError(f"Expected a {self.architecture} checkpoint")
        cfg = {
            "vocab": 50280,
            "hidden_size": 768,
            "state_size": 16,
            "layers_hidden": 32,
            "layer_norm_epsilon": 1e-5,
            "expand": 2,
            "conv_kernel": 4,
            "use_bias": False,
            "use_conv_bias": True,
            "residual_in_fp32": True,
            "time_step_rank": "auto",
            "tie_word_embeddings": True,
            "mixer_rms_eps": 1e-6,
            **self.defaults,
            **config,
        }
        if cfg.get("hidden_act", "silu") not in ("silu", "swish") or cfg.get("is_encoder_decoder"):
            raise ValueError(f"Unsupported {self.architecture} decoder configuration")
        for name in ("hidden_size", "state_size", "vocab", "layers_hidden", "conv_kernel", "expand"):
            _positive_int(cfg[name], name)
        for name in ("tie_word_embeddings", "use_conv_bias", "use_bias", "residual_in_fp32"):
            if type(cfg[name]) is not bool:
                raise ValueError(f"{name} must be boolean")
        _positive_float(cfg["layer_norm_epsilon"], "layer_norm_epsilon")
        _positive_float(cfg["mixer_rms_eps"], "mixer_rms_eps")
        width = cfg["hidden_size"]
        cfg["intermediate_size"] = width * cfg["expand"]
        if cfg["time_step_rank"] == "auto":
            cfg["time_step_rank"] = (width + 15) // 16
        _positive_int(cfg["time_step_rank"], "time_step_rank")
        group = packed_group_size(cfg)
        self.config = cfg
        self.backbone = nn.Module()
        self.backbone.embeddings = nn.Embedding(cfg["vocab"], width)
        self.backbone.layers = nn.ModuleList(_Block(cfg, i, group, self.mixer) for i in range(cfg["layers_hidden"]))
        self.backbone.final_layernorm = _RMSNorm(width, cfg["layer_norm_epsilon"])
        self.lm_head = nn.Linear(width, cfg["vocab"], bias=False)
        if cfg["tie_word_embeddings"]:
            self.lm_head.weight = self.backbone.embeddings.weight
        self.eval()

    def forward(
        self,
        input_ids=None,
        position_ids=None,
        attention_mask=None,
        cache=None,
        use_cache=False,
        *,
        inputs_embeds=None,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        hidden = self.backbone.embeddings(input_ids) if inputs_embeds is None else inputs_embeds
        if hidden.ndim != 3 or hidden.size(1) == 0:
            raise ValueError("Expected a nonempty batched token sequence")
        mask = None
        if attention_mask is not None:
            if (
                attention_mask.ndim != 2
                or attention_mask.size(0) != hidden.size(0)
                or attention_mask.size(1) < hidden.size(1)
            ):
                raise ValueError("Expected a two-dimensional Mamba padding mask")
            if attention_mask.size(0) > 1 and attention_mask.size(1) > 1:
                mask = attention_mask[:, -hidden.size(1) :, None].to(hidden.dtype)
        if use_cache and cache is None:
            cache = _StateCache()
        for layer in self.backbone.layers:
            hidden = layer(hidden, mask, cache)
        if isinstance(cache, _StateCache):
            cache.length += hidden.size(1)
        hidden = self.backbone.final_layernorm(hidden.to(self.backbone.final_layernorm.weight.dtype))
        return DecoderOutput(self.lm_head(hidden).float(), cache)

    def continuous_dispatch(
        self, *, page_size=16, max_batch_size=8, max_prefix_pages=256, max_prefix_state_bytes=DEFAULT_PREFIX_STATE_BYTES,
    ):
        weight = self.backbone.embeddings.weight
        return ContinuousDispatch(
            self,
            device=weight.device,
            dtype=weight.dtype,
            vocab_size=self.config["vocab"],
            layer_count=len(self.backbone.layers),
            model_masks=True,
            page_size=page_size,
            max_batch_size=max_batch_size,
            max_prefix_pages=max_prefix_pages,
            max_prefix_state_bytes=max_prefix_state_bytes,
        )

    def continuous_batcher(self, **kwargs):
        return ContinuousBatcher(self.continuous_dispatch(**kwargs))


class StandaloneFalconMamba(StandaloneMamba):
    family = "falcon_mamba"
    architecture = "FalconMambaForCausalLM"
