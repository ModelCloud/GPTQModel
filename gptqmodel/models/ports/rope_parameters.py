# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned RoPE scaling parameters and frequency initializers.

Modeling code must not import ``transformers.modeling_rope_utils``. The
formulas here are the published RoPE scaling definitions (linear, dynamic
NTK, YaRN, LongRoPE, Llama-3 and proportional); the configuration object
still owns the normalized ``rope_parameters`` mapping.
"""

import math
from contextlib import contextmanager
from functools import wraps
from typing import Callable, TypedDict

import torch


@contextmanager
def preserve_dynamic_rope_state(model):
    """Restore the frequencies and cached lengths advanced within one replay."""

    snapshots = []
    for module in model.modules():
        rope_type = getattr(module, "rope_type", None)
        patterns = rope_type.items() if isinstance(rope_type, dict) else ((None, rope_type),)
        for layer_type, kind in patterns:
            if not isinstance(kind, str) or "dynamic" not in kind:
                continue
            prefix = "" if layer_type is None else f"{layer_type}_"
            inv_freq = getattr(module, f"{prefix}inv_freq", None)
            original_inv_freq = getattr(module, f"{prefix}original_inv_freq", None)
            if inv_freq is None or original_inv_freq is None:
                continue
            scale = module.attention_scaling if layer_type is None else module.attention_scaling[layer_type]
            snapshots.append((
                module, layer_type, prefix, scale, inv_freq, original_inv_freq,
                vars(module).get(f"{prefix}max_seq_len_cached"),
            ))
    try:
        yield
    finally:
        for module, layer_type, prefix, scale, inv_freq, original_inv_freq, cached_len in snapshots:
            setattr(module, f"{prefix}inv_freq", inv_freq)
            setattr(module, f"{prefix}original_inv_freq", original_inv_freq)
            length_field = f"{prefix}max_seq_len_cached"
            if cached_len is None:
                if length_field in vars(module):
                    delattr(module, length_field)
            else:
                setattr(module, length_field, cached_len)
            if layer_type is None:
                module.attention_scaling = scale
            else:
                module.attention_scaling[layer_type] = scale


class RopeParameters(TypedDict, total=False):
    """Normalized rotary parameters carried by a modeling config."""

    rope_theta: float | None
    rope_type: str | None
    partial_rotary_factor: float | None
    head_dim: int
    factor: float | None
    original_max_position_embeddings: int | None
    attention_factor: float | None
    beta_fast: float | None
    beta_slow: float | None
    short_factor: list[float] | None
    long_factor: list[float] | None
    short_mscale: float | None
    long_mscale: float | None
    low_freq_factor: float | None
    high_freq_factor: float | None
    mscale: float | None
    mscale_all_dim: float | None
    truncate: bool | None
    mrope_section: list[int] | None


def _layer_config(config, layer_type):
    if layer_type is None:
        return config
    try:
        return config.per_layer_config[layer_type]
    except ValueError:
        return config


def _parameters(config, layer_type):
    config.standardize_rope_params()
    return config.rope_parameters[layer_type] if layer_type is not None else config.rope_parameters


def _head_dim(config, parameters, head_dim_key="head_dim"):
    return (
        parameters.get("head_dim")
        or getattr(config, head_dim_key, None)
        or config.hidden_size // config.num_attention_heads
    )


def _rope_width(config, parameters):
    return int(_head_dim(config, parameters) * parameters.get("partial_rotary_factor", 1.0))


def _default_inv_freq(config, parameters, device=None):
    width = _rope_width(config, parameters)
    base = parameters["rope_theta"]
    return 1.0 / (base ** (torch.arange(0, width, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / width))


def compute_linear_parameters(config, device=None, seq_len=None, layer_type=None):
    """Linear interpolation: divide every inverse frequency by the factor."""

    config = _layer_config(config, layer_type)
    parameters = _parameters(config, layer_type)
    inv_freq = _default_inv_freq(config, parameters, device)
    return inv_freq / parameters["factor"], 1.0


def compute_proportional_parameters(config, device=None, seq_len=None, layer_type=None, head_dim_key="head_dim"):
    """Proportional RoPE: rotate a fraction of the head and zero the tail."""

    config = _layer_config(config, layer_type)
    parameters = _parameters(config, layer_type)
    head_dim = _head_dim(config, parameters, head_dim_key)
    base = parameters["rope_theta"]
    factor = parameters.get("factor", 1.0)
    rope_angles = int(parameters.get("partial_rotary_factor", 1.0) * head_dim // 2)
    rotated = 1.0 / (
        base
        ** (torch.arange(0, 2 * rope_angles, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / head_dim)
    )
    nope_angles = head_dim // 2 - rope_angles
    if nope_angles > 0:
        rotated = torch.cat(
            (rotated, torch.zeros(nope_angles, dtype=torch.float32, device=device)),
            dim=0,
        )
    return rotated / factor, 1.0


def compute_dynamic_parameters(config, device=None, seq_len=None, layer_type=None):
    """Dynamic NTK: grow the base with the requested sequence length."""

    config = _layer_config(config, layer_type)
    parameters = _parameters(config, layer_type)
    width = _rope_width(config, parameters)
    factor = parameters["factor"]
    if seq_len is None:
        seq_len = config.max_position_embeddings
    elif isinstance(seq_len, torch.Tensor):
        seq_len = torch.maximum(
            seq_len,
            torch.tensor(config.max_position_embeddings, dtype=seq_len.dtype, device=seq_len.device),
        )
    else:
        seq_len = max(seq_len, config.max_position_embeddings)
    base = parameters["rope_theta"] * (
        (factor * seq_len / config.max_position_embeddings) - (factor - 1)
    ) ** (width / (width - 2))
    return 1.0 / (
        base ** (torch.arange(0, width, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / width)
    ), 1.0


def yarn_get_mscale(scale=1, mscale=1):
    """YaRN magnitude scale: ``0.1 * mscale * log(scale) + 1``."""

    if scale <= 1:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


def yarn_apply_mscale(rope_parameters, scaling):
    """Fold YaRN's ``mscale_all_dim`` into an attention softmax scale."""

    if rope_parameters.get("rope_type", "default") != "default":
        mscale_all_dim = rope_parameters.get("mscale_all_dim", 0)
        if mscale_all_dim:
            mscale = yarn_get_mscale(rope_parameters["factor"], mscale_all_dim)
            scaling = scaling * mscale * mscale
    return scaling


def compute_yarn_parameters(config, device=None, seq_len=None, layer_type=None):
    """YaRN: interpolate high-frequency dimensions and extrapolate low ones."""

    config = _layer_config(config, layer_type)
    parameters = _parameters(config, layer_type)
    base = parameters["rope_theta"]
    width = _rope_width(config, parameters)
    factor = parameters["factor"]
    attention_factor = parameters.get("attention_factor")
    mscale = parameters.get("mscale")
    mscale_all_dim = parameters.get("mscale_all_dim")
    original = parameters["original_max_position_embeddings"]

    if factor is None:
        factor = config.max_position_embeddings / original
    if attention_factor is None:
        if mscale and mscale_all_dim:
            attention_factor = float(yarn_get_mscale(factor, mscale) / yarn_get_mscale(factor, mscale_all_dim))
        else:
            attention_factor = yarn_get_mscale(factor)

    beta_fast = parameters.get("beta_fast") or 32
    beta_slow = parameters.get("beta_slow") or 1

    def correction_dim(rotations):
        return (width * math.log(original / (rotations * 2 * math.pi))) / (2 * math.log(base))

    def correction_range(low_rot, high_rot):
        low, high = correction_dim(low_rot), correction_dim(high_rot)
        if parameters.get("truncate", True):
            low, high = math.floor(low), math.ceil(high)
        return max(low, 0), min(high, width - 1)

    def ramp(low, high):
        if low == high:
            high += 0.001
        return torch.clamp((torch.arange(width // 2, dtype=torch.float32) - low) / (high - low), 0, 1).to(
            device=device, dtype=torch.float
        )

    pos_freqs = base ** (torch.arange(0, width, 2).to(device=device, dtype=torch.float) / width)
    extrapolation = 1.0 / pos_freqs
    interpolation = 1.0 / (factor * pos_freqs)
    low, high = correction_range(beta_fast, beta_slow)
    extrapolation_factor = 1 - ramp(low, high)
    return interpolation * (1 - extrapolation_factor) + extrapolation * extrapolation_factor, attention_factor


def _longrope_attn_factor(config, parameters, use_long):
    attention_factor = parameters.get("attention_factor")
    if attention_factor is not None:
        return attention_factor
    mscale = parameters.get("long_mscale" if use_long else "short_mscale")
    if isinstance(mscale, (int, float)) and not isinstance(mscale, bool) and mscale > 0:
        return float(mscale)
    original = parameters["original_max_position_embeddings"]
    factor = parameters.get("factor")
    if factor is None:
        factor = config.max_position_embeddings / original
    return 1.0 if factor <= 1.0 else math.sqrt(1 + math.log(factor) / math.log(original))


def compute_longrope_parameters(config, device=None, seq_len=None, layer_type=None):
    """LongRoPE: pick the short or long per-dimension factors by sequence length."""

    config = _layer_config(config, layer_type)
    parameters = _parameters(config, layer_type)
    base = parameters["rope_theta"]
    width = _rope_width(config, parameters)
    use_long = seq_len is not None and seq_len > parameters["original_max_position_embeddings"]
    attention_factor = _longrope_attn_factor(config, parameters, use_long)
    factors = parameters["long_factor"] if use_long else parameters["short_factor"]
    exponent = torch.arange(0, width, 2, dtype=torch.int64, device=device).float() / width
    return 1.0 / (torch.tensor(factors, dtype=torch.float32, device=device) * base**exponent), attention_factor


def compute_llama3_parameters(config, device=None, seq_len=None, layer_type=None):
    """Llama-3: smooth the wavelength band between the low and high frequency factors."""

    config = _layer_config(config, layer_type)
    parameters = _parameters(config, layer_type)
    inv_freq = _default_inv_freq(config, parameters, device)
    factor = parameters["factor"]
    low_factor = parameters["low_freq_factor"]
    high_factor = parameters["high_freq_factor"]
    old_context = parameters["original_max_position_embeddings"]
    low_wavelen = old_context / low_factor
    high_wavelen = old_context / high_factor
    wavelen = 2 * math.pi / inv_freq
    scaled = torch.where(wavelen > low_wavelen, inv_freq / factor, inv_freq)
    smooth = (old_context / wavelen - low_factor) / (high_factor - low_factor)
    smoothed = (1 - smooth) * scaled / factor + smooth * scaled
    medium = ~(wavelen < high_wavelen) * ~(wavelen > low_wavelen)
    return torch.where(medium, smoothed, scaled), 1.0


ROPE_INIT_FUNCTIONS: dict[str, Callable[..., tuple[torch.Tensor, float]]] = {
    "linear": compute_linear_parameters,
    "dynamic": compute_dynamic_parameters,
    "yarn": compute_yarn_parameters,
    "longrope": compute_longrope_parameters,
    "llama3": compute_llama3_parameters,
    "proportional": compute_proportional_parameters,
}


def _longrope_frequency_update(module, position_ids, device, layer_type):
    if layer_type is None:
        original_inv_freq = module.original_inv_freq
        prefix = ""
        parameters = module.config.rope_parameters
    else:
        original_inv_freq = getattr(module, f"{layer_type}_original_inv_freq")
        prefix = f"{layer_type}_"
        parameters = module.config.rope_parameters[layer_type]
    original = parameters["original_max_position_embeddings"]

    long_inv_freq = getattr(module, f"{prefix}long_inv_freq", None)
    if long_inv_freq is None:
        long_inv_freq, _ = compute_longrope_parameters(
            module.config, device, seq_len=original + 1, layer_type=layer_type
        )
    long_inv_freq = long_inv_freq.to(device)
    original_inv_freq = original_inv_freq.to(device)
    setattr(module, f"{prefix}long_inv_freq", long_inv_freq)
    use_long = position_ids.max() >= original
    inv_freq = torch.where(use_long, long_inv_freq, original_inv_freq)
    if "short_mscale" in parameters or "long_mscale" in parameters:
        config = _layer_config(module.config, layer_type)
        short_scale = _longrope_attn_factor(config, parameters, use_long=False)
        long_scale = _longrope_attn_factor(config, parameters, use_long=True)
        scale = torch.where(use_long, long_scale, short_scale)
        if layer_type is None:
            module.attention_scaling = scale
        else:
            module.attention_scaling[layer_type] = scale
    getattr(module, f"{prefix}inv_freq").copy_(inv_freq)


def _dynamic_frequency_update(module, position_ids, device, layer_type):
    # Cache the host length so both comparisons share one scalar read.
    max_position = torch.max(position_ids)
    seq_len = max_position.item() + 1
    if layer_type is None:
        rope_type = module.rope_type
        max_seq_len_cached = module.max_seq_len_cached
        original_inv_freq = module.original_inv_freq
        prefix = ""
    else:
        rope_type = module.rope_type[layer_type]
        max_seq_len_cached = getattr(module, f"{layer_type}_max_seq_len_cached", module.max_seq_len_cached)
        original_inv_freq = getattr(module, f"{layer_type}_original_inv_freq")
        prefix = f"{layer_type}_"

    if seq_len > max_seq_len_cached:
        inv_freq, scale = ROPE_INIT_FUNCTIONS[rope_type](
            module.config, device, seq_len=max_position + 1, layer_type=layer_type
        )
        if layer_type is None:
            module.attention_scaling = scale
        else:
            module.attention_scaling[layer_type] = scale
        module.register_buffer(f"{prefix}inv_freq", inv_freq, persistent=False)
        setattr(module, f"{prefix}max_seq_len_cached", seq_len)

    if seq_len <= module.original_max_seq_len and max_seq_len_cached > module.original_max_seq_len:
        original_inv_freq = original_inv_freq.to(device)
        module.register_buffer(f"{prefix}inv_freq", original_inv_freq, persistent=False)
        setattr(module, f"{prefix}original_inv_freq", original_inv_freq)
        setattr(module, f"{prefix}max_seq_len_cached", module.original_max_seq_len)


def dynamic_rope_update(rope_forward):
    """Refresh dynamic/long RoPE frequencies before the forward phase."""

    @wraps(rope_forward)
    def wrapper(self, x, position_ids, layer_type=None, **kwargs):
        rope_type = self.rope_type if layer_type is None else self.rope_type[layer_type]
        if layer_type is not None:
            kwargs["layer_type"] = layer_type
        if "dynamic" in rope_type:
            _dynamic_frequency_update(self, position_ids, x.device, layer_type)
        elif rope_type == "longrope":
            _longrope_frequency_update(self, position_ids, x.device, layer_type)
        return rope_forward(self, x, position_ids, **kwargs)

    return wrapper
