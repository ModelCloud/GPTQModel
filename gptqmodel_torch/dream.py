# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Load packed Dream weights and refine text with bidirectional Qwen-style attention."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import SimpleNamespace

import torch

from .checkpoint_metadata import checkpoint_config
from .diffusion_dispatch import DiffusionDispatch
from .diffusion_traits import DiffusionTraits, Sampling
from .dispatch import ContinuousBatcher
from .dream_sampling import dream_refinement
from .llama import _Attn, _Layer, _ScaledRotaryDecoder
from .model_config import _positive_int


_SAMPLING_DEFAULTS = {
    "steps": 512, "eps": 1e-3, "alg": "origin", "alg_temp": None, "temperature": 0.0,
    "top_p": None, "top_k": None, "max_new_tokens": None, "max_length": None,
    "mask_token_id": None, "num_return_sequences": 1, "output_history": False, "return_dict_in_generate": False,
}


@dataclass
class DreamOutput:
    sequences: torch.Tensor
    history: list[torch.Tensor] | None


class _DreamAttn(_Attn):
    is_causal = False


class _DreamLayer(_Layer):
    attn_class = _DreamAttn


class StandaloneDream(_ScaledRotaryDecoder):
    """Packed Dream diffusion, with no persistent KV across refinement steps."""
    diffusion_traits = DiffusionTraits(Sampling.SEQUENCE, incremental=True)


    family = "dream"
    layer_class = _DreamLayer

    def __init__(self, config):
        if str(config.get("model_type", "")).casefold() != self.family:
            raise ValueError("StandaloneDream requires a Dream checkpoint")
        if config.get("use_sliding_window") or config.get("use_mrope") or any(
            config.get(key) for key in ("mlp_bias", "experts", "local_experts", "vision_config")
        ):
            raise ValueError("StandaloneDream requires full bidirectional text attention")
        width = _positive_int(config.get("hidden_size"), "hidden_size")
        heads = _positive_int(config.get("attn_heads"), "attn_heads")
        expected_dim = width // heads
        if width % heads or config.get("head_dim", expected_dim) != expected_dim:
            raise ValueError("Dream attention head dimension must match hidden_size / num_attention_heads")
        super().__init__({**config, "model_type": self.family, "sliding_window": None})
        self.max_generation_positions = _positive_int(config.get("max_position_embeddings", 32768), "max_position_embeddings")
        self.generation_options = {**_SAMPLING_DEFAULTS, "mask_token_id": config.get("mask_token_id", 151666)}

    def load_generation_settings(self, src):
        sidecar = checkpoint_config(src, "generation_config.json", optional=True) or {}
        self.generation_options.update({
            key: sidecar[key] for key in _SAMPLING_DEFAULTS.keys() & sidecar.keys() if sidecar[key] is not None
        })

    def forward(
        self, input_ids=None, attention_mask=None, position_ids=None, cache=None, use_cache=False, *, inputs_embeds=None,
    ):
        if use_cache or cache is not None:
            raise ValueError("Dream's bidirectional refinement requires fresh attention projections")
        return super().forward(input_ids, position_ids, attention_mask, inputs_embeds=inputs_embeds)

    def full_attn_mask(self, mask, offset, timeline, hidden):
        if mask is None or isinstance(mask, str) and mask == "full":
            return None
        batch, length = hidden.shape[:2]
        if isinstance(mask, torch.Tensor) and mask.shape == (batch, length):
            return mask[:, None, None, :].bool()
        if (
            not isinstance(mask, torch.Tensor) or mask.ndim != 4
            or mask.size(0) not in (1, batch) or mask.size(1) not in (1, self.config["attn_heads"])
            or mask.size(2) not in (1, length) or mask.size(3) != length
            or (mask.dtype != torch.bool and not mask.is_floating_point())
        ):
            raise ValueError("Dream requires a 2-D padding mask or a boolean or additive 4-D attention mask")
        return mask

    def _sampling_config(self, ids, generation_config, options):
        if generation_config is not None and not isinstance(generation_config, Mapping):
            raise TypeError("Dream generation_config must be a mapping")
        overrides = {**(generation_config or {}), **options}
        if unsupported := overrides.keys() - _SAMPLING_DEFAULTS.keys():
            raise TypeError(f"Unsupported Dream generation arguments: {sorted(unsupported)}")
        settings = SimpleNamespace(**(self.generation_options | overrides))
        if settings.max_new_tokens is not None:
            length = ids.size(1) + _positive_int(settings.max_new_tokens, "max_new_tokens")
        elif settings.max_length is not None:
            length = _positive_int(settings.max_length, "max_length")
        else:
            length = min(self.max_generation_positions, ids.size(1) + 20)
        if not ids.size(1) < length <= self.max_generation_positions:
            raise ValueError("Dream requires a positive generation budget within max_position_embeddings")
        settings.max_length = length
        _positive_int(settings.steps, "steps")
        _positive_int(settings.num_return_sequences, "num_return_sequences")
        if type(settings.eps) not in (int, float) or not 0 < settings.eps < 1:
            raise ValueError("Dream eps must lie between zero and one")
        if settings.alg not in ("origin", "maskgit_plus", "topk_margin", "entropy"):
            raise ValueError(f"Unknown Dream alg: {settings.alg}")
        if type(settings.mask_token_id) is not int or not 0 <= settings.mask_token_id < self.config["vocab"]:
            raise ValueError("Dream requires a mask_token_id in the vocabulary")
        for name in ("temperature", "alg_temp"):
            value = getattr(settings, name)
            if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value < 0):
                raise ValueError(f"Dream {name} must be nonnegative and finite")
        settings.temperature = settings.temperature or 0.0
        if settings.top_k is not None:
            _positive_int(settings.top_k, "top_k")
        if settings.top_p is not None and (type(settings.top_p) not in (int, float) or not 0 < settings.top_p <= 1):
            raise ValueError("Dream top_p must lie in (0, 1]")
        return settings

    @torch.inference_mode()
    def diffusion_generate(
        self, inputs=None, generation_config=None, *, input_ids=None, attention_mask=None,
        generation_tokens_hook_func=None, generation_logits_hook_func=None, **options,
    ):
        if (inputs is None) == (input_ids is None):
            raise ValueError("Supply exactly one of inputs or input_ids")
        ids = inputs if input_ids is None else input_ids
        if not isinstance(ids, torch.Tensor) or ids.ndim != 2 or not ids.numel() or ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("Dream generation requires rank-2 integer token IDs")
        settings = self._sampling_config(ids, generation_config, options)
        if attention_mask is not None and (not isinstance(attention_mask, torch.Tensor) or attention_mask.shape != ids.shape):
            raise ValueError("Dream generation requires a padding mask matching input IDs")
        if settings.num_return_sequences != 1:
            ids = ids.repeat_interleave(settings.num_return_sequences, dim=0)
            if attention_mask is not None:
                attention_mask = attention_mask.repeat_interleave(settings.num_return_sequences, dim=0)
        history = [] if settings.return_dict_in_generate and settings.output_history else None
        for canvas, _ in dream_refinement(
            self, ids, attention_mask, settings, tokens_hook=generation_tokens_hook_func,
            logits_hook=generation_logits_hook_func, history=history,
        ):
            pass
        return DreamOutput(canvas, history) if settings.return_dict_in_generate else canvas

    generate = diffusion_generate

    def dispatch_refinement(self, ids, budget, options):
        options = dict(options)
        settings = self._sampling_config(ids, options.pop("generation_config", None), {**options, "max_new_tokens": budget})
        if settings.num_return_sequences != 1:
            raise ValueError("Dream dispatch requires one sequence per request")
        for canvas, final in dream_refinement(self, ids, None, settings):
            yield canvas[:, ids.size(1):] if final else None

    def continuous_dispatch(self, *, batching=None, generation_kwargs=None):
        if self.training or self.device.type not in {"cpu", "cuda"}:
            raise ValueError("Dream dispatch requires an evaluation-mode CPU or CUDA model")
        return DiffusionDispatch(self, batching=batching, generation_kwargs=generation_kwargs)

    def continuous_batcher(self, **kwargs):
        return ContinuousBatcher(self.continuous_dispatch(**kwargs))
