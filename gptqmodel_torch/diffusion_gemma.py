# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed DiffusionGemma with a tied text stack and a nonmutating canvas decoder."""

import math
from collections import deque
from types import SimpleNamespace

import torch
from torch import nn

from .checkpoint_metadata import checkpoint_config
from .diffusion_dispatch import DiffusionDispatch, _GemmaPagedHistory, gemma_encoder_masks
from .diffusion_gemma_config import self_conditioning_width
from .dispatch import ContinuousBatcher
from .gemma import GemmaScaledRMSNorm, _GemmaEmbedding, _GemmaMLP
from .gemma4 import _Attention, gemma4_rotary_embeddings
from .gemma4_composite import StandaloneGemma4, _VisionTower
from .gemma4_unified import _Projection
from .gemma_config import gemma4_decoder_config, gemma4_layer_configs
from .llama import _StandaloneDecoder, packed_group_size
from .mixtral import apply_experts, normalize_expert_index
from .model_config import _positive_int
from .nn import softcap_logits


_DECODER = "model.decoder"
_MEDIA_INPUTS = ("pixel_values", "image_position_ids", "mm_token_type_ids")
_DEFAULTS = {
    "max_new_tokens": 256,
    "max_denoising_steps": 48,
    "stability_threshold": 1,
    "confidence_threshold": 0.005,
    "t_min": 0.4,
    "t_max": 0.8,
    "sampler_config": {"_cls_name": "EntropyBoundSamplerConfig", "entropy_bound": 0.1},
    "pad_token_id": 0,
    "eos_token_id": 1,
}


class _Router(nn.Module):
    def __init__(self, config):
        super().__init__()
        width, experts = config["hidden_size"], config["num_experts"]
        self.norm = GemmaScaledRMSNorm(width, config["rms_norm_eps"], False)
        self.proj = nn.Linear(width, experts, bias=False)
        self.scale = nn.Parameter(torch.ones(width))
        self.per_expert_scale = nn.Parameter(torch.ones(experts))
        self.width_scale = width ** -0.5
        self.top_k = config["top_k_experts"]

    def forward(self, tokens):
        probabilities = self.proj(self.norm(tokens) * self.scale * self.width_scale).softmax(-1)
        weights, experts = probabilities.topk(self.top_k)
        return experts, (weights / weights.sum(-1, keepdim=True)) * self.per_expert_scale[experts]


class _Layer(nn.Module):
    def __init__(self, config, dimensions, index, kind, group):
        super().__init__()
        width, eps = config["hidden_size"], config["rms_norm_eps"]
        self.self_attn = _Attention(config, dimensions, index, kind, False, False, group)
        self.mlp = _GemmaMLP({**config, "intermediate_size": dimensions["intermediate_size"]}, group)
        self.input_layernorm = GemmaScaledRMSNorm(width, eps)
        self.post_attention_layernorm = GemmaScaledRMSNorm(width, eps)
        self.pre_feedforward_layernorm = GemmaScaledRMSNorm(width, eps)
        self.post_feedforward_layernorm = GemmaScaledRMSNorm(width, eps)
        self.register_buffer("layer_scalar", torch.ones(1))
        if config["num_experts"]:
            self.router = _Router(config)
            expert = {**config, "intermediate_size": config["moe_intermediate_size"]}
            self.experts = nn.ModuleList(_GemmaMLP(expert, group) for _ in range(config["num_experts"]))
            self.pre_feedforward_layernorm_2 = GemmaScaledRMSNorm(width, eps)
            self.post_feedforward_layernorm_1 = GemmaScaledRMSNorm(width, eps)
            self.post_feedforward_layernorm_2 = GemmaScaledRMSNorm(width, eps)

    def forward(self, x, rotation, mask, cache, scalar):
        attended = self.self_attn(self.input_layernorm(x), rotation, mask, cache, None)
        x = x + self.post_attention_layernorm(attended)
        dense = self.mlp(self.pre_feedforward_layernorm(x))
        if hasattr(self, "experts"):
            tokens = x.flatten(0, 1)
            experts, weights = self.router(tokens)
            mixed = apply_experts(self.pre_feedforward_layernorm_2(tokens), self.experts, experts, weights)
            dense = self.post_feedforward_layernorm_1(dense) + self.post_feedforward_layernorm_2(mixed.view_as(dense))
        return (x + self.post_feedforward_layernorm(dense)) * scalar


class _SelfConditioning(_GemmaMLP):
    def __init__(self, config, group, intermediate):
        super().__init__({**config, "intermediate_size": intermediate}, group)
        self.pre_norm = GemmaScaledRMSNorm(config["hidden_size"], config["rms_norm_eps"])
        self.post_norm = GemmaScaledRMSNorm(config["hidden_size"], config["rms_norm_eps"], False)

    def condition(self, x, signal):
        return self.post_norm(x + self(self.pre_norm(signal)))


class _ReadEncoderKV:
    def __init__(self, cache):
        self.cache = cache

    def update(self, keys, values, layer_idx):
        if preview := getattr(self.cache, "preview", None):
            return preview(keys, values, layer_idx)
        layer = self.cache.layers[layer_idx]
        if layer.keys is None:
            return keys, values
        return torch.cat((layer.keys, keys), dim=2), torch.cat((layer.values, values), dim=2)


def _settings(options):
    settings = SimpleNamespace(**options)
    _positive_int(settings.max_new_tokens, "max_new_tokens")
    _positive_int(settings.max_denoising_steps, "max_denoising_steps")
    if type(settings.stability_threshold) is not int or settings.stability_threshold < 0:
        raise ValueError("stability_threshold must be a nonnegative integer")
    sampler = settings.sampler_config
    if not isinstance(sampler, dict) or sampler.get("_cls_name", "EntropyBoundSamplerConfig") != "EntropyBoundSamplerConfig":
        raise ValueError("DiffusionGemma requires the entropy-bound sampler")
    settings.entropy_bound = sampler.get("entropy_bound", 0.1)
    for name in ("confidence_threshold", "entropy_bound"):
        value = getattr(settings, name)
        if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be nonnegative and finite")
    if any(type(t) not in (int, float) or not math.isfinite(t) or t <= 0 for t in (settings.t_min, settings.t_max)):
        raise ValueError("DiffusionGemma temperatures must be positive and finite")
    if settings.t_min > settings.t_max:
        raise ValueError("DiffusionGemma t_min must not exceed t_max")
    return settings


class StandaloneDiffusionGemma(_StandaloneDecoder):
    family = "diffusion_gemma"
    tied_embedding_key = f"{_DECODER}.embed_tokens.weight"
    diffusion_processor_inputs = frozenset(_MEDIA_INPUTS)

    @classmethod
    def from_dense_index(cls, config, index):
        width = self_conditioning_width(
            config.get("self_conditioning_intermediate_size"), config.get("text_config", {}).get("intermediate_size"), index,
        )
        config = {**config, "self_conditioning_intermediate_size": width}
        if config["quantization_config"].get("true_sequential"):
            # The causal encoder does not use this decoder-only projection.
            config["keep_self_conditioning_dense"] = True
        return cls(config)

    def __init__(self, config):
        nn.Module.__init__(self)
        if config.get("model_type") != self.family or config.get("architectures") not in (
            None, [], ["DiffusionGemmaForBlockDiffusion"],
        ):
            raise ValueError("Expected a DiffusionGemma block diffusion checkpoint")
        text = config.get("text_config", {})
        if (
            text.get("tie_word_embeddings", True) is not True
            or config.get("tie_word_embeddings", True) is not True
            or text.get("num_kv_shared_layers", 0)
            or text.get("use_bidirectional_attention") not in (None, "vision")
        ):
            raise ValueError("DiffusionGemma requires tied text weights and causal text encoding")
        self.text_config = gemma4_decoder_config(
            {**text, "model_type": "diffusion_gemma_text", "attention_k_eq_v": True, "final_logit_softcapping": text.get("final_logit_softcapping", 30.0)},
            "diffusion_gemma_text", None, final_full_attention=True, uses_per_layer_inputs=False,
        )
        self.config = {**config, "text_config": self.text_config, "tie_word_embeddings": True}
        settings = self.text_config
        self.canvas_length = _positive_int(config.get("canvas_length", 256), "canvas_length")
        self.max_positions = _positive_int(settings.get("max_position_embeddings", 131072), "max_position_embeddings")
        settings.setdefault("num_experts", None)
        if settings["num_experts"] is not None:
            experts = _positive_int(settings["num_experts"], "num_experts")
            if _positive_int(settings.get("top_k_experts"), "top_k_experts") > experts:
                raise ValueError("top_k_experts must not exceed num_experts")
            _positive_int(settings.get("moe_intermediate_size"), "moe_intermediate_size")
        width, eps = settings["hidden_size"], settings["rms_norm_eps"]
        group = packed_group_size(config)
        packed = {**settings, "quantization_config": config.get("quantization_config")}
        layers, self.rotary_widths = gemma4_layer_configs(settings)
        self.layer_windows = tuple(
            settings["sliding_window"] if kind == "sliding_attention" else None for kind in settings["layer_types"]
        )
        self.model = nn.Module()
        self.model.decoder = nn.Module()
        self.model.encoder = nn.Module()
        self.model.encoder.language_model = nn.Module()
        scalars = nn.ModuleList(nn.Module() for _ in layers)
        for scalar in scalars:
            scalar.register_buffer("layer_scalar", torch.ones(1))
        self.model.encoder.language_model.layers = scalars
        decoder = self.model.decoder
        decoder.embed_tokens = _GemmaEmbedding(settings["vocab_size"], width)
        decoder.layers = nn.ModuleList(
            _Layer(packed, dimensions, i, kind, group) for i, (kind, dimensions, _, _) in enumerate(layers)
        )
        decoder.norm = GemmaScaledRMSNorm(width, eps)
        intermediate = _positive_int(
            self_conditioning_width(config.get("self_conditioning_intermediate_size"), settings["intermediate_size"]),
            "self_conditioning_intermediate_size",
        )
        conditioning_group = None if config.get("keep_self_conditioning_dense") else group
        decoder.self_conditioning = _SelfConditioning(packed, conditioning_group, intermediate)
        self.lm_head = nn.Linear(width, settings["vocab_size"], bias=False)
        vision = config.get("vision_config")
        if vision is not None:
            tower = self.model.encoder.vision_tower = _VisionTower(vision)
            self.model.encoder.embed_vision = _Projection(tower.config.hidden_size, width, tower.config.rms_norm_eps)
        self.tie_weights()
        self.packed_config = config.copy()
        self.generation_options = {**_DEFAULTS, **{k: settings[k] for k in ("eos_token_id", "pad_token_id") if k in settings}}
        self.eval()

    @property
    def text_backbone(self):
        return self.model.decoder

    def normalize_checkpoint_index(self, index):
        cfg = self.text_config
        return normalize_expert_index(
            index, cfg["num_experts"], cfg["hidden_size"], cfg.get("moe_intermediate_size"),
            "DiffusionGemma", module="", layers=f"{_DECODER}.layers",
        )

    def allows_nonfinite_dense(self, name, value):
        return StandaloneGemma4.allows_nonfinite_dense(self, name, value)

    def initialize_runtime_buffers(self, device):
        if hasattr(self.model.encoder, "vision_tower"):
            self.model.encoder.vision_tower.initialize_runtime_buffers(device)

    def load_generation_settings(self, directory):
        sidecar = checkpoint_config(directory, "generation_config.json", optional=True) or {}
        self.generation_options.update({
            key: sidecar[key] for key in _DEFAULTS.keys() & sidecar.keys()
            if sidecar[key] is not None or key in ("pad_token_id", "eos_token_id")
        })

    def get_image_features(self, pixel_values, image_position_ids):
        encoder = self.model.encoder
        tower = getattr(encoder, "vision_tower", None)
        if tower is None:
            raise ValueError("Image inputs require a configured DiffusionGemma vision tower")
        return encoder.embed_vision(tower.features(pixel_values, image_position_ids))

    def rotary_embeddings(self, position, dtype):
        return gemma4_rotary_embeddings(position, self.rotary_widths, self.text_config["rope_parameters"], dtype)

    def _run(self, x, position, masks, cache, *, encode):
        config = self.text_config
        decoder = self.text_backbone
        rotations = self.rotary_embeddings(position, x.dtype)
        scalars = self.model.encoder.language_model.layers if encode else decoder.layers
        for layer, kind, scale in zip(decoder.layers, config["layer_types"], scalars, strict=True):
            x = layer(x, rotations[kind], masks[kind], cache, scale.layer_scalar)
        return decoder.norm(x)

    def encode(self, input_ids, cache, *, pixel_values=None, image_position_ids=None, mm_token_type_ids=None):
        x = self.embed(input_ids)
        seen = cache.get_seq_length()
        if pixel_values is not None:
            if seen:
                raise ValueError("Image patches must be supplied with the initial encoder prompt")
            features = self.get_image_features(pixel_values, image_position_ids).to(x)
            placeholders = input_ids == self.config.get("image_token_id", 258880)
            if placeholders.sum().item() != features.numel() // x.size(-1):
                raise ValueError("DiffusionGemma image placeholders must match the image features")
            x = x.masked_scatter(placeholders[..., None], features)
        positions = torch.arange(seen, seen + input_ids.size(1), device=input_ids.device)[None]
        groups = None
        if mm_token_type_ids is not None:
            if seen or mm_token_type_ids.shape != input_ids.shape:
                raise ValueError("Media token type IDs must cover the initial encoder prompt")
            if self.text_config.get("use_bidirectional_attention") == "vision":
                vision = (mm_token_type_ids == 1) | (mm_token_type_ids == 2)
                starts = vision & ~nn.functional.pad(vision[:, :-1], (1, 0))
                groups = (starts.long().cumsum(-1) - 1).masked_fill(~vision, -1)
        masks = gemma_encoder_masks(self.text_config, cache, positions, input_ids.size(1), self.dtype, vision_groups=groups)
        return self._run(x, positions, masks, cache, encode=True)

    def forward(self, decoder_input_ids, cache, *, self_conditioning_logits=None, self_conditioning_mask=None):
        x = self.embed(decoder_input_ids)
        signal = torch.zeros_like(x)
        if self_conditioning_logits is not None:
            signal = self_conditioning_logits.softmax(-1) @ self.token_embedding.weight
            signal = signal * signal.new_tensor(math.sqrt(signal.size(-1)))
            if self_conditioning_mask is not None:
                signal = signal * self_conditioning_mask[:, None, None].to(x)
        x = self.text_backbone.self_conditioning.condition(x, signal)
        start = cache.get_seq_length()
        position = torch.arange(start, start + x.size(1), device=x.device)[None]
        # Passing an explicit valid mask disables the Gemma attention helper's causal default.
        masks = dict.fromkeys(self.text_config["layer_types"], torch.ones((), device=x.device, dtype=torch.bool))
        hidden = self._run(x, position, masks, _ReadEncoderKV(cache), encode=False)
        return softcap_logits(self.lm_head(hidden), self.text_config["final_logit_softcapping"])

    def _sampling_options(self, options, generation_config=None):
        if generation_config is not None and not isinstance(generation_config, dict):
            raise TypeError("DiffusionGemma generation_config must be a mapping")
        overrides = {**(generation_config or {}), **options}
        if unexpected := overrides.keys() - _DEFAULTS.keys():
            raise TypeError(f"Unsupported DiffusionGemma options: {sorted(unexpected)}")
        return _settings(self.generation_options | overrides)

    def _generate_canvases(self, ids, budget, options, page_size, prefix_index=None):
        options = dict(options)
        media = {k: options.pop(k) for k in _MEDIA_INPUTS if k in options}
        generation_config = options.pop("generation_config", None)
        settings = self._sampling_options({**options, "max_new_tokens": budget}, generation_config)
        width, vocab = self.canvas_length, self.text_config["vocab_size"]
        length, device = ids.size(1), ids.device
        rounded = ((budget + width - 1) // width) * width
        if not ids.numel() or length + rounded > self.max_positions:
            raise ValueError("DiffusionGemma prompt and canvases exceed max_position_embeddings")
        if any(value is not None for value in media.values()):
            prefix_index = None
        pager = _GemmaPagedHistory(self.text_config, ids, page_size, prefix_index)
        cache = pager.cache
        for start in range(0, budget, width):
            pager.commit(self, ids, media, prompt=start == 0)
            media.clear()
            yield None
            draft = torch.randint(vocab, (ids.size(0), width), device=device)
            best, signal = draft, None
            stable = torch.zeros(ids.size(0), device=device, dtype=torch.bool)
            history = deque(maxlen=settings.stability_threshold)
            for step in range(settings.max_denoising_steps, 0, -1):
                remaining = torch.tensor(step, device=device, dtype=torch.int32)
                temperature = settings.t_min + (settings.t_max - settings.t_min) * (remaining / settings.max_denoising_steps)
                logits = self(draft, cache, self_conditioning_logits=signal) / temperature
                probs = logits.softmax(-1, dtype=torch.float32)
                sampled = torch.multinomial(probs.flatten(0, 1), 1).view_as(draft)
                entropy = torch.distributions.Categorical(logits=logits).entropy()
                ordered, order = entropy.sort(dim=-1)
                accepted = ordered.cumsum(-1) - ordered <= settings.entropy_bound
                keep = torch.empty_like(accepted).scatter_(-1, order, accepted)
                noise = torch.randint(vocab, draft.shape, device=device)
                draft = torch.where(stable[:, None], draft, torch.where(keep, sampled, noise))
                best = torch.where(stable[:, None], best, logits.argmax(-1))
                if signal is not None:
                    logits = torch.where(stable[:, None, None], signal, logits)
                signal = logits.to(self.dtype)
                if len(history) == history.maxlen:
                    unchanged = torch.ones_like(stable) if not history else (torch.stack(tuple(history)) == best).all(dim=(0, 2))
                    stable |= unchanged & (entropy.mean(-1) < settings.confidence_threshold)
                history.append(best)
                if step == 1 or stable.all():
                    break
                yield None
            ids = best
            yield best

    @torch.inference_mode()
    def generate(self, input_ids, *, generation_config=None, page_size=16, pixel_values=None, image_position_ids=None, mm_token_type_ids=None, **options):
        if input_ids.ndim != 2:
            raise ValueError("DiffusionGemma input_ids must have batch and sequence dimensions")
        settings = self._sampling_options(options, generation_config)
        result = [input_ids]
        stopped = torch.zeros(input_ids.size(0), device=self.device, dtype=torch.bool)
        eos_ids = [] if settings.eos_token_id is None else settings.eos_token_id
        eos = torch.as_tensor(eos_ids, device=self.device, dtype=input_ids.dtype).reshape(-1)
        media = {"pixel_values": pixel_values, "image_position_ids": image_position_ids, "mm_token_type_ids": mm_token_type_ids}
        for block in self._generate_canvases(
            input_ids, settings.max_new_tokens, {**options, **media, "generation_config": generation_config},
            _positive_int(page_size, "page_size"),
        ):
            if block is None:
                continue
            hits = torch.isin(block, eos)
            before = hits.cumsum(-1) - hits.long()
            if settings.pad_token_id is not None:
                block = block.masked_fill(stopped[:, None] | (before > 0), settings.pad_token_id)
            result.append(block)
            stopped |= hits.any(-1)
            if stopped.all():
                break
        return torch.cat(result, dim=1)

    def continuous_dispatch(self, *, max_batch_size=8, page_size=16, max_prefix_pages=256, generation_kwargs=None):
        if self.training or self.device.type not in {"cpu", "cuda"}:
            raise ValueError("DiffusionGemma dispatch requires an evaluation-mode CPU or CUDA model")
        return DiffusionDispatch(
            self, max_batch_size=max_batch_size, page_size=page_size, max_prefix_pages=max_prefix_pages,
            generation_kwargs=generation_kwargs,
        )

    def continuous_batcher(self, **kwargs):
        return ContinuousBatcher(self.continuous_dispatch(**kwargs))
