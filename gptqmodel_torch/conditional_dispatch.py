# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Request-private processor inputs and generation state for native conditional models."""

from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import Lock
from types import SimpleNamespace
from weakref import WeakKeyDictionary

import torch
from torch.utils._pytree import tree_leaves, tree_map

from .encoder_decoder import _CrossAttentionCache as _SourceAttentionCache
from .encoder_decoder import _EncoderDecoderCache
from .visual_prompt import VisualPrompt


# Processor fields consumed when the prompt is embedded. Decode retains
# positional/mask state and the encoded attention cache, not input feature arrays.
_PREFILL_FEATURES = frozenset(
    """
    mm_encoder_outputs pixel_values pixel_mask input_features input_features_mask input_values padding_mask
    input_values_mask pixel_values_videos num_local_patches high_res_pixel_values image_patches_indices
    image_patches image_sizes image_sizes_videos pixel_attention_mask pixel_values_images pixel_values_local
    patches_grid image_token_pooling image_grids video_token_pooling video_grids inputs_embeds
    image_hidden_states image_pixel_values audio_input_features
""".split()
)


_model_locks = WeakKeyDictionary()
_lock_registry = Lock()
_absent = object()


@dataclass
class ConditionalContext:
    inputs: dict
    module_state: list
    ready: object = None
    position: int = 0
    text_forward: object = None
    extra_prompt_tokens: int = 0
    cross_attention: dict = field(default_factory=dict)
    source_cache: _SourceAttentionCache | None = None


class _CrossLayers:
    def __init__(self, text_layers, cross):
        self.text_layers = text_layers
        self.cross = cross

    def __getitem__(self, index):
        return self.cross[index] if index in self.cross else self.text_layers[index]


class _CrossAttentionCache:
    """Mllama's image K/V spans patches, separately from the paged text sequence."""

    def __init__(self, text_cache, cross_layers, cross):
        self._text_cache = text_cache
        self._cross_layers = cross_layers
        self._cross = cross
        self.layers = _CrossLayers(text_cache.layers, cross)

    def __getattr__(self, key):
        return getattr(self._text_cache, key)

    def get_seq_length(self, layer_idx=None):
        if layer_idx in self._cross_layers:
            entry = self._cross.get(layer_idx)
            return entry.keys.shape[-2] if entry is not None else 0
        return self._text_cache.get_seq_length() if layer_idx is None else self._text_cache.get_seq_length(layer_idx)

    def update(self, key, value, layer_idx, *args, **kwargs):
        if layer_idx in self._cross_layers:
            self._cross[layer_idx] = SimpleNamespace(keys=key, values=value)
            return key, value
        return self._text_cache.update(key, value, layer_idx, *args, **kwargs)


def _model_state(model):
    fields = []
    for module in model.modules():
        if "rope_deltas" in vars(module):
            fields.append((module, "rope_deltas", None))
        local_state = getattr(module, "dispatch_rotary_state", None)
        if local_state is not None:
            fields.extend((module, name, value) for name, value in local_state().items())
            continue
        rope = getattr(module, "rope_type", None)
        types = rope if isinstance(rope, dict) else {"": rope}
        for layer_type, kind in types.items():
            if not isinstance(kind, str) or not ("dynamic" in kind or kind == "longrope"):
                continue
            prefix = f"{layer_type}_" if layer_type else ""
            if not hasattr(module, prefix + "inv_freq"):
                continue
            fields.append((module, prefix + "inv_freq", getattr(module, prefix + "original_inv_freq")))
            if kind == "longrope":
                fields.append((module, prefix + "long_inv_freq", _absent))
            else:
                fields.append((module, prefix + "max_seq_len_cached", module.original_max_seq_len))
        if any(isinstance(kind, str) and "dynamic" in kind for kind in types.values()):
            if hasattr(module, "attention_scaling"):
                fields.append((module, "attention_scaling", module.attention_scaling))
    return fields


def _assign(module, name, value):
    if value is not _absent:
        setattr(module, name, value)
    elif hasattr(module, name):
        delattr(module, name)


class ConditionalDispatchAdapter:
    """Drive a single prompt per context through the model's native generation hooks.

    The scheduler supplies the entire unshared prompt on step zero and one new
    token per later step. Its cache owns text K/V. Encoder-decoder architectures
    use their adapter to retain encoder outputs and cross-attention K/V.
    """

    def __init__(self, model, device=None):
        self.encoder_decoder = None
        self.requires_rotary_context = False
        self.input_vocab_size = 0
        self.media_tokens = set()
        if model.config.is_encoder_decoder:
            from .encoder_decoder import EncoderDecoderAdapter

            self.encoder_decoder = EncoderDecoderAdapter(model, device=device)
            return
        if model.config.model_type in {"qwen2_5_omni", "qwen3_omni_moe"}:
            model = getattr(model, "thinker", model)
        if model.config.model_type == "qwen_drive" and hasattr(model, "vlm"):
            model = model.vlm
        self.visual_prompt = VisualPrompt.from_model(model)
        if self.visual_prompt is not None:
            self.media_tokens.update(self.visual_prompt.media_tokens)
            model = self.visual_prompt.decoder
        self.model = model
        self.device = torch.device(device) if device is not None else next(model.parameters()).device
        try:
            embeddings = model.get_input_embeddings()
        except (AttributeError, NotImplementedError):
            embeddings = None
        self.input_vocab_size = getattr(embeddings, "num_embeddings", 0)
        for config in (
            model.config,
            getattr(model.config, "vision_config", None),
            getattr(model.config, "audio_config", None),
        ):
            for name in (
                "image_token_id",
                "audio_token_id",
                "video_token_id",
                "image_token_index",
                "audio_token_index",
                "video_token_index",
            ):
                value = getattr(config, name, None)
                if isinstance(value, int):
                    self.media_tokens.add(value)
        self.fields = _model_state(model)
        self.requires_rotary_context = any(key.endswith("inv_freq") for _, key, _ in self.fields)
        self.cross_layers = set()
        if model.config.model_type == "mllama":
            self.cross_layers.update(model.config.text_config.cross_attention_layers)
        with _lock_registry:
            self.lock = _model_locks.setdefault(model, Lock())

    def valid_prompt_token(self, token_id, vocab_size):
        """Image/audio placeholders may lie outside the language head's output vocabulary."""
        return 0 <= token_id < max(vocab_size or 0, self.input_vocab_size) or token_id in self.media_tokens

    def new_context(self, processor_inputs=None):
        if self.encoder_decoder is not None:
            return self.encoder_decoder.new_context(processor_inputs)
        if processor_inputs is None:
            processor_inputs = {}
        if not isinstance(processor_inputs, Mapping):
            raise TypeError("processor_inputs must be a mapping of model input names to values")
        reserved = {"cache", "past_key_values", "cache_position", "use_cache", "return_dict", "labels"}
        conflicts = reserved.intersection(processor_inputs)
        if conflicts:
            raise ValueError(f"Dispatcher owns generation arguments {sorted(conflicts)}")
        values = tree_map(
            lambda x: x.detach().to(self.device, copy=True) if torch.is_tensor(x) else x,
            dict(processor_inputs),
        )
        initial = [value.detach().clone() if torch.is_tensor(value) else value for _, _, value in self.fields]
        ready = torch.cuda.current_stream(self.device).record_event() if self.device.type == "cuda" else None
        return ConditionalContext(values, initial, ready=ready)

    @contextmanager
    def _restore_request(self, context):
        if not self.fields:
            yield
            return
        with self.lock:
            previous = [getattr(module, key, _absent) for module, key, _ in self.fields]
            try:
                for (module, key, _), value in zip(self.fields, context.module_state):
                    _assign(module, key, value)
                yield
            finally:
                for i, ((module, key, _), value) in enumerate(zip(self.fields, previous)):
                    context.module_state[i] = getattr(module, key, _absent)
                    _assign(module, key, value)

    @torch.no_grad()
    def forward_step(self, *, input_ids, attention_mask, cache, context, position):
        if self.encoder_decoder is not None:
            return self.encoder_decoder.forward_step(
                input_ids=input_ids, attention_mask=attention_mask, cache=cache, context=context, position=position
            )
        if position != context.position or input_ids.ndim != 2 or input_ids.size(0) != 1:
            raise ValueError("A conditional step must continue one request at its current token position")
        prefill = position == 0
        if not prefill and input_ids.size(1) != 1:
            raise ValueError("Conditional decoding expects one continuation token")
        values = context.inputs
        if context.ready is not None:
            stream = torch.cuda.current_stream(self.device)
            stream.wait_event(context.ready)
            # Submission snapshots can outlive the stream that allocated them.
            for tensor in tree_leaves((values, context.module_state)):
                if torch.is_tensor(tensor):
                    tensor.record_stream(stream)
            context.ready = None
        if prefill and "input_ids" in values:
            supplied = torch.as_tensor(values.pop("input_ids"), device=input_ids.device)
            if supplied.ndim == 1:
                supplied = supplied.unsqueeze(0)
            if not torch.equal(supplied, input_ids):
                raise ValueError("Processor input_ids differ from the submitted text prompt")
        if values.get("encoder_hidden_states") is not None:
            if context.source_cache is None:
                context.source_cache = _SourceAttentionCache()
            cache = _EncoderDecoderCache(cache, context.source_cache)
        if self.cross_layers:
            cache = _CrossAttentionCache(cache, self.cross_layers, context.cross_attention)
        with self._restore_request(context):
            if context.text_forward is not None:
                output = context.text_forward(input_ids=input_ids, attention_mask=attention_mask, cache=cache,
                                              use_cache=True)
                context.position += input_ids.size(1)
                return output.logits[:, -1]
            query_length = input_ids.size(1)
            if self.visual_prompt is not None:
                if prefill:
                    query_length = self.visual_prompt.prepare(input_ids, values, attention_mask)
                    context.extra_prompt_tokens = query_length - input_ids.size(1)
                if context.extra_prompt_tokens:
                    cache = cache.for_expanded_prompt(context.extra_prompt_tokens, query_length)
            if values.get("attention_mask") is None:
                values["attention_mask"] = attention_mask
            if values["attention_mask"].shape != (1, position + input_ids.size(1) + context.extra_prompt_tokens):
                raise ValueError("Processor attention_mask must cover the submitted text sequence")
            values["use_cache"] = True
            if prefill and values.get("position_ids") is None:
                values["position_ids"] = self.model._prepare_position_ids_for_generation(input_ids, values)
            prepared = self.model.prepare_inputs_for_generation(
                input_ids, cache=cache, next_sequence_length=query_length, is_first_iteration=prefill, **values
            )
            output = self.model(**prepared, return_dict=True)
            context.inputs = self.model._update_model_kwargs_for_generation(output, values)
            context.inputs.pop("cache", None)
            if prefill:
                # These processor tensors have already been encoded into the request's K/V.
                for name in _PREFILL_FEATURES:
                    context.inputs.pop(name, None)
            if self.cross_layers:
                context.inputs.pop("cross_attention_states", None)
            context.position += input_ids.size(1)
            logits = output.logits[:, -1]
            if self.model.config.model_type == "lfm3_omni":
                from .audio_text import suppress_lfm3_speech_tokens

                return suppress_lfm3_speech_tokens(logits, self.model.config)
            return logits
