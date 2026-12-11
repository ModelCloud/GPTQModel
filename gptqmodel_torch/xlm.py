# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Causal XLM with language embeddings and paged mask-token generation."""

from collections.abc import Mapping
from operator import index

import pcre
import torch
from torch import nn
from torch.nn import functional as F

from .checkpoint import rename_checkpoint_keys
from .classic_gpt import _SplitAttention
from .dispatch import ContinuousDispatch
from .gpt2 import _MLP
from .llama import _AppendCache, _positive_float, _positive_int, _StandaloneDecoder, packed_group_size
from .outputs import DecoderOutput


_RELEASE_LAYER = pcre.compile(r"^transformer\.(attentions|ffns|layer_norm1|layer_norm2)\.(\d+)\.")
_LAYER_TARGET = {
    "attentions": "self_attn",
    "ffns": "ffns",
    "layer_norm1": "input_layernorm",
    "layer_norm2": "post_attention_layernorm",
}


def _release_layer(name):
    match = _RELEASE_LAYER.match(name)
    if match is None:
        return name
    return f"transformer.layers.{match.group(2)}.{_LAYER_TARGET[match.group(1)]}." + name[match.end():]


class _Attention(_SplitAttention):
    projection_bias = True
    input_projection_names = ("q", "k", "v")
    output_projection_name = "out"
    scaled_attention = True


class _FeedForward(_MLP):
    input_projection_name = "up"
    output_projection_name = "down"


class _Layer(nn.Module):
    def __init__(self, config, layer, group, activation):
        super().__init__()
        width, epsilon = config["emb_dim"], config["layer_norm_eps"]
        self.self_attn = _Attention(config, layer, group)
        self.input_layernorm = nn.LayerNorm(width, eps=epsilon)
        self.ffns = _FeedForward(config, group, activation)
        self.post_attention_layernorm = nn.LayerNorm(width, eps=epsilon)

    def forward(self, hidden, valid, allowed, cache):
        hidden = self.input_layernorm(hidden + self.self_attn(hidden, allowed, cache))
        return self.post_attention_layernorm(hidden + self.ffns(hidden)) * valid


class _MaskProbeCache:
    """Store the real query tokens and return their history plus one ephemeral key/value."""

    is_paged_dispatch_cache = True

    def __init__(self, pages):
        self.pages = pages

    def get_seq_length(self):
        return self.pages.get_seq_length()

    def update(self, key, value, layer):
        # The scheduler groups requests by the same physical offset for model-owned masks.
        real_key, query_key = key[..., :-1, :], key[..., -1:, :]
        real_value, query_value = value[..., :-1, :], value[..., -1:, :]
        history = self.pages.update(real_key, real_value, layer)
        return tuple(torch.cat((saved, probe), dim=-2) for saved, probe in zip(history, (query_key, query_value), strict=True))


class StandaloneXlm(_StandaloneDecoder):
    family = "xlm"

    @staticmethod
    def checkpoint_export_key(name):
        """Emit the published per-layer ``attentions`` container."""
        return pcre.sub(
            r"^transformer\.layers\.(\d+)\.self_attn\.",
            lambda match: f"transformer.attentions.{match[1]}.",
            name,
        )

    token_embedding_name = "embeddings"
    tied_embedding_key = "transformer.embeddings.weight"
    tied_head_key = "pred_layer.proj.weight"

    def __init__(self, config):
        nn.Module.__init__(self)
        if config.get("model_type") != self.family or config.get("causal") is not True or config.get("architectures") not in (
            None, [], ["XLMWithLMHeadModel"],
        ):
            raise ValueError("Standalone XLM requires XLMWithLMHeadModel with causal=true")
        config = {
            "vocab": 30145, "emb_dim": 2048, "layers_hidden": 12, "attention_heads": 16,
            "n_langs": 1, "max_position_embeddings": 512, "layer_norm_eps": 1e-12,
            "gelu_activation": True, "use_lang_emb": True, "asm": False, "pad_token_id": 2,
            "mask_token_id": 0, "lang_id": 0, **config,
        }
        for key in ("vocab", "emb_dim", "layers_hidden", "attention_heads", "n_langs", "max_position_embeddings"):
            _positive_int(config[key], key)
        width, heads = config["emb_dim"], config["attention_heads"]
        if width % heads:
            raise ValueError("XLM emb_dim must be divisible by n_heads")
        epsilon = _positive_float(config["layer_norm_eps"], "layer_norm_eps")
        group = packed_group_size(config)
        self.config = config
        self.mask_id, self.pad_id = config["mask_token_id"], config["pad_token_id"]
        vocab = config["vocab"]
        if any(type(token) is not int or not 0 <= token < vocab for token in (self.mask_id, self.pad_id)):
            raise ValueError("XLM mask_token_id and pad_token_id must be in the vocabulary")
        self.default_language = config["lang_id"]
        if self.default_language is not None:
            self._language(self.default_language)
        self.adaptive = config["asm"]
        self.tied_weights = not self.adaptive and config.get("tie_word_embeddings", config.get("share_inout_emb", True))
        self.layer_windows = (None,) * config["layers_hidden"]
        self.transformer = transformer = nn.Module()
        self.pred_layer = nn.Module()
        transformer.embeddings = nn.Embedding(vocab, width, padding_idx=self.pad_id)
        transformer.position_embeddings = nn.Embedding(config["max_position_embeddings"], width)
        if config["use_lang_emb"] and config["n_langs"] > 1:
            transformer.lang_embeddings = nn.Embedding(config["n_langs"], width)
        transformer.layer_norm_emb = nn.LayerNorm(width, eps=epsilon)
        config_for_layers = dict(config, hidden_size=width, attention_heads=heads, n_inner=4 * width, scale_attn_weights=True)
        activation = F.gelu if config["gelu_activation"] else F.relu
        transformer.layers = nn.ModuleList(_Layer(config_for_layers, i, group, activation) for i in range(config["layers_hidden"]))
        if self.adaptive:
            self.pred_layer.proj = nn.AdaptiveLogSoftmaxWithLoss(
                width, vocab, config.get("asm_cutoffs"), div_value=config.get("asm_div_value", 4.0), head_bias=True,
            )
        else:
            self.pred_layer.proj = nn.Linear(width, vocab)
        self.tie_weights()
        self.eval()

    @property
    def text_backbone(self):
        return self.transformer

    def tie_weights(self):
        if self.tied_weights:
            self.pred_layer.proj.weight = self.token_embedding.weight

    def normalize_checkpoint_index(self, checkpoint):
        return rename_checkpoint_keys(
            checkpoint, _release_layer, "XLM",
        )

    def forward(
        self, input_ids=None, position_ids=None, attention_mask=None, cache=None, use_cache=False, *,
        inputs_embeds=None, langs=None, token_type_ids=None, lengths=None, logits_to_keep=0,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        t = self.transformer
        hidden = t.embeddings(input_ids) if inputs_embeds is None else inputs_embeds
        if hidden.ndim != 3 or not hidden.size(0) or not hidden.size(1):
            raise ValueError("XLM expects a nonempty batch of token sequences")
        if use_cache and cache is None:
            cache = _AppendCache(self.layer_windows)
        past = cache.get_seq_length() if cache is not None else 0
        length = hidden.size(1)
        if past and length > past and not getattr(cache, "is_paged_dispatch_cache", False) and (
            attention_mask is None or attention_mask.size(-1) == length
        ):
            # The XLM cache API also accepts a growing full prefix.
            hidden, length = hidden[:, past:], length - past
            input_ids, langs, token_type_ids, position_ids = (
                value[..., past:] if value is not None else None
                for value in (input_ids, langs, token_type_ids, position_ids)
            )
            if lengths is not None:
                lengths = (lengths - past).clamp_min(0)
        timeline = torch.arange(length, device=hidden.device)
        physical = timeline + past
        hidden = hidden + t.position_embeddings(physical if position_ids is None else position_ids)
        if langs is not None and hasattr(t, "lang_embeddings"):
            hidden = hidden + t.lang_embeddings(langs)
        if token_type_ids is not None:
            hidden = hidden + t.embeddings(token_type_ids)
        if attention_mask is None:
            if lengths is None:
                lengths = input_ids.ne(self.pad_id).sum(-1) if input_ids is not None else timeline.new_full((hidden.size(0),), length)
            valid = timeline < lengths[:, None]
        else:
            if attention_mask.ndim != 2 or attention_mask.size(0) != hidden.size(0) or attention_mask.size(-1) not in (
                length, past + length,
            ):
                raise ValueError("XLM attention_mask must cover the current queries or the complete history")
            valid = attention_mask[:, -length:].bool()
        valid = valid.unsqueeze(-1)
        allowed = torch.arange(past + length, device=hidden.device) <= physical[:, None]
        hidden = t.layer_norm_emb(hidden) * valid
        for layer in t.layers:
            hidden = layer(hidden, valid, allowed, cache)
        selected = hidden[:, slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep]
        proj = self.pred_layer.proj
        logits = proj.log_prob(selected.flatten(0, 1)).unflatten(0, selected.shape[:2]) if self.adaptive else proj(selected)
        return DecoderOutput(logits, cache)

    def _language(self, value):
        value = index(value)
        if not 0 <= value < self.config["n_langs"]:
            raise ValueError("XLM language ID outside the checkpoint language table")
        return value

    def new_context(self, processor_inputs):
        if not isinstance(processor_inputs, Mapping) or processor_inputs.keys() - {"lang_id", "langs"}:
            raise ValueError("XLM processor_inputs accepts lang_id and optional prompt langs")
        prompt = processor_inputs.get("langs")
        if prompt is not None:
            if torch.is_tensor(prompt):
                if prompt.ndim == 2 and prompt.size(0) == 1:
                    prompt = prompt[0]
                if prompt.ndim != 1:
                    raise ValueError("XLM prompt langs must represent one sequence")
                prompt = prompt.tolist()
            if not isinstance(prompt, (list, tuple)) or not prompt:
                raise ValueError("XLM prompt langs must be a nonempty sequence")
            prompt = tuple(self._language(value) for value in prompt)
        language = processor_inputs.get("lang_id", prompt[-1] if prompt else self.default_language)
        if language is None and prompt is not None:
            raise ValueError("XLM prompt langs require a generation language")
        return (None if language is None else self._language(language)), prompt

    def _generation_step(self, input_ids, attention_mask, cache, use_cache=True, *, context=None):
        language, prompt = context if context is not None else (self.default_language, None)
        ids = F.pad(input_ids, (0, 1), value=self.mask_id)
        langs = None if language is None else torch.full_like(ids, language)
        if prompt is not None:
            if len(prompt) != input_ids.size(1):
                raise ValueError("XLM prompt langs must cover every submitted token")
            langs[:, :-1] = ids.new_tensor(prompt)
        mask = F.pad(attention_mask, (0, 1), value=1)
        return self.forward(ids, attention_mask=mask, langs=langs, cache=_MaskProbeCache(cache), logits_to_keep=1)

    def forward_step(self, *, input_ids, attention_mask, cache, context, position):
        if position:
            context = (context[0], None)
        return self._generation_step(input_ids, attention_mask, cache, context=context).logits[:, -1]

    def continuous_dispatch(self, *, page_size=16, max_batch_size=8, max_prefix_pages=256):
        if self.training:
            raise ValueError("Continuous dispatch requires evaluation mode")
        return ContinuousDispatch(
            self._generation_step, conditional=self, device=self.device, dtype=self.dtype, model_masks=True,
            layer_count=len(self.layer_windows), vocab_size=self.config["vocab"], page_size=page_size,
            max_batch_size=max_batch_size, max_prefix_pages=max_prefix_pages,
        )
