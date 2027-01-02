# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed MusicGen codebook decoders with prepared conditioning."""

from functools import partial
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from .activations import ACT2FN
from .audio_traits import AudioGeneration
from .bart import _SelfCache, _SourceLayer
from .checkpoint import CheckpointIndexView, rename_checkpoint_prefixes
from .checkpoint_inspection import checkpoint_config
from .dimensions import StandaloneConfigBoundary
from .encoder_decoder import _CrossAttnCache, _EncoderDecoderCache
from .kv_policy import BatchConfig
from .llama import _positive_int, packed_group_size, packed_linear
from .musicgen_dispatch import MusicgenBatcher, MusicgenDispatch
from .musicgen_inputs import MusicgenInputPreparation, musicgen_positions
from .outputs import DecoderOutput


_ARCHITECTURES = {
    "musicgen_decoder": "MusicgenForCausalLM",
    "musicgen_melody_decoder": "MusicgenMelodyForCausalLM",
}
_GENERATION_FIELDS = frozenset({"decoder_start_token_id", "guidance_scale", "eos_token_id", "pad_token_id"})
_COMPOSITE_ARCHITECTURES = {
    "musicgen": "MusicgenForConditionalGeneration",
    "musicgen_melody": "MusicgenMelodyForConditionalGeneration",
}
_POSITION_KEY = "model.decoder.embed_positions.weights"


def musicgen_decoder_config(config):
    family = config.get("model_type")
    if family in _ARCHITECTURES:
        return config, False
    if family not in _COMPOSITE_ARCHITECTURES or config.get("architectures") != [_COMPOSITE_ARCHITECTURES[family]]:
        raise ValueError("Expected a MusicGen conditional checkpoint or codebook decoder")
    decoder = config.get("decoder")
    if not isinstance(decoder, dict) or decoder.get("model_type") != family + "_decoder":
        raise ValueError("MusicGen checkpoint does not declare the expected codebook decoder")
    if config.get("quantization_config") is not None:
        raise ValueError("MusicGen decoder extraction requires a floating-point conditional checkpoint")
    return dict(decoder, architectures=[_ARCHITECTURES[decoder["model_type"]]]), True


def musicgen_decoder_index(index):
    subset = CheckpointIndexView({name: ref for name, ref in index.refs.items() if name.startswith("decoder.")})
    return rename_checkpoint_prefixes(subset, (("decoder.", ""),), "MusicGen")


def _musicgen_attn(query, key, value, *, attn_mask, is_causal=False):
    if attn_mask is not None:
        attn_mask, uniform_rows = attn_mask
        if uniform_rows is not None:
            # Eager MusicGen averages the values on a fully padded row. Some
            # fused kernels instead return zero for a row filled with finfo.min.
            query = query.masked_fill(uniform_rows, 0)
    return F.scaled_dot_product_attention(query, key, value, attn_mask=attn_mask, is_causal=is_causal)


def _allow_empty_rows(allowed, available=True):
    empty = ~allowed.any(dim=-1, keepdim=True)
    return allowed | (empty & available), empty


class StandaloneMusicgen(MusicgenInputPreparation, nn.Module, metaclass=StandaloneConfigBoundary):
    activation_dtype_key = "model.decoder.token_embedding.0.weight"
    calibration_embedding_key = activation_dtype_key
    keep_in_fp32 = frozenset({_POSITION_KEY})

    def __init__(self, config, *, position_shape=None):
        super().__init__()
        self.family = config.get("model_type")
        if self.family not in _ARCHITECTURES or config.get("architectures") not in (
            None, [], [_ARCHITECTURES[self.family]],
        ):
            raise ValueError("Expected a MusicGen or MusicGen Melody codebook decoder")
        self.audio_generation = (AudioGeneration.MELODY_CODEBOOK if self.family == "musicgen_melody_decoder"
                                 else AudioGeneration.CODEBOOK)
        self.config = dict(config)
        self.config.setdefault("audio_channels", 1)
        self.config.setdefault("activation_function", "gelu")
        for key in ("codebooks", "audio_channels", "layers_hidden", "attn_heads", "ffn_dim",
                    "hidden_size", "vocab"):
            _positive_int(self.config.get(key), key)
        options = self._codebook_config = SimpleNamespace(**self.config)
        width, vocab = options.hidden_size, options.vocab
        if width < 4 or width % options.attn_heads or options.codebooks % options.audio_channels:
            raise ValueError("Invalid MusicGen attention or audio channel geometry")
        if options.pad_token_id != vocab or self.config.get("tie_word_embeddings", False):
            raise ValueError("MusicGen requires a terminal padding index and separate codebook heads")

        group = packed_group_size(self.config)
        layer_config = dict(self.config, enable_bias=False, do_layer_norm_before=True, add_cross_attention=self.audio_generation is AudioGeneration.CODEBOOK)
        activation = ACT2FN[options.activation_function]
        cross_linear = partial(packed_linear, layer_config, group_size=group)
        self.model = nn.Module()
        decoder = self.model.decoder = nn.Module()
        decoder.token_embedding = nn.ModuleList(nn.Embedding(vocab + 1, width) for _ in range(options.codebooks))
        if position_shape is not None:
            if position_shape != (options.max_position_embeddings, width):
                raise ValueError("MusicGen position table does not match the decoder geometry")
            decoder.embed_positions = nn.Module()
            decoder.embed_positions.register_buffer("weights", torch.empty(position_shape, dtype=torch.float32))
        decoder.layers = nn.ModuleList(
            _SourceLayer(
                layer_config, i, group, activation, attention_bias=False, cross_linear=cross_linear,
                attn=_musicgen_attn,
            )
            for i in range(options.layers_hidden)
        )
        decoder.layer_norm = nn.LayerNorm(width)
        self.lm_heads = nn.ModuleList(nn.Linear(width, vocab, bias=False) for _ in range(options.codebooks))
        self.layer_windows = (None,) * options.layers_hidden
        self.generation_config = SimpleNamespace(**{key: self.config.get(key) for key in _GENERATION_FIELDS})
        self.eval()

    @classmethod
    def from_packed_index(cls, config, index):
        position = index.refs.get(_POSITION_KEY) or index.refs.get("decoder." + _POSITION_KEY)
        return cls(config, position_shape=position.shape if position is not None else None)

    from_dense_index = from_packed_index

    @property
    def codebook_config(self):
        return self._codebook_config

    @property
    def device(self):
        return self.model.decoder.token_embedding[0].weight.device

    @property
    def dtype(self):
        return self.model.decoder.token_embedding[0].weight.dtype

    def load_generation_settings(self, src):
        sidecar = checkpoint_config(src, "generation_config.json", optional=True) or {}
        for field in _GENERATION_FIELDS & sidecar.keys():
            if sidecar[field] is not None:
                setattr(self.generation_config, field, sidecar[field])

    @staticmethod
    def _attn_masks(hidden, past, mask, condition_mask):
        end = past + hidden.size(1)
        slots = torch.arange(end, device=hidden.device)
        causal = (slots <= slots[past:, None])[None, None]
        self_mask = causal, None
        if mask is not None:
            if mask.shape != (hidden.size(0), end):
                raise ValueError("MusicGen attention_mask must cover the cached and current positions")
            # A padding fallback can use only causal values. The first page
            # must remain valid when a later prompt has a different suffix.
            self_mask = _allow_empty_rows(causal & mask[:, None, None, :].bool(), causal)
        cross_mask = None if condition_mask is None else _allow_empty_rows(condition_mask[:, None, None, :].bool())
        return self_mask, cross_mask

    def forward(
        self, input_ids=None, attention_mask=None, encoder_hidden_states=None, encoder_attention_mask=None,
        cache=None, inputs_embeds=None, use_cache=False, logits_to_keep=0,
    ):
        if cache is None and use_cache:
            cache = _SelfCache(self.layer_windows)
        past = 0 if cache is None else cache.get_seq_length()
        hidden, mask, condition, cross_mask = self.prepare_decoder_inputs(
            input_ids, inputs_embeds, attention_mask, encoder_hidden_states, encoder_attention_mask, past,
        )
        if cache is not None and condition is not None and not hasattr(cache, "cross_attention_cache"):
            cache = _EncoderDecoderCache(cache, _CrossAttnCache())
        decoder = self.model.decoder
        for layer in decoder.layers:
            hidden = layer(hidden, None, mask, cache, source=condition, source_mask=cross_mask)
        hidden = decoder.layer_norm(hidden)
        tail = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        hidden = hidden[:, tail]
        scores = torch.stack([head(hidden) for head in self.lm_heads], dim=1).flatten(0, 1)
        return DecoderOutput(scores, cache)

    def prepare_decoder_inputs(self, input_ids, inputs_embeds, attention_mask, condition, encoder_attention_mask, past):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply MusicGen codebook input_ids or inputs_embeds")
        decoder = self.model.decoder
        books = self.codebook_config.codebooks
        if inputs_embeds is None:
            codes = input_ids.reshape(-1, books, input_ids.size(-1))
            inputs_embeds = sum(embedding(codes[:, i]) for i, embedding in enumerate(decoder.token_embedding))
        hidden = inputs_embeds
        if attention_mask is not None and attention_mask.size(0) != hidden.size(0):
            attention_mask = attention_mask.reshape(hidden.size(0), books, -1)[:, 0]
        if condition is not None and self.audio_generation is AudioGeneration.MELODY_CODEBOOK:
            hidden = torch.cat((condition, hidden), dim=1)
            if attention_mask is not None or encoder_attention_mask is not None:
                prefix = hidden.new_ones(condition.shape[:2]) if encoder_attention_mask is None else encoder_attention_mask
                steps = hidden.new_ones(inputs_embeds.shape[:2]) if attention_mask is None else attention_mask
                attention_mask = torch.cat((prefix, steps), dim=-1)
            condition = None
        mask, cross_mask = self._attn_masks(
            hidden, past, attention_mask, encoder_attention_mask if condition is not None else None,
        )
        positions = getattr(decoder, "embed_positions", None)
        end = past + hidden.size(1)
        if positions is not None and end <= positions.weights.size(0):
            positional = positions.weights[past:end].to(hidden.dtype)
        else:
            positional = musicgen_positions(hidden, past)
        return hidden + positional, mask, condition, cross_mask

    def continuous_dispatch(self, **options):
        return MusicgenDispatch(self, **options)

    def continuous_batcher(self, **options):
        return MusicgenBatcher(self.continuous_dispatch(**options))

    @torch.inference_mode()
    def generate(self, input_ids=None, *, max_new_tokens, **options):
        dispatcher = self.continuous_dispatch(batching=BatchConfig(batch=1))
        future = dispatcher.submit(0, input_ids, max_new_tokens=max_new_tokens, **options)
        while not future.done():
            dispatcher.step()
        return future.result()
