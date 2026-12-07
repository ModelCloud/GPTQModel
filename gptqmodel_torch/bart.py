# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The registered BART causal decoder with optional precomputed encoder states."""

import math
from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from .dispatch import ContinuousDispatch
from .encoder_decoder import EncoderDecoderAdapter, _CrossAttentionCache, _EncoderDecoderCache
from .llama import _AppendCache, _positive_int, _StandaloneDecoder, packed_group_size
from .opt import _OPTLayer
from .outputs import DecoderOutput


class _SelfCache(_AppendCache):
    def get_seq_length(self, layer_idx=0):
        return super().get_seq_length()

    get_query_offset = get_seq_length

    def get_mask_sizes(self, query_length, layer_idx=0):
        return self.get_seq_length() + query_length, 0


class _CrossAttention(nn.Module):
    def __init__(self, width, heads, index, *, key_bias=True):
        super().__init__()
        self.heads = heads
        self.index = index
        # Production BART retains encoder_attn in checkpoint precision.
        self.q_proj = nn.Linear(width, width)
        self.k_proj = nn.Linear(width, width, bias=key_bias)
        self.v_proj = nn.Linear(width, width)
        self.out_proj = nn.Linear(width, width)

    def split(self, tensor):
        return tensor.unflatten(-1, (self.heads, -1)).transpose(1, 2)

    def forward(self, x, source, mask, cache):
        q = self.split(self.q_proj(x))
        if cache is not None and cache.is_updated.get(self.index):
            k, v = cache.layers[self.index]
        else:
            k, v = self.split(self.k_proj(source)), self.split(self.v_proj(source))
            if cache is not None:
                k, v = cache.update(k, v, self.index)
                cache.is_updated[self.index] = True
        mixed = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.out_proj(mixed.transpose(1, 2).reshape_as(x))


class _SourceLayer(_OPTLayer):
    """OPT-style self-attention and FFN with an optional encoder-attention sublayer."""

    def __init__(self, config, index, group, activation, *, key_bias=None):
        super().__init__(config, index, group, activation, key_bias=key_bias)
        if config["add_cross_attention"]:
            width = config["hidden_size"]
            self.encoder_attn = _CrossAttention(width, config["num_attention_heads"], index, key_bias=key_bias is not False)
            self.encoder_attn_layer_norm = nn.LayerNorm(width)

    def forward(self, x, rotations, mask, cache, *, source=None, source_mask=None, reuse_cross=False):
        x = self.attend(x, mask, getattr(cache, "self_attention_cache", cache))
        if source is not None or reuse_cross:
            normalized = self.encoder_attn_layer_norm(x) if self.before else x
            cross_cache = getattr(cache, "cross_attention_cache", None)
            x = x + self.encoder_attn(normalized, source, source_mask, cross_cache)
            if not self.before:
                x = self.encoder_attn_layer_norm(x)
        return self.feed_forward(x)


class _SourceAdapter(EncoderDecoderAdapter):
    """Use the encoder-decoder scheduler's source snapshot and per-request KV bank."""

    source_field = "encoder_hidden_states"
    accepts_source_mask = True

    @staticmethod
    def source_states(value):
        return value

    def __init__(self, decoder):
        self.decoder = decoder
        super().__init__(self.decode, decoder.device)

    def valid_prompt_token(self, token, vocab_size):
        return 0 <= token < vocab_size

    def new_context(self, processor_inputs):
        if not isinstance(processor_inputs, Mapping):
            raise ValueError(f"{self.decoder.family} expects a source mapping with {self.source_field}")
        values = dict(processor_inputs)
        states = self.source_states(values.pop(self.source_field, None))
        if not torch.is_tensor(states) or states.ndim != 3 or states.shape[0] != 1:
            raise ValueError(f"{self.source_field} must represent one encoded source")
        inputs = {"encoder_outputs": states}
        if self.accepts_source_mask and "encoder_attention_mask" in values:
            inputs["attention_mask"] = values.pop("encoder_attention_mask")
        if "attention_mask" in values:
            inputs["decoder_attention_mask"] = values.pop("attention_mask")
        if values:
            raise ValueError(f"Unsupported {self.decoder.family} source input names: {sorted(values)}")
        return super().new_context(inputs)

    def decode(self, *, encoder_outputs, attention_mask, decoder_input_ids, decoder_attention_mask, cache, **kwargs):
        return self.decoder(
            input_ids=decoder_input_ids,
            attention_mask=decoder_attention_mask,
            cache=cache,
            **{self.source_field: encoder_outputs},
            **({"encoder_attention_mask": attention_mask} if self.accepts_source_mask else {}),
        )


class _SourceDecoder(_StandaloneDecoder):
    """Decoder-only generation with optional request-private encoder states."""

    supports_source = True
    head_name = "lm_head"
    requires_source = False

    def source_adapter(self):
        return _SourceAdapter(self)

    def get_output_embeddings(self):
        return getattr(self, self.head_name)

    def tie_weights(self):
        if self.tied_weights:
            self.get_output_embeddings().weight = self.decoder.embed_tokens.weight

    @property
    def device(self):
        return self.get_output_embeddings().weight.device

    @property
    def dtype(self):
        return self.get_output_embeddings().weight.dtype

    def forward(
        self,
        input_ids=None,
        position_ids=None,
        attention_mask=None,
        cache=None,
        use_cache=False,
        *,
        inputs_embeds=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply input_ids or inputs_embeds")
        decoder = self.decoder
        x = inputs_embeds if inputs_embeds is not None else decoder.embed_tokens(input_ids) * self.embedding_scale
        if x.ndim != 3 or x.size(-1) != self.config["hidden_size"] or not x.size(1):
            raise ValueError("Expected a nonempty sequence of decoder embeddings")
        if not self.supports_source and encoder_hidden_states is not None:
            raise ValueError(f"{self.family} checkpoint does not have encoder attention")
        if cache is None and use_cache:
            cache = _SelfCache(self.layer_windows)
        if cache is not None and encoder_hidden_states is not None and not hasattr(cache, "cross_attention_cache"):
            cache = _EncoderDecoderCache(cache, _CrossAttentionCache())
        offset = cache.get_seq_length() if cache is not None else 0
        timeline = torch.arange(x.size(1), device=x.device) + offset
        if position_ids is None:
            position_ids = timeline[None]
        x = self.position_embeddings(x, position_ids)
        mask = attention_mask
        if mask is None or mask.ndim == 2:
            causal = torch.arange(offset + x.size(1), device=x.device) <= timeline[:, None]
            if mask is not None and mask.shape != (x.size(0), offset + x.size(1)):
                raise ValueError("attention_mask must cover all cached and current decoder tokens")
            mask = causal if mask is None else causal & mask[:, None, None, :].bool()
        source_mask = None
        if encoder_hidden_states is not None:
            if (
                encoder_hidden_states.ndim != 3
                or encoder_hidden_states.size(0) != x.size(0)
                or encoder_hidden_states.size(-1) != x.size(-1)
            ):
                raise ValueError("encoder_hidden_states must have shape [batch, source_length, d_model]")
            if encoder_attention_mask is not None:
                if encoder_attention_mask.shape != encoder_hidden_states.shape[:2]:
                    raise ValueError("encoder_attention_mask must cover the source")
                source_mask = encoder_attention_mask[:, None, None, :].bool()
        for layer in decoder.layers:
            x = layer(
                x, None, mask, cache, source=encoder_hidden_states, source_mask=source_mask,
                reuse_cross=self.requires_source and encoder_hidden_states is None,
            )
        return DecoderOutput(self.project_logits(x), cache)

    def continuous_dispatch(self, *, page_size=16, max_batch_size=8, max_prefix_pages=256):
        if self.training or self.device.type not in {"cpu", "cuda"}:
            raise ValueError("Continuous dispatch requires an evaluation-mode CPU or CUDA model")
        return ContinuousDispatch(
            self,
            device=self.device,
            dtype=self.dtype,
            page_size=page_size,
            max_batch_size=max_batch_size,
            max_prefix_pages=max_prefix_pages,
            layer_count=len(self.layer_windows),
            vocab_size=self.config["vocab_size"],
            conditional=self.source_adapter() if self.supports_source else None,
            requires_source=self.requires_source,
        )


class StandaloneBart(_SourceDecoder):
    family = "bart"
    architecture = "BartForCausalLM"
    pre_norm = False
    position_offset = 2
    normalize_embeddings = True
    config_defaults = {}
    tied_embedding_key = "model.decoder.embed_tokens.weight"

    def __init__(self, config):
        nn.Module.__init__(self)
        architectures = config.get("architectures")
        decoder_only = config.get("is_decoder", False) and not config.get("is_encoder_decoder", True)
        supported_head = self.architecture in architectures if architectures else decoder_only
        if config.get("model_type") != self.family or not supported_head:
            raise ValueError(f"Expected a standalone {self.architecture} checkpoint")
        config = {**self.config_defaults, **config}
        for name, default in (
            ("d_model", 1024),
            ("vocab_size", 50265),
            ("decoder_layers", 12),
            ("decoder_attention_heads", 16),
            ("decoder_ffn_dim", 4096),
            ("max_position_embeddings", 1024),
        ):
            _positive_int(config.setdefault(name, default), name)
        width, heads = config["d_model"], config["decoder_attention_heads"]
        if width % heads:
            raise ValueError("d_model must be divisible by decoder_attention_heads")
        if any(
            type(config.get(name, default)) is not bool
            for name, default in (("tie_word_embeddings", True), ("scale_embedding", False))
        ):
            raise ValueError("BART embedding options must be boolean")
        activation = config.get("activation_function", "gelu")
        activations = {
            "gelu": F.gelu,
            "silu": F.silu,
            "relu": F.relu,
            "gelu_pytorch_tanh": nn.GELU(approximate="tanh"),
        }
        if activation not in activations:
            raise ValueError(f"Unsupported BART activation_function {activation!r}")
        group = packed_group_size(config)
        config.update(
            hidden_size=width, num_attention_heads=heads, ffn_dim=config["decoder_ffn_dim"], enable_bias=True,
            layer_norm_elementwise_affine=True, add_cross_attention=True, do_layer_norm_before=self.pre_norm,
        )
        self.config = config
        self.tied_weights = config.get("tie_word_embeddings", True)
        self.embedding_scale = math.sqrt(width) if config.get("scale_embedding") else 1.0
        self.model = nn.Module()
        decoder = self.model.decoder = nn.Module()
        decoder.embed_tokens = nn.Embedding(config["vocab_size"], width)
        decoder.embed_positions = nn.Embedding(config["max_position_embeddings"] + self.position_offset, width)
        decoder.layernorm_embedding = nn.LayerNorm(width) if self.normalize_embeddings else nn.Identity()
        decoder.layer_norm = nn.LayerNorm(width) if self.pre_norm else nn.Identity()
        decoder.layers = nn.ModuleList(
            _SourceLayer(config, index, group, activations[activation]) for index in range(config["decoder_layers"])
        )
        self.layer_windows = (None,) * len(decoder.layers)
        self.lm_head = nn.Linear(width, config["vocab_size"], bias=False)
        self.tie_weights()
        self.eval()

    @property
    def decoder(self):
        return self.model.decoder

    def position_embeddings(self, hidden, position_ids):
        decoder = self.decoder
        return decoder.layernorm_embedding(hidden + decoder.embed_positions(position_ids + self.position_offset))

    def project_logits(self, hidden):
        return self.lm_head(self.decoder.layer_norm(hidden))


class StandaloneMBart(StandaloneBart):
    family = "mbart"
    architecture = "MBartForCausalLM"
    pre_norm = True


class StandalonePegasus(StandaloneBart):
    family = "pegasus"
    architecture = "PegasusForCausalLM"
    pre_norm = True
    # Pegasus serializes its sinusoidal table directly in embed_positions.weight.
    position_offset = 0
    normalize_embeddings = False


class StandaloneBlenderbot(StandaloneBart):
    family = "blenderbot"
    architecture = "BlenderbotForCausalLM"
    pre_norm = True
    position_offset = 0
    normalize_embeddings = False
    config_defaults = {
        "d_model": 2560,
        "vocab_size": 8008,
        "decoder_layers": 24,
        "decoder_attention_heads": 32,
        "decoder_ffn_dim": 10240,
        "max_position_embeddings": 128,
    }


class StandaloneBlenderbotSmall(StandaloneBart):
    family = "blenderbot-small"
    architecture = "BlenderbotSmallForCausalLM"
    position_offset = 0
    config_defaults = {"d_model": 512, "decoder_layers": 8, "decoder_ffn_dim": 2048, "max_position_embeddings": 512}

    def position_embeddings(self, hidden, position_ids):
        return self.decoder.layernorm_embedding(hidden) + self.decoder.embed_positions(position_ids)


class StandalonePLBart(StandaloneBart):
    family = "plbart"
    architecture = "PLBartForCausalLM"
    config_defaults = {
        "d_model": 768,
        "vocab_size": 50005,
        "decoder_layers": 6,
        "decoder_attention_heads": 12,
        "decoder_ffn_dim": 3072,
        "scale_embedding": True,
    }


class StandaloneMarian(StandaloneBart):
    family = "marian"
    architecture = "MarianForCausalLM"
    position_offset = 0
    normalize_embeddings = False
    config_defaults = {"vocab_size": 58101}

    def __init__(self, config):
        if config.get("decoder_vocab_size") is not None:
            config = {**config, "vocab_size": config["decoder_vocab_size"]}
        super().__init__(config)
