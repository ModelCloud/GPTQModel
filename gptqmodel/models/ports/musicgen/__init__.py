# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MusicGen and MusicGen Melody decoders for parallel audio codebooks."""
import torch
from torch import nn
from torch.nn import functional as F
from transformers.cache_utils import DynamicCache, EncoderDecoderCache
from transformers.configuration_utils import PreTrainedConfig
from transformers.generation import ClassifierFreeGuidanceLogitsProcessor, GenerationMixin, LogitsProcessorList
from transformers.masking_utils import create_causal_mask
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutputWithPastAndCrossAttentions, CausalLMOutputWithCrossAttentions
from transformers.utils import can_return_tuple
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs

from gptqmodel_torch.activations import ACT2FN

from ..native.auto import NativePreTrainedModel
from ..native.bart.modeling_bart import BartAttention


class MusicgenDecoderConfig(PreTrainedConfig):
    model_type = "musicgen_decoder"
    vocab_size: int = 2048
    hidden_size: int = 1024
    ffn_dim: int = 4096
    num_hidden_layers: int = 24
    num_attention_heads: int = 16
    max_position_embeddings: int = 2048
    layerdrop: float = 0.0
    activation_function: str = "gelu"
    dropout: float = 0.1
    attention_dropout: float = 0.0
    activation_dropout: float = 0.0
    initializer_factor: float = 0.02
    scale_embedding: bool = False
    num_codebooks: int = 4
    audio_channels: int = 1
    pad_token_id: int = 2048
    bos_token_id: int = 2048
    eos_token_id: int | None = None
    cross_attention_hidden_size: int | None = None
    is_decoder: bool = False
    add_cross_attention: bool = False
    use_cache: bool = True
    tie_word_embeddings: bool = False


class MusicgenMelodyDecoderConfig(MusicgenDecoderConfig):
    model_type = "musicgen_melody_decoder"


class MusicgenDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, index):
        super().__init__()
        args = {
            "embed_dim": config.hidden_size, "num_heads": config.num_attention_heads, "dropout": config.attention_dropout,
            "is_decoder": True, "bias": False, "config": config, "layer_idx": index,
        }
        self.self_attn = BartAttention(**args, is_causal=True)
        self.self_attn_layer_norm = nn.LayerNorm(config.hidden_size)
        if config.model_type == "musicgen_decoder":
            self.encoder_attn = BartAttention(**args)
            self.encoder_attn_layer_norm = nn.LayerNorm(config.hidden_size)
        self.fc1 = nn.Linear(config.hidden_size, config.ffn_dim, bias=False)
        self.fc2 = nn.Linear(config.ffn_dim, config.hidden_size, bias=False)
        self.final_layer_norm = nn.LayerNorm(config.hidden_size)
        self.activation = ACT2FN[config.activation_function]
        self.dropout = nn.Dropout(config.dropout)
        self.act_dropout = nn.Dropout(config.activation_dropout)

    def forward(self, hidden_states, attention_mask=None, encoder_hidden_states=None,
                encoder_attention_mask=None, cache=None, **kwargs):
        delta, _ = self.self_attn(self.self_attn_layer_norm(hidden_states), attention_mask=attention_mask, cache=cache)
        x = hidden_states + self.dropout(delta)
        if encoder_hidden_states is not None:
            delta, _ = self.encoder_attn(self.encoder_attn_layer_norm(x), key_value_states=encoder_hidden_states,
                                         attention_mask=encoder_attention_mask, cache=cache)
            x = x + self.dropout(delta)
        delta = self.fc2(self.act_dropout(self.activation(self.fc1(self.final_layer_norm(x)))))
        return x + self.dropout(delta)


class MusicgenDecoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.ModuleList(nn.Embedding(config.vocab_size + 1, config.hidden_size)
                                          for _ in range(config.num_codebooks))
        self.layers = nn.ModuleList(MusicgenDecoderLayer(config, i) for i in range(config.num_hidden_layers))
        self.layer_norm = nn.LayerNorm(config.hidden_size)
        self.dropout = nn.Dropout(config.dropout)

    def positions(self, x, past):
        half = x.shape[-1] // 2
        frequencies = torch.arange(half, device=x.device).float() / (half - 1)
        times = torch.arange(past, past + x.shape[1], device=x.device)
        angles = times[:, None] * 10000.0**(-frequencies)
        embedding = torch.cat([angles.cos(), angles.sin()], dim=-1)
        return F.pad(embedding, (0, x.shape[-1] % 2)).to(x.dtype)


class MusicgenModel(NativePreTrainedModel):
    config_class = MusicgenDecoderConfig
    base_model_prefix = "model"
    _no_split_modules = ["MusicgenDecoderLayer"]
    _supports_sdpa = True
    _can_record_outputs = {"hidden_states": MusicgenDecoderLayer}

    def __init__(self, config):
        super().__init__(config)
        self.decoder = MusicgenDecoder(config)
        self.gradient_checkpointing = False
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, input_ids=None, attention_mask=None, encoder_hidden_states=None,
                encoder_attention_mask=None, inputs_embeds=None, cache=None, use_cache=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply codebook input_ids or inputs_embeds.")
        if inputs_embeds is None:
            codes = input_ids.reshape(-1, self.config.num_codebooks, input_ids.shape[-1])
            inputs_embeds = sum(embedding(codes[:, i]) for i, embedding in enumerate(self.decoder.embed_tokens))
        if use_cache and cache is None:
            cache = EncoderDecoderCache(DynamicCache(config=self.config), DynamicCache(config=self.config))
        if cache is not None and not hasattr(cache, "cross_attention_cache") and encoder_hidden_states is not None:
            cache = EncoderDecoderCache(cache, DynamicCache(config=self.config))
        past = cache.get_seq_length() if cache is not None else 0
        x = inputs_embeds
        if attention_mask is not None and attention_mask.shape[0] != x.shape[0]:
            attention_mask = attention_mask.view(x.shape[0], self.config.num_codebooks, -1)[:, 0]
        if encoder_hidden_states is not None and self.config.model_type == "musicgen_melody_decoder":
            x = torch.cat([encoder_hidden_states, x], dim=1)
            if attention_mask is not None or encoder_attention_mask is not None:
                if attention_mask is None:
                    attention_mask = encoder_attention_mask.new_ones(inputs_embeds.shape[:2])
                prefix = (attention_mask.new_ones(encoder_hidden_states.shape[:2])
                          if encoder_attention_mask is None else encoder_attention_mask)
                attention_mask = torch.cat((prefix, attention_mask), dim=-1)
            encoder_hidden_states = None
        cross_mask = None
        if encoder_hidden_states is not None and encoder_attention_mask is not None:
            cross_mask = (1.0 - encoder_attention_mask[:, None, None].to(x.dtype)) * torch.finfo(x.dtype).min
        mask = create_causal_mask(config=self.config, inputs_embeds=x, attention_mask=attention_mask, cache=cache)
        x = self.decoder.dropout(x + self.decoder.positions(x, past))
        for layer in self.decoder.layers:
            if self.training and self.config.layerdrop and torch.rand(()) < self.config.layerdrop:
                continue
            x = layer(x, attention_mask=mask, encoder_hidden_states=encoder_hidden_states,
                      encoder_attention_mask=cross_mask, cache=cache)
        return BaseModelOutputWithPastAndCrossAttentions(last_hidden_state=self.decoder.layer_norm(x), cache=cache)


class MusicgenMelodyModel(MusicgenModel):
    config_class = MusicgenMelodyDecoderConfig


class MusicgenForCausalLM(NativePreTrainedModel, GenerationMixin):
    config_class = MusicgenDecoderConfig
    base_model_prefix = "model"
    _no_split_modules = MusicgenModel._no_split_modules
    _supports_sdpa = True
    _can_record_outputs = MusicgenModel._can_record_outputs
    backbone = MusicgenModel

    def __init__(self, config):
        super().__init__(config)
        self.model = self.backbone(config)
        self.lm_heads = nn.ModuleList(nn.Linear(config.hidden_size, config.vocab_size, bias=False)
                                      for _ in range(config.num_codebooks))
        self.post_init()

    def get_input_embeddings(self):
        return self.model.decoder.embed_tokens

    def get_output_embeddings(self):
        return self.lm_heads

    def build_delay_pattern_mask(self, input_ids, pad_token_id, max_length):
        books, channels = self.config.num_codebooks, self.config.audio_channels
        rows, length = input_ids.shape
        if rows % books or books % channels:
            raise ValueError("Codebook rows must form complete audio samples and channel pairs.")
        tracks = books // channels
        pattern = input_ids.new_full((rows, max_length), -1)
        if max_length < 2 * tracks - 1:
            return input_ids, pattern
        for index in range(books):
            delay = index // channels
            pattern[index::books, :delay] = pad_token_id
            available = min(length, max_length - delay)
            pattern[index::books, delay:delay + available] = input_ids[index::books, :available]
            end_padding = tracks - delay - 1
            if end_padding:
                pattern[index::books, -end_padding:] = pad_token_id
        return pattern[:, :length].clone(), pattern

    def prepare_inputs_for_generation(self, input_ids, next_sequence_length=None, cache=None,
                                      attention_mask=None, delay_pattern_mask=None, codebook_guidance=False, **kwargs):
        if delay_pattern_mask is not None:
            fixed = delay_pattern_mask[:, :input_ids.shape[-1]]
            input_ids = torch.where(fixed < 0, input_ids, fixed)
        if next_sequence_length is not None:
            input_ids = input_ids[:, -next_sequence_length:]
        if codebook_guidance:
            input_ids = torch.cat([input_ids, input_ids])
            if attention_mask is not None:
                attention_mask = torch.cat([attention_mask, attention_mask])
        encoder = kwargs.get("encoder_hidden_states")
        encoder_mask = kwargs.get("encoder_attention_mask")
        if self.config.model_type == "musicgen_melody_decoder" and cache is not None and cache.get_seq_length():
            if attention_mask is not None and encoder is not None:
                prefix = (encoder_mask if encoder_mask is not None else attention_mask.new_ones(encoder.shape[:2]))
                attention_mask = attention_mask.reshape(encoder.shape[0], -1, attention_mask.shape[-1])[:, 0]
                attention_mask = torch.cat((prefix, attention_mask), dim=-1)
            encoder = None
        return {"input_ids": input_ids, "attention_mask": attention_mask, "cache": cache,
                "use_cache": kwargs.get("use_cache", True), "encoder_hidden_states": encoder,
                "encoder_attention_mask": encoder_mask}

    @torch.no_grad()
    def generate(self, inputs=None, generation_config=None, **kwargs):
        config = generation_config or self.generation_config
        ids = kwargs.pop("input_ids", inputs)
        pad = kwargs.get("decoder_start_token_id", config.decoder_start_token_id)
        pad = self.config.pad_token_id if pad is None else pad
        guidance = kwargs.get("guidance_scale", config.guidance_scale)
        if ids is None:
            condition = kwargs.get("encoder_hidden_states")
            batch = 1 if condition is None else condition.shape[0]
            if condition is not None and guidance is not None and guidance > 1:
                batch //= 2
            ids = torch.full((batch * self.config.num_codebooks, 1), pad, device=self.device, dtype=torch.long)
        if kwargs.get("num_beams", config.num_beams) not in (None, 1):
            raise ValueError("MusicGen codebook generation supports greedy decoding and sampling.")
        repeats = kwargs.get("num_return_sequences", config.num_return_sequences) or 1
        if repeats > 1:
            codes = ids.reshape(-1, self.config.num_codebooks, ids.shape[-1])
            ids = codes.repeat_interleave(repeats, dim=0).flatten(0, 1)
            if kwargs.get("attention_mask") is not None:
                masks = kwargs["attention_mask"]
                kwargs["attention_mask"] = masks.reshape(codes.shape[0], -1, masks.shape[-1]).repeat_interleave(
                    repeats, dim=0
                ).flatten(0, 1)
            for name in ("encoder_hidden_states", "encoder_attention_mask"):
                if kwargs.get(name) is not None:
                    kwargs[name] = kwargs[name].repeat_interleave(repeats, dim=0)
            kwargs["num_return_sequences"] = 1
        if guidance is not None and guidance > 1:
            condition = kwargs.get("encoder_hidden_states")
            if condition is not None and condition.shape[0] != 2 * ids.shape[0] // self.config.num_codebooks:
                raise ValueError("Guidance requires conditional and unconditional encoder states stacked in that order.")
            processors = LogitsProcessorList(kwargs.pop("logits_processor", ()))
            processors.append(ClassifierFreeGuidanceLogitsProcessor(guidance))
            kwargs.update(logits_processor=processors, codebook_guidance=True, guidance_scale=1.0)
        maximum = kwargs.get("max_length", config.max_length)
        new = kwargs.get("max_new_tokens", config.max_new_tokens)
        maximum = ids.shape[1] + new if new is not None else (maximum or 20)
        prompt, pattern = self.build_delay_pattern_mask(ids, pad, maximum)
        kwargs.setdefault("attention_mask", ids.ne(pad).long())
        if kwargs.get("use_cache", config.use_cache) is not False and kwargs.get("cache") is None:
            kwargs["cache"] = EncoderDecoderCache(DynamicCache(config=self.config), DynamicCache(config=self.config))
        generated = super().generate(inputs=prompt, generation_config=generation_config, delay_pattern_mask=pattern, **kwargs)
        seq = generated if isinstance(generated, torch.Tensor) else generated.sequences
        fixed = pattern[:, :seq.shape[-1]]
        seq = torch.where(fixed < 0, seq, fixed)
        codes = seq.masked_select(seq != pad).view(-1, self.config.num_codebooks, (seq[0] != pad).sum())
        if isinstance(generated, torch.Tensor):
            return codes
        generated.sequences = codes
        return generated

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, encoder_hidden_states=None, encoder_attention_mask=None,
                cache=None, inputs_embeds=None, labels=None, use_cache=None, logits_to_keep=0, **kwargs):
        if labels is not None and input_ids is None and inputs_embeds is None:
            # Labels are [batch, time, codebook].
            start = labels.new_full((labels.shape[0], 1, labels.shape[2]), self.config.bos_token_id)
            shifted = torch.cat([start, labels[:, :-1]], dim=1)
            input_ids = shifted.masked_fill(shifted == -100, self.config.pad_token_id).transpose(1, 2)
        out = self.model(input_ids=input_ids, attention_mask=attention_mask,
                         encoder_hidden_states=encoder_hidden_states, encoder_attention_mask=encoder_attention_mask,
                         cache=cache, inputs_embeds=inputs_embeds, use_cache=use_cache, **kwargs)
        x = out.last_hidden_state
        if isinstance(logits_to_keep, int):
            x = x[:, -logits_to_keep:]
        else:
            x = x[:, logits_to_keep]
        scores = torch.stack([head(x) for head in self.lm_heads], dim=1)
        loss = None
        if labels is not None:
            labels = labels.masked_fill(labels == self.config.pad_token_id, -100)
            loss = torch.stack([F.cross_entropy(scores[:, i, -labels.shape[1]:].reshape(-1, self.config.vocab_size),
                                                 labels[:, :, i].reshape(-1)) for i in range(self.config.num_codebooks)]).mean()
        return CausalLMOutputWithCrossAttentions(logits=scores.flatten(0, 1), loss=loss, cache=out.cache,
                                                  hidden_states=out.hidden_states, attentions=out.attentions,
                                                  cross_attentions=out.cross_attentions)


class MusicgenMelodyForCausalLM(MusicgenForCausalLM):
    config_class = MusicgenMelodyDecoderConfig
    backbone = MusicgenMelodyModel
