# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Causal audio encoding and delay-conditioned decoding for Voxtral Realtime."""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.attention_keys import canonicalize_attn_key
from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_leaf
from gptqmodel_torch.execution_traits import ForwardTraits
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..model_entry import TypedModelBase
from ..native.mistral.modeling_mistral import (
    MistralAttn,
    MistralDecoderLayer,
    MistralMLP,
    MistralModel,
    MistralRMSNorm,
    MistralRotaryEmbedding,
)
from ..runtime import (
    CausalLMOutputWithPast,
    DynamicCache,
    GenerationMixin,
    can_return_tuple,
    create_causal_mask,
    create_sliding_window_causal_mask,
    slice_logits_to_keep,
)
from .configuration import VoxtralRealtimeConfig


class VoxtralRealtimeAudioAttn(MistralAttn):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        for projection in (self.q, self.v, self.out):
            projection.bias = nn.Parameter(projection.weight.new_zeros(projection.out_features))


class VoxtralRealtimeAudioMLP(MistralMLP):
    def __init__(self, config):
        super().__init__(config)
        self.down.bias = nn.Parameter(self.down.weight.new_zeros(self.down.out_features))


class VoxtralRealtimeEncoderLayer(MistralDecoderLayer):
    attn_class = VoxtralRealtimeAudioAttn
    mlp_class = VoxtralRealtimeAudioMLP


@dataclass
class VoxtralRealtimeStreamState:
    audio_cache: DynamicCache
    text_cache: DynamicCache
    conv1_tail: torch.Tensor | None = None
    conv2_tail: torch.Tensor | None = None


class VoxtralRealtimeAudioEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.conv1 = nn.Conv1d(config.num_mel_bins, config.hidden_size, kernel_size=3)
        self.conv2 = nn.Conv1d(config.hidden_size, config.hidden_size, kernel_size=3, stride=2)

    @staticmethod
    def _convolve(x, conv, tail, width):
        padded = F.pad(x, (width, 0)) if tail is None else torch.cat((tail, x), dim=-1)
        return F.gelu(conv(padded)), padded[..., -width:].clone()

    def forward(self, features, stream=None):
        features = features.to(self.conv1.weight)
        hidden_states, tail1 = self._convolve(features, self.conv1, None if stream is None else stream.conv1_tail, 2)
        hidden_states, tail2 = self._convolve(hidden_states, self.conv2, None if stream is None else stream.conv2_tail, 1)
        if stream is not None:
            stream.conv1_tail = tail1
            stream.conv2_tail = tail2
        return hidden_states.transpose(1, 2)


class VoxtralRealtimeAudioEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embedder = VoxtralRealtimeAudioEmbedding(config)
        self.layers = nn.ModuleList(VoxtralRealtimeEncoderLayer(config, idx) for idx in range(config.layers_hidden))
        self.final_layernorm = MistralRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = MistralRotaryEmbedding(config)

    def forward(self, features, stream=None):
        states = self.embedder(features, stream)
        cache = None if stream is None else stream.audio_cache
        start = 0 if cache is None else cache.get_seq_length()
        positions = (torch.arange(states.shape[1], device=states.device) + start).unsqueeze(0)
        make_mask = create_causal_mask if self.config.sliding_window is None else create_sliding_window_causal_mask
        mask = make_mask(self.config, states, None, cache, positions)
        rotary = self.rotary_emb(states, positions)
        for layer in self.layers:
            states = layer(states, attention_mask=mask, position_embeddings=rotary, position_ids=positions, cache=cache)
        return self.final_layernorm(states)


class VoxtralRealtimeDelayGate(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.gate_up_projection = nn.Linear(hidden_size, 32, bias=False)
        self.gate_down_projection = nn.Linear(32, hidden_size, bias=False)

    def forward(self, condition):
        return self.gate_down_projection(F.gelu(self.gate_up_projection(condition)))


class VoxtralRealtimeDecoderLayer(MistralDecoderLayer):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.delay_gate = VoxtralRealtimeDelayGate(config.hidden_size)

    def forward(self, hidden_states, attention_mask=None, position_ids=None, cache=None,
                use_cache=False, position_embeddings=None, delay_embedding=None, **kwargs):
        attended, _ = self.self_attn(
            self.input_layernorm(hidden_states), position_embeddings, attention_mask,
            cache=cache, use_cache=use_cache, position_ids=position_ids, **kwargs,
        )
        residual = hidden_states + attended
        normalized = self.post_attn_layernorm(residual)
        return residual + self.mlp(normalized * (1 + self.delay_gate(delay_embedding)))


class VoxtralRealtimeTextModel(MistralModel):
    layer_class = VoxtralRealtimeDecoderLayer


class VoxtralRealtimeProjector(nn.Module):
    def __init__(self, config):
        super().__init__()
        input_width = config.audio_config.hidden_size * config.downsample_factor
        output_width = config.text_config.hidden_size
        self.up = nn.Linear(input_width, output_width, bias=False)
        self.down = nn.Linear(output_width, output_width, bias=False)
        self.activation = ACT2FN[config.projector_hidden_act]

    def forward(self, audio):
        packed = audio.reshape(audio.shape[0], -1, self.up.in_features)
        return self.down(self.activation(self.up(packed)))


class VoxtralRealtimeModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.audio_tower = VoxtralRealtimeAudioEncoder(config.audio_config)
        self.language_model = VoxtralRealtimeTextModel(config.text_config)
        self.multi_modal_projector = VoxtralRealtimeProjector(config)


class VoxtralRealtimeForConditionalGeneration(TypedModelBase, GenerationMixin):
    forward_traits = ForwardTraits(attention_mask=True, position_ids=True, logits_to_keep=True)
    text_traits = PAGED_TEXT
    config_class = VoxtralRealtimeConfig
    base_model_prefix = "model"
    _tied_weights_keys = {"lm_head.weight": "model.language_model.token_embedding.weight"}
    attn_features = SDPA

    def __init__(self, config):
        super().__init__(config)
        for tower in (config.audio_config, config.text_config):
            if tower.resolved_attn is None:
                tower.resolved_attn = config.resolved_attn
        self.model = VoxtralRealtimeModel(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab, bias=False)
        self.post_init()

    @staticmethod
    def _normalize_checkpoint_state_dict(state_dict):
        mapped = {}
        for name, tensor in state_dict.items():
            key = checkpoint_key(name)
            if key in mapped:
                raise ValueError(f"Multiple Voxtral Realtime checkpoint tensors map to {key!r}")
            mapped[key] = tensor
        return mapped

    def get_input_embeddings(self):
        return self.model.language_model.token_embedding

    def get_audio_features(self, input_features, stream=None):
        if input_features.ndim != 3 or input_features.shape[1] != self.config.audio_config.num_mel_bins:
            raise ValueError("Expected audio features with shape (batch, mel, time)")
        frames = self.config.audio_length_per_tok
        if input_features.shape[-1] == 0 or input_features.shape[-1] % frames:
            raise ValueError(f"Expected complete audio steps of {frames} mel frames")
        return self.model.multi_modal_projector(self.model.audio_tower(input_features, stream))

    def _delay_embedding(self, inputs, num_delay_tokens):
        delay = self.config.default_num_delay_tokens if num_delay_tokens is None else num_delay_tokens
        half_width = inputs.shape[-1] // 2
        exponent = -math.log(10000.0) * torch.arange(half_width, device=inputs.device, dtype=torch.float32) / half_width
        angle = exponent.exp().to(inputs.dtype) * torch.as_tensor(delay, device=inputs.device, dtype=inputs.dtype)
        return torch.cat((angle.cos(), angle.sin())).unsqueeze(0)

    @can_return_tuple
    def forward(self, input_ids=None, input_features=None, attention_mask=None, position_ids=None,
                cache=None, inputs_embeds=None, num_delay_tokens=None, use_cache=None, logits_to_keep=0,
                audio_embeddings=None, labels=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        if input_features is not None and audio_embeddings is not None:
            raise ValueError("Supply one audio representation")
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)
        if input_features is not None:
            audio_embeddings = self.get_audio_features(input_features)
        if audio_embeddings is not None:
            if audio_embeddings.shape != inputs_embeds.shape:
                raise ValueError("Each text position requires one projected audio step")
            inputs_embeds = inputs_embeds + audio_embeddings.to(inputs_embeds)
        output = self.model.language_model(
            inputs_embeds=inputs_embeds, attention_mask=attention_mask, position_ids=position_ids,
            cache=cache, use_cache=use_cache, delay_embedding=self._delay_embedding(inputs_embeds, num_delay_tokens),
            **kwargs,
        )
        logits = self.lm_head(slice_logits_to_keep(output.last_hidden_state, logits_to_keep))
        loss = None if labels is None else self.loss_function(logits=logits, labels=labels, vocab_size=logits.shape[-1], **kwargs)
        return CausalLMOutputWithPast(loss=loss, logits=logits, cache=output.cache, hidden_states=output.hidden_states,
                                      attentions=output.attentions)

    def prepare_inputs_for_generation(self, input_ids, audio_embeddings=None, **kwargs):
        inputs = super().prepare_inputs_for_generation(input_ids, **kwargs)
        cache = inputs.get("cache")
        # Sliding caches retain only nearby keys but report the absolute consumed length.
        start = 0 if cache is None else cache.get_seq_length()
        length = inputs["input_ids"].shape[-1]
        inputs["audio_embeddings"] = audio_embeddings[:, start:start + length]
        return inputs

    @torch.no_grad()
    def generate(self, inputs=None, *, input_features=None, **kwargs):
        if input_features is None:
            raise ValueError("Voxtral Realtime transcription requires input_features")
        input_ids = inputs if inputs is not None else kwargs.get("input_ids")
        if input_ids is None:
            raise ValueError("Use the Voxtral Realtime processor to prepare input_ids")
        audio = self.get_audio_features(input_features)
        remaining = audio.shape[1] - input_ids.shape[-1]
        if remaining <= 0:
            raise ValueError("The audio must extend beyond the Voxtral Realtime prompt")
        explicit_config = kwargs.get("generation_config")
        generation_config = explicit_config or self.generation_config
        new_tokens = kwargs.get("max_new_tokens", generation_config.max_new_tokens)
        max_length = kwargs.get("max_length", None if explicit_config is None else explicit_config.max_length)
        if new_tokens is None and max_length is not None:
            new_tokens = max_length - input_ids.shape[-1]
        kwargs["max_new_tokens"] = remaining if new_tokens is None else min(new_tokens, remaining)
        if kwargs.get("num_delay_tokens") is not None:
            kwargs["num_delay_tokens"] = int(kwargs["num_delay_tokens"])
        return super().generate(inputs, audio_embeddings=audio, **kwargs)

    def generate_stream(self, chunks):
        """Yield one greedy token per speech step from an individual recording."""
        chunks = iter(chunks)
        first = next(chunks, None)
        if first is None or first["input_features"].shape[0] != 1:
            raise ValueError("Streaming requires one recording and an initial processor chunk")
        state = VoxtralRealtimeStreamState(
            audio_cache=DynamicCache(config=self.config.audio_config),
            text_cache=DynamicCache(config=self.config.text_config),
        )
        input_ids = first["input_ids"].to(self.get_input_embeddings().weight.device)
        delay = first["num_delay_tokens"]
        batch = first
        while batch is not None:
            with torch.no_grad():
                audio = self.get_audio_features(batch["input_features"], state)
                output = self(input_ids=input_ids, audio_embeddings=audio, num_delay_tokens=delay,
                              cache=state.text_cache, use_cache=True, logits_to_keep=1)
                input_ids = output.logits[:, -1].argmax(dim=-1, keepdim=True)
            yield input_ids
            if input_ids.item() == self.config.eos_token_id:
                return
            batch = next(chunks, None)


def checkpoint_key(key):
    if key.startswith("language_model.model."):
        key = "model.language_model." + key.removeprefix("language_model.model.")
    elif key.startswith(("audio_tower.", "multi_modal_projector.")):
        key = "model." + key
    elif key == "language_model.lm_head.weight":
        return "lm_head.weight"
    if key.startswith("model.audio_tower."):
        key = key.replace(".audio_tower.norm.", ".audio_tower.final_layernorm.")
        key = key.replace(".self_attn_layer_norm.", ".input_layernorm.")
        key = key.replace(".final_layer_norm.", ".post_attn_layernorm.")
    if key.startswith("model.multi_modal_projector."):
        key = key.replace(".linear_1.", ".up.").replace(".linear_2.", ".down.")
    key = key.replace(".ada_rms_norm.linear1.", ".delay_gate.gate_up_projection.")
    key = key.replace(".ada_rms_norm.linear2.", ".delay_gate.gate_down_projection.")
    return canonicalize_checkpoint_leaf(canonicalize_attn_key(key))
