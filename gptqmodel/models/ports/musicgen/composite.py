# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MusicGen and MusicGen Melody text conditioning, codec and generation."""

import torch
from torch import nn

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.execution_traits import ForwardTraits

from ..configuration import ModelingConfig
from ..model_entry import TypedModelBase
from ..runtime import GenerationMixin, SubConfigSpec
from . import MusicgenDecoderConfig, MusicgenForCausalLM, MusicgenMelodyDecoderConfig, MusicgenMelodyForCausalLM
from .codec import MusicgenCodec
from .text_encoder import MusicgenTextEncoder, text_checkpoint_key


_DEFAULT_AUDIO = {
    "audio_channels": 1, "hidden_size": 128, "codebook_size": 2048, "codebook_dim": 128,
    "sampling_rate": 32000, "target_bandwidths": [2.2], "upsampling_ratios": [8, 5, 4, 4],
    "norm_type": "weight_norm", "normalize": False, "chunk_length_s": None, "pad_mode": "reflect",
    "use_causal_conv": False, "trim_right_ratio": 1.0, "num_filters": 64, "num_lstm_layers": 2,
    "num_residual_layers": 1, "compress": 2, "dilation_growth_rate": 2, "residual_kernel_size": 3,
    "kernel_size": 7, "last_kernel_size": 7, "use_conv_shortcut": False,
}
_DEFAULT_TEXT = {
    "d_model": 768, "d_kv": 64, "d_ff": 3072, "num_heads": 12, "num_layers": 12, "vocab_size": 32128,
    "layer_norm_epsilon": 1e-6, "dropout_rate": 0.1, "relative_attention_num_buckets": 32,
    "relative_attention_max_distance": 128, "feed_forward_proj": "relu",
}


class MusicgenConfig(ModelingConfig):
    model_type = "musicgen"
    sub_configs_defaults = {"decoder": MusicgenDecoderConfig}
    decoder: MusicgenDecoderConfig | dict | None = None
    audio_encoder: dict | None = None
    text_encoder: dict | None = None
    decoder_start_token_id: int = 2048
    pad_token_id: int = 2048
    bos_token_id: int = 2048
    tie_word_embeddings: bool = False
    is_encoder_decoder: bool = True

    def get_text_config(self, decoder=False, encoder=False):
        return self.decoder


class MusicgenMelodyConfig(MusicgenConfig):
    model_type = "musicgen_melody"
    sub_configs_defaults = {"decoder": SubConfigSpec(MusicgenMelodyDecoderConfig, init_kwargs={
        "hidden_size": 1536, "num_hidden_layers": 48, "num_attention_heads": 24, "ffn_dim": 6144,
    })}
    decoder: MusicgenMelodyDecoderConfig | dict | None = None
    chroma_length: int = 235
    num_chroma: int = 12


class MusicgenForConditionalGeneration(TypedModelBase, GenerationMixin):
    forward_traits = ForwardTraits(attention_mask=True, inputs_embeds=True)
    config_class = MusicgenConfig
    decoder_class = MusicgenForCausalLM
    melody = False
    attn_features = SDPA
    base_model_prefix = ""
    _tied_weights_keys = {}
    _keys_to_ignore_on_load_unexpected = [r"^decoder\.model\.decoder\.embed_positions\.weights$"]

    def __init__(self, config):
        super().__init__(config)
        text = _DEFAULT_TEXT | (config.text_encoder or {})
        audio = _DEFAULT_AUDIO | (config.audio_encoder or {})
        self.text_encoder = MusicgenTextEncoder(text, attn_implementation=config.resolved_attn)
        self.audio_encoder = MusicgenCodec(audio)
        self.decoder = self.decoder_class(config.decoder)
        dim = config.decoder.hidden_size
        self.enc_to_dec_proj = nn.Linear(text["d_model"], dim) if text["d_model"] != dim else nn.Identity()
        if self.melody:
            self.audio_enc_to_dec_proj = nn.Linear(config.chroma, dim)
        self.post_init()

    def _apply_local_attn_implementation(self, implementation: str) -> None:
        self.text_encoder.set_attn_implementation(implementation)

    def get_encoder(self):
        return self.text_encoder

    def get_decoder(self):
        return self.decoder

    def get_input_embeddings(self):
        return self.text_encoder.token_embedding

    def _condition(self, ids, mask, features):
        if ids is None and features is None and not self.melody:
            return None, None
        text = None
        if ids is not None:
            text = self.enc_to_dec_proj(self.text_encoder(ids, mask))
            if mask is None:
                mask = torch.ones_like(ids, dtype=torch.bool)
            text = text.masked_fill(~mask[:, :, None].bool(), 0)
        if not self.melody:
            return text, mask
        if features is None:
            batch = 1 if text is None else text.shape[0]
            features = self.audio_enc_to_dec_proj.weight.new_zeros(batch, 1, self.config.chroma)
            features[..., 0] = 1
        if features.ndim != 3 or features.shape[-1] != self.config.chroma or features.shape[1] == 0:
            raise ValueError("Expected melody chroma with shape [batch, frames, chroma]")
        length = self.config.chroma_length
        repeats = (length + features.shape[1] - 1) // features.shape[1]
        features = features.repeat(1, repeats, 1)[:, :length]
        melody = self.audio_enc_to_dec_proj(features)
        if text is None:
            return melody, None
        # Melody feeds the conditioning sequence as a fixed causal prefix.
        # Padding in the text portion has already been zeroed above.
        return torch.cat((melody, text), dim=1), None

    def forward(self, input_ids=None, attention_mask=None, input_features=None, decoder_input_ids=None,
                decoder_attention_mask=None, labels=None, cache=None, use_cache=None, **kwargs):
        condition, mask = self._condition(input_ids, attention_mask, input_features)
        return self.decoder(input_ids=decoder_input_ids, attention_mask=decoder_attention_mask,
                            encoder_hidden_states=condition, encoder_attention_mask=mask,
                            labels=labels, cache=cache, use_cache=use_cache, **kwargs)

    @torch.no_grad()
    def generate(self, inputs=None, *, input_ids=None, attention_mask=None, input_features=None, input_values=None,
                 decoder_input_ids=None, decoder_attention_mask=None, generation_config=None, return_audio_codes=False,
                 **kwargs):
        ids = inputs if input_ids is None else input_ids
        condition, mask = self._condition(ids, attention_mask, input_features)
        config = generation_config or self.generation_config
        guidance = kwargs.get("guidance_scale", config.guidance_scale)
        codebooks = self.config.decoder.codebooks
        channels = self.config.decoder.audio_channels
        if input_values is not None:
            if decoder_input_ids is not None or self.melody:
                raise ValueError("Use either audio continuation or decoder_input_ids for MusicGen, or chroma for Melody")
            if input_values.shape[1] != channels or codebooks % channels:
                raise ValueError("Audio channels and codebooks must match the decoder")
            if channels == 1:
                decoder_input_ids = self.audio_encoder.encode(input_values, codebooks)
            else:
                sides = [self.audio_encoder.encode(input_values[:, i:i + 1], codebooks // channels)
                         for i in range(channels)]
                decoder_input_ids = torch.stack(sides, dim=2).flatten(1, 2)
            start = decoder_input_ids.new_full((*decoder_input_ids.shape[:2], 1), self.config.decoder.pad_token_id)
            decoder_input_ids = torch.cat((start, decoder_input_ids), dim=-1)
        if condition is not None and guidance is not None and guidance > 1:
            null = torch.zeros_like(condition)
            null_mask = torch.zeros_like(mask) if mask is not None else None
            if self.melody:
                null_features = condition.new_zeros(condition.shape[0], 1, self.config.chroma)
                null_features[..., 0] = 1
                null[:, :self.config.chroma_length] = self.audio_enc_to_dec_proj(null_features)
            condition = torch.cat((condition, null), dim=0)
            if mask is not None:
                mask = torch.cat((mask, null_mask), dim=0)
        if decoder_input_ids is not None:
            decoder_input_ids = decoder_input_ids.reshape(-1, decoder_input_ids.shape[-1])
        if decoder_attention_mask is not None:
            kwargs["attention_mask"] = decoder_attention_mask
        generated = self.decoder.generate(
            input_ids=decoder_input_ids, generation_config=config,
            encoder_hidden_states=condition, encoder_attention_mask=mask, **kwargs,
        )
        codes = generated if isinstance(generated, torch.Tensor) else generated.sequences
        if return_audio_codes:
            return codes
        waves = self.audio_encoder.decode(codes) if channels == 1 else torch.cat(
            [self.audio_encoder.decode(codes[:, i::channels]) for i in range(channels)], dim=1
        )
        if isinstance(generated, torch.Tensor):
            return waves
        generated.sequences = waves
        return generated


class MusicgenMelodyForConditionalGeneration(MusicgenForConditionalGeneration):
    config_class = MusicgenMelodyConfig
    decoder_class = MusicgenMelodyForCausalLM
    melody = True


def checkpoint_key(key):
    if key.startswith("text_encoder."):
        return text_checkpoint_key(key)
    if key.startswith("decoder."):
        aliases = {"embed_tokens": "token_embedding", "q_proj": "q", "k_proj": "k", "v_proj": "v",
                   "out_proj": "out", "encoder_attn": "cross_attn", "encoder_attn_layer_norm": "cross_attn_layer_norm",
                   "fc1": "up", "fc2": "down", "final_layer_norm": "final_layernorm"}
        return ".".join(aliases.get(part, part) for part in key.split("."))
    return key
