# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Gemma 3n image/audio conditional generation with per-request paged text KV."""

from types import SimpleNamespace

import torch
from torch import nn

from .gemma3n import StandaloneGemma3nText
from .gemma3n_media import (
    AudioTower,
    Gemma3nAudioAttention,
    Gemma3nAudioRelativePositionEmbedding,
    Gemma3nMultimodalEmbedder,
    MediaInputs,
    _ClippedAudioModule,
)
from .llava import _ImageTokenDecoder


class _MobileNet(nn.Module):
    def __init__(self, config):
        super().__init__()
        try:
            import timm
        except ModuleNotFoundError as error:
            if error.name != "timm":
                raise
            raise ImportError("Gemma 3n multimodal checkpoints require gptqmodel-torch[gemma3n]") from error
        options = config.model_args or {}
        if not timm.is_model(config.architecture) or "checkpoint_path" in options:
            raise ValueError(
                "Gemma 3n must build its vision tower with a registered timm architecture and checkpoint-owned weights"
            )
        self.timm_model = timm.create_model(config.architecture, pretrained=False, num_classes=0, **options)

    def forward(self, pixel_values, **kwargs):
        features = self.timm_model.forward_features(pixel_values.to(next(self.parameters())))
        return SimpleNamespace(last_hidden_state=features)


class _AudioEncoder(AudioTower, nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.build_audio(config)

    def forward(self, audio_mel, audio_mel_mask, **kwargs):
        features, mask = self.encode_audio(
            audio_mel.to(self.subsample_conv_projection.conv_0.conv.weight), audio_mel_mask
        )
        return SimpleNamespace(last_hidden_state=features, audio_mel_mask=mask)


class _Backbone(MediaInputs, nn.Module):
    def get_input_embeddings(self):
        return self.language_model.embed_tokens


class StandaloneGemma3n(_ImageTokenDecoder):
    vision_options = frozenset({"input_features", "input_features_mask", "token_type_ids", "mm_token_type_ids"})

    def __init__(self, config):
        super().__init__()
        if config.get("model_type") != "gemma3n" or config.get("architectures") not in (
            None,
            [],
            ["Gemma3nForConditionalGeneration"],
        ):
            raise ValueError("Expected a Gemma3nForConditionalGeneration checkpoint")
        self.config = config.copy()
        self.model = _Backbone()
        text = {
            **config.get("text_config", {}),
            "model_type": "gemma3n_text",
            "quantization_config": config["quantization_config"],
        }
        decoder = self._attach_decoder(text, StandaloneGemma3nText)
        self._normalize_text = decoder.normalize_checkpoint_index
        self._lookup_tokens = decoder.lookup_per_layer_inputs
        self._init_text_buffers = decoder.initialize_runtime_buffers
        self.tied_weights = decoder.config["tie_word_embeddings"]
        vision = SimpleNamespace(
            **{
                "model_args": None,
                "architecture": "mobilenetv5_300m_enc",
                "hidden_size": 2048,
                "vocab_offset": 262144,
                "vocab_size": 128,
                "rms_norm_eps": 1e-6,
                **config.get("vision_config", {}),
            }
        )
        audio = SimpleNamespace(
            **{
                "hidden_size": 1536,
                "vocab_offset": 262272,
                "vocab_size": 128,
                "rms_norm_eps": 1e-6,
                "input_feat_size": 128,
                "gradient_clipping": 1e10,
                "conf_attention_chunk_size": 12,
                "conf_attention_context_left": 13,
                "conf_attention_context_right": 0,
                "conf_attention_logit_cap": 50.0,
                "conf_num_attention_heads": 8,
                "conf_num_hidden_layers": 12,
                "conf_conv_kernel_size": 5,
                "conf_reduction_factor": 4,
                "conf_residual_weight": 0.5,
                "sscp_conv_channel_size": [128, 32],
                "sscp_conv_group_norm_eps": 1e-3,
                "sscp_conv_kernel_size": [[3, 3], [3, 3]],
                "sscp_conv_stride_size": [[2, 2], [2, 2]],
                **config.get("audio_config", {}),
            }
        )
        self.model.config = SimpleNamespace(
            **{
                "vision_soft_tokens_per_image": 256,
                "audio_soft_tokens_per_image": 188,
                "image_token_id": 262145,
                "audio_token_id": 262273,
                **config,
                "vision_config": vision,
                "audio_config": audio,
                "text_config": SimpleNamespace(**decoder.config),
            }
        )
        self.model.vision_tower = _MobileNet(vision)
        self.model.audio_tower = _AudioEncoder(audio)
        self.model.embed_vision = Gemma3nMultimodalEmbedder(vision, self.model.config.text_config)
        self.model.embed_audio = Gemma3nMultimodalEmbedder(audio, self.model.config.text_config)
        self.eval()

    def normalize_checkpoint_index(self, index):
        return self._normalize_text(index, prefix="model.language_model.layers.")

    def initialize_runtime_buffers(self, device):
        self._init_text_buffers(device)
        for module in self.model.audio_tower.modules():
            if isinstance(module, _ClippedAudioModule):
                module.gradient_clipping = torch.tensor(module.clip_value, device=device)
            elif isinstance(module, Gemma3nAudioAttention):
                module.q_scale = torch.tensor(module.query_scale(), device=device)
                module.softcap = torch.tensor(module.cap, device=device)
                module.local_causal_valid_mask = module.window_mask(device)
            elif isinstance(module, Gemma3nAudioRelativePositionEmbedding):
                module.inv_timescales = module.timescales(device).to(self.dtype)

    def continuous_dispatch(self, **kwargs):
        dispatcher = super().continuous_dispatch(**kwargs)
        dispatcher.forward = self
        return dispatcher

    def forward(
        self,
        input_ids=None,
        *,
        pixel_values=None,
        input_features=None,
        input_features_mask=None,
        inputs_embeds=None,
        per_layer_inputs=None,
        mm_encoder_outputs=None,
        token_type_ids=None,
        mm_token_type_ids=None,
        **kwargs,
    ):
        inputs_embeds, per_layer_inputs, _, _ = self.model.prepare_modalities(
            self._lookup_tokens,
            input_ids,
            inputs_embeds,
            per_layer_inputs,
            pixel_values,
            input_features,
            input_features_mask,
            mm_encoder_outputs,
        )
        return self._text_forward(inputs_embeds=inputs_embeds, per_layer_inputs=per_layer_inputs, **kwargs)
