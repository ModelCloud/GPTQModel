# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from math import isqrt

from torch import nn

from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import MEDIA_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..internvl_chat.modeling_intern_vit import DropPath
from ..native.internvl.modeling_internvl import (
    InternVLForConditionalGeneration,
    InternVLModel,
    InternVLVisionEncoder,
    InternVLVisionLayer,
    InternVLVisionModel,
)
from ..native.llama.modeling_llama import LlamaRMSNorm, eager_attn_forward
from ..runtime import can_return_tuple
from .checkpoint import checkpoint_key, vision_checkpoint_key
from .configuration import QianfanOCRConfig, QianfanOCRVisionConfig


class QianfanOCRVisionAttn(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        width = config.hidden_size
        self.head_dim = width // config.attn_heads
        if self.head_dim * config.attn_heads != width:
            raise ValueError(
                f"hidden_size ({width}) must be divisible by attention heads ({config.attn_heads})"
            )
        self.kv_groups = 1
        self.is_causal = False
        self.fused_qkv = nn.Linear(width, 3 * width, bias=config.attention_bias)
        self.out = nn.Linear(width, width)
        self.projection_dropout = (
            nn.Dropout(config.projection_dropout)
            if config.projection_dropout > 0
            else nn.Identity()
        )
        self.q_norm = LlamaRMSNorm(width) if config.use_qk_norm else nn.Identity()
        self.k_norm = LlamaRMSNorm(width) if config.use_qk_norm else nn.Identity()

    def project_qkv(self, hidden_states):
        query, key, value = self.fused_qkv(hidden_states).chunk(3, dim=-1)
        query = self.q_norm(query)
        key = self.k_norm(key)
        return tuple(
            projection.unflatten(-1, (-1, self.head_dim)).transpose(1, 2)
            for projection in (query, key, value)
        )

    def forward(self, hidden_states, attention_mask=None, **kwargs):
        q, k, v = self.project_qkv(hidden_states)
        attend = self.config.attention_plan.kernel or eager_attn_forward
        features, weights = attend(
            self, q, k, v, attention_mask,
            scaling=self.head_dim**-0.5,
            dropout=self.config.attention_dropout if self.training else 0.0,
            **kwargs,
        )
        return self.projection_dropout(self.out(features.flatten(2))), weights


class QianfanOCRVisionLayer(InternVLVisionLayer):
    attn_class = QianfanOCRVisionAttn

    def __init__(self, config, layer_index):
        super().__init__(config)
        rate = config.drop_path_rate * layer_index / max(1, config.layers_hidden - 1)
        self.drop_path = DropPath(rate)

    def forward(self, hidden_states):
        attn, _ = self.self_attn(self.layernorm_before(hidden_states))
        hidden_states = hidden_states + self.drop_path(attn * self.lambda_1)
        feed_forward = self.mlp(self.layernorm_after(hidden_states))
        return hidden_states + self.drop_path(self.dropout(feed_forward) * self.lambda_2)


class QianfanOCRVisionEncoder(InternVLVisionEncoder):
    def build_layer(self, config, index):
        return QianfanOCRVisionLayer(config, index)


class QianfanOCRVisionModel(InternVLVisionModel):
    config_class = QianfanOCRVisionConfig
    encoder_class = QianfanOCRVisionEncoder
    _can_record_outputs = {"hidden_states": QianfanOCRVisionLayer, "attentions": QianfanOCRVisionAttn}
    no_split_modules = ["QianfanOCRVisionLayer"]

    @staticmethod
    def _normalize_checkpoint_state_dict(state_dict):
        return {vision_checkpoint_key(key): value for key, value in state_dict.items()}


class QianfanOCRModel(InternVLModel):
    image_inputs = EncoderInputTraits("pixel_values", ("vision_feature_layer", "vision_feature_select_strategy"))

    config_class = QianfanOCRConfig
    _owns_checkpoint_key_normalization = True
    vision_class = QianfanOCRVisionModel

    @staticmethod
    def _normalize_checkpoint_state_dict(state_dict):
        return {checkpoint_key(key): value for key, value in state_dict.items()}

    @can_return_tuple
    def get_image_features(
        self, pixel_values, vision_feature_layer=None, vision_feature_select_strategy=None, **kwargs,
    ):
        layer = self.config.vision_feature_layer if vision_feature_layer is None else vision_feature_layer
        strategy = vision_feature_select_strategy or self.config.vision_feature_select_strategy
        if strategy != "default":
            raise ValueError("Qianfan-OCR requires spatial image patches without the class token.")
        if isinstance(layer, (list, tuple)):
            if len(layer) != 1:
                raise ValueError("Qianfan-OCR's projector accepts one vision layer.")
            layer = layer[0]

        if layer != -1:
            kwargs["output_hidden_states"] = True
        patches = self.vision_tower.get_input_embeddings().projection
        image = self.vision_tower(
            pixel_values=pixel_values.to(dtype=patches.weight.dtype), return_dict=True, **kwargs,
        )
        features = image.last_hidden_state if layer == -1 else image.hidden_states[layer]
        features = features[:, 1:]
        side = isqrt(features.shape[1])
        factor = int(1 / self.config.downsample_ratio)
        height, width = pixel_values.shape[-2:]
        patch_height, patch_width = self.config.vision_config.patch_size
        if height // patch_height != width // patch_width or side % factor:
            raise ValueError("Qianfan-OCR requires square image tiles aligned to its projector downsampling factor.")
        packed = self.pixel_shuffle(features.reshape(features.size(0), side, side, -1), self.config.downsample_ratio)
        image.pooler_output = self.multi_modal_projector(packed.flatten(1, 2))
        return image


class QianfanOCRForConditionalGeneration(InternVLForConditionalGeneration):
    forward_traits = MEDIA_FORWARD
    text_traits = PAGED_TEXT
    config_class = QianfanOCRConfig
    _owns_checkpoint_key_normalization = True
    decoder_type = QianfanOCRModel
    _normalize_checkpoint_state_dict = staticmethod(QianfanOCRModel._normalize_checkpoint_state_dict)
