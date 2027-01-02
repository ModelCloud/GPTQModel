# SPDX-License-Identifier: Apache-2.0
"""Aria vision encoder, learned cross-attention projector and routed text decoder."""

import torch
from torch import nn

from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import MEDIA_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..aria_text import AriaTextConfig, AriaTextModel
from ..configuration import ModelingConfig
from ..native.llava.modeling_llava import LlavaForConditionalGeneration, LlavaModel, LlavaModelBase
from ..native.smolvlm.configuration_smolvlm import SmolVLMVisionConfig
from ..native.smolvlm.modeling_smolvlm import SmolVLMVisionTransformer
from ..runtime import (
    MultimodalBaseModelOutputWithPast,
    MultimodalCausalLMOutputWithPast,
    can_return_tuple,
    slice_logits_to_keep,
)
from ..runtime import initialization as init


class AriaVisionConfig(SmolVLMVisionConfig):
    model_type = "idefics3_vision"


class AriaConfig(ModelingConfig):
    model_type = "aria"
    sub_configs = {"vision_config": AriaVisionConfig, "text_config": AriaTextConfig}
    vision_config: dict | AriaVisionConfig | None = None
    text_config: dict | AriaTextConfig | None = None
    vision_feature_layer: int = -1
    projector_patch_to_query_dict: dict | None = None
    image_token_index: int = 9
    initializer_range: float = 0.02
    tie_word_embeddings: bool = False
    attribute_map = {"image_token_id": "image_token_index"}

    def __post_init__(self, **kwargs):
        for name, cls in self.sub_configs.items():
            value = getattr(self, name)
            if value is None or isinstance(value, dict):
                setattr(self, name, cls(**(value or {})))
        sizes = self.projector_patch_to_query_dict or {1225: 128, 4900: 256}
        self.projector_patch_to_query_dict = {int(k): int(v) for k, v in sizes.items()}
        self.max_value_projector_patch_to_query_dict = max(self.projector_patch_to_query_dict.values())
        super().__post_init__(**kwargs)


class _CrossAttn(nn.Module):
    def __init__(self, config):
        super().__init__()
        size = config.hidden_size
        self.layer_norm = nn.LayerNorm(size)
        self.layer_norm_kv = nn.LayerNorm(size)
        self.q = nn.Linear(size, size, bias=False)
        self.k = nn.Linear(size, size, bias=False)
        self.v = nn.Linear(size, size, bias=False)
        self.multihead_attn = nn.MultiheadAttention(size, config.attn_heads, batch_first=True)
        self.linear = nn.Linear(size, size)

    def forward(self, queries, features, padding_mask):
        q = self.q(self.layer_norm(queries))
        memory = self.layer_norm_kv(features)
        content, _ = self.multihead_attn(q, self.k(memory), self.v(memory), key_padding_mask=padding_mask)
        return self.linear(content)


class _ProjectorMLP(nn.Module):
    def __init__(self, input_size, text_size):
        super().__init__()
        self.linear_in = nn.Linear(input_size, text_size, bias=False)
        self.linear_out = nn.Linear(text_size, text_size, bias=False)
        self.act = ACT2FN["gelu_new"]

    def forward(self, x):
        return self.linear_out(self.act(self.linear_in(x)))


class _AriaProjector(nn.Module):
    def __init__(self, config):
        super().__init__()
        size = config.vision_config.hidden_size
        self.query = nn.Parameter(torch.empty(config.max_value_projector_patch_to_query_dict, size))
        self.cross_attn = _CrossAttn(config.vision_config)
        self.layer_norm = nn.LayerNorm(size)
        self.feed_forward = _ProjectorMLP(size, config.text_config.hidden_size)
        self.query_counts = config.projector_patch_to_query_dict

    def forward(self, features, patch_mask):
        patches = features.shape[1]
        if patches not in self.query_counts:
            raise ValueError(f"No Aria projector query count configured for {patches} patches")
        queries = self.query[: self.query_counts[patches]].expand(features.shape[0], -1, -1)
        mask = None if patch_mask is None else ~patch_mask.flatten(1)
        return self.feed_forward(self.layer_norm(self.cross_attn(queries, features, mask)))


class AriaModel(LlavaModelBase):
    image_inputs = EncoderInputTraits("pixel_values", ("pixel_mask", "vision_feature_layer"))

    config_class = AriaConfig
    get_placeholder_mask = LlavaModel.get_placeholder_mask
    no_split_modules = ["AriaTextDecoderLayer", "SmolVLMEncoderLayer"]
    # Routed experts live in aria_text; match Transformers' module-level heuristic.
    supports_experts = True

    def __init__(self, config):
        super().__init__(config)
        self.vision_tower = SmolVLMVisionTransformer(config.vision_config)
        self.multi_modal_projector = _AriaProjector(config)
        self.language_model = AriaTextModel(config.text_config)
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, _AriaProjector):
            init.normal_(module.query, std=self.config.initializer_range)

    def get_image_features(self, pixel_values, pixel_mask=None, vision_feature_layer=None, **kwargs):
        patch_mask = None
        if pixel_mask is not None:
            p = self.config.vision_config.patch_size
            patch_mask = pixel_mask.bool().unfold(1, p, p).unfold(2, p, p).any(-1).any(-1)
        layer = self.config.vision_feature_layer if vision_feature_layer is None else vision_feature_layer
        capture = kwargs.get("output_hidden_states") or [layer]
        outputs = self.vision_tower(
            pixel_values, patch_attention_mask=patch_mask, output_hidden_states=capture, return_dict=True
        )
        outputs.pooler_output = self.multi_modal_projector(outputs.hidden_states[layer], patch_mask)
        return outputs

    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        pixel_values=None,
        pixel_mask=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        vision_feature_layer=None,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.language_model.token_embedding(input_ids)
        image = (mm_encoder_outputs or {}).get("image")
        if pixel_values is not None:
            if image is not None:
                raise ValueError("Supply pixel_values or precomputed image features")
            image = self.get_image_features(pixel_values, pixel_mask, vision_feature_layer)
        if image is not None:
            features = image.pooler_output.to(inputs_embeds)
            mask = self.get_placeholder_mask(input_ids, inputs_embeds, features.flatten(0, 1))
            inputs_embeds = inputs_embeds.masked_scatter(mask, features)
        out = self.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )
        return MultimodalBaseModelOutputWithPast(**out, image_outputs=image)


class AriaForConditionalGeneration(LlavaForConditionalGeneration):
    image_inputs = EncoderInputTraits("pixel_values", ("pixel_mask", "vision_feature_layer"))

    forward_traits = MEDIA_FORWARD
    text_traits = PAGED_TEXT
    config_class = AriaConfig
    no_split_modules = AriaModel.no_split_modules
    supports_experts = True

    def __init__(self, config):
        LlavaModelBase.__init__(self, config)
        self.model = AriaModel(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab, bias=False)
        self.post_init()

    def get_image_features(self, pixel_values, pixel_mask=None, vision_feature_layer=None, **kwargs):
        return self.model.get_image_features(pixel_values, pixel_mask, vision_feature_layer, **kwargs)

    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        pixel_values=None,
        pixel_mask=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        out = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            pixel_mask=pixel_mask,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )
        logits = self.lm_head(slice_logits_to_keep(out.last_hidden_state, logits_to_keep))
        loss = (
            None
            if labels is None
            else self.loss_function(
                logits=logits, labels=labels, vocab_size=self.config.text_config.vocab, **kwargs
            )
        )
        return MultimodalCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=out.cache,
            hidden_states=out.hidden_states,
            attentions=out.attentions,
            image_outputs=out.image_outputs,
        )
