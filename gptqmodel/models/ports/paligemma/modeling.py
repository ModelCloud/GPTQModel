# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""PaliGemma image prefixes over native SigLIP and Gemma decoders."""

import torch
from torch import nn

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import ForwardTraits
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..configuration import ModelingConfig
from ..model_entry import TypedModelBase
from ..native.auto import NativeConfig
from ..native.decoder_forward import layer_type_masks
from ..native.deepseek_vl.modeling_deepseek_vl import ImageTokenDecoder, ImageTokenGeneration
from ..native.gemma.modeling_gemma import GemmaModel
from ..native.gemma2.modeling_gemma2 import Gemma2Model
from ..native.siglip.configuration_siglip import SiglipVisionConfig
from ..native.siglip.modeling_siglip import SiglipVisionModel
from ..runtime import (
    GenerationMixin,
    MultimodalBaseModelOutputWithPast,
    MultimodalCausalLMOutputWithPast,
    SubConfigSpec,
    create_causal_mask,
    slice_logits_to_keep,
)


class PaliGemmaConfig(ModelingConfig):
    model_type = "paligemma"
    attribute_map = {"image_token_id": "image_token_index"}
    sub_configs_defaults = {
        "vision_config": SubConfigSpec(SiglipVisionConfig, init_kwargs={"vision_use_head": False}),
        "text_config": SubConfigSpec(NativeConfig, model_type="gemma"),
    }
    vision_config: SiglipVisionConfig | dict | None = None
    text_config: ModelingConfig | dict | None = None
    image_token_index: int = 257152
    tie_word_embeddings: bool = True
    pad_token_id: int = 0
    bos_token_id: int = 2
    eos_token_id: int = 1
    final_logit_softcapping: float | None = None

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        self.final_logit_softcapping = getattr(self.text_config, "final_logit_softcapping", self.final_logit_softcapping)


class PaliGemmaProjector(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.linear = nn.Linear(config.vision_config.hidden_size, config.text_config.hidden_size)

    def forward(self, features):
        return self.linear(features)


class PaliGemmaModelBase(TypedModelBase):
    config_class = PaliGemmaConfig
    base_model_prefix = "model"
    input_modalities = ("image", "text")
    attn_features = SDPA


class PaliGemmaModel(ImageTokenDecoder, PaliGemmaModelBase):
    image_inputs = EncoderInputTraits("pixel_values")

    output_type = MultimodalBaseModelOutputWithPast

    def __init__(self, config):
        super().__init__(config)
        self.vision_tower = SiglipVisionModel(config.vision_config)
        self.multi_modal_projector = PaliGemmaProjector(config)
        backbone = {"gemma": GemmaModel, "gemma2": Gemma2Model}[config.text_config.model_type]
        self.language_model = backbone(config.text_config)
        self.post_init()

    def get_input_embeddings(self):
        return self.language_model.get_input_embeddings()

    def get_image_features(self, pixel_values, **kwargs):
        output = self.vision_tower(pixel_values, **kwargs)
        output.pooler_output = self.multi_modal_projector(output.last_hidden_state)
        return output

    def get_placeholder_mask(self, input_ids, inputs_embeds, image_features):
        if input_ids is not None:
            return super().get_placeholder_mask(input_ids, inputs_embeds, image_features)
        embedding = self.get_input_embeddings()
        token = self.config.image_token_id
        if token >= embedding.num_embeddings:
            raise ValueError("Supply input_ids to locate out-of-vocabulary image placeholders")
        placeholder = embedding(torch.tensor(token, device=inputs_embeds.device))
        slots = (inputs_embeds == placeholder).all(-1)
        if slots.sum() * inputs_embeds.shape[-1] != image_features.numel():
            raise ValueError("Image feature count does not match the number of image tokens")
        return slots.unsqueeze(-1)

    def forward(self, input_ids=None, pixel_values=None, attention_mask=None, position_ids=None, cache=None,
                inputs_embeds=None, token_type_ids=None, use_cache=None, mm_encoder_outputs=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify either input_ids or inputs_embeds")
        image = (mm_encoder_outputs or {}).get("image")
        if pixel_values is not None:
            if image is not None:
                raise ValueError("Supply one image representation")
            image = self.get_image_features(pixel_values)
        if inputs_embeds is None:
            embedding_ids = input_ids.masked_fill(input_ids == self.config.image_token_id, self.config.pad_token_id)
            inputs_embeds = self.language_model.get_input_embeddings()(embedding_ids)
        if image is not None:
            features = image.pooler_output
            slots = self.get_placeholder_mask(input_ids, inputs_embeds, features)
            # Each prompt may consume zero or more whole images. A batch total
            # alone would allow the flattened scatter to split one across rows.
            if slots.size(0) > 1 and features.ndim == 3 and features.size(1):
                if (slots.sum(1) % features.size(1)).any():
                    raise ValueError("Each PaliGemma prompt must contain placeholders for complete images")
            inputs_embeds = inputs_embeds.masked_scatter(slots, features.to(inputs_embeds))

        past = 0 if cache is None else cache.get_seq_length()
        length = inputs_embeds.shape[1]
        if position_ids is None:
            position_ids = (torch.arange(length, device=inputs_embeds.device) + past + 1).unsqueeze(0)
        if past == 0 and (attention_mask is None or attention_mask.ndim == 2):
            if token_type_ids is None:
                prefix = torch.ones(inputs_embeds.shape[:2], dtype=torch.bool, device=inputs_embeds.device)
            else:
                prefix = token_type_ids[:, :length].eq(0)

            def prefix_attn(batch, head, query, key):
                return prefix[batch, query] & prefix[batch, key]

            settings = {"config": self.language_model.config, "inputs_embeds": inputs_embeds,
                            "attention_mask": attention_mask, "cache": cache, "or_mask_function": prefix_attn}
            layer_types = getattr(self.language_model.config, "layer_types", None)
            attention_mask = layer_type_masks(layer_types, **settings) if layer_types else create_causal_mask(**settings)
        text = self.language_model(inputs_embeds=inputs_embeds, attention_mask=attention_mask, position_ids=position_ids,
                                   cache=cache, use_cache=use_cache, **kwargs)
        return self.output_type(**text, image_outputs=image)


class PaliGemmaForConditionalGeneration(ImageTokenGeneration, PaliGemmaModelBase, GenerationMixin):
    image_inputs = EncoderInputTraits("pixel_values")

    forward_traits = ForwardTraits(attention_mask=True, position_ids=True, logits_to_keep=True, mm_encoder_outputs=True)
    text_traits = PAGED_TEXT
    decoder_type = PaliGemmaModel
    output_type = MultimodalCausalLMOutputWithPast

    def get_image_features(self, pixel_values, **kwargs):
        return self.model.get_image_features(pixel_values, **kwargs)

    def forward(self, input_ids=None, pixel_values=None, attention_mask=None, position_ids=None, cache=None,
                inputs_embeds=None, labels=None, token_type_ids=None, use_cache=None, logits_to_keep=0,
                mm_encoder_outputs=None, **kwargs):
        output = self.model(
            input_ids=input_ids, pixel_values=pixel_values, attention_mask=attention_mask, position_ids=position_ids,
            cache=cache, inputs_embeds=inputs_embeds, token_type_ids=token_type_ids, use_cache=use_cache,
            mm_encoder_outputs=mm_encoder_outputs, **kwargs,
        )
        logits = self.lm_head(slice_logits_to_keep(output.last_hidden_state, 0 if labels is not None else logits_to_keep))
        cap = self.config.final_logit_softcapping
        if cap is not None:
            logits = (logits / cap).tanh() * cap
        loss = None if labels is None else self.loss_function(logits=logits, labels=labels, vocab_size=logits.shape[-1], **kwargs)
        return self.output_type(loss=loss, logits=logits, cache=output.cache, hidden_states=output.hidden_states,
                                attentions=output.attentions, image_outputs=output.image_outputs)

    def generate(self, inputs=None, **kwargs):
        ids = kwargs.get("input_ids", inputs)
        if ids is not None and kwargs.get("token_type_ids") is None:
            kwargs["token_type_ids"] = torch.zeros_like(ids)
        return super().generate(inputs, **kwargs)

    def _update_model_kwargs_for_generation(self, outputs, model_kwargs, is_encoder_decoder=False, num_new_tokens=1):
        updated = super()._update_model_kwargs_for_generation(outputs, model_kwargs, is_encoder_decoder, num_new_tokens)
        if updated.get("token_type_ids") is not None:
            updated["token_type_ids"][:, -num_new_tokens:] = 1
        return updated

    def _prepare_position_ids_for_generation(self, inputs_tensor, model_kwargs):
        return super()._prepare_position_ids_for_generation(inputs_tensor, model_kwargs) + 1

    def prepare_inputs_for_generation(self, input_ids, **kwargs):
        inputs = super().prepare_inputs_for_generation(input_ids, **kwargs)
        cache = inputs.get("cache")
        if cache is not None and cache.get_seq_length():
            inputs.pop("pixel_values", None)
            inputs.pop("mm_encoder_outputs", None)
        return inputs


def checkpoint_key(key):
    names = {
        "language_model.model.": "model.language_model.",
        "language_model.lm_head.": "lm_head.",
        "vision_tower.vision_model.": "model.vision_tower.",
        "model.vision_tower.vision_model.": "model.vision_tower.",
        "multi_modal_projector.": "model.multi_modal_projector.",
    }
    for source, target in names.items():
        if key.startswith(source):
            key = target + key.removeprefix(source)
            break
    aliases = {
            "post_layernorm": "final_layernorm", "embed_tokens": "token_embedding",
        "q_proj": "q", "k_proj": "k", "v_proj": "v", "o_proj": "out", "out_proj": "out",
        "gate_proj": "gate", "up_proj": "up", "down_proj": "down", "fc1": "up", "fc2": "down",
        "layer_norm1": "input_layernorm", "layer_norm2": "post_attn_layernorm",
    }
    return ".".join(aliases.get(part, part) for part in key.split("."))
