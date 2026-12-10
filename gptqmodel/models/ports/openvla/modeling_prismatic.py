# SPDX-FileCopyrightText: 2024 Moo Jin Kim, Karl Pertsch, Siddharth Karamcheti
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: MIT
"""OpenVLA vision-language-action model.

Adapted from github.com/openvla/openvla@c8f03f48af692657d3060c19588038c7220e9af9
(prismatic/extern/hf) for checkpoint openvla/openvla-7b@47a0ec7fc4ec123775a391911046cf33cf9ed83f.
"""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from transformers import GenerationMixin
from transformers.cache_utils import DynamicCache
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.utils.deprecation import deprecate_kwarg

from gptqmodel_torch.openvla_ops import (
    PrismaticProjector,
    action_bounds,
    action_prompt,
    action_stats,
    cached_visual_mask,
    expand_visual_prompt,
    insert_visual_tokens,
    unnormalize_action,
)

from ....utils.dependency import require_timm_version
from ...dispatch import is_dispatch_cache
from ..model_entry import TypedPreTrainedModel
from .configuration_prismatic import OpenVLAConfig, PrismaticConfig


class _ScaleFactor(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.scale_factor = source.gamma
        self.inplace = source.inplace

    def forward(self, inputs):
        return inputs.mul_(self.scale_factor) if self.inplace else inputs * self.scale_factor


class PrismaticVisionBackbone(nn.Module):
    def __init__(self, config):
        super().__init__()
        timm = require_timm_version()
        from timm.layers import LayerScale

        self.use_fused_vision_backbone = config.use_fused_vision_backbone
        self.embed_dim = 0
        for i, name in enumerate(("featurizer", "fused_featurizer")[:len(config.timm_model_ids)]):
            model = timm.create_model(
                config.timm_model_ids[i], pretrained=False, num_classes=0,
                img_size=config.image_sizes[i], act_layer=config.timm_override_act_layers[i],
                **config.vision_backbone_kwargs[i],
            )
            # The released checkpoint calls LayerScale's parameter scale_factor, not gamma.
            for module in list(model.modules()):
                for child_name, child in list(module.named_children()):
                    if isinstance(child, LayerScale):
                        setattr(module, child_name, _ScaleFactor(child))
            setattr(self, name, model)
            self.embed_dim += model.embed_dim

    @staticmethod
    def _patches(model, pixels):
        # timm 1.x returns a list; the original tuple-only unwrapping is insufficient.
        return model.get_intermediate_layers(pixels, n={len(model.blocks) - 2})[0]

    def forward(self, pixel_values):
        channels = 6 if self.use_fused_vision_backbone else 3
        if pixel_values.ndim != 4 or pixel_values.shape[1] != channels:
            raise ValueError(f"OpenVLA expects BCHW images with {channels} channels")
        if not self.use_fused_vision_backbone:
            return self._patches(self.featurizer, pixel_values)
        first, second = pixel_values.split(3, dim=1)
        return torch.cat((self._patches(self.featurizer, first),
                          self._patches(self.fused_featurizer, second)), dim=-1)


@dataclass
class PrismaticCausalLMOutputWithPast(CausalLMOutputWithPast):
    projector_features: torch.Tensor | None = None


class PrismaticForConditionalGeneration(TypedPreTrainedModel, GenerationMixin):
    config_class = PrismaticConfig
    base_model_prefix = ""
    main_input_name = "input_ids"
    _supports_sdpa = True
    _no_split_modules = ["PrismaticProjector", "LlamaDecoderLayer", "MistralDecoderLayer", "PhiDecoderLayer"]
    _skip_keys_device_placement = ["cache"]

    def __init__(self, config):
        super().__init__(config)
        from ..native.llama.modeling_llama import LlamaForCausalLM
        from ..native.mistral.modeling_mistral import MistralForCausalLM
        from ..native.phi.modeling_phi import PhiForCausalLM

        self.vision_backbone = PrismaticVisionBackbone(config)
        self.projector = PrismaticProjector(config.use_fused_vision_backbone,
                                            self.vision_backbone.embed_dim, config.text_config.hidden_size)
        classes = {"llama": LlamaForCausalLM, "mistral": MistralForCausalLM, "phi": PhiForCausalLM}
        self.language_model = classes[config.text_config.model_type]._from_config(
            config.text_config, attn_implementation=config._attn_implementation,
        )
        if config.text_config.model_type == "phi":
            # Phi runs attention and the MLP in parallel from one norm, so the
            # shared norm cannot absorb a scale for either branch alone, the
            # attention output never feeds `fc1`, and GELU separates fc1/fc2.
            # Only `v_proj -> dense` is an AWQ fold (same flags as `phi.py`).
            attention = ("q_proj:0:in=x", "k_proj:0:in=x", "v_proj:0:in=x", "dense:1:nosrc")
            if config.text_config.qk_layernorm:
                # Per-head q/k norms are not on the value path; declared first
                # so they do not interrupt the `v_proj -> dense` fold.
                attention = ("q_layernorm:!", "k_layernorm:!") + attention
            self.gptqmodel_effective_module_tree = [
                "language_model", "model", "layers", "#", {
                    "input_layernorm": ("input_layernorm:!:nosrc",),
                    "self_attn": attention,
                    "mlp": ("fc1:0:nosrc", "fc2:1"),
                },
            ]
        self.vocab_size = config.text_config.vocab
        self.pad_token_id = config.pad_token_id
        self.post_init()

    def get_input_embeddings(self):
        return self.language_model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.language_model.set_input_embeddings(value)

    def get_output_embeddings(self):
        return self.language_model.get_output_embeddings()

    def set_output_embeddings(self, new_embeddings):
        self.language_model.set_output_embeddings(new_embeddings)

    def get_decoder(self):
        return self.language_model.get_decoder()

    def set_decoder(self, decoder):
        self.language_model.set_decoder(decoder)

    def resize_token_embeddings(self, new_num_tokens=None, pad_to_multiple_of=None, mean_resizing=True, **kwargs):
        embedding = self.language_model.resize_token_embeddings(
            new_num_tokens, pad_to_multiple_of, mean_resizing=mean_resizing, **kwargs,
        )
        self.config.text_config.vocab = embedding.num_embeddings
        self.vocab_size = embedding.num_embeddings
        return embedding

    def _multimodal_inputs(self, input_ids, inputs_embeds, pixel_values, attention_mask, labels, position_ids):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("OpenVLA requires exactly one of input_ids and inputs_embeds")
        embeddings = self.get_input_embeddings()(input_ids) if inputs_embeds is None else inputs_embeds
        features = self.projector(self.vision_backbone(pixel_values))
        embeddings, attention_mask, position_ids = expand_visual_prompt(
            embeddings, features, attention_mask, position_ids,
        )
        if labels is not None:
            labels = insert_visual_tokens(labels, labels.new_full(features.shape[:2], -100))
        return embeddings, attention_mask, labels, position_ids, features

    _cached_mask = staticmethod(cached_visual_mask)

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(self, input_ids=None, attention_mask=None, pixel_values=None, labels=None,
                inputs_embeds=None, cache=None, use_cache=None, output_attentions=None,
                output_hidden_states=None, output_projector_features=None, return_dict=None,
                position_ids=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("OpenVLA requires exactly one of input_ids and inputs_embeds")
        if cache is not None and not isinstance(cache, DynamicCache) and not is_dispatch_cache(cache):
            raise ValueError("OpenVLA currently supports native DynamicCache only")
        cached = cache is not None and cache.get_seq_length() > 0
        features = None
        if cached:
            length = input_ids.shape[1] if input_ids is not None else inputs_embeds.shape[1]
            attention_mask = self._cached_mask(attention_mask, cache, length)
        elif pixel_values is not None:
            inputs_embeds, attention_mask, labels, position_ids, features = self._multimodal_inputs(
                input_ids, inputs_embeds, pixel_values, attention_mask, labels, position_ids,
            )
            input_ids = None
        result = self.language_model(
            input_ids=input_ids, inputs_embeds=inputs_embeds, attention_mask=attention_mask,
            labels=labels, cache=cache, position_ids=position_ids,
            use_cache=(self.config.text_config.use_cache if use_cache is None else use_cache) and not self.training,
            output_attentions=output_attentions, output_hidden_states=output_hidden_states, return_dict=True,
            **kwargs,
        )
        if features is not None and result.past_key_values is not None:
            result.past_key_values.prismatic_patch_count = features.shape[1]
        output = PrismaticCausalLMOutputWithPast(
            loss=result.loss, logits=result.logits, past_key_values=result.past_key_values,
            hidden_states=result.hidden_states, attentions=result.attentions,
            projector_features=features if output_projector_features else None,
        )
        return output if (self.config.return_dict if return_dict is None else return_dict) else output.to_tuple()

    @torch.no_grad()
    def generate(self, input_ids=None, pixel_values=None, attention_mask=None, inputs_embeds=None, **kwargs):
        past = kwargs.get("past_key_values")
        patches = getattr(past, "prismatic_patch_count", 0)
        if past is not None and not isinstance(past, DynamicCache):
            raise ValueError("OpenVLA currently supports native DynamicCache only")
        if past is not None and past.get_seq_length():
            length = input_ids.shape[1] if input_ids is not None else inputs_embeds.shape[1]
            attention_mask = self._cached_mask(attention_mask, past, length)
        elif pixel_values is not None:
            if attention_mask is None:
                shape = input_ids.shape if input_ids is not None else inputs_embeds.shape[:2]
                device = input_ids.device if input_ids is not None else inputs_embeds.device
                attention_mask = torch.ones(shape, dtype=torch.long, device=device)
            inputs_embeds, attention_mask, _, _, features = self._multimodal_inputs(
                input_ids, inputs_embeds, pixel_values, attention_mask, None, None,
            )
            patches = features.shape[1]
        # Native generation owns positions, image-expanded masks and per-request caches.
        generation_config = deepcopy(kwargs.pop("generation_config", None) or self.generation_config)
        kwargs = generation_config.update(**kwargs)
        result = self.language_model.generate(
            input_ids=input_ids, inputs_embeds=inputs_embeds, attention_mask=attention_mask,
            generation_config=generation_config, **kwargs,
        )
        cache = getattr(result, "past_key_values", past)
        if cache is not None and patches:
            cache.prismatic_patch_count = patches
        return result


class OpenVLAForActionPrediction(PrismaticForConditionalGeneration):
    config_class = OpenVLAConfig

    def __init__(self, config):
        super().__init__(config)
        self.norm_stats = config.norm_stats
        self.bins = np.linspace(-1, 1, config.n_action_bins)
        self.bin_centers = (self.bins[:-1] + self.bins[1:]) / 2
        self.vocab_size = config.text_config.vocab - config.pad_to_multiple_of

    def get_action_stats(self, unnorm_key=None):
        return action_stats(self.norm_stats, unnorm_key)

    def get_action_dim(self, unnorm_key=None):
        return len(self.get_action_stats(unnorm_key)["q01"])

    @torch.no_grad()
    def predict_action(self, input_ids=None, unnorm_key=None, **kwargs):
        vocab_size = self.config.text_config.vocab
        mask = kwargs.pop("attention_mask", None)
        input_ids, mask = action_prompt(input_ids, mask, vocab_size)
        bounds = action_bounds(self.get_action_stats(unnorm_key))
        count = bounds[0].numel()
        generated = self.generate(input_ids, attention_mask=mask, max_new_tokens=count, **kwargs)
        if not torch.is_tensor(generated) or generated.size(1) != input_ids.size(1) + count:
            raise ValueError("OpenVLA generation ended before producing a complete action")
        return unnormalize_action(
            generated[0, -count:], torch.from_numpy(self.bin_centers),
            vocab_size - self.config.pad_to_multiple_of, bounds,
        ).numpy()
