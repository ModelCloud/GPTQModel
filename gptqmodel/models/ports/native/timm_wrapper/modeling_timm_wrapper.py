# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Adapt native image backbones to the checkpoint wrapper interface."""

from dataclasses import dataclass

import torch

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.execution_traits import Objective

from ...runtime import ImageClassifierOutput, ModelOutput, can_return_tuple
from ..auto import NativeModelBase
from .backbones import build_backbone
from .configuration_timm_wrapper import TimmWrapperConfig


@dataclass
class TimmWrapperModelOutput(ModelOutput):
    last_hidden_state: torch.Tensor
    pooler_output: torch.Tensor | None = None
    hidden_states: tuple[torch.Tensor, ...] | None = None
    attentions: tuple[torch.Tensor, ...] | None = None


class TimmWrapperModelBase(NativeModelBase):
    config_class = TimmWrapperConfig
    base_model_prefix = "timm_model"
    main_input_name = "pixel_values"
    input_modalities = ("image",)
    model_tags = ["timm"]
    no_split_modules = ["TimmWrapperModel"]
    attn_features = SDPA
    accepts_loss_kwargs = False

    def _build_backbone(self, num_classes):
        self.timm_model = build_backbone(self.config.architecture, num_classes, self.config.model_args or {})
        self.supports_gradient_checkpointing = self.timm_model.supports_activation_checkpointing
        self.post_init()

    def activation_checkpointing_enable(self, *args, **kwargs):
        if not self.supports_gradient_checkpointing:
            raise ValueError("This timm model does not implement gradient checkpointing.")
        self.timm_model.set_grad_checkpointing(True)

    def activation_checkpointing_disable(self):
        if self.supports_gradient_checkpointing:
            self.timm_model.set_grad_checkpointing(False)

    def get_input_embeddings(self):
        return None

    def set_input_embeddings(self, value):
        raise NotImplementedError("TimmWrapper models do not own token embeddings and cannot set them.")

    def load_state_dict(self, state_dict, *args, **kwargs):
        if state_dict and all(not key.startswith("timm_model.") for key in state_dict):
            return self.timm_model.load_state_dict(state_dict, *args, **kwargs)
        return super().load_state_dict(state_dict, *args, **kwargs)

    def _output_options(self, output_attentions, output_hidden_states):
        if self.config.output_attentions if output_attentions is None else output_attentions:
            raise ValueError("Cannot set `output_attentions` for timm models.")
        hidden = self.config.output_hidden_states if output_hidden_states is None else output_hidden_states
        if hidden and not self.timm_model.exposes_intermediate_features:
            raise ValueError("This native backbone does not expose intermediate features.")
        return hidden

    def _intermediates(self, pixels, hidden, kwargs):
        if isinstance(hidden, list):
            kwargs["indices"] = hidden
        return self.timm_model.forward_intermediates(pixels, **kwargs)


class TimmWrapperModel(TimmWrapperModelBase):
    def __init__(self, config):
        super().__init__(config)
        self.features_only = (config.model_args or {}).get("features_only", False)
        self._build_backbone(0)

    @can_return_tuple
    def forward(
        self, pixel_values, output_attentions=None, output_hidden_states=None,
        return_dict=None, do_pooling=None, use_cache=None, **kwargs,
    ):
        hidden = self._output_options(output_attentions, output_hidden_states)
        pixels = pixel_values.to(device=self.device, dtype=self.dtype)
        hidden_states = None
        if hidden:
            features, hidden_states = self._intermediates(pixels, hidden, kwargs)
        elif self.features_only:
            features = self.timm_model(pixels, **kwargs)
        else:
            features = self.timm_model.forward_features(pixels, **kwargs)

        pool = self.config.do_pooling if do_pooling is None else do_pooling
        pooled = self.timm_model.forward_head(features) if pool and not self.features_only else None
        result = TimmWrapperModelOutput(features, pooled, hidden_states)
        return result


class TimmWrapperForImageClassification(TimmWrapperModelBase):
    objective = Objective.IMAGE_CLASSIFICATION
    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.labels
        self._build_backbone(self.num_labels)

    @can_return_tuple
    def forward(
        self, pixel_values, labels=None, output_attentions=None, output_hidden_states=None,
        return_dict=None, **kwargs,
    ):
        hidden = self._output_options(output_attentions, output_hidden_states)
        pixels = pixel_values.to(device=self.device, dtype=self.dtype)
        hidden_states = None
        if hidden:
            features, hidden_states = self._intermediates(pixels, hidden, kwargs)
            logits = self.timm_model.forward_head(features)
        else:
            logits = self.timm_model(pixels, **kwargs)
        loss = None
        if labels is not None:
            loss = self.loss_function(labels=labels, pooled_logits=logits, config=self.config)
        result = ImageClassifierOutput(loss=loss, logits=logits, hidden_states=hidden_states)
        return result


__all__ = ["TimmWrapperModelBase", "TimmWrapperModel", "TimmWrapperForImageClassification"]
