# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..owlvit.checkpoint import normalize_checkpoint_state
from ..owlvit.modeling import OwlViTBoxHead, OwlViTForObjectDetection, OwlViTModel, OwlViTTextModel, OwlViTVisionModel
from .checkpoint import checkpoint_key, encoder_checkpoint_key
from .configuration import Owlv2Config, Owlv2TextConfig, Owlv2VisionConfig


class Owlv2ForObjectDetection(OwlViTForObjectDetection):
    config_class = Owlv2Config

    @staticmethod
    def _normalize_checkpoint_state_dict(state_dict):
        return normalize_checkpoint_state(state_dict, key_fn=checkpoint_key)

    @staticmethod
    def _make_objectness_head(width):
        return OwlViTBoxHead(width, output_dim=1)

    def _query_patch(self, boxes, embeddings, features):
        # OWLv2 chooses one exemplar per image using the learned objectness head.
        best = self.objectness_head(features.detach()).argmax(dim=1)
        return embeddings.gather(1, best.unsqueeze(-1).expand(-1, 1, embeddings.size(-1)))


class Owlv2VisionModel(OwlViTVisionModel):
    config_class = Owlv2VisionConfig

    @staticmethod
    def _normalize_checkpoint_state_dict(state_dict):
        return normalize_checkpoint_state(state_dict, encoder_checkpoint_key)


class Owlv2TextModel(OwlViTTextModel):
    config_class = Owlv2TextConfig

    @staticmethod
    def _normalize_checkpoint_state_dict(state_dict):
        return normalize_checkpoint_state(state_dict, encoder_checkpoint_key)


class Owlv2Model(OwlViTModel):
    config_class = Owlv2Config
    base_model_prefix = "owlv2"

    @staticmethod
    def _normalize_checkpoint_state_dict(state_dict):
        return normalize_checkpoint_state(state_dict, encoder_checkpoint_key)
