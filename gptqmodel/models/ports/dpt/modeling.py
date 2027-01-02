# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import FEATURE
from gptqmodel_torch.execution_traits import Objective

from ..depth_anything.modeling import (
    DepthAnythingOutput,
    DepthNeck,
    DinoV2Embeddings,
    DinoV2ModelBase,
    RelativeDepthHead,
)
from ..runtime import can_return_tuple, capture_outputs
from ..segformer.modeling import SegformerOutput
from ..upernet.modeling import FeatureConv
from ..vit.modeling import ViTAttn, ViTBackbone
from ..vit_msn.modeling import ViTMSNModel
from .checkpoint import feature_key, normalize_checkpoint_state, segmentation_key
from .configuration import DPTConfig


class DPTEmbeddings(DinoV2Embeddings):
    interpolation_mode = "bilinear"


class DPTBackbone(ViTBackbone):
    embedder_class = DPTEmbeddings

    def __init__(self, config):
        super().__init__(config)
        self.stages = frozenset(config.backbone_out_indices)

    def forward(self, pixels, trace=False):
        state = self.embedder(pixels)
        states = [state] if trace else None
        features = []
        for index, layer in enumerate(self.encoder.layers):
            state = layer(state)
            if index in self.stages:
                features.append(state)
            if trace:
                states.append(state)
        return features, tuple(states) if trace else None


class DPTNeck(DepthNeck):
    def __init__(self, config):
        super().__init__(config, batch_norm=config.use_batch_norm_in_fusion_residual)
        # The coarsest level has no skip input or corresponding released weights.
        self.fusion[0].skip_residual = None
        width = config.hidden_size
        self.readouts = nn.ModuleList(nn.Linear(2 * width, width) for _ in config.neck_hidden_sizes)

    def forward(self, features, grid):
        projected = []
        for tokens, readout in zip(features, self.readouts, strict=True):
            cls = tokens[:, :1].expand_as(tokens)
            projected.append(F.gelu(readout(torch.cat((tokens, cls), dim=-1))))
        return super().forward(projected, grid)


class DPTMaskNeck(DPTNeck):
    @staticmethod
    def fusion_targets(pyramid):
        # Double each coarser map even when a stride-two convolution rounded up an odd patch grid.
        h, w = pyramid[-1].shape[-2:]
        return [(h * scale, w * scale) for scale in (2, 4, 8, 16)]


class DPTModelBase(DinoV2ModelBase):
    neck_class = DPTNeck
    config_class = DPTConfig
    base_model_prefix = "vit"
    main_input_name = "pixel_values"
    input_modalities = ("image",)
    attn_features = DinoV2ModelBase.attn_features | {FEATURE.ATTN_SDPA}
    no_split_modules = ["ViTLayer"]
    _can_record_outputs = {"attentions": ViTAttn}
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)

    def __init__(self, config):
        super().__init__(config)
        if config.architectures and config.architectures != [type(self).__name__]:
            raise ValueError("DPT checkpoint architecture does not match the requested head")
        self.vit = DPTBackbone(config)
        self.neck = self.neck_class(config)

    def get_input_embeddings(self):
        return None

    @can_return_tuple
    @capture_outputs
    def forward(self, pixel_values, labels=None, output_hidden_states=None, **kwargs):
        if labels is not None:
            raise NotImplementedError("DPT supports inference without training labels")
        patch = self.config.patch_size
        if pixel_values.ndim != 4 or not pixel_values.numel() or min(pixel_values.shape[-2:]) < patch:
            raise ValueError("DPT expects a batch of images containing at least one patch")
        grid = tuple(dim // patch for dim in pixel_values.shape[-2:])
        trace = self.config.output_hidden_states if output_hidden_states is None else output_hidden_states
        features, states = self.vit(pixel_values, trace=trace)
        fused = self.neck(features, grid)[-1]
        return self.predict(fused, tuple(dim * patch for dim in grid), states)


class DPTForDepthEstimation(DPTModelBase):
    def __init__(self, config):
        super().__init__(config)
        self.depth_head = RelativeDepthHead(config)
        self.post_init()

    def predict(self, fused, size, states):
        return DepthAnythingOutput(predicted_depth=self.depth_head(fused, size), hidden_states=states)


class DPTMaskHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.fusion_hidden_size
        self.features = FeatureConv(width, width)
        self.dropout = nn.Dropout(config.semantic_classifier_dropout)
        self.classifier = nn.Conv2d(width, config.num_labels, 1)

    def forward(self, grid):
        return self.classifier(self.dropout(self.features(grid)))


class DPTForSemanticSegmentation(DPTModelBase):
    objective = Objective.SEMANTIC_SEGMENTATION
    neck_class = DPTMaskNeck
    _normalize_checkpoint_state_dict = staticmethod(partial(normalize_checkpoint_state, translate=segmentation_key))

    def __init__(self, config):
        super().__init__(config)
        self.decode_head = DPTMaskHead(config)
        # Preserve the training branch in exports without scoring it during inference.
        self.auxiliary_head = DPTMaskHead(config) if config.use_auxiliary_head else None
        self.post_init()

    def predict(self, fused, size, states):
        logits = F.interpolate(self.decode_head(fused), scale_factor=2, mode="bilinear", align_corners=True)
        return SegformerOutput(logits=logits, hidden_states=states)


class DPTModel(ViTMSNModel):
    config_class = DPTConfig
    embedding_class = DPTEmbeddings
    base_model_prefix = "dpt"
    _normalize_checkpoint_state_dict = staticmethod(partial(normalize_checkpoint_state, translate=feature_key))

    def forward(self, pixel_values, **kwargs):
        kwargs.pop("interpolate_pos_encoding", None)
        return super().forward(pixel_values, interpolate_pos_encoding=True, **kwargs)
