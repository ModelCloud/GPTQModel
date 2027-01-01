# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..native.roberta.configuration_roberta import RobertaConfig


class LayoutLMv3Config(RobertaConfig):
    model_type = "layoutlmv3"

    def __init__(self, **kwargs):
        kwargs.setdefault("type_vocab_size", 1)
        kwargs.setdefault("layer_norm_eps", 1e-5)
        kwargs.setdefault("input_size", 224)
        kwargs.setdefault("patch_size", 16)
        kwargs.setdefault("coordinate_size", 128)
        kwargs.setdefault("shape_size", 128)
        kwargs.setdefault("max_position_embeddings", 514)
        kwargs.setdefault("max_2d_position_embeddings", 1024)
        kwargs.setdefault("rel_pos_bins", 32)
        kwargs.setdefault("rel_2d_pos_bins", 64)
        kwargs.setdefault("max_rel_pos", 128)
        kwargs.setdefault("max_rel_2d_pos", 256)
        super().__init__(**kwargs)
        if self.architectures and self.architectures not in (
            ["LayoutLMv3Model"], ["LayoutLMv3ForSequenceClassification"],
            ["LayoutLMv3ForTokenClassification"], ["LayoutLMv3ForQuestionAnswering"],
        ):
            raise ValueError("LayoutLMv3 supports the base encoder, sequence or token classification and question answering")
        if self.input_size % self.patch_size:
            raise ValueError("Page resolution must be divisible by patch size")
        if not all(getattr(self, key, True) for key in (
            "visual_embed", "text_embed", "has_relative_attention_bias", "has_spatial_attention_bias"
        )):
            raise ValueError("LayoutLMv3 requires both modalities and both relative biases")
        if 4 * self.coordinate_size + 2 * self.shape_size != self.hidden_size:
            raise ValueError("LayoutLMv3 spatial embedding widths must sum to hidden_size")
