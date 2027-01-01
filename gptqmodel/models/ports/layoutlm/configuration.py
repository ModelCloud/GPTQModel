# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..native.roberta.configuration_roberta import RobertaConfig


class LayoutLMConfig(RobertaConfig):
    model_type = "layoutlm"

    def __init__(self, max_2d_position_embeddings=1024, **kwargs):
        architectures = kwargs.get("architectures")
        if architectures and architectures not in (
            ["LayoutLMModel"], ["LayoutLMForMaskedLM"], ["LayoutLMForQuestionAnswering"],
            ["LayoutLMForTokenClassification"], ["LayoutLMForSequenceClassification"],
        ):
            raise ValueError("LayoutLM supports base document embeddings, masked language modeling, extractive question answering and token or sequence classification")
        kwargs.setdefault("vocab_size", 30522)
        kwargs.setdefault("pad_token_id", 0)
        super().__init__(**kwargs)
        self.max_2d_position_embeddings = max_2d_position_embeddings
