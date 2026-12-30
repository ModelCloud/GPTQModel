# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..native.roberta.configuration_roberta import RobertaConfig


class VisualBertConfig(RobertaConfig):
    model_type = "visual_bert"

    def __init__(self, visual_embedding_dim=512, bypass_transformer=False, **kwargs):
        if bypass_transformer:
            raise ValueError("VisualBERT VQA requires joint text and visual encoding")
        kwargs.setdefault("type_vocab_size", 2)
        super().__init__(**kwargs)
        self.visual_embedding_dim = visual_embedding_dim
