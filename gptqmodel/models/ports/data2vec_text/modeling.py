# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..bert_decoders.configuration import Data2VecTextConfig
from ..native.roberta.modeling_roberta import RobertaLMHead, RobertaModel, RobertaModelBase
from ..runtime import MaskedLMOutput, can_return_tuple
from ..runtime.loss import aligned_cross_entropy


class Data2VecTextModel(RobertaModel):
    config_class = Data2VecTextConfig
    base_model_prefix = "data2vec_text"


class Data2VecTextForMaskedLM(RobertaModelBase):
    config_class = Data2VecTextConfig
    base_model_prefix = "data2vec_text"
    _tied_weights_keys = {
        "lm_head.decoder.weight": "data2vec_text.embeddings.token_embedding.weight",
        "lm_head.decoder.bias": "lm_head.bias",
    }

    def __init__(self, config):
        super().__init__(config)
        self.data2vec_text = Data2VecTextModel(config, add_pooling_layer=False)
        self.lm_head = RobertaLMHead(config)
        self.post_init()

    def get_input_embeddings(self):
        return self.data2vec_text.get_input_embeddings()

    def get_output_embeddings(self):
        return self.lm_head.decoder

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, labels=None, **kwargs):
        encoded = self.data2vec_text(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        logits = self.lm_head(encoded.last_hidden_state)
        return MaskedLMOutput(
            logits=logits, loss=aligned_cross_entropy(logits, labels) if labels is not None else None,
            hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )
