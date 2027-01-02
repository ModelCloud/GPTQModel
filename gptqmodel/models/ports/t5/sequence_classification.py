# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel_torch.execution_traits import Objective

from ..native.bart.modeling_bart import BartClassificationHead, _head_fields
from ..runtime import Seq2SeqSequenceClassifierOutput, can_return_tuple
from .modeling import T5Model


class T5ForSequenceClassification(T5Model):
    objective = Objective.SEQUENCE_CLASSIFICATION
    def __init__(self, config):
        super().__init__(config)
        self.classification_head = BartClassificationHead(
            config.hidden_size, config.hidden_size, config.labels, config.classifier_dropout,
        )
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, decoder_input_ids=None, decoder_attention_mask=None,
                encoder_outputs=None, decoder_inputs_embeds=None, labels=None, use_cache=None, **kwargs):
        if input_ids is None:
            raise ValueError("T5 sequence classification requires input IDs for EOS pooling")
        if decoder_input_ids is None and decoder_inputs_embeds is None:
            decoder_input_ids = self.prepare_decoder_input_ids_from_labels(input_ids)
        outputs = super().forward(
            input_ids, attention_mask, decoder_input_ids, decoder_attention_mask, encoder_outputs,
            decoder_inputs_embeds=decoder_inputs_embeds, use_cache=False if labels is not None else use_cache,
            return_dict=True, **kwargs,
        )
        pooled = self.classification_head.pool_eos(outputs, input_ids, self.config.eos_token_id)
        logits = self.classification_head(pooled)
        loss = None if labels is None else self.loss_function(labels=labels, pooled_logits=logits, config=self.config)
        return Seq2SeqSequenceClassifierOutput(loss=loss, logits=logits, **_head_fields(outputs))
