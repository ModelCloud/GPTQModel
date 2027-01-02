# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from torch import nn

from gptqmodel_torch.execution_traits import Objective

from ..runtime import Seq2SeqQuestionAnsweringModelOutput, can_return_tuple, merge_with_config_defaults
from ..runtime.loss import ForQuestionAnsweringLoss
from .modeling import T5EncoderDecoder


class T5ForQuestionAnswering(T5EncoderDecoder):
    objective = Objective.QUESTION_ANSWERING
    def __init__(self, config):
        super().__init__(config)
        self.qa_outputs = nn.Linear(config.hidden_size, 2)
        self.post_init()

    @can_return_tuple
    @merge_with_config_defaults
    def forward(self, input_ids=None, attention_mask=None, decoder_input_ids=None, decoder_attention_mask=None,
                encoder_outputs=None, start_positions=None, end_positions=None, inputs_embeds=None,
                decoder_inputs_embeds=None, use_cache=None, **kwargs):
        if start_positions is not None and end_positions is not None:
            use_cache = False
        # Without explicit decoder inputs, each span score aligns with a source position.
        encoded, decoded = self._decode(
            input_ids, attention_mask, decoder_input_ids, decoder_attention_mask, encoder_outputs,
            inputs_embeds=inputs_embeds, decoder_inputs_embeds=decoder_inputs_embeds, labels=input_ids,
            use_cache=use_cache, **kwargs,
        )
        start, end = self.qa_outputs(decoded.last_hidden_state).unbind(-1)
        return Seq2SeqQuestionAnsweringModelOutput(
            loss=ForQuestionAnsweringLoss(start, end, start_positions, end_positions),
            start_logits=start.contiguous(), end_logits=end.contiguous(), cache=decoded.cache,
            decoder_hidden_states=decoded.hidden_states, decoder_attentions=decoded.attentions,
            cross_attentions=decoded.cross_attentions, encoder_last_hidden_state=encoded.last_hidden_state,
            encoder_hidden_states=encoded.hidden_states, encoder_attentions=encoded.attentions,
        )
