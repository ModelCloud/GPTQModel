# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from torch import nn

from gptqmodel_torch.execution_traits import Objective

from ..native.auto import NativeModelBase
from ..runtime import GenericForQuestionAnswering
from . import ReformerConfig, ReformerModel


class ReformerForQuestionAnswering(GenericForQuestionAnswering, NativeModelBase):
    objective = Objective.QUESTION_ANSWERING
    config_class = ReformerConfig
    base_model_prefix = "reformer"
    no_split_modules = ReformerModel.no_split_modules

    def __init__(self, config):
        NativeModelBase.__init__(self, config)
        self.reformer = ReformerModel(config)
        # Each token carries both streams from the reversible blocks.
        self.qa_outputs = nn.Linear(2 * config.hidden_size, 2)
        self.post_init()

    def forward(self, input_ids=None, position_ids=None, attention_mask=None, inputs_embeds=None,
                num_hashes=None, start_positions=None, end_positions=None, **kwargs):
        return super().forward(
            input_ids=input_ids, position_ids=position_ids, attention_mask=attention_mask, inputs_embeds=inputs_embeds,
            num_hashes=num_hashes, start_positions=start_positions, end_positions=end_positions, **kwargs,
        )
