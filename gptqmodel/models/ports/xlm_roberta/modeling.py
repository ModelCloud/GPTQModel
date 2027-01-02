# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..bert_decoders.configuration import XLMRobertaConfig
from ..native.roberta.modeling_roberta import RobertaModel


class XLMRobertaModel(RobertaModel):
    config_class = XLMRobertaConfig
