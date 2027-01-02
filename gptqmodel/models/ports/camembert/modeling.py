# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..bert_decoders.configuration import CamembertConfig
from ..native.roberta.modeling_roberta import RobertaModel


class CamembertModel(RobertaModel):
    config_class = CamembertConfig
