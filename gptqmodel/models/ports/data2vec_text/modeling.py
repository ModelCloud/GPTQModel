# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..bert_decoders.configuration import Data2VecTextConfig
from ..native.roberta.modeling_roberta import RobertaModel


class Data2VecTextModel(RobertaModel):
    config_class = Data2VecTextConfig
    base_model_prefix = "data2vec_text"
