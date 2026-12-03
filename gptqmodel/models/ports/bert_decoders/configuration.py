# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..native.roberta.configuration_roberta import RobertaConfig


class CamembertConfig(RobertaConfig):
    model_type = "camembert"
    vocab_size: int = 30522


class XLMRobertaConfig(RobertaConfig):
    model_type = "xlm-roberta"
    vocab_size: int = 30522


class Data2VecTextConfig(RobertaConfig):
    model_type = "data2vec-text"
    vocab_size: int = 30522


class BertConfig(RobertaConfig):
    model_type = "bert"
    vocab_size: int = 30522
    pad_token_id: int = 0
    eos_token_id: int | None = None
    bos_token_id: int | None = None


class BertGenerationConfig(BertConfig):
    model_type = "bert-generation"
    vocab_size: int = 50358
    hidden_size: int = 1024
    intermediate_size: int = 4096
    num_attention_heads: int = 16
    num_hidden_layers: int = 24
    eos_token_id: int = 1
    bos_token_id: int = 2


class ErnieConfig(BertConfig):
    model_type = "ernie"
    use_task_id: bool = False
    task_type_vocab_size: int = 3


class ElectraConfig(BertConfig):
    model_type = "electra"
    embedding_size: int = 128
    hidden_size: int = 256
    intermediate_size: int = 1024
    num_attention_heads: int = 4


class BigBirdConfig(BertConfig):
    model_type = "big_bird"
    vocab_size: int = 50358
    hidden_act: str = "gelu_new"
    max_position_embeddings: int = 4096
    bos_token_id: int = 1
    eos_token_id: int = 2
    sep_token_id: int = 66
    attention_type: str = "block_sparse"
    rescale_embeddings: bool = False
    use_bias: bool = True
    block_size: int = 64
    num_random_blocks: int = 3


class RoFormerConfig(BertConfig):
    model_type = "roformer"
    vocab_size: int = 50000
    max_position_embeddings: int = 1536
    embedding_size: int | None = None
    rotary_value: bool = False

    def __post_init__(self, **kwargs):
        if self.embedding_size is None:
            self.embedding_size = self.hidden_size
        super().__post_init__(**kwargs)
