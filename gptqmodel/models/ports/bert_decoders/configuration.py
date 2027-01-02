# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass, replace
from enum import Enum, auto

from ..native.roberta.configuration_roberta import RobertaConfig


class Positions(Enum):
    PAD_RELATIVE = auto()
    ABSOLUTE = auto()
    ROTARY = auto()


class Prediction(Enum):
    NORMALIZED = auto()
    TRANSFORM = auto()
    PROJECTED = auto()
    DIRECT = auto()
    GENERATOR = auto()


@dataclass(frozen=True)
class PreNorm:
    attn: str
    feed_forward: str
    final: str
    normalize_embeddings: bool = False


@dataclass(frozen=True)
class DecoderTraits:
    positions: Positions = Positions.PAD_RELATIVE
    prediction: Prediction = Prediction.NORMALIZED
    token_types: bool = True
    character_inputs: bool = False
    encoder_input_mapping: bool = False
    language_adapters: bool = False
    pooler: bool = False
    configurable_qkv_bias: bool = False
    pre_norm: PreNorm | None = None


PAD_RELATIVE_DECODER = DecoderTraits()
ABSOLUTE_DECODER = DecoderTraits(positions=Positions.ABSOLUTE, prediction=Prediction.TRANSFORM)


def decoder_traits(config: RobertaConfig) -> DecoderTraits:
    """The shared native RoBERTa config uses the base padding-relative layout."""
    return getattr(type(config), "decoder_traits", PAD_RELATIVE_DECODER)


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
    decoder_traits = ABSOLUTE_DECODER
    model_type = "bert"
    rescale_embeddings: bool = False
    use_task_id: bool = False
    vocab_size: int = 30522
    pad_token_id: int = 0
    eos_token_id: int | None = None
    bos_token_id: int | None = None


class BertGenerationConfig(BertConfig):
    decoder_traits = replace(ABSOLUTE_DECODER, token_types=False, prediction=Prediction.DIRECT)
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
    decoder_traits = replace(ABSOLUTE_DECODER, prediction=Prediction.GENERATOR)
    model_type = "electra"
    summary_type: str = "first"
    summary_use_proj: bool = True
    summary_proj_to_labels: bool = False
    summary_activation: str | None = "gelu"
    summary_first_dropout: float = 0.0
    summary_last_dropout: float = 0.1
    embedding_size: int = 128
    hidden_size: int = 256
    intermediate_size: int = 1024
    num_attention_heads: int = 4


class BigBirdConfig(BertConfig):
    decoder_traits = replace(ABSOLUTE_DECODER, pooler=True, configurable_qkv_bias=True)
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
    decoder_traits = replace(ABSOLUTE_DECODER, positions=Positions.ROTARY)
    model_type = "roformer"
    vocab_size: int = 50000
    max_position_embeddings: int = 1536
    embedding_size: int | None = None
    rotary_value: bool = False
    summary_type: str = "last"
    summary_use_proj: bool = False
    summary_proj_to_labels: bool = False
    summary_activation: str | None = None
    summary_first_dropout: float | int = 0.0
    summary_last_dropout: float | int = 0.0


class MegatronBertConfig(BertConfig):
    decoder_traits = replace(ABSOLUTE_DECODER, pre_norm=PreNorm("ln", "ln", "encoder.ln"))
    model_type = "megatron-bert"
    vocab_size: int = 29056
    hidden_size: int = 1024
    num_hidden_layers: int = 24
    num_attention_heads: int = 16
    intermediate_size: int = 4096


class RobertaPreLayerNormConfig(RobertaConfig):
    decoder_traits = DecoderTraits(
        pre_norm=PreNorm("LayerNorm", "intermediate.LayerNorm", "LayerNorm", normalize_embeddings=True)
    )
    model_type = "roberta-prelayernorm"


class XLMRobertaXLConfig(RobertaConfig):
    decoder_traits = DecoderTraits(pre_norm=PreNorm("self_attn_layer_norm", "LayerNorm", "encoder.LayerNorm"))
    model_type = "xlm-roberta-xl"
    vocab_size: int = 250880
    hidden_size: int = 2560
    num_hidden_layers: int = 36
    num_attention_heads: int = 32
    intermediate_size: int = 10240
    max_position_embeddings: int = 514
    type_vocab_size: int = 1
    layer_norm_eps: float = 1e-5


class RemBertConfig(BertConfig):
    decoder_traits = replace(ABSOLUTE_DECODER, encoder_input_mapping=True, prediction=Prediction.PROJECTED)
    model_type = "rembert"
    vocab_size: int = 250300
    hidden_size: int = 1152
    num_hidden_layers: int = 32
    num_attention_heads: int = 18
    input_embedding_size: int = 256
    output_embedding_size: int = 1664
    intermediate_size: int = 4608
    hidden_dropout_prob: float = 0.0
    attention_probs_dropout_prob: float = 0.0
    classifier_dropout_prob: float = 0.1
    tie_word_embeddings: bool = False
    bos_token_id: int = 312
    eos_token_id: int = 313


class RoCBertConfig(BertConfig):
    decoder_traits = replace(ABSOLUTE_DECODER, character_inputs=True)
    model_type = "roc_bert"
    enable_pronunciation: bool = True
    enable_shape: bool = True
    pronunciation_embed_dim: int = 768
    pronunciation_vocab_size: int = 910
    shape_embed_dim: int = 512
    shape_vocab_size: int = 24858
    concat_input: bool = True


class XmodConfig(RobertaConfig):
    decoder_traits = DecoderTraits(language_adapters=True)
    model_type = "xmod"
    vocab_size: int = 30522
    pre_norm: bool = False
    adapter_reduction_factor: int = 2
    adapter_layer_norm: bool = False
    adapter_reuse_layer_norm: bool = True
    ln_before_adapter: bool = True
    languages: tuple[str, ...] | list[str] = ("en_XX",)
    default_language: str | None = None
