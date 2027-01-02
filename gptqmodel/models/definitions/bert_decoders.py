# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from gptqmodel import capabilities as caps

from ..base import AWQFoldDeclaration, BaseQModel
from ..local import DecoderCheckpointLoader


BERT_ROBERTA_CHECKPOINT_ALIASES = (
    (r"\.attention\.self\.q\.", ".attention.self.query."),
    (r"\.attention\.self\.k\.", ".attention.self.key."),
    (r"\.attention\.self\.v\.", ".attention.self.value."),
    (r"\.cross_attn\.self\.q\.", ".crossattention.self.query."),
    (r"\.cross_attn\.self\.k\.", ".crossattention.self.key."),
    (r"\.cross_attn\.self\.v\.", ".crossattention.self.value."),
    (r"\.attention\.output\.out\.", ".attention.output.dense."),
    (r"\.cross_attn\.output\.out\.", ".crossattention.output.dense."),
    (r"\.intermediate\.up\.", ".intermediate.dense."),
    (r"\.output\.down\.", ".output.dense."),
)


def _loader(config, model):
    package = "gptqmodel.models.ports.bert_decoders."
    return DecoderCheckpointLoader(config_class=package + "modeling." + config, model_class=package + "modeling." + model)


def _tree(prefix):
    return [
        prefix,
        "encoder",
        "layer",
        "#",
        {
            "attention.self": ("q:0:in=x", "k:0:in=x", "v:0:in=x"),
            "attention.output": ("out:0", "LayerNorm:!:nosrc"),
            # Cross-attention uses separate encoder activations unavailable to text calibration.
            "cross_attn.self": ("q:!", "k:!", "v:!"),
            "cross_attn.output": ("out:!", "LayerNorm:!"),
            "intermediate": ("up:0:nosrc",),
            "output": ("down:0", "LayerNorm:!:nosrc"),
        },
    ]


class RobertaDecoderQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA

    @classmethod
    def encoder_tasks(cls):
        return {}

    @classmethod
    def for_architecture(cls, architectures, is_decoder=False, add_cross_attention=False):
        if is_decoder or add_cross_attention or not isinstance(architectures, list) or len(architectures) != 1:
            return cls
        return cls.encoder_tasks().get(architectures[0], cls)

    loader = _loader("RobertaConfig", "RobertaForCausalLM")
    module_tree = _tree("roberta")
    lm_head = "lm_head.decoder"
    lazy_checkpoint_aliases = BERT_ROBERTA_CHECKPOINT_ALIASES
    # The post-residual norms and GELU do not admit an inverse scale fold.
    awq_folds = (AWQFoldDeclaration("attention.self.v", "attention.output.out"),)


class CamembertDecoderQModel(RobertaDecoderQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA

    @classmethod
    def encoder_tasks(cls):
        from .camembert import (
            CamembertEncoderQModel,
            CamembertMaskedLMQModel,
            CamembertMultipleChoiceQModel,
            CamembertQuestionAnsweringQModel,
            CamembertSequenceClassificationQModel,
            CamembertTokenClassificationQModel,
        )

        return {
            "CamembertModel": CamembertEncoderQModel,
            "CamembertForMaskedLM": CamembertMaskedLMQModel,
            "CamembertForSequenceClassification": CamembertSequenceClassificationQModel,
            "CamembertForTokenClassification": CamembertTokenClassificationQModel,
            "CamembertForQuestionAnswering": CamembertQuestionAnsweringQModel,
            "CamembertForMultipleChoice": CamembertMultipleChoiceQModel,
        }

    loader = _loader("CamembertConfig", "CamembertForCausalLM")


class XLMRobertaDecoderQModel(RobertaDecoderQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA

    loader = _loader("XLMRobertaConfig", "XLMRobertaForCausalLM")

    @classmethod
    def encoder_tasks(cls):
        from .xlm_roberta import XLM_ROBERTA_TASKS

        return XLM_ROBERTA_TASKS


class Data2VecTextDecoderQModel(RobertaDecoderQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA

    loader = _loader("Data2VecTextConfig", "Data2VecTextForCausalLM")
    module_tree = _tree("data2vec_text")

    @classmethod
    def encoder_tasks(cls):
        from .data2vec_text import (
            Data2VecTextEncoderQModel,
            Data2VecTextMaskedLMQModel,
            Data2VecTextMultipleChoiceQModel,
            Data2VecTextQAQModel,
            Data2VecTextSequenceQModel,
            Data2VecTextTokenQModel,
        )

        return {
            "Data2VecTextModel": Data2VecTextEncoderQModel,
            "Data2VecTextForMaskedLM": Data2VecTextMaskedLMQModel,
            "Data2VecTextForSequenceClassification": Data2VecTextSequenceQModel,
            "Data2VecTextForTokenClassification": Data2VecTextTokenQModel,
            "Data2VecTextForQuestionAnswering": Data2VecTextQAQModel,
            "Data2VecTextForMultipleChoice": Data2VecTextMultipleChoiceQModel,
        }


class BertDecoderQModel(RobertaDecoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = _loader("BertConfig", "BertLMHeadModel")
    module_tree = _tree("bert")
    lm_head = "cls.predictions.decoder"


class BertGenerationQModel(BertDecoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = _loader("BertGenerationConfig", "BertGenerationDecoder")
    lm_head = "lm_head.decoder"


class ElectraDecoderQModel(RobertaDecoderQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA

    loader = _loader("ElectraConfig", "ElectraForCausalLM")
    module_tree = _tree("electra")
    lm_head = "generator_lm_head"


class ErnieDecoderQModel(BertDecoderQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA

    loader = _loader("ErnieConfig", "ErnieForCausalLM")
    module_tree = _tree("ernie")


class BigBirdDecoderQModel(BertDecoderQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA

    loader = _loader("BigBirdConfig", "BigBirdForCausalLM")

    @classmethod
    def encoder_tasks(cls):
        from .big_bird import BIG_BIRD_TASKS

        return BIG_BIRD_TASKS


class RoFormerDecoderQModel(BertDecoderQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA

    loader = _loader("RoFormerConfig", "RoFormerForCausalLM")
    module_tree = _tree("roformer")

    # Rotating the projected values mixes channels after their projection.
    awq_folds = ()


def _pre_norm_tree(prefix, attention_norm, ffn_norm):
    tree = _tree(prefix)
    tree[-1] = {
        "attention": (attention_norm + ":!:nosrc",),
        "attention.self": ("q:0:in=x", "k:0:in=x", "v:0:in=x"),
        "attention.output": ("out:0",),
        "cross_attn": (attention_norm + ":!:nosrc",),
        "cross_attn.self": ("q:!", "k:!", "v:!"),
        "cross_attn.output": ("out:!",),
        ffn_norm: (ffn_norm + ":!:nosrc",),
        "intermediate": ("up:0:nosrc",),
        "output": ("down:0",),
    }
    return tree


class MegatronBertDecoderQModel(BertDecoderQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA

    loader = _loader("MegatronBertConfig", "MegatronBertForCausalLM")
    module_tree = _pre_norm_tree("bert", "ln", "ln")


class RobertaPreLayerNormDecoderQModel(RobertaDecoderQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA

    loader = _loader("RobertaPreLayerNormConfig", "RobertaPreLayerNormForCausalLM")
    module_tree = _pre_norm_tree("roberta_prelayernorm", "LayerNorm", "intermediate.LayerNorm")


class XLMRobertaXLDecoderQModel(RobertaDecoderQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA

    loader = _loader("XLMRobertaXLConfig", "XLMRobertaXLForCausalLM")
    module_tree = _pre_norm_tree("roberta", "self_attn_layer_norm", "LayerNorm")


class RemBertDecoderQModel(BertDecoderQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA

    loader = _loader("RemBertConfig", "RemBertForCausalLM")
    module_tree = _tree("rembert")


class RoCBertDecoderQModel(BertDecoderQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA

    loader = _loader("RoCBertConfig", "RoCBertForCausalLM")
    module_tree = _tree("roc_bert")

    @classmethod
    def encoder_tasks(cls):
        from .roc_bert import (
            RoCBertEncoderQModel,
            RoCBertMaskedLMQModel,
            RoCBertQAQModel,
            RoCBertSequenceQModel,
            RoCBertTokenQModel,
        )

        return {
            "RoCBertModel": RoCBertEncoderQModel,
            "RoCBertForMaskedLM": RoCBertMaskedLMQModel,
            "RoCBertForSequenceClassification": RoCBertSequenceQModel,
            "RoCBertForTokenClassification": RoCBertTokenQModel,
            "RoCBertForQuestionAnswering": RoCBertQAQModel,
        }


class XmodDecoderQModel(RobertaDecoderQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA

    loader = _loader("XmodConfig", "XmodForCausalLM")
    module_tree = _tree("roberta")
    # Different language routes see disjoint calibration samples.
    module_tree[-1]["output"] += ("adapter_modules:!", "adapter_layer_norm:!")

    @classmethod
    def encoder_tasks(cls):
        from .xmod import (
            XmodEncoderQModel,
            XmodMaskedLMQModel,
            XmodMultipleChoiceQModel,
            XmodQuestionAnsweringQModel,
            XmodSequenceQModel,
            XmodTokenQModel,
        )

        return {
            "XmodModel": XmodEncoderQModel,
            "XmodForMaskedLM": XmodMaskedLMQModel,
            "XmodForMultipleChoice": XmodMultipleChoiceQModel,
            "XmodForQuestionAnswering": XmodQuestionAnsweringQModel,
            "XmodForSequenceClassification": XmodSequenceQModel,
            "XmodForTokenClassification": XmodTokenQModel,
        }
