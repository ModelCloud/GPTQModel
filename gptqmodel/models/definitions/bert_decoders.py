# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..base import AWQFoldDeclaration, BaseQModel
from ..local import DecoderCheckpointLoader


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
            "attention.self": ("query:0:in=x", "key:0:in=x", "value:0:in=x"),
            "attention.output": ("dense:0", "LayerNorm:!:nosrc"),
            # Cross-attention uses separate encoder activations unavailable to text calibration.
            "crossattention.self": ("query:!", "key:!", "value:!"),
            "crossattention.output": ("dense:!", "LayerNorm:!"),
            "intermediate": ("dense:0:nosrc",),
            "output": ("dense:0", "LayerNorm:!:nosrc"),
        },
    ]


class RobertaDecoderQModel(BaseQModel):
    loader = _loader("RobertaConfig", "RobertaForCausalLM")
    module_tree = _tree("roberta")
    lm_head = "lm_head.decoder"
    # The post-residual norms and GELU do not admit an inverse scale fold.
    awq_folds = (AWQFoldDeclaration("attention.self.value", "attention.output.dense"),)


class CamembertDecoderQModel(RobertaDecoderQModel):
    loader = _loader("CamembertConfig", "CamembertForCausalLM")


class XLMRobertaDecoderQModel(RobertaDecoderQModel):
    loader = _loader("XLMRobertaConfig", "XLMRobertaForCausalLM")


class Data2VecTextDecoderQModel(RobertaDecoderQModel):
    loader = _loader("Data2VecTextConfig", "Data2VecTextForCausalLM")
    module_tree = _tree("data2vec_text")


class BertDecoderQModel(RobertaDecoderQModel):
    loader = _loader("BertConfig", "BertLMHeadModel")
    module_tree = _tree("bert")
    lm_head = "cls.predictions.decoder"


class BertGenerationQModel(BertDecoderQModel):
    loader = _loader("BertGenerationConfig", "BertGenerationDecoder")
    lm_head = "lm_head.decoder"


class ElectraDecoderQModel(RobertaDecoderQModel):
    loader = _loader("ElectraConfig", "ElectraForCausalLM")
    module_tree = _tree("electra")
    lm_head = "generator_lm_head"


class ErnieDecoderQModel(BertDecoderQModel):
    loader = _loader("ErnieConfig", "ErnieForCausalLM")
    module_tree = _tree("ernie")


class BigBirdDecoderQModel(BertDecoderQModel):
    loader = _loader("BigBirdConfig", "BigBirdForCausalLM")


class RoFormerDecoderQModel(BertDecoderQModel):
    loader = _loader("RoFormerConfig", "RoFormerForCausalLM")
    module_tree = _tree("roformer")

    # Rotating the projected values mixes channels after their projection.
    awq_folds = ()


def _pre_norm_tree(prefix, attention_norm, ffn_norm):
    tree = _tree(prefix)
    tree[-1] = {
        "attention": (attention_norm + ":!:nosrc",),
        "attention.self": ("query:0:in=x", "key:0:in=x", "value:0:in=x"),
        "attention.output": ("dense:0",),
        "crossattention": (attention_norm + ":!:nosrc",),
        "crossattention.self": ("query:!", "key:!", "value:!"),
        "crossattention.output": ("dense:!",),
        ffn_norm: (ffn_norm + ":!:nosrc",),
        "intermediate": ("dense:0:nosrc",),
        "output": ("dense:0",),
    }
    return tree


class MegatronBertDecoderQModel(BertDecoderQModel):
    loader = _loader("MegatronBertConfig", "MegatronBertForCausalLM")
    module_tree = _pre_norm_tree("bert", "ln", "ln")


class RobertaPreLayerNormDecoderQModel(RobertaDecoderQModel):
    loader = _loader("RobertaPreLayerNormConfig", "RobertaPreLayerNormForCausalLM")
    module_tree = _pre_norm_tree("roberta_prelayernorm", "LayerNorm", "intermediate.LayerNorm")


class XLMRobertaXLDecoderQModel(RobertaDecoderQModel):
    loader = _loader("XLMRobertaXLConfig", "XLMRobertaXLForCausalLM")
    module_tree = _pre_norm_tree("roberta", "self_attn_layer_norm", "LayerNorm")


class RemBertDecoderQModel(BertDecoderQModel):
    loader = _loader("RemBertConfig", "RemBertForCausalLM")
    module_tree = _tree("rembert")


class RoCBertDecoderQModel(BertDecoderQModel):
    loader = _loader("RoCBertConfig", "RoCBertForCausalLM")
    module_tree = _tree("roc_bert")


class XmodDecoderQModel(RobertaDecoderQModel):
    loader = _loader("XmodConfig", "XmodForCausalLM")
    module_tree = _tree("roberta")
    # Different language routes see disjoint calibration samples.
    module_tree[-1]["output"] += ("adapter_modules:!", "adapter_layer_norm:!")
