# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..base import AWQFoldDeclaration, BaseQModel
from ..local import LocalModelLoader


def _loader(config, model):
    package = "gptqmodel.models.ports.bert_decoders."
    return LocalModelLoader(config_class=package + "modeling." + config, model_class=package + "modeling." + model)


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
