# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader
from ..ports.bert.checkpoint import checkpoint_key


class FNetQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = frozenset()

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.fnet.modeling.FNetConfig",
        model_class="gptqmodel.models.ports.fnet.modeling.FNetModel",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    # Residual consumers and the nonlinear activation preclude inverse AWQ scale folds.
    module_tree = ["encoder", "layer", "#", {
        "fourier.output": ("LayerNorm:!:nosrc",),
        "intermediate": ("up:0:nosrc",),
        "output": ("down:0", "LayerNorm:!:nosrc"),
    }]
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False
    calibration_device_modules = ("embeddings",)
    lm_head = None


class FNetTaskQModel(FNetQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = frozenset()

    module_tree = ["fnet", *FNetQModel.module_tree]
    calibration_device_modules = ("fnet.embeddings",)


class FNetMaskedLMQModel(FNetTaskQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = frozenset()

    loader = replace(FNetQModel.loader, model_class="gptqmodel.models.ports.fnet.modeling.FNetForMaskedLM")
    lm_head = "cls.predictions.decoder"


class FNetSequenceQModel(FNetTaskQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = frozenset()

    loader = replace(
        FNetQModel.loader, model_class="gptqmodel.models.ports.fnet.modeling.FNetForSequenceClassification",
    )
    lm_head = "classifier"


class FNetTokenQModel(FNetTaskQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = frozenset()

    loader = replace(
        FNetQModel.loader, model_class="gptqmodel.models.ports.fnet.modeling.FNetForTokenClassification",
    )
    lm_head = "classifier"


class FNetMultipleChoiceQModel(FNetTaskQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = frozenset()

    loader = replace(
        FNetQModel.loader, model_class="gptqmodel.models.ports.fnet.modeling.FNetForMultipleChoice",
    )
    lm_head = "classifier"


class FNetQAQModel(FNetTaskQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = frozenset()

    loader = replace(
        FNetQModel.loader, model_class="gptqmodel.models.ports.fnet.modeling.FNetForQuestionAnswering",
    )
    lm_head = "qa_outputs"


def fnet_definition(architectures):
    if architectures == ["FNetForMultipleChoice"]:
        return FNetMultipleChoiceQModel
    if architectures == ["FNetForQuestionAnswering"]:
        return FNetQAQModel
    if architectures == ["FNetForTokenClassification"]:
        return FNetTokenQModel
    if architectures == ["FNetForSequenceClassification"]:
        return FNetSequenceQModel
    if architectures == ["FNetForMaskedLM"]:
        return FNetMaskedLMQModel
    if not architectures or architectures == ["FNetModel"]:
        return FNetQModel
    raise ValueError(f"Unsupported FNet architecture {architectures}")
