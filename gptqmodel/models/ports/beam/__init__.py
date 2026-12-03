# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ...local import LocalModelLoader
from .configuration import BeamConfig
from .modeling import BeamForCausalLM, BeamForTokenClassification, BeamModel


beam_token_classifier_loader = LocalModelLoader(
    config_class="gptqmodel.models.ports.beam.BeamConfig",
    model_class="gptqmodel.models.ports.beam.BeamForTokenClassification",
)
__all__ = ["BeamConfig", "BeamForCausalLM", "BeamModel", "BeamForTokenClassification", "beam_token_classifier_loader"]
