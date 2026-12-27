# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Composite/sibling definitions inherit their text definition's hooks instead of copying them.

Gemma 3n and Gemma 4 text definitions derive from ``LlamaQModel``, so their
composite subclasses now also have ``LlamaQModel`` in the MRO. The Llama-only
opt-ins (rotation, OSTQuant, verified shared inputs, attention-sink exclusion)
are read from the class's own ``__dict__`` and must stay off for the composite
model types, and the composite Gemma 3n keeps its explicit "no fusion".
"""

from types import SimpleNamespace

import pytest
import torch

from gptqmodel.models.base import ost_supported, resolve_calibration_attention_sinks, rotation_supported
from gptqmodel.models.definitions.gemma3n import Gemma3nForConditionalGenerationGPTQ, Gemma3nTextQModel
from gptqmodel.models.definitions.gemma4 import Gemma4ForConditionalGenerationGPTQ, Gemma4TextQModel
from gptqmodel.models.definitions.gemma4_unified import (
    Gemma4UnifiedForConditionalGenerationGPTQ,
    Gemma4UnifiedTextQModel,
)
from gptqmodel.models.definitions.zamba import ZambaQModel
from gptqmodel.models.definitions.zamba2 import Zamba2QModel
from gptqmodel.quantization.config import CalibrationConfig, QuantizeConfig


CPU = torch.device("cpu")


@pytest.mark.parametrize(
    ("child", "parent"),
    [
        (Gemma3nForConditionalGenerationGPTQ, Gemma3nTextQModel),
        (Gemma4ForConditionalGenerationGPTQ, Gemma4TextQModel),
        (Gemma4UnifiedForConditionalGenerationGPTQ, Gemma4UnifiedTextQModel),
        (Zamba2QModel, ZambaQModel),
    ],
)
def test_sibling_keeps_its_own_tree_and_inherits_the_hooks(child, parent):
    assert child.__mro__[1] is parent
    assert child.module_tree != parent.module_tree
    for name in ("prepare_layer_replay_kwargs", "capture_first_layer_input_kwargs"):
        if name in parent.__dict__:
            assert name not in child.__dict__


@pytest.mark.parametrize(
    ("definition", "with_position_embeddings"),
    [
        (Gemma3nTextQModel, True),
        (Gemma3nForConditionalGenerationGPTQ, True),
        (Gemma4TextQModel, False),
        (Gemma4ForConditionalGenerationGPTQ, False),
    ],
)
def test_positional_capture_resolves_through_the_text_definition(definition, with_position_embeddings):
    # The old shared helper called `super(type(self), self)`, which recurses
    # once a composite subclasses the text definition; the hook uses `super()`.
    model_def = object.__new__(definition)
    hidden = torch.randn(1, 3, 4)
    per_layer_input = torch.randn(1, 3, 5)
    if with_position_embeddings:
        args = (hidden, (torch.randn(1, 3, 2), torch.randn(1, 3, 2)), per_layer_input)
    else:
        args = (hidden, per_layer_input)

    layer_input = model_def.capture_first_layer_positional_inputs(args, {}, CPU)

    assert len(layer_input) == len(args)
    assert torch.equal(layer_input[0], hidden)
    assert torch.equal(layer_input[-1], per_layer_input)


@pytest.mark.parametrize(
    ("definition", "model_type"),
    [(Gemma3nForConditionalGenerationGPTQ, "gemma3n"), (Gemma4ForConditionalGenerationGPTQ, "gemma4")],
)
def test_llama_only_opt_ins_do_not_reach_composite_gemma(definition, model_type):
    config = SimpleNamespace(model_type=model_type)
    model_def = object.__new__(definition)
    model_def.__dict__["model"] = SimpleNamespace(config=config)

    assert not rotation_supported(model_def)
    assert not ost_supported(model_def)
    assert not definition.shared_input_verified(config)
    resolved = resolve_calibration_attention_sinks(
        definition, QuantizeConfig(bits=4, group_size=128), CalibrationConfig(), model_config=config
    )
    assert resolved.attention_sink[0].exclude is False


def test_composite_gemma3n_has_no_fusion_admission():
    assert Gemma3nForConditionalGenerationGPTQ.fusable is None
    assert Gemma3nTextQModel.fusable is not None
