# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The package-owned output-capture hooks behind ``@capture_outputs``."""

import torch
from transformers.utils.output_capturing import _CAN_RECORD_REGISTRY as _FRAMEWORK_REGISTRY

from gptqmodel.models.ports.native.llama.configuration_llama import LlamaConfig
from gptqmodel.models.ports.native.llama.modeling_llama import LlamaForCausalLM, LlamaModel
from gptqmodel.models.ports.runtime import (
    OutputRecorder,
    capture_outputs,
    select_hidden_states,
    selected_hidden_states,
)
from gptqmodel.models.ports.runtime.model_base import PreTrainedModel
from gptqmodel.models.ports.runtime.output_capturing import (
    _CAN_RECORD_REGISTRY,
    maybe_install_capturing_hooks,
)


def _config():
    config = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=False,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    config._attn_implementation = "eager"
    return config


def _model():
    torch.manual_seed(0)
    return LlamaForCausalLM(_config()).eval()


def test_registry_is_keyed_on_the_class_and_owned_by_the_package():
    model = _model()

    assert issubclass(type(model), PreTrainedModel)
    # The package model base fills the package registry, not the framework one.
    assert _CAN_RECORD_REGISTRY.get(model) is type(model)._can_record_outputs
    assert _FRAMEWORK_REGISTRY.get(model) == {}


def test_hidden_states_and_attentions_are_captured_without_manual_returns():
    model = _model()
    assert not getattr(model, "_output_capturing_hooks_installed", False)

    with torch.no_grad():
        out = model(input_ids=torch.tensor([[1, 5, 6, 7]]), output_hidden_states=True, output_attentions=True)

    assert len(out.hidden_states) == model.config.num_hidden_layers + 1
    assert out.hidden_states[0].shape == (1, 4, model.config.hidden_size)
    assert len(out.attentions) == model.config.num_hidden_layers
    assert out.attentions[0].shape[-1] == 4
    # Hooks are installed lazily, once per submodel, when a capture is first requested.
    assert model.model._output_capturing_hooks_installed
    installed = sum(len(module._forward_hooks) for module in model.modules())
    maybe_install_capturing_hooks(model.model)
    assert sum(len(module._forward_hooks) for module in model.modules()) == installed


def test_hidden_states_tie_the_last_state_to_the_model_output():
    model = LlamaModel(_config()).eval()
    with torch.no_grad():
        out = model(input_ids=torch.tensor([[1, 5, 6, 7]]), output_hidden_states=True)

    assert out.hidden_states[-1] is out.last_hidden_state


def test_index_selection_and_return_dict_false():
    model = _model()
    with torch.no_grad():
        selected = model(input_ids=torch.tensor([[1, 5, 6, 7]]), output_hidden_states=[0, -1])
        one = model(input_ids=torch.tensor([[1, 5, 6, 7]]), output_hidden_states=1)
        flat = model(input_ids=torch.tensor([[1, 5, 6, 7]]), output_hidden_states=True, return_dict=False)

    assert [None if h is None else h.shape for h in selected.hidden_states] == [
        torch.Size([1, 4, model.config.hidden_size]),
        None,
        torch.Size([1, 4, model.config.hidden_size]),
    ]
    assert [None if h is None else h.shape for h in one.hidden_states] == [
        None,
        torch.Size([1, 4, model.config.hidden_size]),
        None,
    ]
    assert isinstance(flat, tuple)
    assert len(flat[2]) == model.config.num_hidden_layers + 1


def test_selected_hidden_states_reads_flags_and_indices():
    assert selected_hidden_states(None) is None
    assert selected_hidden_states(True) is None
    assert selected_hidden_states(False) is None
    assert selected_hidden_states(2) == [2]
    assert selected_hidden_states([0, 2]) == [0, 2]


def test_select_hidden_states_fills_the_submodel_request():
    class _Container:
        def __init__(self):
            self.seen = None

        @select_hidden_states("indices")
        def forward(self, indices, output_hidden_states=None):
            self.seen = output_hidden_states
            return indices

        @select_hidden_states(lambda model: [0])
        def forward_from_model(self, indices, output_hidden_states=None):
            self.seen = output_hidden_states
            return indices

    container = _Container()
    assert container.forward([1, 2]) == [1, 2]
    assert container.seen == [1, 2]
    # A caller-provided request takes precedence over the decorator's selection.
    assert container.forward([1, 2], output_hidden_states=[3]) == [1, 2]
    assert container.seen == [3]
    assert container.forward_from_model(0) == 0
    assert container.seen == [0]


def test_output_recorder_defaults_match_the_moved_definition():
    recorder = OutputRecorder(target_class=torch.nn.Linear)
    assert recorder.index == 0
    assert recorder.capture_initial_hidden_state is True
    assert recorder.num_hidden_layers_key == "num_hidden_layers"
    assert recorder.layer_name is None
    assert recorder.class_name is None


def test_capture_outputs_decorator_is_importable_from_the_runtime_package():
    assert capture_outputs is not None
    assert callable(capture_outputs)
