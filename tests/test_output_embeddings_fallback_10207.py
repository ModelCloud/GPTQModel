# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Output-head fallback resolves declared and custom-named wrapper heads."""

import pytest
from torch import nn

from gptqmodel.models.base import BaseQModel


def _wrapper(definition, model):
    instance = definition.__new__(definition)
    nn.Module.__init__(instance)
    instance.__dict__["model"] = model
    return instance


def _raise_output_embeddings(self):
    raise NotImplementedError("`get_output_embeddings` not auto-handled for Synthetic")


@pytest.mark.parametrize(
    "head_name",
    [
        "output_projection",
        "head",
        "proj",
        "proj_out",
        "decoder",
        "lm_loss",
        "diffusion_head",
        "generator_lm_head",
    ],
)
def test_fallback_resolves_custom_direct_output_head_name(head_name):
    class Def(BaseQModel):
        @classmethod
        def extract_layers_node(cls):
            return ["layers"]

    wrapper = nn.Module()
    wrapper.layers = nn.ModuleList()
    head = nn.Linear(16, 32, bias=False)
    wrapper.add_module(head_name, head)
    wrapper.get_input_embeddings = lambda: None
    wrapper.get_output_embeddings = _raise_output_embeddings.__get__(wrapper)

    instance = _wrapper(Def, wrapper)

    assert instance.get_output_embeddings() is head
    assert instance.get_output_embeddings_name() == head_name


def test_fallback_resolves_nested_declared_output_head_path():
    class Def(BaseQModel):
        lm_head = "lm_head.decoder"

        @classmethod
        def extract_layers_node(cls):
            return ["layers"]

    wrapper = nn.Module()
    wrapper.layers = nn.ModuleList()
    wrapper.lm_head = nn.Module()
    head = nn.Linear(16, 32, bias=False)
    wrapper.lm_head.decoder = head
    wrapper.get_output_embeddings = _raise_output_embeddings.__get__(wrapper)

    instance = _wrapper(Def, wrapper)

    assert instance.get_output_embeddings() is head
    assert instance.get_output_embeddings_name() == "lm_head.decoder"


@pytest.mark.parametrize("declare_path", [False, True])
def test_fallback_resolves_output_head_below_declared_decoder_ancestor(declare_path):
    class Def(BaseQModel):
        if declare_path:
            lm_head = "transformer.output_layer"

        @classmethod
        def extract_layers_node(cls):
            return ["transformer.encoder.layers"]

    wrapper = nn.Module()
    wrapper.transformer = nn.Module()
    wrapper.transformer.encoder = nn.Module()
    wrapper.transformer.encoder.layers = nn.ModuleList()
    head = nn.Linear(16, 32, bias=False)
    wrapper.transformer.output_layer = head
    wrapper.get_output_embeddings = _raise_output_embeddings.__get__(wrapper)

    instance = _wrapper(Def, wrapper)

    assert instance.get_output_embeddings() is head
    assert instance.get_output_embeddings_name() == "transformer.output_layer"


def test_declared_output_head_path_takes_precedence():
    class Def(BaseQModel):
        lm_head = "output_projection"

        @classmethod
        def extract_layers_node(cls):
            return ["layers"]

    wrapper = nn.Module()
    wrapper.layers = nn.ModuleList()
    wrapper.lm_head = nn.Linear(16, 32, bias=False)
    declared = nn.Linear(16, 32, bias=False)
    wrapper.output_projection = declared
    wrapper.get_output_embeddings = _raise_output_embeddings.__get__(wrapper)

    instance = _wrapper(Def, wrapper)

    assert instance.get_output_embeddings() is declared


def test_fallback_does_not_accept_an_unrelated_auxiliary_projection():
    class Def(BaseQModel):
        @classmethod
        def extract_layers_node(cls):
            return ["layers"]

    wrapper = nn.Module()
    wrapper.layers = nn.ModuleList()
    wrapper.aux_projection = nn.Linear(16, 32, bias=False)
    wrapper.get_output_embeddings = _raise_output_embeddings.__get__(wrapper)

    instance = _wrapper(Def, wrapper)

    with pytest.raises(NotImplementedError):
        instance.get_output_embeddings()


def test_fallback_still_resolves_standard_head_on_a_decoder_ancestor():
    class Def(BaseQModel):
        @classmethod
        def extract_layers_node(cls):
            return ["model.layers"]

    wrapper = nn.Module()
    wrapper.model = nn.Module()
    wrapper.model.layers = nn.ModuleList()
    head = nn.Linear(16, 32, bias=False)
    wrapper.model.lm_head = head
    wrapper.get_output_embeddings = _raise_output_embeddings.__get__(wrapper)

    instance = _wrapper(Def, wrapper)

    assert instance.get_output_embeddings() is head
