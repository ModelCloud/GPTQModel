# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The package-owned ``can_return_tuple`` and ``deprecate_kwarg`` decorators."""

from types import SimpleNamespace

import pytest

from gptqmodel.models.ports.runtime import can_return_tuple, deprecate_kwarg
from gptqmodel.models.ports.runtime.outputs import CausalLMOutputWithPast


class _Model:
    def __init__(self, return_dict=True):
        self.config = SimpleNamespace(return_dict=return_dict)

    @can_return_tuple
    def forward(self, value, return_dict=None):
        return CausalLMOutputWithPast(logits=value)


def test_can_return_tuple_honours_config_return_dict():
    output = _Model(return_dict=False).forward(1)
    assert isinstance(output, tuple)
    assert output == (1,)


def test_can_return_tuple_honours_keyword_override():
    assert isinstance(_Model().forward(1), CausalLMOutputWithPast)
    assert _Model().forward(1, return_dict=False) == (1,)


def test_can_return_tuple_treats_none_as_default():
    assert isinstance(_Model().forward(1, return_dict=None), CausalLMOutputWithPast)


def test_deprecate_kwarg_renames_and_warns():
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(self, cache=None):
        return cache

    with pytest.warns(FutureWarning, match="past_key_values"):
        assert forward(object(), past_key_values=7) == 7
    assert forward(object(), cache=8) == 8


def test_deprecate_kwarg_prefers_the_new_name_when_both_are_set():
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(self, cache=None):
        return cache

    with pytest.warns(FutureWarning, match="Both"):
        assert forward(object(), past_key_values=1, cache=2) == 2


def test_deprecate_kwarg_raises_when_requested():
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache", raise_if_both_names=True)
    def forward(self, cache=None):
        return cache

    with pytest.raises(ValueError, match="Both"):
        forward(object(), past_key_values=1, cache=2)


def test_deprecate_kwarg_without_a_new_name_only_warns():
    @deprecate_kwarg("_deprecated", "0")
    def forward(**kwargs):
        return kwargs

    with pytest.warns(FutureWarning, match="_deprecated"):
        assert forward(_deprecated=3) == {"_deprecated": 3}


class _DecoratedParent:
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(self, hidden_states, cache=None):
        return self.q(hidden_states), self.k(hidden_states), self.v(hidden_states)


def test_fusion_strips_the_package_decorators():
    from gptqmodel.models.fusion import _parent_template

    assert _parent_template(_DecoratedParent.forward, ("q", "k", "v")) is not None
