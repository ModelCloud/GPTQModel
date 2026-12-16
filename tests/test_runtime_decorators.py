# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The package-owned ``can_return_tuple`` and ``deprecate_kwarg`` decorators."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
from transformers.utils.deprecation import deprecate_kwarg as framework_deprecate_kwarg
from transformers.utils.generic import can_return_tuple as framework_can_return_tuple

from gptqmodel.models.ports.runtime import (
    add_start_docstrings,
    auto_docstring,
    can_return_tuple,
    deprecate_attr,
    deprecate_kwarg,
    merge_with_config_defaults,
)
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


class _FrameworkDecoratedParent:
    @framework_deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(self, hidden_states, cache=None):
        return self.q(hidden_states), self.k(hidden_states), self.v(hidden_states)


def test_fusion_strips_the_framework_decorators():
    from gptqmodel.models.fusion import _parent_template

    assert _parent_template(_FrameworkDecoratedParent.forward, ("q", "k", "v")) is not None


def test_forward_wrapper_callback_covers_package_and_framework_decorators():
    from gptqmodel.models.ports.runtime import decorators

    assert decorators.forward_wrapper_callback(
        deprecate_kwarg("_deprecated", "0")(lambda: None)
    ) == "func"
    assert decorators.forward_wrapper_callback(can_return_tuple(lambda self: None)) == "func"
    assert decorators.forward_wrapper_callback(
        framework_deprecate_kwarg("_deprecated", "0")(lambda: None)
    ) == "func"
    assert decorators.forward_wrapper_callback(
        framework_can_return_tuple(lambda self: None)
    ) == "func"
    assert decorators.forward_wrapper_callback(lambda: None) is None


def test_runtime_decorators_do_not_import_transformers():
    path = Path("gptqmodel/models/ports/runtime/decorators.py")
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("transformers"):
            raise AssertionError(f"{path} imports {node.module}")
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("transformers"):
                    raise AssertionError(f"{path} imports {alias.name}")


def test_fusion_does_not_import_transformers():
    path = Path("gptqmodel/models/fusion.py")
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("transformers"):
            raise AssertionError(f"{path}:{node.lineno} imports {node.module}")
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("transformers"):
                    raise AssertionError(f"{path}:{node.lineno} imports {alias.name}")


class _MergedConfig:
    def __init__(self, **config):
        self.config = SimpleNamespace(**config)
        self.gradient_checkpointing = False
        self.training = False
        self.seen_is_causal = None

    @merge_with_config_defaults
    def forward(
        self,
        x=None,
        use_cache=None,
        vision_feature_layer=None,
        vision_feature_select_strategy=None,
        vision_aspect_ratio=None,
        **kwargs,
    ):
        self.seen_is_causal = getattr(self.config, "is_causal", "<absent>")
        return (
            x,
            use_cache,
            vision_feature_layer,
            vision_feature_select_strategy,
            vision_aspect_ratio,
            kwargs.get("is_causal", "<absent>"),
        )


def test_merge_with_config_defaults_fills_omitted_arguments():
    model = _MergedConfig(
        use_cache=True,
        vision_feature_layer=-2,
        vision_feature_select_strategy="default",
        vision_aspect_ratio="anyres",
    )
    assert model.forward(1) == (1, True, -2, "default", "anyres", "<absent>")


def test_merge_with_config_defaults_prefers_explicit_arguments():
    model = _MergedConfig(use_cache=True, vision_feature_layer=-2)
    assert model.forward(1, False, -1, "full") == (1, False, -1, "full", None, "<absent>")


def test_merge_with_config_defaults_exposes_is_causal_only_during_the_call():
    model = _MergedConfig(use_cache=False, is_causal=True)
    assert model.forward(1)[5] is True
    assert model.seen_is_causal is True
    assert model.config.is_causal is True


def test_merge_with_config_defaults_removes_a_temporary_is_causal():
    model = _MergedConfig(use_cache=False)
    model.forward(1, is_causal=True)
    assert model.seen_is_causal is True
    assert not hasattr(model.config, "is_causal")


def test_merge_with_config_defaults_disables_use_cache_under_checkpointing():
    from gptqmodel.models.ports.runtime import decorators

    decorators._warned.clear()
    model = _MergedConfig(use_cache=True)
    model.gradient_checkpointing = True
    model.training = True
    assert model.forward(1)[1] is False


def test_merge_with_config_defaults_rejects_an_unknown_vision_strategy():
    model = _MergedConfig(use_cache=False, vision_feature_select_strategy="wide")
    with pytest.raises(ValueError, match="select feature strategy"):
        model.forward(1)


def test_merge_with_config_defaults_matches_the_framework_decorator():
    from transformers.utils.generic import merge_with_config_defaults as framework

    class Framework:
        def __init__(self, **config):
            self.config = SimpleNamespace(**config)
            self.gradient_checkpointing = False
            self.training = False
            self.seen_is_causal = None

        @framework
        def forward(
            self,
            x=None,
            use_cache=None,
            vision_feature_layer=None,
            vision_feature_select_strategy=None,
            vision_aspect_ratio=None,
            **kwargs,
        ):
            self.seen_is_causal = getattr(self.config, "is_causal", "<absent>")
            return (
                x,
                use_cache,
                vision_feature_layer,
                vision_feature_select_strategy,
                vision_aspect_ratio,
                kwargs.get("is_causal", "<absent>"),
            )

    configs = [
        {
            "use_cache": True,
            "vision_feature_layer": -2,
            "vision_feature_select_strategy": "default",
            "vision_aspect_ratio": "anyres",
        },
        {"use_cache": False, "vision_feature_layer": 0, "vision_feature_select_strategy": "full"},
        {"is_causal": True},
        {"is_causal": False},
        {"use_cache": True, "is_causal": None},
    ]
    calls = [((1,), {}), ((1, False), {}), ((1,), {"use_cache": False}), ((1,), {"vision_feature_layer": 3})]
    for config in configs:
        for args, kwargs in calls:
            ours = _MergedConfig(**config).forward(*args, **kwargs)
            theirs = Framework(**config).forward(*args, **kwargs)
            assert ours == theirs, (config, args, kwargs, ours, theirs)


def test_deprecate_attr_resolves_removed_attribute_with_a_future_warning():
    module = SimpleNamespace()
    getattr_with_deprecation = deprecate_attr(
        "demo", remove={"OldName": (module, "5.40.0")}, rename={"NewName": (module, "6.0.0")}
    )

    with pytest.warns(FutureWarning, match="OldName.*5.40.0"):
        assert getattr_with_deprecation("OldName") is module
    with pytest.warns(FutureWarning, match="NewName.*6.0.0"):
        assert getattr_with_deprecation("NewName") is module


def test_deprecate_attr_rejects_overlapping_remove_and_rename():
    with pytest.raises(ValueError, match="both"):
        deprecate_attr("demo", remove={"Same": (object, "1.0.0")}, rename={"Same": (object, "2.0.0")})


def test_deprecate_attr_raises_for_unknown_attributes():
    getattr_with_deprecation = deprecate_attr("demo")
    with pytest.raises(AttributeError, match="module 'demo' has no attribute 'missing'"):
        getattr_with_deprecation("missing")


def test_auto_docstring_keeps_the_object_and_its_docstring():
    class Documented:
        """Hand-written docstring."""

    assert auto_docstring(Documented) is Documented
    assert auto_docstring(checkpoint="org/model")(Documented) is Documented
    assert auto_docstring(custom_intro="Intro")(Documented) is Documented
    assert Documented.__doc__ == "Hand-written docstring."

    def documented_function():
        """Function docstring."""

    assert auto_docstring(documented_function) is documented_function
    assert auto_docstring(custom_args="x")(documented_function) is documented_function
    assert documented_function.__doc__ == "Function docstring."


def test_add_start_docstrings_prepends_to_the_docstring():
    @add_start_docstrings("Header.\n", "Second line.\n")
    def documented():
        """Body."""

    assert documented.__doc__ == "Header.\nSecond line.\nBody."

    @add_start_docstrings("Header only.\n")
    def without_docstring():
        pass

    assert without_docstring.__doc__ == "Header only.\n"


def test_modeling_code_does_not_import_auto_docstring_from_transformers():
    offenders = []
    for path in sorted(Path("gptqmodel/models").rglob("*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or node.module is None:
                continue
            if node.module.startswith("transformers.utils"):
                for alias in node.names:
                    if alias.name == "auto_docstring":
                        offenders.append(f"{path}:{node.lineno}")
    assert offenders == []
