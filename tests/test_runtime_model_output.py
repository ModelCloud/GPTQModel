# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The package-owned ``ModelOutput`` matches the framework behaviour."""

import ast
import copy
import pickle
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
from transformers.utils import ModelOutput as FrameworkModelOutput

from gptqmodel.models.ports.runtime import ModelOutput
from gptqmodel.models.ports.runtime.model_output import _registered_model_output_types


@dataclass
class _Output(ModelOutput):
    logits: torch.Tensor | None = None
    cache: object | None = None
    hidden_states: tuple[torch.Tensor, ...] | None = None


@dataclass
class _FrameworkOutput(FrameworkModelOutput):
    logits: torch.Tensor | None = None
    cache: object | None = None
    hidden_states: tuple[torch.Tensor, ...] | None = None


@dataclass
class _Pairs(ModelOutput):
    items: list = None


def _build(cls):
    logits = torch.arange(6.0).reshape(2, 3)
    return cls(logits=logits, cache=("cache",), hidden_states=(logits,))


def test_mapping_and_attribute_behaviour_match_the_framework():
    ours, theirs = _build(_Output), _build(_FrameworkOutput)

    assert list(ours.keys()) == list(theirs.keys()) == ["logits", "cache", "hidden_states"]
    assert len(ours.to_tuple()) == len(theirs.to_tuple())
    assert torch.equal(ours.to_tuple()[0], theirs.to_tuple()[0])
    assert ours.to_tuple()[1] == theirs.to_tuple()[1]
    assert torch.equal(ours.to_tuple()[2][0], theirs.to_tuple()[2][0])
    assert ours[0] is ours.logits
    assert ours[-1] is ours.hidden_states
    assert ours["cache"] == theirs["cache"] == ("cache",)
    ours_slice, theirs_slice = ours[1:], theirs[1:]
    assert len(ours_slice) == len(theirs_slice) == 2
    assert ours_slice[0] == theirs_slice[0]
    assert torch.equal(ours_slice[1][0], theirs_slice[1][0])
    assert "logits" in ours and "missing" not in ours
    assert ours.get("missing", "default") == "default"
    assert [key for key, _ in ours.items()] == [key for key, _ in theirs.items()]


def test_assignment_updates_the_mapping_like_the_framework():
    ours, theirs = _build(_Output), _build(_FrameworkOutput)
    tensor = torch.ones(2, 2)

    ours.logits = tensor
    theirs.logits = tensor
    assert ours["logits"] is tensor and theirs["logits"] is tensor

    ours["cache"] = None
    theirs["cache"] = None
    assert ours.get("cache") is None and theirs.get("cache") is None
    assert "cache" in ours and "cache" in theirs


@pytest.mark.parametrize("method", ["__delitem__", "setdefault", "pop", "update"])
def test_mutation_helpers_are_rejected_like_the_framework(method):
    ours, theirs = _build(_Output), _build(_FrameworkOutput)
    args = ("cache",) if method != "update" else ({"cache": 1},)
    with pytest.raises(Exception, match="cannot use"):
        getattr(ours, method)(*args)
    with pytest.raises(Exception, match="cannot use"):
        getattr(theirs, method)(*args)


def test_constructor_requires_a_dataclass():
    class Plain(ModelOutput):
        pass

    with pytest.raises(TypeError, match="must use the @dataclass decorator"):
        Plain()


def test_first_field_dict_unpacks_into_fields():
    ours = _Pairs(items={"logits": 1, "cache": 2})
    theirs = _Pairs(items={"logits": 1, "cache": 2})
    assert ours.logits == theirs.logits == 1
    assert ours.cache == theirs.cache == 2


def test_legacy_cache_keywords_are_accepted_and_mapped():
    ours = _Output(past_key_values=("legacy",))
    theirs = _FrameworkOutput(past_key_values=("legacy",))
    assert ours.cache == theirs.cache == ("legacy",)
    assert ours.past_key_values == theirs.past_key_values == ("legacy",)
    assert ours["past_key_values"] == theirs["past_key_values"] == ("legacy",)
    assert ours.get("cache_params") == theirs.get("cache_params") == ("legacy",)

    with pytest.raises(ValueError, match="both `cache` and `past_key_values`"):
        _Output(cache=("new",), past_key_values=("old",))


def test_pickle_and_deepcopy_roundtrip():
    original = _build(_Output)
    restored = pickle.loads(pickle.dumps(original))
    assert list(restored.keys()) == list(original.keys())
    assert torch.equal(restored.logits, original.logits)
    assert restored.cache == original.cache
    assert torch.equal(restored.hidden_states[0], original.hidden_states[0])
    copied = copy.deepcopy(original)
    assert torch.equal(copied.logits, original.logits)
    assert copied.logits is not original.logits


def test_outputs_are_registered_as_pytree_nodes():
    from torch.utils._pytree import tree_flatten, tree_unflatten

    assert _Output in _registered_model_output_types
    output = _build(_Output)
    leaves, spec = tree_flatten(output)
    rebuilt = tree_unflatten(leaves, spec)
    assert isinstance(rebuilt, _Output)
    assert list(rebuilt.keys()) == list(output.keys())
    for left, right in zip(rebuilt.to_tuple(), output.to_tuple()):
        if torch.is_tensor(left):
            assert torch.equal(left, right)
        else:
            assert left == right


def test_model_output_is_package_owned():
    root = Path(__file__).resolve().parents[1] / "gptqmodel" / "models" / "ports" / "runtime"
    for name in ("outputs.py", "model_output.py"):
        tree = ast.parse((root / name).read_text(encoding="utf-8"), filename=name)
        imports = [
            node.module
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("transformers")
        ]
        assert imports == [], (name, imports)
