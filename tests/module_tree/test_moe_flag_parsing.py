# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""
Unit tests for :moe flag parsing and MoE module detection.
"""
# GPU=-1
from types import SimpleNamespace

import pytest

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.base import AWQ_NO_SCALE_CONSUMER_FLAG, MOE_FLAG, NORM_FLAG, POST_NORM_FLAG, BaseQModel
from gptqmodel.models.definitions.nemotron_h import NemotronHQModel
from gptqmodel.models.module_plan import ModulePlan, iter_variants, split_aliases, split_spec


class TestMoEFlagParsing:
    """Tests for :moe flag parsing utilities."""

    def test_parse_module_flags_basic(self):
        """Test basic flag parsing."""
        name, flags = split_spec("gate_proj")
        assert name == "gate_proj"
        assert flags == []

    def test_parse_module_flags_with_moe(self):
        """Test parsing with :moe flag."""
        name, flags = split_spec("mlp:moe")
        assert name == "mlp"
        assert "moe" in flags

    def test_parse_module_flags_combined(self):
        """Test parsing with multiple flags."""
        name, flags = split_spec("gate:moe:!")
        assert name == "gate"
        assert "moe" in flags
        assert "!" in flags

    def test_parse_module_flags_with_optional_capture(self):
        """Test parsing with :? and order variations."""
        name, flags = split_spec("mlp:moe:?")
        assert name == "mlp"
        assert "moe" in flags
        assert "?" in flags

        name, flags = split_spec("mlp:?:moe")
        assert name == "mlp"
        assert "moe" in flags
        assert "?" in flags

    def test_split_aliases_keeps_checkpoint_aliases_in_order(self):
        assert split_aliases("gate_up_proj|w13:0:gate:up") == (["gate_up_proj", "w13"], ["0", "gate", "up"])
        assert split_spec("gate_up_proj|w13:0:gate:up") == ("gate_up_proj", ["0", "gate", "up"])
        # Empty segments are dropped; an alias-free name falls back to the raw segment.
        assert split_aliases("|:moe::!") == (["|"], ["moe", "!"])
        assert split_aliases("") == ([""], [])

    def test_has_moe_flag(self):
        """Test MoE flag detection."""
        assert BaseQModel.has_moe_flag("mlp:moe") is True
        assert BaseQModel.has_moe_flag("experts:moe") is True
        assert BaseQModel.has_moe_flag("gate:moe:!") is True
        assert BaseQModel.has_moe_flag("mlp:moe:?") is True
        assert BaseQModel.has_moe_flag("mlp:?:moe") is True
        assert BaseQModel.has_moe_flag("gate_proj") is False
        assert BaseQModel.has_moe_flag("gate_proj:!") is False
        assert BaseQModel.has_moe_flag("mlp:mode:?") is False
        assert BaseQModel.has_moe_flag("mlp:?:mode") is False

    def test_has_moe_flag_non_string(self):
        """Test MoE flag detection with non-string input."""
        assert BaseQModel.has_moe_flag(None) is False
        assert BaseQModel.has_moe_flag(123) is False
        assert BaseQModel.has_moe_flag({}) is False

    def test_collect_moe_modules_with_optional_capture(self):
        """Test MoE module collection with :? flag in module tree."""
        module_tree = [
            "model",
            "layers",
            "#",
            {
                "mlp:moe:?": {
                    "experts": {
                        "#": ("gate_proj:0",),
                    },
                },
            }
        ]

        assert ModulePlan.from_tree(module_tree).is_moe("mlp")


class TestMockMoEModel:
    """Mock MoE model for testing."""

    @staticmethod
    def create_mock_model_class(module_tree):
        """Create a mock model class with given module_tree."""

        class MockMoEModel(BaseQModel):
            pass

        MockMoEModel.module_tree = module_tree
        return MockMoEModel


class TestMoEModuleDetection:
    """Tests for MoE module detection from module_tree."""

    def test_collect_moe_modules_simple(self):
        """Test MoE module collection with simple tree."""
        module_tree = [
            "model",
            "layers",
            "#",
            {
                "mlp:moe": {
                    "gate_proj": ("gate_proj:0",),
                    "up_proj": ("up_proj:0",),
                },
            }
        ]

        assert ModulePlan.from_tree(module_tree).is_moe("mlp")

    def test_collect_moe_modules_nested(self):
        """Test MoE module collection with nested structure (experts + shared_experts)."""
        module_tree = [
            "model",
            "layers",
            "#",
            {
                "mlp:moe": {
                    "shared_experts": {
                        "gate_proj": ("gate_proj:0",),
                    },
                    "experts": {
                        "#": ("gate_proj:0", "up_proj:0"),
                    },
                    "gate:!": ("gate:!",),
                },
            }
        ]

        plan = ModulePlan.from_tree(module_tree)
        assert [spec.template for spec in plan.moe_roots()] == ["mlp"]
        for path in ("mlp", "mlp.shared_experts", "mlp.experts", "mlp.gate", "mlp.experts.3.up_proj"):
            assert plan.is_moe(path), path

    def test_is_moe_module_detection(self):
        """Test is_moe_module() detection."""
        module_tree = [
            "model",
            "layers",
            "#",
            {
                "self_attn": {
                    "q_proj": ("q_proj:0",),
                },
                "mlp:moe": {
                    "experts": {
                        "#": ("gate_proj:0",),
                    },
                },
            }
        ]

        MockModel = TestMockMoEModel.create_mock_model_class(module_tree)

        # MoE modules
        assert MockModel.is_moe_module("model.layers.0.mlp") is True
        assert MockModel.is_moe_module("model.layers.0.mlp.experts.5.gate_proj") is True
        assert MockModel.is_moe_module("layers.3.mlp.experts.10") is True

        # Non-MoE modules
        assert MockModel.is_moe_module("model.layers.0.self_attn.q_proj") is False
        assert MockModel.is_moe_module("model.layers.0.self_attn") is False

    def test_is_moe_module_with_optional_capture(self):
        """Test is_moe_module() with :? flag in module tree."""
        module_tree = [
            "model",
            "layers",
            "#",
            {
                "mlp:?:moe": {
                    "experts": {
                        "#": ("gate_proj:0",),
                    },
                },
            }
        ]

        MockModel = TestMockMoEModel.create_mock_model_class(module_tree)

        assert MockModel.is_moe_module("model.layers.0.mlp") is True
        assert MockModel.is_moe_module("model.layers.0.mlp.experts.3.gate_proj") is True

    def test_backward_compatibility_no_moe_flags(self):
        """Test that models without :moe flags still work."""
        module_tree = [
            "model",
            "layers",
            "#",
            {
                "self_attn": {
                    "q_proj": ("q_proj:0",),
                    "k_proj": ("k_proj:0",),
                },
                "mlp": {
                    "gate_proj": ("gate_proj:0",),
                },
            }
        ]

        MockModel = TestMockMoEModel.create_mock_model_class(module_tree)

        assert ModulePlan.from_tree(module_tree).moe_roots() == ()
        assert MockModel.get_moe_module_name() == []
        assert MockModel.is_moe_module("model.layers.0.mlp") is False


class TestMoEModuleName:
    """Tests for MoE module name extraction."""

    def test_get_moe_module_name_glm4(self):
        """Test get_moe_module_name() with GLM-4 style tree."""
        module_tree = [
            "model",
            "layers",
            "#",
            {
                "self_attn": ("q_proj:0",),
                "mlp:moe": {
                    "shared_experts": {"gate_proj": ("gate_proj:0",)},
                },
            }
        ]

        MockModel = TestMockMoEModel.create_mock_model_class(module_tree)
        moe_module_name = MockModel.get_moe_module_name()

        assert moe_module_name == ["mlp"]

    def test_get_moe_module_name_minimax(self):
        """Test get_moe_module_name() with MiniMax-M2 style tree."""
        module_tree = [
            "model",
            "layers",
            "#",
            {
                "self_attn": ("q_proj:0",),
                "block_sparse_moe:moe": {
                    "gate": ("gate:!",),
                    "experts": {"#": ("w1:0",)},
                },
            }
        ]

        MockModel = TestMockMoEModel.create_mock_model_class(module_tree)
        moe_module_name = MockModel.get_moe_module_name()

        assert moe_module_name == ["block_sparse_moe"]

    def test_get_moe_module_name_no_moe(self):
        """Test get_moe_module_name() with no MoE flag."""
        module_tree = [
            "model",
            "layers",
            "#",
            {
                "self_attn": ("q_proj:0",),
                "mlp": {"gate_proj": ("gate_proj:0",)},
            }
        ]

        MockModel = TestMockMoEModel.create_mock_model_class(module_tree)
        moe_module_name = MockModel.get_moe_module_name()

        assert moe_module_name == []

    def test_get_moe_module_name_none_tree(self):
        """Test get_moe_module_name() with None module_tree."""
        MockModel = TestMockMoEModel.create_mock_model_class(None)
        moe_module_name = MockModel.get_moe_module_name()

        assert moe_module_name is None


class TestMoEFlagConstant:
    """Test MOE_FLAG constant."""

    def test_moe_flag_value(self):
        """Test that MOE_FLAG has the correct value."""
        assert MOE_FLAG == ":moe"


def _layer_mappings(tree):
    """First dict after ``#`` in each layout variant."""
    for variant in iter_variants(tree):
        if "#" in variant:
            mapping = next((item for item in variant[variant.index("#") + 1:] if isinstance(item, dict)), None)
            if mapping is not None:
                yield mapping


def _reference_flagged(tree, flag):
    """Independent walk with the pre-ModulePlan semantics of ``_collect_flagged_layer_modules``.

    Dict keys and leaves are visited depth-first; ``#`` expert subtrees are skipped;
    a leaf repeating its parent's last segment denotes the parent itself.
    """
    flag = flag.lstrip(":")
    found = []

    def walk(node, parent):
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "#":
                    continue
                name, flags = split_spec(key)
                path = f"{parent}.{name}" if parent else name
                if flag in flags:
                    found.append(path)
                walk(value, path)
        elif isinstance(node, (list, tuple)):
            for item in node:
                if isinstance(item, dict):
                    walk(item, parent)
                elif isinstance(item, str):
                    name, flags = split_spec(item)
                    if flag not in flags:
                        continue
                    if parent == name or parent.endswith(f".{name}"):
                        found.append(parent)
                    else:
                        found.append(f"{parent}.{name}" if parent else name)

    for mapping in _layer_mappings(tree):
        walk(mapping, "")
    return list(dict.fromkeys(found))


def _reference_moe_roots(tree):
    """Pre-ModulePlan ``get_moe_module_name``: ``:moe`` keys of each layer mapping, in order."""
    roots = [split_spec(key)[0] for mapping in _layer_mappings(tree) for key in mapping if BaseQModel.has_moe_flag(key)]
    return list(dict.fromkeys(roots))


def _effective_trees(definition):
    methods = {"gptq", *(getattr(method, "value", method) for method in (definition.module_tree_overrides or {}))}
    for method in sorted(methods):
        tree = definition._resolve_effective_module_tree(SimpleNamespace(), SimpleNamespace(method=method))
        if tree is not None:
            yield method, tree


@pytest.mark.parametrize("model_type", sorted(MODEL_MAP))
def test_plan_flag_and_moe_queries_match_reference_walk(model_type):
    """ModulePlan answers the norm/postnorm/noconsumer/MoE-root queries exactly, in order."""
    definition = MODEL_MAP[model_type]
    for method, tree in _effective_trees(definition):
        with definition._module_tree_context(tree):
            assert definition.get_norm_modules() == _reference_flagged(tree, NORM_FLAG), method
            assert definition.get_post_norm_modules() == _reference_flagged(tree, POST_NORM_FLAG), method
            assert definition.get_awq_no_scale_consumer_modules() == _reference_flagged(
                tree, AWQ_NO_SCALE_CONSUMER_FLAG
            ), method
            assert definition.get_moe_module_name() == _reference_moe_roots(tree), method


def test_dotted_moe_root_key_is_reported():
    """Nemotron-H declares its MoE root as the dotted key ``mixer.experts:moe``."""
    assert NemotronHQModel.get_moe_module_name() == ["mixer.experts"]


def test_flagged_skips_expert_placeholders_and_folds_parent_repeat_leaves():
    tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!:norm",),
            "mlp:moe": {
                "experts": {"#": ("expert_norm:!:norm", "down_proj:1")},
                "shared_norm:!:norm": ("weight:!",),
            },
            "post_feedforward_layernorm": ("post_feedforward_layernorm:!:postnorm",),
        },
    ]
    plan = ModulePlan.from_tree(tree)
    assert list(plan.flagged(NORM_FLAG)) == _reference_flagged(tree, NORM_FLAG) == ["input_layernorm", "mlp.shared_norm"]
    assert list(plan.flagged(POST_NORM_FLAG)) == ["post_feedforward_layernorm"]
    assert plan.flagged(AWQ_NO_SCALE_CONSUMER_FLAG) == ()
