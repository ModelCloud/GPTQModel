# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Declared AWQ folds are resolved per concrete layer variant.

The generic planner selects a source from module-tree order, widths and tags.
A same-width projection on another branch can satisfy those checks, so a
definition must be able to declare the qualified source, its scaled targets and
the extra consumers that need compensation. These cases pin the declaration
contract, the pre-mutation validation, and the plain-quantization variant.
"""

from __future__ import annotations

import importlib
import logging
from types import SimpleNamespace

import pytest
import torch
from awq_neutrality import _wrapper
from tokenizers import Tokenizer, models, pre_tokenizers
from torch import nn
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from gptqmodel import OffloadConfig
from gptqmodel.models.base import BaseQModel
from gptqmodel.quantization.awq.fold_rules import DROP, planned_group
from gptqmodel.utils.load_policy import PlacementConfig


WIDTH = 8
TOKENS = 4


def test_planned_group_rejects_a_zero_size_source():
    """A config-disabled projection cannot be a fold source (#6657 follow-up)."""

    layer = nn.Module()
    layer.source = nn.Linear(WIDTH, 0, bias=False)
    layer.target = nn.Linear(0, WIDTH, bias=False)
    verdict = planned_group(
        layer,
        SimpleNamespace(find=lambda name: None),
        {"prev_op": layer.source, "layers": [layer.target]},
    )
    assert verdict.kind == DROP
    assert "no weight elements" in verdict.reason


class _BranchLayer(nn.Module):
    """``out(left(norm(x))) + right(norm(x))`` plus an optional router."""

    def __init__(self, width: int = WIDTH, router: bool = False):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.mixer = nn.Module()
        self.mixer.left = nn.Linear(width, width, bias=False)
        self.mixer.right = nn.Linear(width, width, bias=False)
        if router:
            self.mixer.router = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, width, bias=False)

    def forward(self, hidden_states):
        normed = self.norm(hidden_states)
        value = self.out(self.mixer.left(normed)) + self.mixer.right(normed)
        if hasattr(self.mixer, "router"):
            value = value + self.mixer.router(normed)
        return value


class _SyntheticModel(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer
        self.config = SimpleNamespace()


_TREE = [
    "synthetic",
    "#",
    {
        "norm": ("norm:!",),
        "mixer": {
            "left": ("left:0",),
            "right": ("right:0",),
        },
        "out": ("out:1",),
    },
]

_TREE_REORDERED = [
    "synthetic",
    "#",
    {
        "norm": ("norm:!",),
        "mixer": {
            "right": ("right:0",),
            "left": ("left:0",),
        },
        "out": ("out:1",),
    },
]

_TREE_ROUTER = [
    "synthetic",
    "#",
    {
        "norm": ("norm:!",),
        "mixer": {
            "left": ("left:0",),
            "router": ("router:!",),
            "right": ("right:0",),
        },
        "out": ("out:1",),
    },
]


class _DeclaredBranchQModel(BaseQModel):
    module_tree = _TREE

    def awq_fold_declarations(self, layer):
        return [{"source": "norm", "targets": ("mixer.left", "mixer.right")}]


class _ReorderedBranchQModel(_DeclaredBranchQModel):
    module_tree = _TREE_REORDERED


class _PlainBranchQModel(_DeclaredBranchQModel):
    def awq_fold_declarations(self, layer):
        return []


class _DefaultBranchQModel(BaseQModel):
    module_tree = _TREE


class _TreeOrderBranchQModel(_DefaultBranchQModel):
    awq_groups_from_tree_order = True


class _MissingTargetQModel(_DeclaredBranchQModel):
    def awq_fold_declarations(self, layer):
        return [{"source": "norm", "targets": ("mixer.missing",)}]


class _MissingSourceQModel(_DeclaredBranchQModel):
    def awq_fold_declarations(self, layer):
        return [{"source": "missing_norm", "targets": ("mixer.left",)}]


class _MissingConsumerQModel(_DeclaredBranchQModel):
    def awq_fold_declarations(self, layer):
        return [
            {
                "source": "norm",
                "targets": ("mixer.left",),
                "consumers": ("mixer.missing_router",),
            }
        ]


class _ConflictingSourcesQModel(_DeclaredBranchQModel):
    def awq_fold_declarations(self, layer):
        return [
            {"source": "norm", "targets": ("mixer.left",)},
            {"source": "out", "targets": ("mixer.left",)},
        ]


class _RouterConsumerQModel(_DeclaredBranchQModel):
    module_tree = _TREE_ROUTER

    def awq_fold_declarations(self, layer):
        return [
            {
                "source": "norm",
                "targets": ("mixer.left", "mixer.right"),
                "consumers": ("mixer.router",),
            }
        ]


def _features() -> dict[str, torch.Tensor]:
    torch.manual_seed(0)
    return {
        "mixer.left": torch.randn(TOKENS, WIDTH),
        "mixer.right": torch.randn(TOKENS, WIDTH),
        "out": torch.randn(TOKENS, WIDTH),
    }


def _edges(layer, nodes):
    names = {id(module): name for name, module in layer.named_modules()}
    return [
        (
            names[id(node["prev_op"])],
            tuple(names[id(target)] for target in node["layers"]),
        )
        for node in nodes
    ]


def _declaration_error_type():
    """The declared error when available; ``ValueError`` keeps HEAD runnable."""

    module = importlib.import_module("gptqmodel.models.base")
    return getattr(module, "AWQFoldDeclarationError", ValueError)


def _case(definition, *, router: bool = False):
    torch.manual_seed(1)
    layer = _BranchLayer(router=router).eval()
    model = _SyntheticModel(layer)
    wrapper = _wrapper(definition, model, definition.module_tree)
    return layer, model, wrapper


def test_declaration_api_exports_and_normalizes_paths():
    from gptqmodel.models.base import AWQFoldDeclaration

    fold = AWQFoldDeclaration(
        source="norm",
        targets="mixer.left",
        consumers="mixer.router",
    )
    assert fold.source == "norm"
    assert fold.targets == ("mixer.left",)
    assert fold.consumers == ("mixer.router",)


def test_merge_keeps_the_group_boundary_when_a_fold_adds_only_consumers():
    """phi4mm's data adds the `lora_A` adapters to the derived norm fold of the same target."""

    from gptqmodel.models.awq_folds import AWQFoldDeclaration, merge_by_source

    derived = AWQFoldDeclaration("input_layernorm", "self_attn.qkv_proj.base_layer")
    data = AWQFoldDeclaration(
        "input_layernorm", "self_attn.qkv_proj.base_layer", consumers="self_attn.qkv_proj.lora_A.vision",
        partial_replay=True,
    )
    assert merge_by_source([derived, data]) == [
        AWQFoldDeclaration(
            "input_layernorm", "self_attn.qkv_proj.base_layer", consumers="self_attn.qkv_proj.lora_A.vision",
            boundary="self_attn", partial_replay=True,
        )
    ]
    # A fold that adds a target still re-anchors the group to its targets.
    (merged,) = merge_by_source([derived, AWQFoldDeclaration("input_layernorm", "mlp.up_proj")])
    assert (merged.boundary, merged.span_roots, merged.partial_replay) == ("self_attn", True, False)


def test_declared_fold_ignores_same_width_sibling_branch():
    """The declaration wins over a same-width wrong-branch generic source."""

    layer, _model, wrapper = _case(_DeclaredBranchQModel)
    features = _features()
    nodes = wrapper.awq_get_modules_for_scaling(layer, features, {})

    assert _edges(layer, nodes) == [("norm", ("mixer.left", "mixer.right"))]
    # Search/replay inputs are retained: one common forward scores both targets
    # from the first target's captured input.
    assert nodes[0]["inp"] is features["mixer.left"]
    assert nodes[0]["module2inspect"] is layer.mixer


def test_sibling_reorder_keeps_resolved_fold_edges():
    """Tree order may change; the declared fold edges and forward must not."""

    layer, model, _wrapper_left = _case(_DeclaredBranchQModel)
    wrapper_right = _wrapper(_ReorderedBranchQModel, model, _ReorderedBranchQModel.module_tree)
    features = _features()
    hidden = torch.randn(TOKENS, WIDTH)
    reference = layer(hidden).clone()

    left_edges = _edges(
        layer, _wrapper_left.awq_get_modules_for_scaling(layer, features, {})
    )
    right_edges = _edges(
        layer, wrapper_right.awq_get_modules_for_scaling(layer, features, {})
    )

    assert left_edges == right_edges == [("norm", ("mixer.left", "mixer.right"))]
    torch.testing.assert_close(layer(hidden), reference)


def test_plain_only_declaration_returns_no_fold_and_does_not_mutate():
    layer, _model, wrapper = _case(_PlainBranchQModel)
    features = _features()
    snapshot = {name: value.clone() for name, value in layer.state_dict().items()}

    nodes = wrapper.awq_get_modules_for_scaling(layer, features, {})

    assert nodes == []
    for name, value in snapshot.items():
        torch.testing.assert_close(layer.state_dict()[name], value, rtol=0, atol=0)


def test_default_declaration_is_the_role_derived_fold_set():
    """Without an override the folds come from module-plan roles, not tree order.

    The layer computes ``out(left(norm(x))) + right(norm(x))``. The tree tracker
    takes each block's predecessor in tree order and folds ``left`` into
    ``right`` and ``right`` into ``out``; neither reads that output. The
    role-derived default folds only the norm into the block after it, and
    ``right`` (a sibling the tree does not tag ``:in=``) stays unscaled.
    ``awq_groups_from_tree_order`` keeps the tracker.
    """

    layer, model, wrapper = _case(_DefaultBranchQModel)
    tracker = _wrapper(_TreeOrderBranchQModel, model, _TreeOrderBranchQModel.module_tree)
    features = _features()

    nodes = wrapper.awq_get_modules_for_scaling(layer, features, {})
    assert _edges(layer, nodes) == [("norm", ("mixer.left",))]
    assert nodes[0]["inp"] is features["mixer.left"]
    assert nodes[0]["module2inspect"] is layer.mixer
    generic = BaseQModel._awq_generic_get_modules_for_scaling(wrapper, layer, features, {})
    assert _edges(layer, generic) == [
        ("norm", ("mixer.left",)),
        ("mixer.left", ("mixer.right",)),
        ("mixer.right", ("out",)),
    ]
    assert _edges(layer, tracker.awq_get_modules_for_scaling(layer, features, {})) == _edges(layer, generic)


def test_declared_fold_without_captured_target_is_kept_without_a_search_input(caplog):
    """A declaration with no captured target stays planned but has no search input.

    Keeping the node (instead of dropping the whole fold) is what lets the
    processor see that every reader is starved and fall the group back to plain
    quantization; an excluded reader must not be folded away from its source
    (#6630).
    """

    layer, _model, wrapper = _case(_DeclaredBranchQModel)
    features = {"out": torch.randn(TOKENS, WIDTH)}

    with caplog.at_level(logging.WARNING):
        nodes = wrapper.awq_get_modules_for_scaling(layer, features, {})

    assert len(nodes) == 1
    node = nodes[0]
    assert node["prev_op"] is layer.norm
    assert node["layers"] == [layer.mixer.left, layer.mixer.right]
    assert node["inp"] is None
    assert node["_input_feature_name"] is None
    messages = [
        record.getMessage()
        for record in caplog.records
        if record.levelno >= logging.WARNING
    ]
    assert any(
        "keeping declared fold `norm`" in message
        and type(layer).__name__ in message
        and "mixer.left" in message
        and "mixer.right" in message
        and "fall back to plain quantization" in message
        for message in messages
    ), messages


@pytest.mark.parametrize(
    "definition,offending_path",
    [
        (_MissingTargetQModel, "mixer.missing"),
        (_MissingSourceQModel, "missing_norm"),
        (_MissingConsumerQModel, "mixer.missing_router"),
        (_ConflictingSourcesQModel, "mixer.left"),
    ],
    ids=["target", "source", "consumer", "conflicting-sources"],
)
def test_malformed_declaration_fails_before_mutation(definition, offending_path):
    layer, _model, wrapper = _case(definition)
    features = _features()
    snapshot = {name: value.clone() for name, value in layer.state_dict().items()}

    with pytest.raises(_declaration_error_type()) as excinfo:
        wrapper.awq_get_modules_for_scaling(layer, features, {})

    message = str(excinfo.value)
    assert "AWQ fold declaration" in message
    assert type(layer).__name__ in message
    assert offending_path in message
    for name, value in snapshot.items():
        torch.testing.assert_close(layer.state_dict()[name], value, rtol=0, atol=0)


def test_declared_consumers_are_translated_and_compensated():
    layer, _model, wrapper = _case(_RouterConsumerQModel, router=True)
    features = _features()
    nodes = wrapper.awq_get_modules_for_scaling(layer, features, {})

    assert _edges(layer, nodes) == [("norm", ("mixer.left", "mixer.right"))]
    assert nodes[0]["_scale_consumers"] == ["mixer.router"]

    hidden = torch.randn(TOKENS, WIDTH)
    reference = layer(hidden).clone()
    scales = torch.linspace(0.55, 1.45, WIDTH)
    snapshot = {name: value.clone() for name, value in layer.state_dict().items()}
    try:
        from gptqmodel.quantization.awq.quantize.scale import apply_scale

        apply_scale(
            layer,
            [("norm", ["mixer.left", "mixer.right"], scales, None)],
            consumer_map={"norm": ["mixer.router"]},
        )
        torch.testing.assert_close(layer(hidden), reference, rtol=0, atol=1e-5)
    finally:
        layer.load_state_dict(snapshot)


@pytest.fixture(scope="module")
def tiny_llama(tmp_path_factory):
    path = tmp_path_factory.mktemp("awq-plain-only-5995")
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=128,
        pad_token_id=0,
        tie_word_embeddings=False,
    )
    config._attn_implementation = "eager"
    LlamaForCausalLM(config).half().eval().save_pretrained(path)
    tokenizer = Tokenizer(
        models.WordLevel({f"w{i}": i for i in range(128)}, unk_token="w0")
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="w0", pad_token="w0"
    ).save_pretrained(path)
    return str(path)


def test_plain_only_variant_still_quantizes_and_packs(tiny_llama, tmp_path):
    """An explicit empty plan must not leave supported linears unquantized."""

    from safetensors.torch import load_file

    from gptqmodel import BACKEND, DtypeConfig, GPTQModel
    from gptqmodel.nn_modules.qlinear import BaseQuantLinear
    from gptqmodel.quantization.config import FORMAT, AWQConfig, CalibrationConfig

    config = AWQConfig(
        bits=4,
        group_size=16,
        format=FORMAT.GEMM,
        placement=PlacementConfig(device="cpu"),
        offload=OffloadConfig(enabled=False),
        fallback=None,
    )
    wrapper = GPTQModel.load(
        tiny_llama, quantization=config, dtypes=DtypeConfig(compute=torch.float16), backend=BACKEND.TORCH
    )
    # The concrete layer variant declares that no fold is qualified.
    wrapper.awq_fold_declarations = lambda layer: []
    wrapper.quantize(
        CalibrationConfig(
            dataset=[
                {
                    "input_ids": list(range(3, 35)),
                    "attention_mask": [1] * 32,
                }
            ],
            min_length=1,
        ),
        backend=BACKEND.TORCH,
    )

    expected = {
        f"model.layers.0.{name}"
        for name in (
            "self_attn.q",
            "self_attn.k",
            "self_attn.v",
            "self_attn.out",
            "mlp.gate",
            "mlp.up",
            "mlp.down",
        )
    }
    linears = {
        name
        for name, module in wrapper.model.named_modules()
        if isinstance(module, BaseQuantLinear)
    }
    assert linears == expected

    target = tmp_path / "packed"
    wrapper.save(str(target))
    saved = {
        key: value
        for payload in target.glob("*.safetensors")
        for key, value in load_file(payload).items()
    }
    for module in expected:
        assert {
            f"{module}.qweight",
            f"{module}.qzeros",
            f"{module}.scales",
        } <= saved.keys()
