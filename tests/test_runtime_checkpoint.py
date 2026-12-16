# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The checkpoint-conversion seam keeps modeling code off framework imports."""

import ast
from pathlib import Path

import torch
import transformers.conversion_mapping as framework_conversion
import transformers.core_model_loading as framework_core
from torch import nn

from gptqmodel.models.ports import runtime
from gptqmodel.models.ports.runtime import checkpoint, conversion_ops, conversion_utils


_OWNED_OPERATIONS = (
    "Chunk",
    "Concatenate",
    "ConversionOps",
    "Interleave",
    "MergeModulelist",
    "Split",
    "Transpose",
)

_FRAMEWORK_SEAM_NAMES = (
    "PrefixChange",
    "WeightConverter",
    "WeightRenaming",
    "get_checkpoint_conversion_mapping",
    "register_checkpoint_conversion_mapping",
)

_OWNED_HELPERS = (
    "apply_converters",
    "apply_renamings",
    "build_glob_alternation",
    "dot_natural_key",
)


def test_checkpoint_seam_owns_conversion_operations():
    for name in _OWNED_OPERATIONS:
        assert hasattr(checkpoint, name), name
        assert hasattr(runtime, name), name
        assert getattr(checkpoint, name) is getattr(conversion_ops, name), name
        assert getattr(runtime, name) is getattr(conversion_ops, name), name
        assert getattr(framework_core, name) is not getattr(conversion_ops, name), name


def test_checkpoint_seam_reexports_the_framework_objects():
    for name in _FRAMEWORK_SEAM_NAMES:
        assert hasattr(checkpoint, name), name
        assert hasattr(runtime, name), name
        framework_object = getattr(framework_core, name, None)
        if framework_object is None:
            framework_object = getattr(framework_conversion, name)
        assert getattr(checkpoint, name) is framework_object, name
        assert getattr(runtime, name) is framework_object, name


def test_checkpoint_seam_owns_conversion_helpers():
    for name in _OWNED_HELPERS:
        assert hasattr(checkpoint, name), name
        assert getattr(checkpoint, name) is getattr(conversion_utils, name), name
        assert getattr(framework_core, name) is not getattr(conversion_utils, name), name
    assert runtime.apply_renamings is conversion_utils.apply_renamings
    assert runtime.build_glob_alternation is conversion_utils.build_glob_alternation


def test_owned_apply_renamings_and_converters_match_framework_objects():
    rename = framework_core.WeightRenaming(r"^old\.(.*)", r"new.\1")
    converter = framework_core.WeightConverter(
        "source.weight",
        "target.weight",
        operations=[checkpoint.Transpose(dim0=0, dim1=1)],
    )

    key = "old.model.weight"
    assert checkpoint.apply_renamings(key, [rename]) == framework_core.apply_renamings(key, [rename])

    key = "source.weight"
    assert checkpoint.apply_converters(key, [converter]) == framework_core.apply_converters(key, [converter])
    assert checkpoint.apply_converters("other.weight", [converter]) == ("other.weight", None)


def test_owned_build_glob_alternation_accepts_transforms_and_strings():
    rename = framework_core.WeightRenaming(r"^old\.", "new.")
    alternation, sources, targets = checkpoint.build_glob_alternation([rename, "literal.*.weight"])
    assert alternation.search("old.layer.weight") is not None
    assert alternation.search("literal.layer.weight") is not None
    assert set(sources.values()) == {r"^old\.", "literal.*.weight"}
    assert set(targets.values()) == {"new.", "literal.*.weight"}


def test_owned_dot_natural_key_orders_numeric_parts():
    names = ["layers.10.mlp.weight", "layers.2.mlp.weight", "layers.1.mlp.weight"]
    assert sorted(names, key=checkpoint.dot_natural_key) == [
        "layers.1.mlp.weight",
        "layers.2.mlp.weight",
        "layers.10.mlp.weight",
    ]


def test_modeling_code_imports_checkpoint_conversions_from_the_runtime():
    offenders = []
    seam = Path("gptqmodel/models/ports/runtime/checkpoint.py").resolve()
    for root in ("gptqmodel/models", "gptqmodel/utils"):
        for path in sorted(Path(root).rglob("*.py")):
            if path.resolve() == seam:
                continue
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if not isinstance(node, ast.ImportFrom) or node.module is None:
                    continue
                if node.module in ("transformers.core_model_loading", "transformers.conversion_mapping"):
                    offenders.append(f"{path}:{node.lineno} {node.module}")
    assert offenders == []


def test_chunk_and_concatenate_round_trip():
    tensor = torch.arange(12).reshape(6, 2)
    chunked = checkpoint.Chunk(dim=0).convert(
        {"source.weight": tensor},
        ["source.weight"],
        ["target.0.weight", "target.1.weight"],
    )
    assert [tuple(value.shape) for value in chunked.values()] == [(3, 2), (3, 2)]
    restored = checkpoint.Concatenate(dim=0).convert(
        {name: [value] for name, value in chunked.items()},
        ["target.0.weight", "target.1.weight"],
        ["source.weight"],
    )
    assert torch.equal(restored["source.weight"], tensor)


def test_chunk_reads_num_shards_from_text_config():
    class Config:
        num_shards = 2

        def get_text_config(self):
            return self

    tensor = torch.arange(8)
    chunked = checkpoint.Chunk(dim=0, num_shards_attribute="num_shards").convert(
        {"source.weight": tensor},
        ["source.weight"],
        ["target.*.weight"],
        config=Config(),
    )
    assert list(chunked) == ["target.0.weight", "target.1.weight"]
    assert torch.equal(chunked["target.0.weight"], tensor[:4])
    assert torch.equal(chunked["target.1.weight"], tensor[4:])


def test_interleave_round_trip():
    tensor = torch.arange(24).reshape(2, 6, 2)
    interleaved = checkpoint.Interleave(dim=1).convert(
        {"source.weight": tensor},
        ["source.weight"],
        ["target.weight"],
    )["target.weight"]
    restored = checkpoint.Interleave(dim=1, inverse=True).convert(
        {"target.weight": interleaved},
        ["target.weight"],
        ["source.weight"],
    )["source.weight"]
    assert torch.equal(restored, tensor)


def test_merge_modulelist_and_split_modulelist_round_trip():
    tensors = [torch.arange(4).reshape(2, 2), torch.arange(4, 8).reshape(2, 2)]
    merged = checkpoint.MergeModulelist(dim=0).convert(
        {"source.*.weight": tensors},
        ["source.*.weight"],
        ["target.weight"],
    )["target.weight"]
    assert torch.equal(merged, torch.stack(tensors, dim=0))

    split_op = checkpoint.MergeModulelist(dim=0).reverse_op
    split = split_op.convert(
        {"target.weight": merged},
        ["target.weight"],
        ["source.*.weight"],
    )
    assert list(split) == ["source.0.weight", "source.1.weight"]
    for index, tensor in enumerate(tensors):
        assert torch.equal(split[f"source.{index}.weight"], tensor)


def test_split_uses_target_parameter_shapes():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.first = nn.Linear(3, 2, bias=False)
            self.second = nn.Linear(3, 4, bias=False)

    tensor = torch.arange(18, dtype=torch.float32).reshape(6, 3)
    split = checkpoint.Split(dim=0).convert(
        {"source.weight": tensor},
        ["source.weight"],
        ["first.weight", "second.weight"],
        full_layer_name="first.weight",
        model=Model(),
    )
    assert torch.equal(split["first.weight"], tensor[:2])
    assert torch.equal(split["second.weight"], tensor[2:])


def test_transpose_round_trip_and_check_dims():
    tensor = torch.arange(6).reshape(2, 3)
    transposed = checkpoint.Transpose(dim0=0, dim1=1).convert(
        {"source.weight": tensor},
        ["source.weight"],
        ["target.weight"],
    )["target.weight"]
    assert tuple(transposed.shape) == (3, 2)
    restored = checkpoint.Transpose(dim0=1, dim1=0).convert(
        {"target.weight": transposed},
        ["target.weight"],
        ["source.weight"],
    )["source.weight"]
    assert torch.equal(restored, tensor)

    class Model(nn.Module):
        def __init__(self, shape):
            super().__init__()
            self.weight = nn.Parameter(torch.empty(shape))

    checked = checkpoint.Transpose(dim0=0, dim1=1, check_dims=True).convert(
        {"source.weight": tensor},
        ["source.weight"],
        ["weight"],
        full_layer_name="weight",
        model=Model(tensor.shape),
    )["weight"]
    assert checked is tensor


def test_framework_converter_accepts_owned_operations():
    converter = framework_core.WeightConverter(
        "source.weight",
        ["target.0.weight", "target.1.weight"],
        operations=[checkpoint.Chunk(dim=0)],
    )
    converter.collected_tensors["source.weight"].append(lambda: torch.arange(8).reshape(4, 2))
    converted = converter.convert("source.weight")
    assert set(converted) == {"target.0.weight", "target.1.weight"}

    reverse = converter.reverse_transform()
    assert isinstance(reverse.operations[0], checkpoint.Concatenate)


def test_owned_operation_reverse_is_owned():
    operations = (
        checkpoint.Chunk(dim=0),
        checkpoint.Concatenate(dim=0),
        checkpoint.Interleave(dim=0),
        checkpoint.MergeModulelist(dim=0),
        checkpoint.Split(dim=0),
        checkpoint.Transpose(dim0=0, dim1=1),
    )
    for operation in operations:
        assert isinstance(operation.reverse_op, checkpoint.ConversionOps)
