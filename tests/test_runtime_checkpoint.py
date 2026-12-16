# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The checkpoint-conversion seam keeps modeling code off framework imports."""

import ast
from pathlib import Path
from types import SimpleNamespace

import torch
import transformers.conversion_mapping as framework_conversion
import transformers.core_model_loading as framework_core
from torch import nn

from gptqmodel.models.ports import runtime
from gptqmodel.models.ports.runtime import checkpoint, checkpoint_engine, conversion_ops, conversion_utils


_OWNED_OPERATIONS = (
    "Chunk",
    "Concatenate",
    "ConversionOps",
    "Interleave",
    "MergeModulelist",
    "Split",
    "Transpose",
)

_OWNED_TRANSFORMS = (
    "PrefixChange",
    "WeightConverter",
    "WeightRenaming",
)

_FRAMEWORK_SEAM_NAMES = (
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
        framework_object = getattr(framework_conversion, name)
        assert getattr(checkpoint, name) is framework_object, name
        assert getattr(runtime, name) is framework_object, name


def test_checkpoint_seam_owns_transform_classes_and_engine():
    for name in _OWNED_TRANSFORMS:
        assert hasattr(checkpoint, name), name
        assert hasattr(runtime, name), name
        assert getattr(checkpoint, name) is getattr(checkpoint_engine, name), name
        assert getattr(framework_core, name) is not getattr(checkpoint_engine, name), name

    engine = checkpoint.convert_and_load_state_dict_in_model
    assert engine is checkpoint_engine.convert_and_load_state_dict_in_model
    assert framework_core.convert_and_load_state_dict_in_model is not engine


def test_checkpoint_transform_helpers_classify_owned_and_framework_transforms():
    for module in (checkpoint, framework_core):
        renaming = module.WeightRenaming("^old\\.", "new.")
        prefix_change = module.PrefixChange(prefix_to_add="base_model.")
        converter = module.WeightConverter(
            "packed.weight",
            "target.weight",
            operations=[module.Transpose(dim0=0, dim1=1)],
        )
        assert checkpoint.is_weight_renaming(renaming)
        assert not checkpoint.is_weight_converter(renaming)
        assert not checkpoint.is_prefix_change(renaming)
        assert checkpoint.is_weight_renaming(prefix_change)
        assert checkpoint.is_prefix_change(prefix_change)
        assert checkpoint.is_weight_converter(converter)
        assert not checkpoint.is_weight_renaming(converter)
        assert not checkpoint.is_prefix_change(converter)


def test_runtime_checkpoint_modules_do_not_import_the_framework_engine():
    runtime_dir = Path("gptqmodel/models/ports/runtime")
    offenders = []
    for path in sorted(runtime_dir.glob("*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "transformers.core_model_loading":
                offenders.append(f"{path}:{node.lineno}")
    assert offenders == []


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


def test_owned_weight_renaming_and_prefix_change_match_framework():
    source = "model.layers.0.self_attn.q_proj.weight"
    for ours, theirs in (
        (
            checkpoint.WeightRenaming(r"\.q_proj\.", ".q."),
            framework_core.WeightRenaming(r"\.q_proj\.", ".q."),
        ),
        (
            checkpoint.PrefixChange(prefix_to_remove="base_model."),
            framework_core.PrefixChange(prefix_to_remove="base_model."),
        ),
        (
            checkpoint.PrefixChange(prefix_to_add="base_model."),
            framework_core.PrefixChange(prefix_to_add="base_model."),
        ),
    ):
        assert ours.rename_source_key(source) == theirs.rename_source_key(source)
        assert ours.reverse_transform().rename_source_key(ours.rename_source_key(source)[0]) == (
            theirs.reverse_transform().rename_source_key(theirs.rename_source_key(source)[0])
        )


def test_owned_weight_converter_matches_framework():
    tensor = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    for op_cls, framework_op_cls in (
        (checkpoint.Chunk, framework_core.Chunk),
        (checkpoint.Transpose, framework_core.Transpose),
    ):
        kwargs = {"dim": 0} if op_cls is checkpoint.Chunk else {"dim0": 0, "dim1": 1}
        ours = checkpoint.WeightConverter(
            "packed.weight",
            ["first.weight", "second.weight"] if op_cls is checkpoint.Chunk else "transposed.weight",
            operations=[op_cls(**kwargs)],
        )
        theirs = framework_core.WeightConverter(
            "packed.weight",
            ["first.weight", "second.weight"] if framework_op_cls is framework_core.Chunk else "transposed.weight",
            operations=[framework_op_cls(**kwargs)],
        )
        ours.add_tensor("first.weight", "packed.weight", "packed.weight", tensor)
        theirs.add_tensor("first.weight", "packed.weight", "packed.weight", tensor)
        ours_out = ours.convert("packed.weight")
        theirs_out = theirs.convert("packed.weight")
        assert ours_out.keys() == theirs_out.keys()
        for key in ours_out:
            assert torch.equal(ours_out[key], theirs_out[key])


def _engine_model():
    class Model(nn.Module):
        base_model_prefix = ""

        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace()
            self.first = nn.Parameter(torch.zeros(2, 2))
            self.second = nn.Parameter(torch.zeros(2, 2))

    return Model()


def _engine_load_config(weight_mapping):
    return SimpleNamespace(
        device_map=None,
        hf_quantizer=None,
        dtype=torch.float32,
        disk_offload_folder=None,
        offload_buffers=False,
        dtype_plan={},
        weight_mapping=weight_mapping,
    )


def test_owned_conversion_engine_matches_framework_renaming_and_chunking():
    tensor = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    state_dict = {
        "old.first": tensor[:2],
        "old.second": tensor[2:],
    }

    ours_model, theirs_model = _engine_model(), _engine_model()
    ours_mapping = [
        checkpoint.WeightRenaming(r"^old\.", ""),
    ]
    theirs_mapping = [
        framework_core.WeightRenaming(r"^old\.", ""),
    ]
    ours_info, _ = checkpoint.convert_and_load_state_dict_in_model(
        ours_model, state_dict, _engine_load_config(ours_mapping)
    )
    theirs_info, _ = framework_core.convert_and_load_state_dict_in_model(
        theirs_model, state_dict, _engine_load_config(theirs_mapping)
    )
    assert ours_info.missing_keys == theirs_info.missing_keys == set()
    assert ours_info.unexpected_keys == theirs_info.unexpected_keys == set()
    for name in ("first", "second"):
        assert torch.equal(getattr(ours_model, name), getattr(theirs_model, name))

    packed_model, packed_reference = _engine_model(), _engine_model()
    packed_state = {"packed.weight": tensor}
    ours_info, _ = checkpoint.convert_and_load_state_dict_in_model(
        packed_model,
        packed_state,
        _engine_load_config(
            [
                checkpoint.WeightConverter(
                    "packed.weight",
                    ["first", "second"],
                    operations=[checkpoint.Chunk(dim=0)],
                )
            ]
        ),
    )
    theirs_info, _ = framework_core.convert_and_load_state_dict_in_model(
        packed_reference,
        packed_state,
        _engine_load_config(
            [
                framework_core.WeightConverter(
                    "packed.weight",
                    ["first", "second"],
                    operations=[framework_core.Chunk(dim=0)],
                )
            ]
        ),
    )
    assert ours_info.missing_keys == theirs_info.missing_keys == set()
    assert ours_info.unexpected_keys == theirs_info.unexpected_keys == set()
    for name in ("first", "second"):
        assert torch.equal(getattr(packed_model, name), getattr(packed_reference, name))


def test_owned_conversion_engine_accepts_framework_transforms():
    tensor = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    model = _engine_model()
    info, _ = checkpoint.convert_and_load_state_dict_in_model(
        model,
        {"old.first": tensor[:2], "old.second": tensor[2:]},
        _engine_load_config([framework_core.WeightRenaming(r"^old\.", "")]),
    )
    assert info.missing_keys == set()
    assert info.unexpected_keys == set()
    assert torch.equal(model.first, tensor[:2])
    assert torch.equal(model.second, tensor[2:])

    model = _engine_model()
    info, _ = checkpoint.convert_and_load_state_dict_in_model(
        model,
        {"packed.weight": tensor},
        _engine_load_config(
            [
                framework_core.WeightConverter(
                    "packed.weight",
                    ["first", "second"],
                    operations=[framework_core.Chunk(dim=0)],
                )
            ]
        ),
    )
    assert info.missing_keys == set()
    assert info.unexpected_keys == set()
    assert torch.equal(model.first, tensor[:2])
    assert torch.equal(model.second, tensor[2:])


def test_revert_weight_conversion_handles_mixed_framework_and_owned_renamings():
    from gptqmodel.models.ports.runtime import checkpoint_io

    model = SimpleNamespace(
        config=SimpleNamespace(),
        _weight_conversions=[
            framework_core.WeightRenaming(r"^old\.", "new."),
            checkpoint.WeightRenaming(r"^new\.", "final."),
        ],
    )
    tensor = torch.arange(4)
    restored = checkpoint_io.revert_weight_conversion(model, {"final.weight": tensor})
    assert set(restored) == {"old.weight"}
    assert torch.equal(restored["old.weight"], tensor)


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
