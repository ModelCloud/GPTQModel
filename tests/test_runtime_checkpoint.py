# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The checkpoint-conversion seam keeps modeling code off framework imports."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import transformers.conversion_mapping as framework_conversion
import transformers.core_model_loading as framework_core
from torch import nn

from gptqmodel.models.ports import runtime
from gptqmodel.models.ports.runtime import (
    checkpoint,
    checkpoint_engine,
    conversion_mapping,
    conversion_ops,
    conversion_utils,
)


_OWNED_OPERATIONS = (
    "Chunk",
    "Concatenate",
    "ConversionOps",
    "ErnieFuseAndSplitTextVisionExperts",
    "ErnieSplitAndDecoupleTextVisionExperts",
    "Inkling2LoopDequantizeExperts",
    "Inkling2LoopMergeMessageQueries",
    "Inkling2UnpadVocab",
    "Interleave",
    "MergeModulelist",
    "PermuteForRope",
    "Split",
    "Transpose",
)

_OWNED_TRANSFORMS = (
    "GroupWeightRename",
    "Inkling2IndexOffsetWeightRename",
    "LayerPairCollapse",
    "PrefixChange",
    "WeightConverter",
    "WeightRenaming",
)

_OWNED_MAPPING_NAMES = (
    "get_checkpoint_conversion_mapping",
    "register_checkpoint_conversion_mapping",
)

_OWNED_HELPERS = (
    "apply_converters",
    "apply_renamings",
    "build_glob_alternation",
    "dot_natural_key",
)

# These entries are supplied by native ports rather than the 5.26 table.
_NATIVE_ONLY = {"iquest_q1", "step3p5", "Step3p7ForConditionalGeneration", "step5", "step5_vl"}
# Mistral Large 4 handles its text and vision keys together. PaddleOCR-VL
# registers on port import. Step-3.7 maps its nested vision tower at the root.
_FRAMEWORK_ONLY = {"mistral_large4", "mistral_large4_text", "paddleocr_vl", "step3p5_vision"}


def test_checkpoint_seam_owns_conversion_operations():
    for name in _OWNED_OPERATIONS:
        assert hasattr(checkpoint, name), name
        assert hasattr(runtime, name), name
        assert getattr(checkpoint, name) is getattr(conversion_ops, name), name
        assert getattr(runtime, name) is getattr(conversion_ops, name), name
        assert getattr(framework_core, name) is not getattr(conversion_ops, name), name


def test_checkpoint_seam_owns_conversion_mapping():
    for name in _OWNED_MAPPING_NAMES:
        assert hasattr(checkpoint, name), name
        assert hasattr(runtime, name), name
        owned_object = getattr(conversion_mapping, name)
        assert getattr(checkpoint, name) is owned_object, name
        assert getattr(runtime, name) is owned_object, name
        assert getattr(framework_conversion, name) is not owned_object, name
    assert checkpoint.USER_REGISTERED_MAPPINGS is conversion_mapping.USER_REGISTERED_MAPPINGS
    assert framework_conversion.USER_REGISTERED_MAPPINGS is not conversion_mapping.USER_REGISTERED_MAPPINGS


def test_owned_conversion_mapping_matches_framework_table():
    owned = conversion_mapping._build_checkpoint_conversion_mapping()
    framework = framework_conversion._build_checkpoint_conversion_mapping()
    assert owned.keys() - framework.keys() == _NATIVE_ONLY
    assert framework.keys() - owned.keys() == _FRAMEWORK_ONLY

    def signature(transform, *, oracle=None):
        targets = list(transform.target_patterns)
        if oracle in {"sarvam_moe", "param2moe"}:
            # Both families share the same native projection and router names.
            targets = {
                ("model.embed_tokens.",): ["model.token_embedding."],
                ("q_proj", "k_proj", "v_proj"): ["q", "k", "v"],
                (".self_attn.o_proj.",): [".self_attn.out."],
                (".mlp.gate.e_score_correction_bias",): [".mlp.router.e_score_correction_bias"],
            }.get(tuple(targets), targets)
        elif oracle and targets == [".attention_residual_gate.weight"]:
            targets = [".attn_residual_gate.weight"]
        elif oracle and targets == [r"layers.\1.attention_input.query"]:
            targets = [r"layers.\1.attn_input.query"]
        elif oracle:
            # The native module names abbreviate attention in these targets.
            targets = [
                target.replace("post_attention_layernorm", "post_attn_layernorm")
                .replace("post_attention_convolution", "post_attn_convolution")
                for target in targets
            ]
        return (
            type(transform).__name__,
            list(transform.source_patterns),
            targets,
            [type(op).__name__ for op in getattr(transform, "operations", ())],
        )

    # Compare complete ordered signatures for every shared entry. Require
    # exactly the known differences, so additions and stale exceptions fail.
    differences = {
        name for name in owned.keys() & framework.keys()
        if list(map(signature, owned[name])) != [signature(rule, oracle=name) for rule in framework[name]]
    }
    assert differences == {
        "Molmo3TextModel", "Molmo3VisionModel", "molmo3", "deepseek_v4", "step3p7", "unlimited_ocr",
    }


def test_native_conversion_targets_use_runtime_module_names():
    table = conversion_mapping._build_checkpoint_conversion_mapping()
    cases = [
        ("inkling2_text", "attn_res.attn_queries.0", "layers.1.attn_input.query"),
        ("inkling2_loop_text", "attn_res.attn_queries.12", "layers.13.attn_input.query"),
        ("ergo", "layers.0.post_attention_residual.scale", "model.layers.0.attn_residual_gate.weight"),
        ("iquest_q1", "model.layers.1.self_attn.q_proj.weight", "model.layers.1.self_attn.q.weight"),
        ("step3p5", "model.layers.44.mlp.down_proj.weight", "model.layers.44.mlp.down.weight"),
        # The prediction layers are outside the decoder backbone.
        ("step3p5", "model.layers.45.mlp.down_proj.weight", "model.layers.45.mlp.down_proj.weight"),
        ("step3p7", "vision_model.conv1.weight", "model.vision_model.patch_embedding.weight"),
        ("step5", "model.layers.2.self_attn.o_proj.weight", "model.layers.2.self_attn.out.weight"),
        ("step5_vl", "vision_model.conv1.weight", "vision_model.patch_embedding.weight"),
        ("deepseek_v4", "model.embed.weight", "model.token_embedding.weight"),
        ("deepseek_v4", "layers.3.ffn.shared_experts.w1.weight", "layers.3.mlp.shared_experts.gate.weight"),
        ("unlimited_ocr", "model.embed_tokens.weight", "model.language_model.token_embedding.weight"),
        ("molmo3", "connector.image_projector.w1.weight", "multi_modal_projector.image_projector.gate.weight"),
        ("Molmo3VisionModel", "transformer.resblocks.1.attention.wq.weight", "layers.1.self_attn.q.weight"),
        ("Molmo3TextModel", "layers.1.q_norm.weight", "layers.1.self_attn.q_norm.weight"),
    ]
    assert table["Step3p7ForConditionalGeneration"] == table["step3p7"]
    for name, source, expected in cases:
        rules = [rule for rule in table[name] if isinstance(rule, checkpoint.WeightRenaming)]
        assert checkpoint.apply_renamings(source, rules) == expected, (name, source)


def test_port_owned_checkpoint_routes():
    from gptqmodel.models.ports.mistral_large4.checkpoint import checkpoint_mapping
    from gptqmodel.models.ports.paddleocr_vl.checkpoint import checkpoint_key_for_load

    rules = checkpoint_mapping()
    assert checkpoint.apply_renamings("vision_encoder.patch_conv.weight", rules) == (
        "model.vision_tower.patch_embedding.weight"
    )
    assert checkpoint.apply_renamings("layers.1.attention.wq.weight", rules) == (
        "model.language_model.layers.1.self_attn.q.weight"
    )
    source = "model.language_model.embed_tokens.weight"
    assert checkpoint_key_for_load(source) == "model.token_embedding.weight"
    assert checkpoint.get_checkpoint_conversion_mapping("paddleocr_vl")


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


_FRAMEWORK_CHECKPOINT_IMPORT_ALLOWLIST = {}


def _framework_checkpoint_imports(path):
    """Yield framework checkpoint conversion module names imported by ``path``."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in (
                    "transformers.core_model_loading",
                    "transformers.conversion_mapping",
                ):
                    yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            if node.module in (
                "transformers.core_model_loading",
                "transformers.conversion_mapping",
            ):
                yield node.lineno, node.module
            elif node.module == "transformers":
                for alias in node.names:
                    if alias.name in ("core_model_loading", "conversion_mapping"):
                        yield node.lineno, f"transformers.{alias.name}"


def test_runtime_checkpoint_modules_do_not_import_the_framework_engine():
    runtime_dir = Path("gptqmodel/models/ports/runtime")
    offenders = []
    allowed = set()
    for path in sorted(runtime_dir.glob("*.py")):
        relative = path.relative_to(runtime_dir).as_posix()
        for lineno, module in _framework_checkpoint_imports(path):
            key = (relative, module)
            if key in _FRAMEWORK_CHECKPOINT_IMPORT_ALLOWLIST:
                allowed.add(key)
                continue
            offenders.append(f"{path}:{lineno} {module}")
    assert offenders == []
    stale = sorted(
        f"{path} {module}"
        for path, module in _FRAMEWORK_CHECKPOINT_IMPORT_ALLOWLIST
        if (path, module) not in allowed
    )
    assert stale == [], f"Remove stale checkpoint import allowlist entries: {stale}"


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


def test_converter_exact_target_skips_partition_and_isolates_output():
    class ExactName(str):
        def partition(self, sep):
            pytest.fail("An exact target has no prefix or suffix to extract")

    outputs = {"first": torch.ones(1), "second": torch.zeros(1)}
    op = SimpleNamespace(convert=lambda *args, **kwargs: outputs)
    converter = checkpoint.WeightConverter("packed", list(outputs), operations=[op])
    result = converter.convert(ExactName("first"))
    assert list(result) == list(outputs)
    assert result.pop("first") is outputs["first"]


def test_converter_preserves_first_partial_match_before_exact_target():
    outputs = {"proj": torch.ones(1), "block.proj": torch.zeros(1)}
    op = SimpleNamespace(convert=lambda *args, **kwargs: outputs)
    converter = checkpoint.WeightConverter("packed", list(outputs), operations=[op])
    assert list(converter.convert("block.proj")) == ["block.proj", "block.block.proj"]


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


def test_rename_replaces_only_the_matched_suffix():
    rule = checkpoint.WeightRenaming(r"weight$", "bias")
    assert rule.rename_source_key("weight.layer.weight") == ("weight.layer.bias", r"weight$")


def test_exact_checkpoint_rename_reverses_without_leaking_anchors():
    rule = checkpoint.WeightRenaming(r"^layer_norm\.weight$", "feature_projection.layernorm.weight")
    reverse = rule.reverse_transform()
    target, _ = rule.rename_source_key("layer_norm.weight")
    assert target == "feature_projection.layernorm.weight"
    assert reverse.rename_source_key(target)[0] == "layer_norm.weight"
    for other in (f"nested.{target}", f"{target}.extra"):
        assert reverse.rename_source_key(other) == (other, None)


def test_rename_selects_outer_branch_with_nested_capture():
    rule = checkpoint.WeightRenaming([r"^old\.(\d+)", r"^other\.(\d+)"], r"layer.\1")
    assert rule.rename_source_key("other.12.weight") == ("layer.12.weight", r"^other\.(\d+)")


def test_direct_checkpoint_keys_are_literal():
    model = _engine_model()
    model.register_parameter("weight[", nn.Parameter(torch.zeros(2, 2)))
    state = {"weight[": torch.ones(2, 2)}

    info, _ = checkpoint.convert_and_load_state_dict_in_model(model, state, _engine_load_config([]))

    torch.testing.assert_close(getattr(model, "weight["), state["weight["])
    assert info.missing_keys == {"first", "second"}
    assert not info.unexpected_keys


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


@pytest.mark.parametrize("as_future", [False, True])
def test_materialize_resolves_each_shard_once_in_order(as_future):
    from concurrent.futures import Future

    calls = []

    class TrackedFuture(Future):
        def result(self, timeout=None):
            calls.append(self)
            return super().result(timeout)

    mapping = checkpoint.WeightRenaming("source", "target")
    jobs = []
    for value in (torch.tensor(0), None, torch.tensor(2)):
        future = TrackedFuture()
        future.set_result(value)
        jobs.append(future)
        mapping.add_tensor("target", "source", "source", future if as_future else future.result)

    outputs = mapping.materialize_tensors()
    assert calls == jobs
    assert [item.item() for item in outputs["source"]] == [0, 2]
    assert not mapping.collected_tensors


@pytest.mark.parametrize("sharded", [False, True])
def test_materialization_schedules_operation_directly_and_lazily(sharded):
    from functools import partial

    from gptqmodel_torch.runtime import checkpoint_engine as engine

    submitted = []

    def submit(operation, *args, **kwargs):
        submitted.append(operation)
        return partial(operation, *args, **kwargs)

    def shard(tensor, *, tensor_idx, device, dtype):
        return tensor[tensor_idx].to(device=device, dtype=dtype)

    op = SimpleNamespace(shard_tensor=shard) if sharded else None
    source = torch.zeros(2)
    jobs = [
        engine.spawn_materialize(pool, source, "cpu", torch.float64, op, 1)
        for pool in (None, SimpleNamespace(submit=submit))
    ]
    source[1] = 3
    expected = source[1] if sharded else source
    for job in jobs:
        torch.testing.assert_close(job(), expected.double())
    assert submitted == [shard if sharded else engine._materialize_copy]


@pytest.mark.parametrize("synchronous", [False, True])
def test_direct_weights_skip_rename_allocation(monkeypatch, synchronous):
    from gptqmodel_torch.runtime import checkpoint_engine as engine

    def unexpected(*args, **kwargs):
        pytest.fail("A direct assignment needs no rename mapping")

    monkeypatch.setattr(engine, "WeightRenaming", unexpected)
    monkeypatch.setenv("HF_DEACTIVATE_ASYNC_LOAD", "1" if synchronous else "0")
    model = _engine_model()
    state = {"first": torch.ones(2, 2, dtype=torch.float64), "extra": torch.zeros(1)}
    info, _ = checkpoint.convert_and_load_state_dict_in_model(model, state, _engine_load_config([]))
    torch.testing.assert_close(model.first, state["first"].float())
    assert info.missing_keys == {"second"}
    assert info.unexpected_keys == {"extra"}


@pytest.mark.parametrize("plan", [False, True])
@pytest.mark.parametrize("source", ["first", "model.first"])
def test_unique_prefix_targets_skip_rename_allocation(monkeypatch, plan, source):
    from gptqmodel_torch.runtime import checkpoint_engine as engine

    def unexpected(*args, **kwargs):
        pytest.fail("Unique prefix targets need no rename mapping")

    monkeypatch.setattr(engine, "WeightRenaming", unexpected)
    model = _engine_model()
    model.base_model_prefix = "model"
    config = _engine_load_config([])
    if plan:
        config.dense_dtypes = object()
        config.resolve_storage_dtypes = lambda model, tensors: {}
    state = {source: torch.ones(2, 2)}
    checkpoint.convert_and_load_state_dict_in_model(model, state, config)
    torch.testing.assert_close(model.first, state[source])


@pytest.mark.parametrize("synchronous", [False, True])
def test_prefix_collision_groups_only_repeated_targets(monkeypatch, synchronous):
    from gptqmodel_torch.runtime import checkpoint_engine as engine

    monkeypatch.setenv("HF_DEACTIVATE_ASYNC_LOAD", "1" if synchronous else "0")
    groups = []

    def record(source, target, **kwargs):
        groups.append(target)
        return checkpoint.WeightRenaming(source, target, **kwargs)

    monkeypatch.setattr(engine, "WeightRenaming", record)
    model = _engine_model()
    model.base_model_prefix = "model"
    state = {"model.first": torch.zeros(2, 2), "first": torch.ones(2, 2), "model.second": torch.full((2, 2), 2.0)}
    checkpoint.convert_and_load_state_dict_in_model(model, state, _engine_load_config([]))
    assert groups == ["first"]
    torch.testing.assert_close(model.first, state["first"])
    torch.testing.assert_close(model.second, state["model.second"])


def test_single_device_load_resolves_root_once(monkeypatch):
    from gptqmodel_torch.runtime import checkpoint_engine as engine

    calls = []
    resolve = engine._get_device

    def record(devices, name, valid_torch_device=False):
        calls.append(name)
        return resolve(devices, name, valid_torch_device)

    monkeypatch.setattr(engine, "_get_device", record)
    state = {"first": torch.ones(2, 2), "second": torch.zeros(2, 2)}
    checkpoint.convert_and_load_state_dict_in_model(_engine_model(), state, _engine_load_config([]))
    assert calls == [""]


def test_cpu_materialization_preserves_view_and_skips_redundant_cast(monkeypatch):
    from gptqmodel_torch.runtime.checkpoint_engine import _materialize_copy

    source = torch.arange(8, dtype=torch.float32)[::2]
    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "to", lambda *args, **kwargs: pytest.fail("Already on CPU in requested dtype"))
        result = _materialize_copy(source, "cpu", source.dtype)
    assert result is not source
    assert result.data_ptr() == source.data_ptr()
    assert result.stride() == source.stride()
    converted = _materialize_copy(source, "cpu", torch.float64)
    torch.testing.assert_close(converted, source.double())


def test_resident_load_skips_offload_inventory_and_output_lookup(monkeypatch):
    from gptqmodel_torch.runtime import checkpoint_engine as engine

    model = _engine_model()
    config = _engine_load_config([])
    config.device_map = {"": "cpu", "first": "cpu"}
    calls = []
    resolve = engine._get_device

    def record(devices, name, valid_torch_device=False):
        calls.append((name, valid_torch_device))
        return resolve(devices, name, valid_torch_device)

    monkeypatch.setattr(engine, "_get_device", record)
    monkeypatch.setattr(model, "named_buffers", lambda: pytest.fail("No disk targets"))
    state = {"first": torch.ones(2, 2)}
    checkpoint.convert_and_load_state_dict_in_model(model, state, config)
    assert calls == [("first", True)]
    torch.testing.assert_close(model.first, state["first"])


@pytest.mark.parametrize("offload_buffers", [False, True])
def test_disk_buffer_placement_follows_offload_policy(monkeypatch, offload_buffers):
    from gptqmodel_torch.runtime import checkpoint_engine as engine

    model = _engine_model()
    model.register_buffer("stats", torch.zeros(2))
    config = _engine_load_config([])
    config.device_map = {"": "cpu", "stats": "disk"}
    config.offload_buffers = offload_buffers
    saved = []
    monkeypatch.setattr(engine, "offload_and_maybe_resave_param", lambda name, *args: saved.append(name))
    checkpoint.convert_and_load_state_dict_in_model(model, {"stats": torch.ones(2)}, config)
    assert saved == (["stats"] if offload_buffers else [])
    if not offload_buffers:
        torch.testing.assert_close(model.stats, torch.ones(2))


def test_unsharded_converter_skips_shard_index(monkeypatch):
    from gptqmodel_torch.runtime import checkpoint_engine as engine

    spawn = engine.spawn_materialize
    calls = []

    def record(pool, tensor, device, dtype, **kwargs):
        calls.append((device, kwargs["sharding_op"], kwargs["tensor_idx"]))
        return spawn(pool, tensor, device, dtype, **kwargs)

    monkeypatch.setattr(engine, "spawn_materialize", record)
    model = _engine_model()
    packed = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    converter = checkpoint.WeightConverter(
        "packed", ["first", "second"], operations=[checkpoint.Chunk(dim=0)], force_cpu=True
    )
    checkpoint.convert_and_load_state_dict_in_model(model, {"packed": packed}, _engine_load_config([converter]))
    assert calls == [("cpu", None, None)]
    torch.testing.assert_close(model.first, packed[:2])
    torch.testing.assert_close(model.second, packed[2:])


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


def _assert_nested_close(left, right):
    if isinstance(left, dict):
        assert set(left) == set(right)
        for key in left:
            _assert_nested_close(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            _assert_nested_close(a, b)
    else:
        assert torch.equal(left, right)


def test_owned_permute_for_rope_matches_framework():
    config = SimpleNamespace(num_attention_heads=2)
    config.vision_config = SimpleNamespace(num_attention_heads=1)
    tensor_2d = torch.arange(24, dtype=torch.float32).reshape(8, 3)
    tensor_1d = torch.arange(8, dtype=torch.float32)
    for inverse in (False, True):
        for subconfig_key in (None, "vision_config"):
            for tensor in (tensor_2d, tensor_1d):
                ours = checkpoint.PermuteForRope(subconfig_key=subconfig_key, inverse=inverse)
                theirs = framework_core.PermuteForRope(subconfig_key=subconfig_key, inverse=inverse)
                _assert_nested_close(
                    ours.convert({"q.weight": tensor}, ["q.weight"], ["q.weight"], config=config),
                    theirs.convert({"q.weight": tensor}, ["q.weight"], ["q.weight"], config=config),
                )
                assert type(ours.reverse_op) is checkpoint.PermuteForRope
                assert ours.reverse_op.inverse is (not inverse)

    ours = checkpoint.PermuteForRope(permute_layer_names=["q_proj"])
    theirs = framework_core.PermuteForRope(permute_layer_names=["q_proj"])
    for name in ("q_proj.weight", "k_proj.weight"):
        _assert_nested_close(
            ours.convert({name: tensor_2d}, [name], [name], config=config),
            theirs.convert({name: tensor_2d}, [name], [name], config=config),
        )


def test_owned_ernie_expert_fusion_matches_framework():
    tensors = {
        "experts.*.gate.weight": [torch.arange(4, dtype=torch.float32).reshape(2, 2) + i for i in range(4)],
        "experts.*.up.weight": [torch.arange(4, dtype=torch.float32).reshape(2, 2) + 10 + i for i in range(4)],
    }
    source_patterns = ["experts.*.gate.weight", "experts.*.up.weight"]
    target_patterns = ["text.weight", "vision.weight"]
    ours = checkpoint.ErnieFuseAndSplitTextVisionExperts(stack_dim=0, concat_dim=1)
    theirs = framework_core.ErnieFuseAndSplitTextVisionExperts(stack_dim=0, concat_dim=1)
    fused_ours = ours.convert(tensors, source_patterns, target_patterns, config=None)
    fused_theirs = theirs.convert(tensors, source_patterns, target_patterns, config=None)
    _assert_nested_close(fused_ours, fused_theirs)

    split_ours = ours.reverse_op
    split_theirs = theirs.reverse_op
    assert isinstance(split_ours, checkpoint.ErnieSplitAndDecoupleTextVisionExperts)
    decoded_ours = split_ours.convert(
        {name: [value] for name, value in fused_ours.items()}, target_patterns, source_patterns, config=None
    )
    decoded_theirs = split_theirs.convert(
        {name: [value] for name, value in fused_theirs.items()}, target_patterns, source_patterns, config=None
    )
    _assert_nested_close(decoded_ours, decoded_theirs)
    assert set(decoded_ours) == {
        f"{pattern.replace('*', str(index))}"
        for pattern in tensors
        for index in range(len(tensors[pattern]))
    }
    for pattern, values in tensors.items():
        for index, value in enumerate(values):
            assert torch.equal(decoded_ours[f"{pattern.replace('*', str(index))}"], value)


def _dequantize_inputs():
    torch.manual_seed(0)
    # MXFP8 layout: weight [E, rows, cols], scale [E, rows, cols // 32]
    mx_weight = torch.randn(2, 2, 32, dtype=torch.float32)
    mx_scale = torch.randint(120, 130, (2, 2, 1), dtype=torch.uint8)
    # NVFP4 layout: weight [E, rows, cols // 2], scale [E, rows, cols // 16]
    nv_weight = torch.randint(0, 255, (2, 2, 16), dtype=torch.uint8)
    nv_scale = torch.rand(2, 2, 2, dtype=torch.float32)
    nv_amax = torch.tensor([1.0, 2.0], dtype=torch.float32)
    nv_denom = torch.tensor([448.0, 448.0], dtype=torch.float32)
    return mx_weight, mx_scale, nv_weight, nv_scale, nv_amax, nv_denom


def test_owned_inkling2_dequantize_experts_matches_framework():
    mx_weight, mx_scale, nv_weight, nv_scale, nv_amax, nv_denom = _dequantize_inputs()
    model = nn.Module()
    model.weight = nn.Parameter(torch.zeros(1, dtype=torch.float32))

    for source_patterns, input_dict in (
        (["w", "s", "amax", "denom"], {"w": [mx_weight], "s": [mx_scale]}),
        (["w", "s", "amax", "denom"], {"w": [nv_weight], "s": [nv_scale], "amax": [nv_amax], "denom": [nv_denom]}),
    ):
        ours = checkpoint.Inkling2LoopDequantizeExperts().convert(
            input_dict, source_patterns, ["out"], model=model, full_layer_name="weight"
        )
        theirs = framework_core.Inkling2LoopDequantizeExperts().convert(
            input_dict, source_patterns, ["out"], model=model, full_layer_name="weight"
        )
        _assert_nested_close(ours, theirs)

    # Single-tensor pass-through
    passthrough = {"w": [torch.arange(3, dtype=torch.float32)]}
    assert torch.equal(
        checkpoint.Inkling2LoopDequantizeExperts().convert(passthrough, ["w"], ["out"])["out"],
        framework_core.Inkling2LoopDequantizeExperts().convert(passthrough, ["w"], ["out"])["out"],
    )


def test_owned_inkling2_message_queries_match_framework():
    torch.manual_seed(1)
    queries = torch.randn(4, 8)
    kv_queries = torch.randn(4, 8)
    ours = checkpoint.Inkling2LoopMergeMessageQueries()
    theirs = framework_core.Inkling2LoopMergeMessageQueries()
    ours_out = ours.convert({"q": [queries], "kv": [kv_queries]}, ["q", "kv"], ["merged"])
    theirs_out = theirs.convert({"q": [queries], "kv": [kv_queries]}, ["q", "kv"], ["merged"])
    _assert_nested_close(ours_out, theirs_out)

    inverse_input = {"merged": [ours_out["merged"]]}
    _assert_nested_close(
        ours.reverse_op.convert(inverse_input, ["merged"], ["q", "kv"]),
        theirs.reverse_op.convert(inverse_input, ["merged"], ["q", "kv"]),
    )


def test_owned_inkling2_unpad_vocab_matches_framework():
    text_config = SimpleNamespace(vocab_size=8, unpadded_vocab_size=5)
    config = SimpleNamespace(get_text_config=lambda: text_config)
    model = nn.Module()
    model.weight = nn.Parameter(torch.zeros(8, 3, dtype=torch.float16))

    padded = torch.arange(24, dtype=torch.float32).reshape(8, 3)
    ours = checkpoint.Inkling2UnpadVocab()
    theirs = framework_core.Inkling2UnpadVocab()
    ours_out = ours.convert({"w": [padded]}, ["w"], ["w"], config=config, model=model, full_layer_name="weight")
    theirs_out = theirs.convert({"w": [padded]}, ["w"], ["w"], config=config, model=model, full_layer_name="weight")
    _assert_nested_close(ours_out, theirs_out)

    unpadded = ours_out["w"]
    _assert_nested_close(
        ours.reverse_op.convert({"w": [unpadded]}, ["w"], ["w"], config=config),
        theirs.reverse_op.convert({"w": [unpadded]}, ["w"], ["w"], config=config),
    )


def test_owned_group_weight_rename_matches_framework():
    source = [r"^norm0\.", r"^norm1\."]
    target = ["norm1.", "norm2."]
    ours = checkpoint.GroupWeightRename(source, target)
    theirs = framework_core.GroupWeightRename(source, target)
    for key in ("norm0.weight", "norm1.weight", "norm2.weight", "other.weight"):
        assert ours.rename_source_key(key) == theirs.rename_source_key(key)

    # A fresh pair loading an already-converted checkpoint must skip dependent renames.
    ours_fresh = checkpoint.GroupWeightRename(source, target)
    theirs_fresh = framework_core.GroupWeightRename(source, target)
    assert ours_fresh.rename_source_key("norm1.weight") == theirs_fresh.rename_source_key("norm1.weight")

    assert ours.reverse_transform().rename_source_key("norm2.weight") == (
        theirs.reverse_transform().rename_source_key("norm2.weight")
    )


def test_owned_inkling2_index_offset_rename_matches_framework():
    for offset in (1, -1):
        ours = checkpoint.Inkling2IndexOffsetWeightRename(
            r"^attn_queries\.(\d+)\.", r"layers.\1.attn_queries.", offset=offset
        )
        theirs = framework_core.Inkling2IndexOffsetWeightRename(
            r"^attn_queries\.(\d+)\.", r"layers.\1.attn_queries.", offset=offset
        )
        for key in ("attn_queries.0.weight", "attn_queries.3.bias", "layers.1.attn_queries.weight"):
            assert ours.rename_source_key(key) == theirs.rename_source_key(key)
        reverse_ours = ours.reverse_transform()
        reverse_theirs = theirs.reverse_transform()
        assert isinstance(reverse_ours, checkpoint.Inkling2IndexOffsetWeightRename)
        assert reverse_ours.offset == -offset
        key = "layers.1.attn_queries.weight"
        assert reverse_ours.rename_source_key(key) == reverse_theirs.rename_source_key(key)


def test_owned_layer_pair_collapse_matches_framework():
    ours = checkpoint.LayerPairCollapse()
    theirs = framework_core.LayerPairCollapse()
    for key in (
        "layers.3.mixer.q_proj.weight",
        "layers.4.mixer.up_proj.weight",
        "layers.1.mlp_alpha",
        "layers.2.attn_alpha",
        "layers.0.self_attn.q_proj.weight",
    ):
        assert ours.rename_source_key(key) == theirs.rename_source_key(key)
    assert ours.reverse_transform() is ours


def test_owned_special_operations_reverse_is_owned():
    for operation in (
        checkpoint.PermuteForRope(),
        checkpoint.ErnieFuseAndSplitTextVisionExperts(),
        checkpoint.ErnieSplitAndDecoupleTextVisionExperts(),
        checkpoint.Inkling2LoopDequantizeExperts(),
        checkpoint.Inkling2LoopMergeMessageQueries(),
        checkpoint.Inkling2UnpadVocab(),
    ):
        assert isinstance(operation, checkpoint.ConversionOps)
        assert isinstance(operation.reverse_op, checkpoint.ConversionOps)


@pytest.mark.parametrize("prefix", ["", "old."])
def test_unmatched_lazy_checkpoint_keys_reported_without_reads(prefix):
    class LazyState(dict):
        def __getitem__(self, key):
            assert key == prefix + "first"
            return super().__getitem__(key)

    model = _engine_model()
    config = _engine_load_config([checkpoint.WeightRenaming(r"^old\.", "")] if prefix else [])
    state = LazyState({prefix + "first": torch.ones(2, 2), prefix + "unused": None})
    info, _ = checkpoint.convert_and_load_state_dict_in_model(model, state, config)

    assert info.unexpected_keys == {"unused"}
    assert info.missing_keys == {"second"}
    torch.testing.assert_close(model.first, torch.ones(2, 2))


def test_dense_replay_releases_consumed_lazy_tensors(monkeypatch):
    import weakref

    from gptqmodel_torch.runtime import checkpoint_engine as engine

    refs = {}

    class LazyState(dict):
        def __getitem__(self, key):
            tensor = torch.ones(2, 2)
            refs[key] = weakref.ref(tensor)
            return tensor

    seen = []

    def record(key, model, loading_info):
        seen.append(key)
        if key == "y":
            assert refs["old.x"]() is None

    monkeypatch.setattr(engine, "_add_unmatched_checkpoint_key", record)
    config = _engine_load_config([checkpoint.WeightRenaming(r"^old\.", "")])
    config.dense_dtypes = object()
    config.resolve_storage_dtypes = lambda model, tensors: {}
    state = LazyState.fromkeys(["old.y", "old.x"])
    checkpoint.convert_and_load_state_dict_in_model(_engine_model(), state, config)
    assert seen == ["x", "y"]


@pytest.mark.parametrize("synchronous", [False, True])
def test_streamed_renames_group_only_repeated_destinations(monkeypatch, synchronous):
    from gptqmodel_torch.runtime import checkpoint_engine as engine

    monkeypatch.setenv("HF_DEACTIVATE_ASYNC_LOAD", "1" if synchronous else "0")
    events = []

    class Rename(checkpoint.WeightRenaming):
        def rename_source_key(self, key):
            events.append(("rename", key))
            return super().rename_source_key(key)

    class Lazy(dict):
        def __getitem__(self, key):
            events.append(("read", key))
            return super().__getitem__(key)

    config = _engine_load_config([Rename(r"^old[0-9]+\.", "")])
    model = _engine_model()
    state = Lazy({f"old{i}.first": torch.full((2, 2), float(i)) for i in (10, 3, 2)})
    state["old2.second"] = torch.ones(2, 2)
    state["old3.unused"] = None
    groups = []

    def record(source, target, **kwargs):
        groups.append(target)
        return checkpoint.WeightRenaming(source, target, **kwargs)

    monkeypatch.setattr(engine, "WeightRenaming", record)
    info, _ = checkpoint.convert_and_load_state_dict_in_model(model, state, config)
    assert groups == ["first"]
    keys = ["old2.first", "old2.second", "old3.first", "old3.unused", "old10.first"]
    assert events == [
        (action, key) for key in keys for action in ("rename", "read")
        if action != "read" or key != "old3.unused"
    ]
    assert info.unexpected_keys == {"unused"}
    torch.testing.assert_close(model.first, torch.full((2, 2), 2.0))
    torch.testing.assert_close(model.second, torch.ones(2, 2))


@pytest.mark.parametrize("collision", [False, True])
def test_dense_rename_replay_groups_only_colliding_targets(monkeypatch, collision):
    from gptqmodel_torch.runtime import checkpoint_engine as engine

    model = _engine_model()
    state = {"old.first": torch.ones(2, 2), "old.second": torch.zeros(2, 2)}
    if collision:
        state["first"] = torch.full((2, 2), 3.0)
    config = _engine_load_config([checkpoint.WeightRenaming(r"^old\.", "")])
    config.dense_dtypes = object()
    planned = []

    def plan(model, tensors):
        planned.append(set(tensors))
        return {}

    config.resolve_storage_dtypes = plan
    if not collision:
        def unexpected(*args, **kwargs):
            pytest.fail("Unique planned targets need no rename mapping")

        monkeypatch.setattr(engine, "WeightRenaming", unexpected)
    info, _ = checkpoint.convert_and_load_state_dict_in_model(model, state, config)
    assert planned == [{"first", "second"}]
    assert not info.missing_keys and not info.unexpected_keys
    torch.testing.assert_close(model.first, state["first" if collision else "old.first"])
    torch.testing.assert_close(model.second, state["old.second"])


def test_converter_only_dtype_plan_precedes_lazy_reads():
    reads = []

    class Lazy(dict):
        def __getitem__(self, key):
            reads.append(key)
            return super().__getitem__(key)

    packed = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    state = Lazy(packed=packed)
    model = _engine_model()
    converter = checkpoint.WeightConverter("packed", ["first", "second"], operations=[checkpoint.Chunk(dim=0)])
    config = _engine_load_config([converter])
    config.dense_dtypes = object()

    def plan(model, tensors):
        assert tensors is state
        assert not reads
        return {}

    config.resolve_storage_dtypes = plan
    checkpoint.convert_and_load_state_dict_in_model(model, state, config)
    assert reads == ["packed"]
    torch.testing.assert_close(model.first, packed[:2])
    torch.testing.assert_close(model.second, packed[2:])


def test_dense_planning_reuses_canonical_checkpoint_mapping():
    model = _engine_model()
    state = {"first": torch.ones(2, 2), "second": torch.zeros(2, 2)}
    config = _engine_load_config([])
    config.dense_dtypes = object()
    seen = []

    def resolve_storage_dtypes(model, tensors):
        seen.append(tensors)
        return {}

    config.resolve_storage_dtypes = resolve_storage_dtypes
    checkpoint.convert_and_load_state_dict_in_model(model, state, config)
    assert len(seen) == 1 and seen[0] is state

    config.weight_mapping = [checkpoint.WeightRenaming(r"^old\.", "")]
    renamed = {"old.first": state["first"], "second": state["second"]}
    checkpoint.convert_and_load_state_dict_in_model(model, renamed, config)
    assert set(seen[1]) == set(state)
    assert seen[1]["first"] is state["first"]
    assert "old.first" in renamed


def test_checkpoint_entries_sort_names_before_reading_values():
    from collections import UserDict

    from gptqmodel_torch.runtime.checkpoint_engine import _checkpoint_load_entries

    reads = []

    class TrackedState(UserDict):
        def __getitem__(self, key):
            reads.append(key)
            return super().__getitem__(key)

    state = TrackedState({"layers.10.weight": 10, "layers.2.weight": 2})
    entries = _checkpoint_load_entries(state, (), (), None, state.data, set())
    assert next(entries) == ("layers.2.weight", "layers.2.weight", None, 2)
    assert reads == ["layers.2.weight"]
    assert list(entries) == [("layers.10.weight", "layers.10.weight", None, 10)]
    assert reads == ["layers.2.weight", "layers.10.weight"]


def test_natural_sort_reuses_parts_without_changing_order():
    cache = {}
    names = ["layers.02.expert10.w", "layers.2.expert2.w", "layers.2.expert10.w", "layers.10.expert2.w"]
    keys = [checkpoint.dot_natural_key(name, cache=cache) for name in names]
    assert keys == [checkpoint.dot_natural_key(name) for name in names]
    assert keys[0][0] is keys[1][0]
    assert keys[0][2] is keys[2][2]
    assert sorted(range(len(keys)), key=keys.__getitem__) == [1, 0, 2, 3]


def test_natural_sort_bounds_unique_parts():
    cache = {}
    for i in range(5000):
        assert checkpoint.dot_natural_key(str(i), cache=cache) == [(0, i)]
    assert len(cache) <= 4096


@pytest.mark.parametrize("late_inversion", [False, True])
def test_large_converter_load_reuses_natural_source_order(monkeypatch, late_inversion):
    from gptqmodel_torch.runtime import checkpoint_engine as engine

    def unexpected(*args, **kwargs):
        pytest.fail("Ordered keys and short tails should avoid a full sort")

    class Converter:
        def rename_source_key(self, key):
            return "packed", "expert"

    names = [f"expert.{i}" for i in range(128)]
    if late_inversion:
        names[-2:] = reversed(names[-2:])
    state = {key: int(key.split(".")[1]) for key in names}
    monkeypatch.setattr(engine, "sorted", unexpected, raising=False)
    entries = engine._checkpoint_load_entries(state, [], [Converter()], None, {}, {"expert"})
    assert [entry[-1] for entry in entries] == list(range(128))


def test_ordered_converter_sorts_again_only_after_rename(monkeypatch):
    from gptqmodel_torch.runtime import checkpoint_engine as engine

    calls = []
    natural_key = engine.dot_natural_key

    def track(key, **kwargs):
        calls.append(key)
        return natural_key(key, **kwargs)

    class Converter:
        def rename_source_key(self, key):
            return ("packed", "expert") if key.startswith("expert.") else (key, None)

    class Rename:
        def rename_source_key(self, key):
            return ("expert.11" if key == "expert.2" else key), None

    monkeypatch.setattr(engine, "dot_natural_key", track)
    state = {"expert.10": 10, "expert.2": 2, "other": 0}

    def values(renamings):
        entries = engine._checkpoint_load_entries(state, renamings, [Converter()], None, {}, {"expert"})
        return [entry[-1] for entry in entries]

    assert values([]) == [0, 2, 10]
    assert len(calls) == len(state)
    assert values([Rename()]) == [0, 10, 2]


@pytest.mark.parametrize("reverse", [False, True])
def test_ordered_converter_releases_consumed_inputs(reverse):
    import weakref

    from gptqmodel_torch.runtime.checkpoint_engine import _checkpoint_load_entries

    refs = {}

    class Lazy(dict):
        def __getitem__(self, key):
            value = torch.tensor(int(key))
            refs[key] = weakref.ref(value)
            return value

    class Rename:
        def rename_source_key(self, key):
            return str(3 - int(key)), None

    class Converter:
        def rename_source_key(self, key):
            return "packed", "expert"

    state = Lazy.fromkeys(["1", "2"])
    entries = _checkpoint_load_entries(state, [Rename()] if reverse else [], [Converter()], None, {}, {"expert"})
    first, second = ("2", "1") if reverse else ("1", "2")
    assert next(entries)[0] == first
    assert next(entries)[0] == second
    assert refs[first]() is None


def test_ordered_converter_preserves_entries_with_colliding_renames():
    from gptqmodel_torch.runtime.checkpoint_engine import _checkpoint_load_entries

    class Rename:
        def rename_source_key(self, key):
            return ("expert.2" if key == "expert.10" else key), None

    class Converter:
        def rename_source_key(self, key):
            return "packed", "expert"

    state = {"expert.10": 10, "expert.3": 3, "expert.2": 2}
    entries = _checkpoint_load_entries(state, [Rename()], [Converter()], None, {}, {"expert"})
    assert list(entries) == [
        ("expert.2", "packed", "expert", 2),
        ("expert.10", "packed", "expert", 10),
        ("expert.3", "packed", "expert", 3),
    ]


@pytest.mark.parametrize("old,new", [
    ("", "model.layers.2."),
    ("model.layers.2.", ""),
    ("model.", "decoder.core."),
    ("model.", "other."),
])
def test_ordered_converter_skips_sort_for_uniform_prefix(monkeypatch, old, new):
    from gptqmodel_torch.runtime import checkpoint_engine as engine

    class Prefix:
        def rename_source_key(self, key):
            return new + key.removeprefix(old), None

    class Converter:
        def rename_source_key(self, key):
            return "packed", "expert"

    calls = []
    natural_key = engine.dot_natural_key

    def track(key, **kwargs):
        calls.append(key)
        return natural_key(key, **kwargs)

    monkeypatch.setattr(engine, "dot_natural_key", track)
    state = {"expert.10": 10, "expert.2": 2, "expert.3": 3}
    state = {old + key: value for key, value in state.items()}
    entries = engine._checkpoint_load_entries(state, [Prefix()], [Converter()], None, {}, {"expert"})
    assert [row[-1] for row in entries] == [2, 3, 10]
    assert len(calls) == len(state)


@pytest.mark.parametrize("remove", [False, True], ids=["add", "remove"])
def test_ordered_converter_sorts_different_prefixes(remove):
    from gptqmodel_torch.runtime.checkpoint_engine import _checkpoint_load_entries

    class Prefix:
        def rename_source_key(self, key):
            if remove:
                return key.partition(".")[2], None
            return ("z." if key == "expert.2" else "a.") + key, None

    class Converter:
        def rename_source_key(self, key):
            return "packed", "expert"

    state = {"expert.10": 10, "expert.2": 2, "expert.3": 3}
    if remove:
        state = {"a.expert.10": 10, "z.expert.2": 2, "z.expert.3": 3}
    entries = _checkpoint_load_entries(state, [Prefix()], [Converter()], None, {}, {"expert"})
    expected = [2, 3, 10] if remove else [3, 10, 2]
    assert [row[-1] for row in entries] == expected


def test_common_prefix_replacement_rejects_changed_expert_rows():
    from gptqmodel_torch.runtime.checkpoint_engine import _checkpoint_load_entries

    class Rename:
        def rename_source_key(self, key):
            return key.replace("model.", "decoder.").replace(".10.", ".1."), None

    class Converter:
        def rename_source_key(self, key):
            return "packed", "expert"

    state = {f"model.expert.{i}.weight": i for i in (2, 3, 10)}
    entries = _checkpoint_load_entries(state, [Rename()], [Converter()], None, {}, {"expert"})
    assert [row[-1] for row in entries] == [10, 2, 3]


def test_uniform_prefix_releases_renamed_keys_before_collection_ends():
    import weakref

    from gptqmodel_torch.runtime.checkpoint_engine import _checkpoint_load_entries

    class Name(str):
        pass

    class Rename:
        def rename_source_key(self, key):
            name = Name("decoder." + key)
            refs.append(weakref.ref(name))
            return name, None

    class Converter:
        def rename_source_key(self, key):
            return ("packed", "expert") if "expert" in key else (key, None)

    refs = []
    state = {f"expert.{i}": i for i in range(20)}
    state["other"] = 20
    entries = _checkpoint_load_entries(state, [Rename()], [Converter()], None, {}, {"expert"})
    assert next(entries)[-1] == 20
    assert all(ref() is None for ref in refs[:-1])
    assert [row[-1] for row in entries] == list(range(20))


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("prefix,source,target,expected", [
    ("model", "model.weight", "weight", "weight"),
    ("model", "weight", "model.weight", "model.weight"),
    ("model", "modelXweight", "weight", "modelXweight"),
    ("", "xweight", "weight", "xweight"),
    ("", "weight", ".weight", "weight"),
    ("encoder.0", "encoder.0.weight", "weight", "weight"),
    ("model+", "model+.weight", "weight", "weight"),
    ("model", "model.weight", "other.weight", "model.weight"),
])
def test_base_model_prefix_matches_literal_path(prefix, source, target, expected, reverse):
    from gptqmodel_torch.runtime.checkpoint_engine import rename_source_key

    assert rename_source_key(source, [], [], prefix, {target: object()}, reverse) == (expected, None)


@pytest.mark.parametrize("prefix", [None, ""])
def test_direct_checkpoint_keys_skip_transform_dispatch(monkeypatch, prefix):
    from gptqmodel_torch.runtime import checkpoint_engine as engine

    def unexpected(*args):
        pytest.fail("No checkpoint transformation was requested")

    monkeypatch.setattr(engine, "rename_source_key", unexpected)
    state = {"layer.10": 10, "layer.2": 2}
    entries = engine._checkpoint_load_entries(state, (), (), prefix, state, set())
    assert list(entries) == [("layer.2", "layer.2", None, 2), ("layer.10", "layer.10", None, 10)]


@pytest.mark.parametrize("converter_only", [False, True])
def test_checkpoint_skips_absent_rules_during_transform_and_fallback(monkeypatch, converter_only):
    from gptqmodel_torch.runtime import checkpoint_engine as engine

    def unexpected(*args):
        pytest.fail("The empty transform pass should be skipped")

    class Rule:
        def rename_source_key(self, key):
            return "new." + key, key

    monkeypatch.setattr(engine, "apply_renamings" if converter_only else "apply_converters", unexpected)
    renames, converters = ([], [Rule()]) if converter_only else ([Rule()], [])
    state = {"a": 1, "b": 2}
    meta = {"model.new.a": 0, "b": 0, "model.b": 0}
    entries = engine._checkpoint_load_entries(state, renames, converters, "model", meta, set())
    assert list(entries) == [
        ("a", "model.new.a", "a" if converter_only else None, 1),
        ("b", "model.b", None, 2),
    ]


def test_prefix_only_entries_skip_empty_transform_lists(monkeypatch):
    from gptqmodel_torch.runtime import checkpoint_engine as engine

    def unexpected(*args):
        pytest.fail("No rename or converter rules were supplied")

    monkeypatch.setattr(engine, "apply_renamings", unexpected)
    monkeypatch.setattr(engine, "apply_converters", unexpected)
    state = {"model.x": 1, "layer.10": 2, "layer.2": 3}
    meta = {"x": 1, "model.layer.10": 2}
    assert list(engine._checkpoint_load_entries(state, (), (), "model", meta, set())) == [
        ("layer.2", "layer.2", None, 3),
        ("layer.10", "model.layer.10", None, 2),
        ("model.x", "x", None, 1),
    ]


@pytest.mark.parametrize("prefix", ["", "model"])
def test_direct_dtype_planning_precedes_entry_reads(prefix):
    reads = []

    class State(dict):
        def __getitem__(self, key):
            reads.append(key)
            return super().__getitem__(key)

    state = State(first=torch.ones(2, 2), second=torch.zeros(2, 2))
    config = _engine_load_config([])
    config.dense_dtypes = object()

    def plan(model, tensors):
        assert tensors is state
        assert not reads
        return {}

    config.resolve_storage_dtypes = plan
    model = _engine_model()
    model.base_model_prefix = prefix
    checkpoint.convert_and_load_state_dict_in_model(model, state, config)
    assert reads == ["first", "second"]


def test_prefix_dtype_collision_reads_once_without_rebuilding_entries(monkeypatch):
    from gptqmodel_torch.runtime import checkpoint_engine as engine

    reads = []

    class Lazy(dict):
        def __getitem__(self, key):
            reads.append(key)
            return super().__getitem__(key)

    def unexpected(*args):
        pytest.fail("Prefix targets are already resolved")

    monkeypatch.setattr(engine, "_storage_dtype_inputs", unexpected)
    model = _engine_model()
    model.base_model_prefix = "model"
    first = torch.ones(2, 2)
    alias = torch.zeros(2, 2)
    state = Lazy({"model.first": alias, "first": first})
    config = _engine_load_config([])
    config.dense_dtypes = object()

    def plan(model, tensors):
        assert list(tensors) == ["first"]
        assert tensors["first"] is alias
        return {}

    config.resolve_storage_dtypes = plan
    checkpoint.convert_and_load_state_dict_in_model(model, state, config)
    assert reads == ["first", "model.first"]
    torch.testing.assert_close(model.first, first)


def test_prefix_dtype_planning_keeps_late_rename():
    model = _engine_model()
    model.base_model_prefix = "model"
    state = {"first": torch.ones(2, 2), "model.second": torch.full((2, 2), 2.0)}
    config = _engine_load_config([])
    config.dense_dtypes = object()

    def plan(model, tensors):
        assert set(tensors) == {"first", "second"}
        assert tensors["second"] is state["model.second"]
        return {}

    config.resolve_storage_dtypes = plan
    checkpoint.convert_and_load_state_dict_in_model(model, state, config)
    torch.testing.assert_close(model.second, state["model.second"])


def test_naturally_ordered_direct_load_skips_sort(monkeypatch):
    from gptqmodel_torch.runtime import checkpoint_engine as engine

    def unexpected(*args, **kwargs):
        pytest.fail("Unexpected sorting or generic key dispatch")

    monkeypatch.setattr(engine, "sorted", unexpected, raising=False)
    monkeypatch.setattr(engine, "dot_natural_key", unexpected)
    state = {"layer.2": 1, "layer.02": 2, "layer.10": 3}
    rows = engine._checkpoint_load_entries(state, (), (), None, state, set())
    assert [row[-1] for row in rows] == [1, 2, 3]


def test_checkpoint_full_sort_retains_compact_keys_and_preserves_ties(monkeypatch):
    from gptqmodel_torch.runtime import checkpoint_engine as engine

    def inspect_sort(names, *, key):
        assert isinstance(key("layers.2"), tuple)
        return sorted(names, key=key)

    monkeypatch.setattr(engine, "sorted", inspect_sort, raising=False)
    names = ["layers.10", "layers.02", "layers.2", "layers.1"]
    assert engine._direct_checkpoint_keys(dict.fromkeys(names)) == [
        "layers.1", "layers.02", "layers.2", "layers.10",
    ]
    assert isinstance(engine.dot_natural_key("layers.2"), list)


def test_direct_load_handles_late_inversion():
    from gptqmodel_torch.runtime.checkpoint_engine import _checkpoint_load_entries

    state = {f"layer.{i}": i for i in (*range(100), 101, 100)}
    rows = _checkpoint_load_entries(state, (), (), None, state, set())
    assert [row[-1] for row in rows] == list(range(102))


def test_short_unordered_tail_reuses_sorted_prefix(monkeypatch):
    from gptqmodel_torch.runtime import checkpoint_engine as engine

    def unexpected(*args, **kwargs):
        pytest.fail("A short tail should reuse the verified prefix")

    monkeypatch.setattr(engine, "sorted", unexpected, raising=False)
    state = {f"layer.{i}": i for i in range(100)}
    state.update({"layer.02": 200, "layer.01": 100})
    keys = list(engine._direct_checkpoint_keys(state))
    assert keys[:5] == ["layer.0", "layer.1", "layer.01", "layer.2", "layer.02"]
    assert keys[5:] == list(state)[3:100]


def test_distant_checkpoint_tail_moves_as_one_stable_block(monkeypatch):
    from gptqmodel_torch.runtime import checkpoint_engine as engine

    def unexpected(*args, **kwargs):
        pytest.fail("A tail that fits in one gap should move together")

    monkeypatch.setattr(engine, "insort_right", unexpected)
    state = {f"layer.{i}": i for i in (0, *range(10, 110))}
    state.update({"layer.3": 3, "layer.00": 0, "layer.03": 3, "layer.2": 2})
    assert list(engine._direct_checkpoint_keys(state)) == sorted(state, key=engine.dot_natural_key)


@pytest.mark.parametrize("prefix", [range(100, 200), range(100), range(0, 200, 2)])
def test_checkpoint_block_parses_each_tail_key_once(monkeypatch, prefix):
    from gptqmodel_torch.runtime import checkpoint_engine as engine

    calls = []
    original = engine._ComponentCache.natural_key

    def track(self, name):
        calls.append(name)
        return original(self, name)

    monkeypatch.setattr(engine._ComponentCache, "natural_key", track)
    tail = ["layer.094", "layer.092", "layer.0092", "layer.091"]
    state = dict.fromkeys([f"layer.{i}" for i in prefix] + tail)
    assert list(engine._direct_checkpoint_keys(state)) == sorted(state, key=engine.dot_natural_key)
    assert all(calls.count(name) == 1 for name in tail)


def test_distant_checkpoint_tail_keeps_equal_upper_bound_after_prefix():
    from gptqmodel_torch.runtime import checkpoint_engine as engine

    state = {f"layer.{i}": i for i in range(10, 110)}
    state.update({"layer.3": 3, "layer.010": 10, "layer.03": 3, "layer.2": 2})
    assert list(engine._direct_checkpoint_keys(state)) == sorted(state, key=engine.dot_natural_key)


def test_short_local_tail_avoids_repeated_prefix_probes(monkeypatch):
    from gptqmodel_torch.runtime import checkpoint_engine as engine

    calls = []
    original = engine._ComponentCache.natural_key

    def track(self, name):
        calls.append(name)
        return original(self, name)

    monkeypatch.setattr(engine._ComponentCache, "natural_key", track)
    state = {f"layer.{i}": i for i in (*range(1000), *reversed(range(1000, 1032)))}
    state["layer.01000"] = -1
    assert list(engine._direct_checkpoint_keys(state)) == sorted(state, key=engine.dot_natural_key)
    assert len(calls) < len(state) + 100


def test_long_local_checkpoint_tail_skips_verified_prefix(monkeypatch):
    from gptqmodel_torch.runtime import checkpoint_engine as engine

    calls = []
    natural_key = engine._ComponentCache.natural_key

    def track(self, name):
        calls.append(name)
        return natural_key(self, name)

    monkeypatch.setattr(engine._ComponentCache, "natural_key", track)
    state = {f"layer.{i}": i for i in (*range(1000), *reversed(range(1000, 1100)))}
    state["layer.0999"] = -1
    assert list(engine._direct_checkpoint_keys(state)) == sorted(state, key=engine.dot_natural_key)
    assert calls.count("layer.0") == 1


def test_checkpoint_sort_handles_non_decimal_digit_names():
    from gptqmodel_torch.runtime.conversion_utils import _ComponentCache, dot_natural_key

    for cache in (None, {}, _ComponentCache(), _ComponentCache.fromkeys(range(4096))):
        assert dot_natural_key("layers.².weight", cache=cache) == [(1, "layers"), (1, "²"), (1, "weight")]
        assert dot_natural_key("٢.02.²10", cache=cache) == [(0, 2), (0, 2), (1, "²", 10)]


def test_checkpoint_component_cache_parses_only_misses():
    from gptqmodel_torch.runtime.conversion_utils import _ComponentCache

    cache = _ComponentCache()
    assert cache["expert10"] == (1, "expert", 10)
    assert cache["02"] == (0, 2)
    for i in range(5000):
        assert cache[str(i)] == (0, i)
    assert len(cache) == 4096


def test_saturated_numeric_cache_skips_general_parser(monkeypatch):
    from gptqmodel_torch.runtime import conversion_utils as utils

    cache = utils._ComponentCache()
    for index in range(4096):
        assert cache[str(index)] == (0, index)

    def unexpected(part):
        pytest.fail(f"General component parser invoked for numeric index {part}")

    monkeypatch.setattr(utils, "_parse_component", unexpected)
    assert utils.dot_natural_key("0005000.5001", cache=cache) == [(0, 5000), (0, 5001)]
    assert len(cache) == 4096


def test_full_cache_classifies_text_component_once():
    from gptqmodel_torch.runtime.conversion_utils import _ComponentCache

    class TrackedName(str):
        checks = 0

        def isdecimal(self):
            self.checks += 1
            return super().isdecimal()

    cache = _ComponentCache.fromkeys(range(4096))
    name = TrackedName("expert0042")
    assert cache[name] == (1, "expert", 42)
    assert name.checks == 1
    assert name not in cache


def test_checkpoint_device_paths_are_literal_and_component_bounded():
    from gptqmodel_torch.runtime.checkpoint_engine import _expand_device_map, _get_device

    devices = {"": "cpu", "layers.1": "disk", "layers.1.q": 0, "layers.1.q.bias": 1, "a+b": 2}
    expected = {
        "layers.10.weight": "cpu",
        "layers.1.q_proj.weight": "disk",
        "layers.1.q.weight": 0,
        "layers.1.q.bias": 1,
        "layersX1.weight": "cpu",
        "a+b.weight": 2,
    }
    assert _expand_device_map(devices, list(expected)) == expected
    for name, device in expected.items():
        assert _get_device(devices, name) == device
    assert _get_device(devices, "layers.1.weight", valid_torch_device=True) == "cpu"
    assert _get_device(None, "weight") == _get_device({}, "weight") == "cpu"


@pytest.mark.parametrize("distributed", [False, True])
def test_checkpoint_assignment_checks_distribution_once(monkeypatch, distributed):
    from gptqmodel_torch.runtime import checkpoint_engine as engine

    model = nn.Linear(3, 2, bias=False)
    ref = model.weight
    calls = []

    def classify(value):
        assert value is ref
        calls.append(value)
        return distributed

    monkeypatch.setattr(engine, "_is_dtensor", classify)
    if distributed:
        ref._local_tensor = torch.zeros(1, 3)
        ref.requires_grad_(False)
        monkeypatch.setattr(engine, "_dtensor_from_local_like", lambda local, _: local)
    value = torch.ones(1 if distributed else 2, 3)
    info = SimpleNamespace(missing_keys={"weight"}, mismatched_keys=set())
    engine.set_param_for_module(model, "weight", value, info, None)
    assert len(calls) == 1
    assert not info.missing_keys and not info.mismatched_keys
    assert model.weight.requires_grad == (not distributed)
    torch.testing.assert_close(model.weight, value)


def test_plain_checkpoint_tensors_skip_distributed_import(monkeypatch):
    import builtins

    from gptqmodel_torch.runtime.checkpoint_engine import _is_dtensor

    imports = []
    original = builtins.__import__

    def track(name, *args, **kwargs):
        if name == "torch.distributed.tensor":
            imports.append(name)
        return original(name, *args, **kwargs)

    tensor = torch.ones(1)
    parameter = nn.Parameter(tensor)
    with monkeypatch.context() as patch:
        patch.setattr(builtins, "__import__", track)
        assert not _is_dtensor(tensor)
        assert not _is_dtensor(parameter)
    assert not imports


def test_checkpoint_assignment_resolves_live_children_once():
    from gptqmodel_torch.runtime.checkpoint_engine import set_param_for_module

    calls = []

    class Model(nn.Module):
        def __getattr__(self, name):
            if name == "child":
                calls.append(name)
            return super().__getattr__(name)

    model = Model()
    first = nn.Linear(2, 2)
    second = nn.Linear(2, 2)
    info = SimpleNamespace(missing_keys=set(), mismatched_keys=set())
    for i, child in enumerate((first, second)):
        model.child = child
        set_param_for_module(model, "child.weight", torch.full((2, 2), float(i)), info, None)
    assert calls == ["child", "child"]
    torch.testing.assert_close(first.weight, torch.zeros(2, 2))
    torch.testing.assert_close(second.weight, torch.ones(2, 2))


def test_checkpoint_assignment_respects_custom_get_submodule():
    from gptqmodel_torch.runtime.checkpoint_engine import set_param_for_module

    class Model(nn.Module):
        def get_submodule(self, target):
            assert target == "alias"
            return self.child

    model = Model()
    model.child = nn.Linear(2, 2)
    info = SimpleNamespace(missing_keys=set(), mismatched_keys=set())
    set_param_for_module(model, "alias.weight", torch.ones(2, 2), info, None)
    torch.testing.assert_close(model.child.weight, torch.ones(2, 2))


@pytest.mark.parametrize("path", ["0.absent", "0.weight"])
def test_checkpoint_owner_preserves_invalid_path_diagnostics(path):
    from gptqmodel_torch.runtime.checkpoint_engine import _checkpoint_owner

    model = nn.Sequential(nn.Linear(2, 2))
    with pytest.raises(AttributeError) as expected:
        model.get_submodule(path)
    with pytest.raises(AttributeError) as actual:
        _checkpoint_owner(model, path)
    assert str(actual.value) == str(expected.value)


@pytest.mark.parametrize("module", [checkpoint, framework_core])
def test_checkpoint_fan_in_copies_converter_once_per_destination(monkeypatch, module):
    from gptqmodel_torch.runtime import checkpoint_engine as engine

    copies = []
    original = engine.deepcopy
    converter = module.WeightConverter(["left", "right"], "first", operations=[module.Concatenate(dim=0)])

    def track(obj, *args, **kwargs):
        result = original(obj, *args, **kwargs)
        if obj is converter:
            copies.append(result)
        return result

    monkeypatch.setattr(engine, "deepcopy", track)
    model = _engine_model()
    state = {"left": torch.ones(1, 2), "right": torch.zeros(1, 2)}
    for _ in range(2):
        checkpoint.convert_and_load_state_dict_in_model(model, state, _engine_load_config([converter]))
        torch.testing.assert_close(model.first, torch.cat([state["left"], state["right"]]))
        assert not converter.collected_tensors
    assert len(copies) == 2
    first, second = copies
    assert first is not second
    assert first.operations[0] is not second.operations[0]
    assert first.collected_tensors is not second.collected_tensors
    assert first.layer_targets is not second.layer_targets
    if module is checkpoint:
        assert first.compiled_sources is second.compiled_sources is converter.compiled_sources


def test_native_converter_prepares_empty_collections_before_deepcopy(monkeypatch):
    from gptqmodel_torch.runtime import checkpoint_engine as engine

    converter = checkpoint.WeightConverter("packed", ["a", "b"], operations=[checkpoint.Chunk(dim=0)])
    original = engine.deepcopy

    def track(obj, memo):
        for table in (converter.collected_tensors, converter.layer_targets):
            assert id(table) in memo
            assert memo[id(table)] is not table
            assert memo[id(table)].default_factory is table.default_factory
        return original(obj, memo)

    monkeypatch.setattr(engine, "deepcopy", track)
    clone = engine._copy_converter_for_load(converter)
    clone.add_tensor("a", "packed", "packed", torch.ones(2))
    assert not converter.collected_tensors and not converter.layer_targets


def test_native_converter_preserves_populated_collection_state():
    from gptqmodel_torch.runtime import checkpoint_engine as engine

    converter = checkpoint.WeightConverter("packed", ["a", "b"], operations=[checkpoint.Chunk(dim=0)])
    converter.add_tensor("a", "packed", "packed", torch.ones(2))
    clone = engine._copy_converter_for_load(converter)
    clone.collected_tensors["packed"][0].zero_()
    assert clone.layer_targets["a"] == {"packed"}
    clone.layer_targets["a"].clear()
    torch.testing.assert_close(converter.collected_tensors["packed"][0], torch.ones(2))
    assert converter.layer_targets["a"] == {"packed"}


def test_native_converter_prepares_independent_plain_pattern_lists(monkeypatch):
    from gptqmodel_torch.runtime import checkpoint_engine as engine

    names = [f"part{i}" for i in range(32)]
    converter = checkpoint.WeightConverter(names, "packed", operations=[checkpoint.Concatenate(dim=0)])
    original = engine.deepcopy

    def track(obj, memo):
        for patterns in (obj.source_patterns, obj._original_source_patterns):
            assert memo[id(patterns)] == patterns
            assert memo[id(patterns)] is not patterns
        return original(obj, memo)

    monkeypatch.setattr(engine, "deepcopy", track)
    clone = engine._copy_converter_for_load(converter)
    clone.source_patterns.clear()
    clone._original_source_patterns.clear()
    assert converter.source_patterns == converter._original_source_patterns == names


def test_native_converter_deepcopies_custom_pattern_metadata():
    from gptqmodel_torch.runtime import checkpoint_engine as engine

    class Pattern(str):
        pass

    converter = checkpoint.WeightConverter("packed", ["a", "b"], operations=[checkpoint.Chunk(dim=0)])
    pattern = Pattern("a")
    pattern.metadata = []
    converter.target_patterns[0] = pattern
    clone = engine._copy_converter_for_load(converter)
    clone.target_patterns[0].metadata.append("changed")
    assert not pattern.metadata
