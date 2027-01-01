# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for gptqmodel.weight_loader (Accelerate-free loading and placement)."""

import json
import os
from collections import Counter
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from gptqmodel.kernel_capabilities import KERNEL_FEATURE
from gptqmodel.weight_loader import (
    AlignDevicesHook,
    ModuleHook,
    OffloadedWeightsLoader,
    Placement,
    PlacementError,
    SequentialHook,
    Target,
    WeightLoader,
    add_hook_to_module,
    align_module_device,
    attach_align_device_hook,
    cpu_offload_with_hook,
    disk_offload,
    find_tied_parameters,
    has_offloaded_params,
    init_empty_weights,
    load_into_existing,
    load_offloaded_weight,
    offload_weight,
    remove_hook_from_submodules,
    save_offload_index,
    send_to_device,
)


CUDA_COUNT = torch.cuda.device_count() if torch.cuda.is_available() else 0


class Block(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        return self.norm(torch.relu(self.proj(x)) + x)


class Tiny(nn.Module):
    def __init__(self, vocab=32, dim=16, layers=4, tie=True):
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        self.layers = nn.ModuleList(Block(dim) for _ in range(layers))
        self.head = nn.Linear(dim, vocab, bias=False)
        self.register_buffer("scale", torch.tensor(2.0), persistent=False)
        if tie:
            self.head.weight = self.embed.weight

    def forward(self, ids):
        x = self.embed(ids) * self.scale
        for layer in self.layers:
            x = layer(x)
        return self.head(x)


def _save(model, path, *, sharded=False):
    state = {k: v.contiguous() for k, v in model.state_dict().items()}
    if find_tied_parameters(model):
        state.pop("head.weight", None)
    if not sharded:
        save_file(state, os.path.join(path, "model.safetensors"), metadata={"format": "pt"})
        return
    keys = sorted(state)
    half = len(keys) // 2
    weight_map = {}
    for shard_id, part in enumerate((keys[:half], keys[half:])):
        name = f"model-{shard_id:05d}.safetensors"
        save_file({k: state[k] for k in part}, os.path.join(path, name), metadata={"format": "pt"})
        weight_map.update(dict.fromkeys(part, name))
    with open(os.path.join(path, "model.safetensors.index.json"), "w") as handle:
        json.dump({"weight_map": weight_map}, handle)


def _meta_model(**kwargs):
    with init_empty_weights():
        model = Tiny(**kwargs)
    if "head.weight" in dict(model.named_parameters()) and kwargs.get("tie", True):
        model.head.weight = model.embed.weight
    return model


# ------------------------------------------------------------------ placement
def test_target_parsing():
    assert Target.parse("cpu") == Target(torch.device("cpu"), torch.device("cpu"))
    t = Target.parse("cpu>cuda:1")
    assert t.storage == torch.device("cpu") and t.execution == torch.device("cuda:1") and t.offloaded
    d = Target.parse("disk>cuda:0")
    assert d.on_disk and d.execution == torch.device("cuda:0")
    for bad in ("auto", "balanced", "disk", "meta", 0, "cuda:0>cpu"):
        with pytest.raises(PlacementError):
            Target.parse(bad)


def test_placement_resolution_and_ranges():
    placement = Placement({"": "cpu", "layers.[0:2]": "cuda:0", "layers.[2:]": "cuda:1", "layers.3.norm": "cpu"})
    assert placement.resolve("embed.weight").execution == torch.device("cpu")
    assert placement.resolve("layers.1.proj.weight").execution == torch.device("cuda:0")
    assert placement.resolve("layers.2.proj.weight").execution == torch.device("cuda:1")
    assert placement.resolve("layers.3.norm.weight").execution == torch.device("cpu")
    assert placement.resolve("layers.3.proj.bias").execution == torch.device("cuda:1")


def test_placement_is_explicit():
    with pytest.raises(PlacementError, match="No placement rule"):
        Placement({"layers": "cpu"}).resolve("embed.weight")
    with pytest.raises(PlacementError, match="equally specific"):
        Placement({"layers.[0:3]": "cpu", "layers.[2:4]": "cuda:0"}).resolve("layers.2.proj.weight")
    with pytest.raises(PlacementError, match="matches no module"):
        Placement({"": "cpu", "layrs.0": "cpu"}).check(Tiny())
    for keyword in ("auto", "balanced", "sequential"):
        with pytest.raises(PlacementError):
            Placement.single(keyword)
    with pytest.raises(PlacementError, match="bare ordinal"):
        Placement({"": 0})
    assert not hasattr(Placement, "from_device_map")
    with pytest.raises(PlacementError, match="empty range"):
        Placement({"layers.[3:1]": "cpu"})


def test_load_rejects_a_rule_that_matches_no_module(tmp_path):
    """A typo in an explicit placement must fail before any payload is read."""

    reference = Tiny(tie=False)
    _save(reference, str(tmp_path))
    model = _meta_model(tie=False)

    with pytest.raises(PlacementError, match="matches no module"):
        WeightLoader(Placement({"": "cpu", "layers.0.nope": "cuda:0"})).load(model, str(tmp_path))

    # The rejection happens before the checkpoint is applied.
    assert model.layers[0].proj.weight.device.type == "meta"


def test_load_accepts_a_rule_that_names_a_tensor(tmp_path):
    """Tensor paths are legal rules; only a rule matching nothing is a typo."""

    reference = Tiny(tie=False)
    _save(reference, str(tmp_path))
    model = _meta_model(tie=False)

    report = WeightLoader(
        Placement({"": "cpu", "layers.0.proj.weight": "cpu"})
    ).load(model, str(tmp_path))

    assert not report.missing and not report.unexpected
    assert model.layers[0].proj.weight.device.type == "cpu"


class _TensorSplit(nn.Module):
    """A module whose own parameter and child resolve to different devices."""

    def __init__(self, dim=4):
        super().__init__()
        self.w = nn.Parameter(torch.ones(dim))
        self.child = nn.Linear(dim, dim)

    def forward(self, x):
        return self.child(x * self.w)


@pytest.mark.skipif(CUDA_COUNT < 2, reason="needs 2 CUDA devices")
def test_tensor_level_placement_survives_dispatch(tmp_path):
    """A tensor rule outranks the module/root rule during dispatch too (#9683)."""

    torch.manual_seed(0)
    reference = _TensorSplit()
    save_file(
        {key: value.contiguous() for key, value in reference.state_dict().items()},
        str(tmp_path / "model.safetensors"),
        metadata={"format": "pt"},
    )
    with init_empty_weights():
        model = _TensorSplit()

    placement = Placement({"": "cpu", "w": "cuda:0", "child": "cuda:1"})
    loader = WeightLoader(placement)
    loader.load(model, str(tmp_path))
    loader.dispatch(model)

    assert model.w.device == torch.device("cuda:0")
    assert model.child.weight.device == torch.device("cuda:1")
    assert model.child.bias.device == torch.device("cuda:1")
    x = torch.randn(2, 4)
    torch.testing.assert_close(model(x), reference(x))


@pytest.mark.skipif(CUDA_COUNT < 2, reason="needs 2 CUDA devices")
def test_dispatch_rejects_tensor_rules_that_split_one_module(tmp_path):
    """One module cannot execute on two devices; fail instead of collapsing."""

    torch.manual_seed(0)
    reference = nn.Linear(4, 4)
    save_file(
        {key: value.contiguous() for key, value in reference.state_dict().items()},
        str(tmp_path / "model.safetensors"),
        metadata={"format": "pt"},
    )
    with init_empty_weights():
        model = nn.Linear(4, 4)

    loader = WeightLoader(Placement({"": "cpu", "weight": "cuda:0", "bias": "cuda:1"}))
    loader.load(model, str(tmp_path))
    with pytest.raises(PlacementError, match="different targets"):
        loader.dispatch(model)


def test_split_is_contiguous_and_even():
    placement = Placement.split("layers", 10, ["cuda:0", "cuda:1", "cuda:2"], overrides={"head": "cuda:2"})
    owners = [placement.resolve(f"layers.{i}.w").execution.index for i in range(10)]
    assert owners == [0, 0, 0, 0, 1, 1, 1, 2, 2, 2]
    assert owners == sorted(owners)
    assert placement.resolve("embed.weight").execution == torch.device("cuda:0")
    assert placement.resolve("head.weight").execution == torch.device("cuda:2")


def test_module_targets_expand_ranges():
    model = Tiny()
    placement = Placement({"": "cpu", "layers.[1:3]": "cpu>cuda:0"})
    targets = placement.module_targets(model)
    assert set(targets) == {"", "layers.1", "layers.2"}
    assert str(targets["layers.1"]) == "cpu>cuda:0"


# ---------------------------------------------------------------------- store
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16, torch.int32, torch.float8_e4m3fn])
def test_offload_store_roundtrip(tmp_path, dtype):
    value = torch.randn(3, 5).to(dtype)
    index = offload_weight(value, "a.b", str(tmp_path), index={})
    restored = load_offloaded_weight(str(tmp_path / "a.b.dat"), index["a.b"])
    assert restored.dtype == dtype
    assert torch.equal(restored.view(torch.uint8), value.view(torch.uint8))


def test_offload_store_scalar(tmp_path):
    index = offload_weight(torch.tensor(3.5), "s", str(tmp_path), index={})
    restored = load_offloaded_weight(str(tmp_path / "s.dat"), index["s"])
    assert restored.shape == () and restored.item() == 3.5


def test_offloaded_weights_loader_reads_safetensors_reference(tmp_path):
    save_file({"x": torch.arange(4.0)}, str(tmp_path / "src.safetensors"))
    loader = OffloadedWeightsLoader(index={"y": {"safetensors_file": str(tmp_path / "src.safetensors"), "weight_name": "x"}})
    assert torch.equal(loader["y"], torch.arange(4.0))
    assert "y" in loader and list(loader) == ["y"]


# --------------------------------------------------------------------- load
@pytest.mark.parametrize("sharded", [False, True])
def test_load_cpu_matches_reference(tmp_path, sharded):
    torch.manual_seed(0)
    reference = Tiny()
    _save(reference, str(tmp_path), sharded=sharded)
    model = _meta_model()
    report = WeightLoader(Placement.single("cpu"), strict=True).load(model, str(tmp_path))
    assert not report.missing and not report.unexpected
    assert model.head.weight is model.embed.weight
    ids = torch.randint(0, 32, (2, 5))
    torch.testing.assert_close(model(ids), reference(ids))


def test_load_casts_dtype_and_keeps_fp32(tmp_path):
    reference = Tiny(tie=False)
    _save(reference, str(tmp_path))
    model = _meta_model(tie=False)
    WeightLoader(Placement.single("cpu"), dtype=torch.float16, keep_in_fp32=["layers.0.norm"]).load(model, str(tmp_path))
    assert model.layers[1].proj.weight.dtype == torch.float16
    assert model.layers[0].norm.weight.dtype == torch.float32


def test_key_converter_and_unexpected(tmp_path):
    reference = Tiny(tie=False)
    state = {f"model.{k}": v for k, v in reference.state_dict().items()}
    state["model.extra"] = torch.zeros(1)
    save_file(state, str(tmp_path / "model.safetensors"), metadata={"format": "pt"})
    model = _meta_model(tie=False)
    report = WeightLoader(Placement.single("cpu"), key_converter=lambda k: k[len("model."):]).load(model, str(tmp_path))
    assert report.unexpected == ["extra"]
    assert not report.missing
    with pytest.raises(RuntimeError, match="Strict"):
        WeightLoader(Placement.single("cpu"), strict=True, key_converter=lambda k: k[6:]).load(_meta_model(tie=False), str(tmp_path))


def test_disk_offload_dispatch_runs_on_cpu(tmp_path):
    torch.manual_seed(0)
    reference = Tiny()
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    _save(reference, str(ckpt))
    model = _meta_model()
    placement = Placement({"": "cpu", "layers.[1:3]": "disk>cpu"}, offload_dir=tmp_path / "off")
    loader = WeightLoader(placement)
    report = loader.load(model, str(ckpt))
    assert any(name.startswith("layers.1.") for name in report.offloaded)
    assert model.layers[1].proj.weight.device.type == "meta"
    loader.dispatch(model)
    ids = torch.randint(0, 32, (2, 5))
    torch.testing.assert_close(model(ids), reference(ids))
    assert model.layers[1].proj.weight.device.type == "meta"
    remove_hook_from_submodules(model)


@pytest.mark.parametrize(
    "execution_device",
    ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(CUDA_COUNT < 1, reason="needs an accelerator"))],
)
@pytest.mark.parametrize("offload_buffers", [False, True])
def test_align_module_device_materializes_an_offloaded_subtree(tmp_path, execution_device, offload_buffers):
    """Aligning a parent onloads descendant hooks and returns them to meta."""

    torch.manual_seed(0)
    reference = Tiny(tie=False)
    reference.layers[1].proj.register_buffer("stored_scale", torch.tensor(3.0))
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    _save(reference, str(ckpt))
    model = _meta_model(tie=False)
    model.layers[1].proj.register_buffer("stored_scale", torch.tensor(0.0))
    loader = WeightLoader(
        Placement({"": "cpu", "layers.1": f"disk>{execution_device}"}),
        offload_dir=str(tmp_path / "off"),
        offload_buffers=offload_buffers,
    )
    loader.load(model, str(ckpt))
    loader.dispatch(model)
    block = model.layers[1]
    assert not list(block.parameters(recurse=False))
    assert all(param.device.type == "meta" for param in block.parameters())

    with align_module_device(block, torch.device("cpu")):
        torch.testing.assert_close(block.proj.stored_scale, reference.layers[1].proj.stored_scale, rtol=0, atol=0)
        assert all(param.device.type == "cpu" for param in block.parameters())
        x = torch.randn(2, 16)
        with align_module_device(block.proj):
            torch.testing.assert_close(block(x), reference.layers[1](x))
            assert all(param.device.type == "cpu" for param in block.parameters())
        assert all(param.device.type == "cpu" for param in block.parameters())

    assert all(param.device.type == "meta" for param in block.parameters())
    buffer_device = torch.device("meta" if offload_buffers else execution_device)
    assert block.proj.stored_scale.device == buffer_device
    assert block(x).device == torch.device(execution_device)
    remove_hook_from_submodules(model)


@pytest.mark.parametrize(
    "execution_device",
    ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(CUDA_COUNT < 1, reason="needs an accelerator"))],
)
def test_align_module_device_materializes_chained_disk_hook(tmp_path, execution_device):
    linear = nn.Linear(4, 4)
    linear.register_buffer("scratch", torch.arange(4), persistent=False)
    x = torch.randn(2, 4)
    expected_weight = linear.weight.detach().clone()
    expected = linear(x)
    disk_offload(linear, str(tmp_path), execution_device=execution_device)
    original_buffer_device = linear.scratch.device
    assert linear.weight.is_meta

    with pytest.raises(RuntimeError, match="abort alignment"), align_module_device(linear, "cpu"):
        torch.testing.assert_close(linear.weight, expected_weight, rtol=0, atol=0)
        assert linear.scratch.device.type == "cpu"
        with align_module_device(linear, execution_device):
            torch.testing.assert_close(linear(x).cpu(), expected)
            assert linear.weight.device == original_buffer_device
            assert linear.scratch.device == original_buffer_device
        assert linear.weight.device.type == "cpu"
        assert linear.scratch.device.type == "cpu"
        raise RuntimeError("abort alignment")

    assert linear.weight.is_meta
    assert linear.scratch.device == original_buffer_device
    torch.testing.assert_close(linear(x).cpu(), expected)
    assert linear.weight.is_meta


def test_has_offloaded_params_flattens_sequential_hook(tmp_path):
    linear = nn.Linear(4, 4)
    disk_offload(linear, str(tmp_path), execution_device="cpu")

    assert isinstance(linear._placement_hook, SequentialHook)
    assert has_offloaded_params(linear)


def test_undo_offload_to_disk_restores_offload_hook_inside_sequential_hook(tmp_path):
    from gptqmodel.utils.offload import undo_offload_to_disk

    reference = nn.Linear(4, 4)
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    _save(reference, str(ckpt))
    with init_empty_weights():
        model = nn.Linear(4, 4)
    offload_dir = str(tmp_path / "off")
    WeightLoader(Placement({"": "disk>cpu"}), offload_dir=offload_dir).load(model, str(ckpt))
    add_hook_to_module(model, ModuleHook())
    attach_align_device_hook(
        model,
        execution_device="cpu",
        offload=True,
        weights_map=OffloadedWeightsLoader(save_folder=offload_dir),
    )

    assert isinstance(model._placement_hook, SequentialHook)
    assert has_offloaded_params(model)
    undo_offload_to_disk(model, device=torch.device("cpu"))

    torch.testing.assert_close(model.weight, reference.weight, rtol=0, atol=0)
    torch.testing.assert_close(model.bias, reference.bias, rtol=0, atol=0)
    assert not hasattr(model, "_placement_hook")


def test_align_module_device_unwinds_other_hooks_after_cleanup_failure(tmp_path, monkeypatch):
    block = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4))
    disk_offload(block, str(tmp_path), execution_device="cpu")
    first, last = (layer._placement_hook for layer in block)
    original_cleanup = last._offload_weights

    def fail_after_offload(module):
        original_cleanup(module)
        raise RuntimeError("offload cleanup failed")

    with monkeypatch.context() as patch:
        patch.setattr(last, "_offload_weights", fail_after_offload)
        with pytest.raises(RuntimeError, match="offload cleanup failed"), align_module_device(block, "cpu"):
            assert all(not param.is_meta for param in block.parameters())

    assert all(param.is_meta for param in block.parameters())
    assert first.execution_device == last.execution_device == "cpu"
    with align_module_device(block):
        assert all(not param.is_meta for param in block.parameters())
    assert all(param.is_meta for param in block.parameters())


def test_load_into_existing_keeps_slot_device_and_dtype(tmp_path):
    reference = Tiny()
    _save(reference, str(tmp_path))
    model = Tiny().to(torch.bfloat16)
    report = load_into_existing(model, str(tmp_path))
    assert not report.unexpected
    assert model.embed.weight.dtype == torch.bfloat16
    torch.testing.assert_close(model.embed.weight.float(), reference.embed.weight.bfloat16().float())
    assert model.head.weight is model.embed.weight


@pytest.mark.parametrize("stored_name", ["embed.weight", "head.weight"])
def test_load_into_existing_tied_group_from_one_member(tmp_path, stored_name):
    """A tied checkpoint stores one member; the other is loaded by re-tying."""

    torch.manual_seed(0)
    reference = Tiny()
    state = {name: tensor.contiguous() for name, tensor in reference.state_dict().items()}
    state.pop("head.weight")
    if stored_name == "head.weight":
        state["head.weight"] = state.pop("embed.weight")
    save_file(state, str(tmp_path / "model.safetensors"), metadata={"format": "pt"})

    model = Tiny()
    with torch.no_grad():
        model.embed.weight.zero_()

    report = load_into_existing(model, str(tmp_path), strict=True)

    assert report.missing == []
    assert report.unexpected == []
    assert stored_name in report.loaded
    assert len(report.loaded) == len(state)
    assert model.head.weight is model.embed.weight
    torch.testing.assert_close(model.embed.weight, reference.embed.weight, rtol=0, atol=0)


def test_load_into_existing_reports_a_wholly_missing_tied_group(tmp_path):
    reference = Tiny()
    state = {name: tensor.contiguous() for name, tensor in reference.state_dict().items()}
    state.pop("head.weight")
    state.pop("embed.weight")
    save_file(state, str(tmp_path / "model.safetensors"), metadata={"format": "pt"})

    report = load_into_existing(Tiny(), str(tmp_path))

    assert report.missing == ["embed.weight", "head.weight"]


def _duplicate_tied_state(reference, *, distinct_head: bool):
    state = {name: tensor.contiguous().clone() for name, tensor in reference.state_dict().items()}
    assert "embed.weight" in state and "head.weight" in state
    assert torch.equal(state["embed.weight"], state["head.weight"])
    if distinct_head:
        state["head.weight"] = state["head.weight"] + 0.5
    return state


class _ThreeWayTied(nn.Module):
    def __init__(self, *, tie=True, alias_source="embed"):
        super().__init__()
        self.embed = nn.Linear(4, 4, bias=False)
        self.head = nn.Linear(4, 4, bias=False)
        self.alias = nn.Linear(4, 4, bias=False)
        if tie:
            self.head.weight = self.embed.weight
            self.alias.weight = self.embed.weight
        self.config = SimpleNamespace(tie_word_embeddings=tie)
        self.all_tied_weights_keys = {
            "head.weight": "embed.weight",
            "alias.weight": f"{alias_source}.weight",
        }

    def forward(self, x):
        return self.embed(x) + self.head(x) + self.alias(x)


def _meta_three_way(*, alias_source="embed"):
    with init_empty_weights():
        model = _ThreeWayTied(tie=True, alias_source=alias_source)
    model.head.weight = model.embed.weight
    model.alias.weight = model.embed.weight
    return model


def _three_way_distinct_state(*, alias_source="embed"):
    reference = _ThreeWayTied(tie=True, alias_source=alias_source)
    state = {name: tensor.contiguous().clone() for name, tensor in reference.state_dict().items()}
    assert torch.equal(state["embed.weight"], state["head.weight"])
    state["head.weight"] = state["head.weight"] + 0.5
    state.pop("alias.weight")
    return state


@pytest.mark.parametrize("distinct_head", [False, True])
def test_load_duplicate_tied_copies(tmp_path, distinct_head):
    """Distinct copies stay separate; equal copies keep the declared tie."""

    torch.manual_seed(0)
    reference = Tiny()
    state = _duplicate_tied_state(reference, distinct_head=distinct_head)
    save_file(state, str(tmp_path / "model.safetensors"), metadata={"format": "pt"})

    model = _meta_model(tie=True)
    WeightLoader(Placement.single("cpu")).load(model, str(tmp_path))

    if distinct_head:
        assert model.head.weight is not model.embed.weight
    else:
        assert model.head.weight is model.embed.weight
    torch.testing.assert_close(model.embed.weight, state["embed.weight"], rtol=0, atol=0)
    torch.testing.assert_close(model.head.weight, state["head.weight"], rtol=0, atol=0)


@pytest.mark.parametrize("distinct_head", [False, True])
def test_load_into_existing_duplicate_tied_copies(tmp_path, distinct_head):
    """The in-place loader follows the same rule for duplicate tied copies."""

    torch.manual_seed(0)
    reference = Tiny()
    state = _duplicate_tied_state(reference, distinct_head=distinct_head)
    save_file(state, str(tmp_path / "model.safetensors"), metadata={"format": "pt"})

    model = Tiny()
    report = load_into_existing(model, str(tmp_path), strict=True)

    assert report.missing == []
    assert report.unexpected == []
    if distinct_head:
        assert model.head.weight is not model.embed.weight
    else:
        assert model.head.weight is model.embed.weight
    torch.testing.assert_close(model.embed.weight, state["embed.weight"], rtol=0, atol=0)
    torch.testing.assert_close(model.head.weight, state["head.weight"], rtol=0, atol=0)


def test_loaded_tied_comparison_uses_bounded_chunks(tmp_path, monkeypatch):
    """A materialized duplicate tie compares in chunks instead of a full-size mask."""

    from gptqmodel.weight_loader import loader as loader_module

    torch.manual_seed(0)
    reference = Tiny()
    state = _duplicate_tied_state(reference, distinct_head=False)
    save_file(state, str(tmp_path / "model.safetensors"), metadata={"format": "pt"})

    model = _meta_model(tie=True)
    monkeypatch.setattr(loader_module, "_TIED_LOAD_COMPARE_WINDOW_BYTES", 128)
    seen = []
    original = torch.equal

    def record(first, second):
        seen.append(first.numel())
        return original(first, second)

    monkeypatch.setattr(torch, "equal", record)
    WeightLoader(Placement.single("cpu")).load(model, str(tmp_path))

    row_bytes = state["embed.weight"][0].numel() * state["embed.weight"].element_size()
    rows = max(1, 128 // row_bytes)
    assert seen and len(seen) > 1
    assert max(seen) <= rows * state["embed.weight"][0].numel()
    assert model.head.weight is model.embed.weight


@pytest.mark.parametrize("alias_source", ["embed", "head"])
def test_load_distinct_tied_copies_refresh_missing_alias(tmp_path, alias_source):
    """An omitted tied alias follows its declared source, not the first loaded member."""

    torch.manual_seed(0)
    state = _three_way_distinct_state(alias_source=alias_source)
    save_file(state, str(tmp_path / "model.safetensors"), metadata={"format": "pt"})

    model = _meta_three_way(alias_source=alias_source)
    WeightLoader(Placement.single("cpu")).load(model, str(tmp_path))

    assert model.head.weight is not model.embed.weight
    assert model.alias.weight is getattr(model, alias_source).weight
    torch.testing.assert_close(model.embed.weight, state["embed.weight"], rtol=0, atol=0)
    torch.testing.assert_close(model.head.weight, state["head.weight"], rtol=0, atol=0)
    torch.testing.assert_close(model.alias.weight, getattr(model, alias_source).weight, rtol=0, atol=0)


def test_load_into_existing_distinct_tied_copies_refresh_missing_alias(tmp_path):
    """In-place loading must not leave an omitted alias on its stale shared value."""

    torch.manual_seed(0)
    state = _three_way_distinct_state()
    save_file(state, str(tmp_path / "model.safetensors"), metadata={"format": "pt"})

    model = _ThreeWayTied(tie=True)
    with torch.no_grad():
        model.embed.weight.fill_(9.0)
        model.head.weight.fill_(9.0)
        model.alias.weight.fill_(9.0)

    load_into_existing(model, str(tmp_path), strict=True)

    assert model.head.weight is not model.embed.weight
    assert model.alias.weight is model.embed.weight
    torch.testing.assert_close(model.embed.weight, state["embed.weight"], rtol=0, atol=0)
    torch.testing.assert_close(model.head.weight, state["head.weight"], rtol=0, atol=0)


def test_disk_offload_keeps_distinct_duplicate_tied_copies(tmp_path):
    """Disk-offloaded slots compare the checkpoint copies, not the meta slots."""

    torch.manual_seed(0)
    reference = Tiny()
    state = _duplicate_tied_state(reference, distinct_head=True)
    checkpoint = tmp_path / "ckpt"
    checkpoint.mkdir()
    save_file(state, str(checkpoint / "model.safetensors"), metadata={"format": "pt"})

    offload_dir = tmp_path / "off"
    placement = Placement({"": "disk>cpu"})
    model = _meta_model(tie=True)
    WeightLoader(placement, offload_dir=str(offload_dir)).load(model, str(checkpoint))

    assert model.head.weight is not model.embed.weight
    with open(os.path.join(offload_dir, "index.json")) as handle:
        stored = json.load(handle)
    assert "embed.weight" in stored and "head.weight" in stored
    torch.testing.assert_close(
        load_offloaded_weight(os.path.join(offload_dir, "embed.weight.dat"), stored["embed.weight"]),
        state["embed.weight"],
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        load_offloaded_weight(os.path.join(offload_dir, "head.weight.dat"), stored["head.weight"]),
        state["head.weight"],
        rtol=0,
        atol=0,
    )


def test_disk_offload_distinct_tied_copies_with_missing_alias_dispatch(tmp_path):
    """A distinct pair plus an omitted alias still runs through the disk hooks."""

    torch.manual_seed(0)
    state = _three_way_distinct_state(alias_source="head")
    checkpoint = tmp_path / "ckpt"
    checkpoint.mkdir()
    save_file(state, str(checkpoint / "model.safetensors"), metadata={"format": "pt"})

    offload_dir = tmp_path / "off"
    placement = Placement({"": "disk>cpu"})
    model = _meta_three_way(alias_source="head")
    loader = WeightLoader(placement, offload_dir=str(offload_dir))
    loader.load(model, str(checkpoint))

    assert model.head.weight is not model.embed.weight
    assert model.alias.weight is model.head.weight
    loader.dispatch(model)
    x = torch.randn(2, 4)
    reference = _ThreeWayTied(tie=False, alias_source="head")
    with torch.no_grad():
        reference.embed.weight.copy_(state["embed.weight"])
        reference.head.weight.copy_(state["head.weight"])
        reference.alias.weight.copy_(state["head.weight"])
    torch.testing.assert_close(model(x), reference(x))
    remove_hook_from_submodules(model)


class _DeclaredTiedModel(nn.Module):
    def __init__(self, *, vocab=4, dim=2, dtype=torch.float32, tie=True):
        super().__init__()
        self.config = SimpleNamespace(tie_word_embeddings=tie)
        self.all_tied_weights_keys = {"lm_head.weight": "embed.weight"}
        self.embed = nn.Embedding(vocab, dim, dtype=dtype)
        self.lm_head = nn.Linear(dim, vocab, bias=False, dtype=dtype)
        if tie:
            self.lm_head.weight = self.embed.weight

    def get_input_embeddings(self):
        return self.embed

    def get_output_embeddings(self):
        return self.lm_head

    def tie_weights(self):
        if getattr(self.config, "tie_word_embeddings", False):
            self.lm_head.weight = self.embed.weight

    def forward(self, ids):
        return self.lm_head(self.embed(ids))


@pytest.mark.parametrize(
    ("dtype", "tiny_delta"),
    [
        (torch.float16, 2**-12),
        (torch.bfloat16, 2**-9),
        (torch.float32, 2**-12),
    ],
    ids=["fp16", "bf16", "fp32-nocast"],
)
@pytest.mark.parametrize("delta_kind", ["zero", "sub_ulp", "visible"])
def test_tied_copies_resolve_before_dtype_cast_across_loaders(tmp_path, dtype, tiny_delta, delta_kind):
    """Eager, strict in-place, disk dispatch, and lazy loaders agree on tied vs distinct heads."""

    from gptqmodel.utils.tied_weights import lm_head_quantization_is_tied, tied_weights_keys
    from gptqmodel.weight_loader.session import CheckpointSession
    from gptqmodel.weight_loader.source import CheckpointSource

    delta = {"zero": 0.0, "sub_ulp": tiny_delta, "visible": 0.5}[delta_kind]
    expected_shared = delta == 0.0
    expected_mapping = {"lm_head.weight": "embed.weight"} if expected_shared else {}

    embed = torch.ones(4, 2, dtype=torch.float32)
    head = embed.clone()
    head[-1, -1] += delta
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    save_file(
        {"embed.weight": embed, "lm_head.weight": head},
        str(ckpt / "model.safetensors"),
        metadata={"format": "pt"},
    )

    ref = _DeclaredTiedModel(dtype=dtype, tie=False)
    with torch.no_grad():
        ref.embed.weight.copy_(embed.to(dtype))
        ref.lm_head.weight.copy_(head.to(dtype))
        ids = torch.tensor([[0, 3]])
        expected_logits = ref(ids)

    for mode in ("cpu", "existing", "disk>cpu", "lazy"):
        if mode in ("cpu", "disk>cpu", "lazy"):
            with init_empty_weights():
                model = _DeclaredTiedModel(dtype=dtype, tie=True)
            model.lm_head.weight = model.embed.weight
        else:
            model = _DeclaredTiedModel(dtype=dtype, tie=True)

        if mode == "existing":
            report = load_into_existing(model, str(ckpt), strict=True)
            assert report.missing == [] and report.unexpected == []
        elif mode == "lazy":
            source = CheckpointSource(
                session=CheckpointSession(str(ckpt)),
                config=model.config,
                dtype=dtype,
                target_model=model,
            )
            source.sync_all_meta(shell_model=model)
        else:
            offload_dir = tmp_path / f"off_{mode.replace('>', '_')}"
            loader = WeightLoader(
                Placement({"": mode}),
                dtype=dtype,
                offload_dir=str(offload_dir),
            )
            loader.load(model, str(ckpt))

        assert (model.embed.weight is model.lm_head.weight) is expected_shared
        assert tied_weights_keys(model) == expected_mapping
        assert model.all_tied_weights_keys == expected_mapping
        assert (
            lm_head_quantization_is_tied(SimpleNamespace(model=model, lm_head="lm_head"))
            is expected_shared
        )

        if mode == "disk>cpu":
            with open(offload_dir / "index.json") as handle:
                stored = json.load(handle)
            torch.testing.assert_close(
                load_offloaded_weight(str(offload_dir / "embed.weight.dat"), stored["embed.weight"]),
                embed,
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(
                load_offloaded_weight(str(offload_dir / "lm_head.weight.dat"), stored["lm_head.weight"]),
                head,
                rtol=0,
                atol=0,
            )
            loader.dispatch(model)
            with torch.no_grad():
                torch.testing.assert_close(model(ids), expected_logits, rtol=0, atol=0)
            remove_hook_from_submodules(model)
        else:
            torch.testing.assert_close(model.embed.weight, embed.to(dtype), rtol=0, atol=0)
            torch.testing.assert_close(model.lm_head.weight, head.to(dtype), rtol=0, atol=0)
            with torch.no_grad():
                torch.testing.assert_close(model(ids), expected_logits, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_tied_one_key_checkpoint_stays_tied_under_lossy_cast(tmp_path, dtype):
    """Single-key tied checkpoints stay tied across all loaders even with lossy dtype casts."""

    from gptqmodel.utils.tied_weights import lm_head_quantization_is_tied, tied_weights_keys
    from gptqmodel.weight_loader.session import CheckpointSession
    from gptqmodel.weight_loader.source import CheckpointSource

    embed = torch.arange(8, dtype=torch.float32).reshape(4, 2) * 0.25
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    save_file({"embed.weight": embed}, str(ckpt / "model.safetensors"), metadata={"format": "pt"})

    for mode in ("cpu", "existing", "disk>cpu", "lazy"):
        if mode == "existing":
            model = _DeclaredTiedModel(dtype=dtype, tie=True)
            report = load_into_existing(model, str(ckpt), strict=True)
            assert report.missing == [] and report.unexpected == []
        elif mode == "lazy":
            with init_empty_weights():
                model = _DeclaredTiedModel(dtype=dtype, tie=True)
            model.lm_head.weight = model.embed.weight
            source = CheckpointSource(
                session=CheckpointSession(str(ckpt)),
                config=model.config,
                dtype=dtype,
                target_model=model,
            )
            source.sync_all_meta(shell_model=model)
        else:
            with init_empty_weights():
                model = _DeclaredTiedModel(dtype=dtype, tie=True)
            model.lm_head.weight = model.embed.weight
            loader = WeightLoader(
                Placement({"": mode}),
                dtype=dtype,
                offload_dir=str(tmp_path / f"off_{mode.replace('>', '_')}"),
            )
            loader.load(model, str(ckpt))

        assert model.lm_head.weight is model.embed.weight
        assert tied_weights_keys(model) == {"lm_head.weight": "embed.weight"}
        assert lm_head_quantization_is_tied(SimpleNamespace(model=model, lm_head="lm_head")) is True


@pytest.mark.parametrize("alias_source", ["embed", "head"])
@pytest.mark.parametrize("mode", ["cpu", "existing", "disk>cpu"])
def test_three_way_missing_alias_routes_to_declared_source_under_lossy_cast(tmp_path, alias_source, mode):
    """A sub-ULP head difference keeps head distinct and routes an omitted third alias to its declared source."""

    from gptqmodel.utils.tied_weights import tied_weights_keys

    embed = torch.ones(4, 4, dtype=torch.float32)
    head = embed.clone()
    head[-1, -1] += 2**-12
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    save_file(
        {"embed.weight": embed, "head.weight": head},
        str(ckpt / "model.safetensors"),
        metadata={"format": "pt"},
    )

    dtype = torch.float16
    if mode == "existing":
        model = _ThreeWayTied(tie=True, alias_source=alias_source).to(dtype=dtype)
        load_into_existing(model, str(ckpt), strict=True)
    else:
        model = _meta_three_way(alias_source=alias_source)
        loader = WeightLoader(
            Placement({"": mode}),
            dtype=dtype,
            offload_dir=str(tmp_path / "off"),
        )
        loader.load(model, str(ckpt))

    assert model.head.weight is not model.embed.weight
    assert model.alias.weight is getattr(model, alias_source).weight
    assert tied_weights_keys(model) == {"alias.weight": f"{alias_source}.weight"}

    x = torch.randn(2, 4, dtype=dtype)
    ref = _ThreeWayTied(tie=False, alias_source=alias_source).to(dtype=dtype)
    with torch.no_grad():
        ref.embed.weight.copy_(embed.to(dtype))
        ref.head.weight.copy_(head.to(dtype))
        ref.alias.weight.copy_((head if alias_source == "head" else embed).to(dtype))
    if mode == "disk>cpu":
        loader.dispatch(model)
        torch.testing.assert_close(model(x), ref(x), rtol=0, atol=0)
        remove_hook_from_submodules(model)
    else:
        torch.testing.assert_close(model(x), ref(x), rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["cpu", "existing", "disk>cpu"])
def test_lossy_cast_checkpoint_comparison_bounds_slice_for_last_row_diff(tmp_path, monkeypatch, mode):
    """Lossy-cast tie resolution reads bounded checkpoint slices even when only the last row differs."""

    from gptqmodel.utils import tied_weights as tied_weights_module

    rows, cols = 64, 16
    embed = torch.ones(rows, cols, dtype=torch.float32)
    head = embed.clone()
    head[-1, -1] += 2**-12
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    save_file(
        {"embed.weight": embed, "lm_head.weight": head},
        str(ckpt / "model.safetensors"),
        metadata={"format": "pt"},
    )

    window_bytes = 256
    monkeypatch.setattr(tied_weights_module, "_TIED_WEIGHT_COMPARE_WINDOW_BYTES", window_bytes)
    seen = []
    original_equal = torch.equal

    def record(first, second):
        seen.append(first.numel())
        return original_equal(first, second)

    monkeypatch.setattr(torch, "equal", record)

    dtype = torch.float16
    if mode == "existing":
        model = _DeclaredTiedModel(vocab=rows, dim=cols, dtype=dtype, tie=True)
        load_into_existing(model, str(ckpt), strict=True)
    else:
        with init_empty_weights():
            model = _DeclaredTiedModel(vocab=rows, dim=cols, dtype=dtype, tie=True)
        model.lm_head.weight = model.embed.weight
        loader = WeightLoader(
            Placement({"": mode}),
            dtype=dtype,
            offload_dir=str(tmp_path / "off"),
        )
        loader.load(model, str(ckpt))

    row_bytes = cols * embed.element_size()
    max_rows_per_slice = max(1, window_bytes // row_bytes)
    assert seen and len(seen) > 1
    assert max(seen) <= max_rows_per_slice * cols
    assert model.lm_head.weight is not model.embed.weight
    assert tied_weights_module.tied_weights_keys(model) == {}


def test_inplace_checkpoint_plans_skipped_and_unowned_tensors_before_reads(tmp_path, monkeypatch):
    from gptqmodel.weight_loader import reader

    checkpoint = tmp_path / "model.safetensors"
    state = {
        "left.weight": torch.full((2, 2), 3.0),
        "right.weight": torch.full((2048, 2048), 7.0),
        "other.weight": torch.full((1024, 1024), 9.0),
    }
    save_file(state, checkpoint)
    model = nn.ModuleDict({
        "left": nn.Linear(2, 2, bias=False),
        "right": nn.Linear(2048, 2048, bias=False),
        "missing": nn.Linear(2, 2, bias=False),
    })
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    actual_ranges = {}
    original = reader.CheckpointIndex.load

    def track(index, *args, **kwargs):
        for ref, value in original(index, *args, **kwargs):
            actual_ranges[ref.name] = ref.wire.nbytes
            yield ref, value

    monkeypatch.setattr(reader.CheckpointIndex, "load", track)
    report = load_into_existing(model, checkpoint, skip=("right.weight",))
    assert actual_ranges == {"left.weight": 16}
    assert report.loaded == ["left.weight"]
    assert report.missing == ["missing.weight"]
    assert report.unexpected == ["other.weight"]
    torch.testing.assert_close(model["left"].weight, state["left.weight"], rtol=0, atol=0)
    assert torch.count_nonzero(model["right"].weight).item() == 0


def test_strict_inplace_skip_is_not_missing(tmp_path):
    checkpoint = tmp_path / "model.safetensors"
    save_file({"left.weight": torch.full((2, 2), 3.0), "right.weight": torch.full((2, 2), 7.0)}, checkpoint)
    model = nn.ModuleDict({
        "left": nn.Linear(2, 2, bias=False),
        "right": nn.Linear(2, 2, bias=False),
    })
    initial = model["right"].weight.detach().clone()
    report = load_into_existing(model, checkpoint, strict=True, skip=("right.weight",))
    assert report.loaded == ["left.weight"]
    assert report.missing == report.unexpected == []
    torch.testing.assert_close(model["right"].weight, initial, rtol=0, atol=0)


def test_bind_co_locates_explicitly_split_ties():
    model = Tiny()  # head tied to embed
    split = Placement({"": "cpu", "head": "cpu>cpu", "layers": "cpu"})
    bound = split.bind(model)
    assert bound.resolve("head.weight") == bound.resolve("embed.weight")


# ------------------------------------------------------------------- budgets
def test_budget_policy_binds_by_packing_in_order():
    from gptqmodel.weight_loader import Target

    model = Tiny(vocab=32, dim=16, layers=4, tie=False)
    per_layer = sum(t.numel() * t.element_size() for t in model.layers[0].state_dict().values())
    placement = Placement.budget({"cpu": per_layer * 2 + 4096, "cuda:1": 1 << 30})  # binding never touches the device
    assert not placement.is_bound
    with pytest.raises(PlacementError, match="bind"):
        placement.resolve("layers.0.proj.weight")
    bound = placement.bind(model)
    assert bound.is_bound
    assert bound.resolve("layers.0.proj.weight") == Target.parse("cpu>cuda:1")  # cpu budget = offload
    assert bound.resolve("layers.3.proj.weight").execution == torch.device("cuda:1")


def test_budget_policy_validates_input():
    with pytest.raises(PlacementError):
        Placement.budget({})
    with pytest.raises(PlacementError):
        Placement.budget({0: "1GiB"})
    with pytest.raises(ValueError):
        Placement.budget({"cpu": "lots"})
    assert "budget(" in str(Placement.budget({"cpu": "1GiB"}).rules[""])


# -------------------------------------------------------------------- hooks
def test_hook_install_remove_restores_forward():
    layer = nn.Linear(4, 4)
    original = layer.forward
    add_hook_to_module(layer, AlignDevicesHook(execution_device="cpu", io_same_device=True))
    assert layer._placement_hook.io_same_device
    assert not hasattr(layer, "_hf_hook") and not hasattr(layer, "_old_forward")
    assert layer._placement_forward == original
    inputs = torch.randn(1, 4)
    torch.testing.assert_close(layer(inputs), original(inputs))
    remove_hook_from_submodules(layer)
    assert not hasattr(layer, "_placement_hook")
    assert not hasattr(layer, "_placement_forward")
    assert layer.forward == original


def test_placement_hook_preserves_rebound_forward_on_removal():
    layer = nn.Linear(4, 4)
    inputs = torch.randn(1, 4)
    original = layer.forward
    add_hook_to_module(layer, AlignDevicesHook(execution_device="cpu"))
    wrapper = layer.forward

    def replacement(x):
        return original(x) + 1

    layer._placement_forward = replacement
    assert layer.forward is wrapper
    torch.testing.assert_close(layer(inputs), original(inputs) + 1)
    remove_hook_from_submodules(layer)
    assert layer.forward is replacement
    torch.testing.assert_close(layer(inputs), original(inputs) + 1)


def test_send_to_device_preserves_containers():
    from collections import namedtuple

    Pair = namedtuple("Pair", "a b")
    data = {"x": [torch.ones(1), (torch.zeros(1),)], "p": Pair(torch.ones(1), 3), "skip": torch.ones(1)}
    moved = send_to_device(data, "cpu", skip_keys="skip")
    assert isinstance(moved["p"], Pair) and moved["p"].b == 3
    assert moved["skip"] is data["skip"]


# ----------------------------------------------------------------- accelerator
@pytest.mark.skipif(CUDA_COUNT < 2, reason="needs 2 CUDA devices")
def test_split_across_two_gpus_matches_reference(tmp_path):
    torch.manual_seed(0)
    reference = Tiny(tie=False)
    _save(reference, str(tmp_path))
    model = _meta_model(tie=False)
    placement = Placement.split("layers", 4, ["cuda:0", "cuda:1"], overrides={"head": "cuda:1"})
    loader = WeightLoader(placement, strict=True)
    loader.load(model, str(tmp_path))
    assert model.layers[0].proj.weight.device == torch.device("cuda:0")
    assert model.layers[3].proj.weight.device == torch.device("cuda:1")
    assert model.head.weight.device == torch.device("cuda:1")
    loader.dispatch(model)
    ids = torch.randint(0, 32, (2, 5))
    out = model(ids)
    assert out.device == torch.device("cpu")  # io_same_device: returned where the input was
    torch.testing.assert_close(out, reference(ids))


@pytest.mark.skipif(CUDA_COUNT < 1, reason="needs CUDA")
def test_cpu_offload_executes_on_gpu(tmp_path):
    torch.manual_seed(0)
    reference = Tiny()
    _save(reference, str(tmp_path))
    model = _meta_model()
    placement = Placement({"": "cuda:0", "layers.[0:4]": "cpu>cuda:0"})
    loader = WeightLoader(placement)
    loader.load(model, str(tmp_path))
    assert model.layers[2].proj.weight.device.type == "cpu"
    loader.dispatch(model)
    ids = torch.randint(0, 32, (2, 5))
    torch.testing.assert_close(model(ids).cpu(), reference(ids))
    assert model.layers[2].proj.weight.device.type == "meta"


@pytest.mark.skipif(CUDA_COUNT < 1, reason="needs CUDA")
def test_accelerator_copies_map_each_tensor_once(tmp_path, monkeypatch):
    """A device copy must not read a second tensor out of the same window.

    Grouping tensors into one private mapping is a zero-copy CPU optimization.
    On aarch64 GB10 (CUDA 13.4) the second copy out of one ``MAP_PRIVATE``
    window takes ~0.25 s/MiB instead of ~2 ms from a fresh mapping of the same
    bytes, which made a 64-expert MoE load take 13 minutes. Each accelerator
    copy now gets a one-shot mapping.
    """
    from datashoal import torch_ranges as reader_module

    from gptqmodel.weight_loader.filebacked import write_safetensors

    values = {
        "layers.0.a_g_idx": torch.arange(2048, dtype=torch.int32),
        "layers.0.b_qweight": torch.randint(-(2**31), 2**31 - 1, (256, 1024), dtype=torch.int32),
        "layers.0.c_qzeros": torch.arange(2048, dtype=torch.int32),
    }
    path = os.path.join(str(tmp_path), "model.safetensors")
    write_safetensors(path, values)

    windows, views = [], []
    real_map, real_view = reader_module.map_file_window, reader_module._view

    def record_map(*args, **kwargs):
        window = real_map(*args, **kwargs)
        windows.append(window)
        return window

    def record_view(buffer, ref, offset):
        views.append((id(buffer), ref.name))
        return real_view(buffer, ref, offset)

    monkeypatch.setattr(reader_module, "map_file_window", record_map)
    monkeypatch.setattr(reader_module, "_view", record_view)

    index = reader_module.CheckpointIndex([path])
    got = {
        ref.name: value
        for ref, value in index.load(device="cuda:0", granularity="module")
    }

    for name, expected in values.items():
        assert torch.equal(got[name].cpu(), expected)
    per_window = Counter(window for window, _ in views)
    assert len(windows) == len(values)
    assert max(per_window.values()) == 1


def test_whole_model_disk_offload_dispatch_runs_on_cpu(tmp_path):
    # A single root rule is one uniform subtree: no child has its own target,
    # so dispatch used to give every leaf a resident hook, which then tried to
    # place the offloaded meta weights and raised.
    torch.manual_seed(0)
    reference = Tiny(tie=False)
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    _save(reference, str(ckpt))
    model = _meta_model(tie=False)
    loader = WeightLoader(Placement({"": "disk>cpu"}), offload_dir=str(tmp_path / "off"))
    report = loader.load(model, str(ckpt))
    assert "layers.1.proj.weight" in report.offloaded
    loader.dispatch(model)
    ids = torch.randint(0, 32, (2, 5))
    torch.testing.assert_close(model(ids), reference(ids))
    assert model.layers[1].proj.weight.device.type == "meta"
    assert model.head.weight.device.type == "meta"
    remove_hook_from_submodules(model)


@pytest.mark.skipif(CUDA_COUNT < 1, reason="needs an accelerator")
def test_whole_model_cpu_offload_keeps_weights_off_the_accelerator(tmp_path):
    # `placement="cpu>accel:0"` must keep the weights off the accelerator; a
    # resident hook per leaf used to move every weight onto it at dispatch.
    torch.manual_seed(0)
    reference = Tiny(tie=False)
    _save(reference, str(tmp_path))
    model = _meta_model(tie=False)
    loader = WeightLoader(Placement({"": "cpu>cuda:0"}))
    loader.load(model, str(tmp_path))
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated(0)
    loader.dispatch(model)
    torch.cuda.synchronize()
    # Only the non-persistent `scale` buffer (not offloaded) may land on the
    # accelerator: one allocator block, far below the parameter bytes.
    param_bytes = sum(p.numel() * p.element_size() for p in reference.parameters())
    assert torch.cuda.memory_allocated(0) - before < param_bytes // 4
    assert all(p.device.type != "cuda" for p in model.parameters())
    seen = []
    handle = model.layers[1].proj.register_forward_hook(lambda _m, _i, o: seen.append(o.device.type))
    ids = torch.randint(0, 32, (2, 5))
    out = model(ids)
    handle.remove()
    assert seen == ["cuda"]  # executed on the accelerator
    torch.testing.assert_close(out.cpu(), reference(ids))
    assert all(p.device.type != "cuda" for p in model.parameters())
    remove_hook_from_submodules(model)


def test_disk_offload_of_a_tied_embedding_onloads_the_head(tmp_path):
    # The checkpoint and the offload index store a tied group once
    # (`embed.weight`); the head's disk hook asked for `head.weight` and
    # raised KeyError on the first forward of a `disk>` quantized load.
    from gptqmodel.utils.model import simple_dispatch_model

    torch.manual_seed(0)
    reference = Tiny(tie=True)
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    _save(reference, str(ckpt))
    offload_dir = str(tmp_path / "off")
    placement = Placement({"": "disk>cpu"})
    model = _meta_model(tie=True)
    WeightLoader(placement, offload_dir=offload_dir).load(model, str(ckpt))
    assert find_tied_parameters(model) == [["embed.weight", "head.weight"]]
    with open(os.path.join(offload_dir, "index.json")) as handle:
        stored = json.load(handle)
    assert "embed.weight" in stored and "head.weight" not in stored

    simple_dispatch_model(model, placement, offload_dir=offload_dir)
    ids = torch.randint(0, 32, (2, 5))
    torch.testing.assert_close(model(ids), reference(ids))
    assert model.head.weight.device.type == "meta"
    remove_hook_from_submodules(model)


def test_disk_placement_offloads_packed_buffers(tmp_path):
    """Packed weights are buffers, not parameters, and must follow ``disk>``."""

    from gptqmodel.nn_modules.qlinear.torch import TorchLinear
    from gptqmodel.utils.model import simple_dispatch_model

    torch.manual_seed(0)
    source = nn.Linear(64, 64, bias=False)
    groups = 2
    scales = torch.rand(64, groups) * 0.05 + 1e-3
    zeros = torch.randint(0, 1 << 4, (64, groups), dtype=torch.int32)
    packed = TorchLinear(
        bits=4,
        group_size=32,
        sym=False,
        desc_act=False,
        in_features=64,
        out_features=64,
        bias=False,
        register_buffers=True,
    )
    packed.pack_original(source, scales, zeros)

    class Wrapper(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.proj = module

        def forward(self, x):
            return self.proj(x)

    model = Wrapper(packed).eval()
    inputs = torch.randn(2, 64, dtype=torch.float16)
    with torch.inference_mode():
        expected = model(inputs)

    offload_dir = tmp_path / "offload"
    # The real load path always leaves a dense-tensor index behind; give the
    # hook the same starting state so the regression observes the packed
    # buffers, not a missing index.
    offload_dir.mkdir()
    (offload_dir / "index.json").write_text(
        json.dumps({"dense.probe": {"dtype": "float32", "shape": [1]}})
    )
    simple_dispatch_model(
        model, Placement({"": "disk>cpu"}), offload_dir=str(offload_dir)
    )

    # Every packed checkpoint tensor lives on disk and is re-materialized per
    # forward; a buffer left resident would keep the whole quantized payload in
    # RAM (and on an accelerator under ``disk>accel``).
    assert packed.qweight.is_meta and packed.qzeros.is_meta and packed.scales.is_meta
    stored = json.loads((offload_dir / "index.json").read_text())
    assert {"proj.qweight", "proj.qzeros", "proj.scales"} <= set(stored)
    with torch.inference_mode():
        assert torch.equal(model(inputs), expected)


def test_disk_placement_keeps_buffers_of_kernels_that_rewrite_them(tmp_path, monkeypatch):
    """A kernel whose ``post_init`` rewrites packed tensors must stay resident."""

    from gptqmodel.nn_modules.qlinear.torch import TorchLinear
    from gptqmodel.utils.model import simple_dispatch_model

    monkeypatch.setattr(TorchLinear, "SUPPORTS", TorchLinear.SUPPORTS - {KERNEL_FEATURE.CPU_OFFLOAD})

    torch.manual_seed(0)
    source = nn.Linear(64, 64, bias=False)
    scales = torch.rand(64, 2) * 0.05 + 1e-3
    zeros = torch.randint(0, 1 << 4, (64, 2), dtype=torch.int32)
    packed = TorchLinear(
        bits=4,
        group_size=32,
        sym=False,
        desc_act=False,
        in_features=64,
        out_features=64,
        bias=False,
        register_buffers=True,
    )
    packed.pack_original(source, scales, zeros)

    class Wrapper(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.proj = module

        def forward(self, x):
            return self.proj(x)

    model = Wrapper(packed).eval()
    inputs = torch.randn(2, 64, dtype=torch.float16)
    with torch.inference_mode():
        expected = model(inputs)

    offload_dir = tmp_path / "offload"
    simple_dispatch_model(
        model, Placement({"": "disk>cpu"}), offload_dir=str(offload_dir)
    )
    assert not packed.qweight.is_meta
    with torch.inference_mode():
        assert torch.equal(model(inputs), expected)


def test_offloaded_weights_loader_resolves_tied_aliases(tmp_path):
    tensor = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    index = {}
    offload_weight(tensor, "embed.weight", str(tmp_path), index=index)
    save_offload_index(index, str(tmp_path))
    store = OffloadedWeightsLoader(save_folder=str(tmp_path), tied_groups=[["embed.weight", "head.weight"]])
    assert "head.weight" in store
    torch.testing.assert_close(store["head.weight"], tensor)
    # An untied store keeps refusing unknown names.
    assert "head.weight" not in OffloadedWeightsLoader(save_folder=str(tmp_path))


@pytest.mark.skipif(CUDA_COUNT < 1, reason="needs CUDA")
def test_cpu_offload_chain():
    a, b = nn.Linear(4, 4), nn.Linear(4, 4)
    _, hook_a = cpu_offload_with_hook(a, execution_device="cuda:0")
    _, hook_b = cpu_offload_with_hook(b, execution_device="cuda:0", prev_module_hook=hook_a)
    y = b(a(torch.randn(2, 4)))
    assert y.device.type == "cuda"
    assert a.weight.device.type == "cpu" and b.weight.device.type == "cuda"
    hook_b.offload()
    assert b.weight.device.type == "cpu"


# ------------------------------------------------------------------ safety
import struct  # noqa: E402

from gptqmodel.weight_loader import (  # noqa: E402
    UnsafeCheckpointError,
    ensure_safe_checkpoint,
    validate_gguf,
    validate_safetensors,
)


def _raw_safetensors(path, header: dict, data: bytes, pad: bytes = b""):
    blob = json.dumps(header).encode() + pad
    with open(path, "wb") as handle:
        handle.write(struct.pack("<Q", len(blob)) + blob + data)


def test_safetensors_written_by_safetensors_is_accepted(tmp_path):
    save_file({"a": torch.ones(3), "b": torch.zeros(2, 2, dtype=torch.bfloat16)}, str(tmp_path / "ok.safetensors"))
    validate_safetensors(str(tmp_path / "ok.safetensors"))


@pytest.mark.parametrize(
    "header,data,pad,match",
    [
        ({"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}, b"\0" * 8, b"", "unused bytes after"),
        ({"a": {"dtype": "F32", "shape": [1], "data_offsets": [4, 8]}}, b"\0" * 8, b"", "unused bytes before"),
        (
            {"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}, "b": {"dtype": "F32", "shape": [1], "data_offsets": [4, 8]}},
            b"\0" * 8, b"", "overlaps",
        ),
        ({"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 4]}}, b"\0" * 4, b"", "needs"),
        ({"a": {"dtype": "OBJ", "shape": [1], "data_offsets": [0, 4]}}, b"\0" * 4, b"", "unknown dtype"),
        ({"a": "not a tensor"}, b"", b"", "not a tensor descriptor"),
        ({"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4], "x": 1}}, b"\0" * 4, b"", "not a tensor descriptor"),
        ({"__metadata__": {"k": 1}}, b"", b"", "__metadata__"),
        ({}, b"", b"\0\0", "single JSON object"),
    ],
)
def test_safetensors_rejects_unaccounted_bytes_and_non_tensors(tmp_path, header, data, pad, match):
    path = str(tmp_path / "bad.safetensors")
    _raw_safetensors(path, header, data, pad)
    with pytest.raises(UnsafeCheckpointError, match=match):
        validate_safetensors(path)


def test_safetensors_duplicate_keys_rejected(tmp_path):
    entry = '{"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}'
    blob = ('{"a": %s, "a": %s}' % (entry, entry)).encode()
    path = tmp_path / "dup.safetensors"
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + b"\0" * 4)
    with pytest.raises(UnsafeCheckpointError, match="duplicate"):
        validate_safetensors(str(path))


def test_pickle_checkpoints_are_refused(tmp_path):
    torch.save(Tiny().state_dict(), tmp_path / "pytorch_model.bin")
    with pytest.raises(UnsafeCheckpointError, match="pickle"):
        WeightLoader(Placement.single("cpu")).load(_meta_model(), str(tmp_path))
    with pytest.raises(UnsafeCheckpointError, match="pickle"):
        ensure_safe_checkpoint([str(tmp_path / "pytorch_model.bin")])


def test_weight_loader_refuses_padded_safetensors_before_touching_model(tmp_path):
    save_file({"embed.weight": torch.ones(32, 16)}, str(tmp_path / "model.safetensors"))
    with open(tmp_path / "model.safetensors", "ab") as handle:
        handle.write(b"hidden payload")
    model = _meta_model()
    with pytest.raises(UnsafeCheckpointError, match="unused bytes"):
        WeightLoader(Placement.single("cpu")).load(model, str(tmp_path))
    assert model.embed.weight.device.type == "meta"


def _write_gguf(path):
    gguf = pytest.importorskip("gguf")
    writer = gguf.GGUFWriter(str(path), "llama")
    writer.add_tensor("a", torch.arange(7, dtype=torch.float32).numpy())
    writer.add_tensor("b", torch.ones(5, dtype=torch.float32).numpy())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def test_gguf_valid_file_accepted(tmp_path):
    path = tmp_path / "m.gguf"
    _write_gguf(path)
    validate_gguf(str(path))


def test_gguf_rejects_trailing_bytes(tmp_path):
    path = tmp_path / "m.gguf"
    _write_gguf(path)
    with open(path, "ab") as handle:
        handle.write(b"\0" * 64)
    with pytest.raises(UnsafeCheckpointError, match="unused bytes after|trailing data"):
        validate_gguf(str(path))


def test_gguf_rejects_nonzero_padding(tmp_path):
    path = tmp_path / "m.gguf"
    _write_gguf(path)
    from gptqmodel.utils.internal_gguf import GGUFReader

    reader = GGUFReader(str(path))
    first = min(reader.tensors, key=lambda t: t.data_offset)
    pad_at = int(first.data_offset + first.n_bytes)  # 7 floats = 28 bytes -> padding to 32
    del reader
    with open(path, "r+b") as handle:
        handle.seek(pad_at)
        handle.write(b"X")
    with pytest.raises(UnsafeCheckpointError, match="non-zero|nonzero"):
        validate_gguf(str(path))


# ------------------------------------------------------------------- accel
def test_accel_index_resolves_to_backend_family():
    from gptqmodel.weight_loader import accelerator_type

    kind = accelerator_type()
    if kind is None:
        with pytest.raises(PlacementError):
            Target.parse("accel:0")
        return
    assert Target.parse("accel:0").execution == torch.device(kind, 0)
    assert Target.parse("cpu>accel:0").execution == torch.device(kind, 0)
    with pytest.raises(PlacementError, match="visible"):
        Target.parse("accel:999")
    with pytest.raises(PlacementError):
        Target.parse("cpu>accel")


def test_accel_auto_is_unbound_until_bind():
    placement = Placement({"": "accel"})
    assert not placement.is_bound
    assert Placement({"": "accel:auto"}) == placement
    with pytest.raises(PlacementError, match="bind"):
        placement.resolve("embed.weight")


@pytest.mark.skipif(CUDA_COUNT < 2, reason="needs 2 CUDA devices")
def test_accel_auto_balances_and_keeps_explicit_rules(tmp_path, monkeypatch):
    from gptqmodel.weight_loader import plan_auto, planner

    # Equal free memory: the balanced split is then an even, two-device split
    # regardless of what else shares the host's GPUs.
    monkeypatch.setattr(planner, "accelerator_free_memory", lambda device: 1 << 34)
    model = Tiny(layers=8)
    rules = plan_auto(model, "", devices=["cuda:0", "cuda:1"])
    owners = [rules[f"layers.{i}"].execution.index for i in range(8)]
    assert owners == sorted(owners) and set(owners) == {0, 1}

    explicit = Placement({"": "accel", "layers.[0:2]": "cpu"}).bind(model)
    assert explicit.resolve("layers.1.proj.weight").execution == torch.device("cpu")
    assert explicit.resolve("layers.7.proj.weight").execution.type == "cuda"
    # Tied head follows the embedding.
    assert explicit.resolve("head.weight") == explicit.resolve("embed.weight")


@pytest.mark.skipif(CUDA_COUNT < 2, reason="needs 2 CUDA devices")
def test_accel_auto_load_matches_reference(tmp_path):
    torch.manual_seed(0)
    reference = Tiny(layers=8)
    _save(reference, str(tmp_path))
    model = _meta_model(layers=8)
    loader = WeightLoader(Placement({"": "accel"}))
    loader.load(model, str(tmp_path))
    loader.dispatch(model)
    ids = torch.randint(0, 32, (2, 5))
    torch.testing.assert_close(model(ids).cpu(), reference(ids))


def test_accel_auto_refuses_when_nothing_fits(monkeypatch):
    from gptqmodel.weight_loader import planner

    monkeypatch.setattr(planner, "accelerator_free_memory", lambda device: 16)
    with pytest.raises(PlacementError, match="exceed"):
        planner.plan_auto(Tiny(), "", devices=["cpu"])


# ------------------------------------------------------ targeted partial mmaps
import gc  # noqa: E402
import sys as _sys  # noqa: E402

from gptqmodel.weight_loader import CheckpointIndex, mapped_bytes  # noqa: E402


linux_only = pytest.mark.skipif(not _sys.platform.startswith("linux"), reason="reads /proc/self/maps")


def _layer_shard(path, layers=8, rows=512):
    save_file(
        {f"layers.{i}.proj.weight": torch.randn(rows, 1024) for i in range(layers)},
        str(path),
        metadata={"format": "pt"},
    )
    return str(path)


@linux_only
def test_mapping_covers_only_requested_module_and_dies_with_it(tmp_path):
    shard = _layer_shard(tmp_path / "s.safetensors")  # 8 x 2 MiB
    layer = 2 * 2**20
    index = CheckpointIndex([shard])
    out = {ref.name: t for ref, t in index.load(["layers.3.proj.weight", "layers.5.proj.weight"])}
    assert mapped_bytes(shard) <= 2 * layer + 2 * 4096 * 2  # two windows, never the whole 16 MiB file
    del out["layers.3.proj.weight"]
    gc.collect()
    assert mapped_bytes(shard) <= layer + 2 * 4096
    del out
    gc.collect()
    assert mapped_bytes(shard) == 0


@linux_only
def test_copies_release_window_immediately(tmp_path):
    shard = _layer_shard(tmp_path / "s.safetensors")
    index = CheckpointIndex([shard])
    cast = [t for _, t in index.load(dtype=torch.bfloat16)]
    assert mapped_bytes(shard) == 0 and cast[0].dtype == torch.bfloat16


@linux_only
def test_zero_copy_values_match_and_are_private(tmp_path):
    shard = _layer_shard(tmp_path / "s.safetensors", layers=2)
    index = CheckpointIndex([shard])
    (ref, view), = index.load(["layers.1.proj.weight"])
    from safetensors.torch import load_file

    expected = load_file(shard)["layers.1.proj.weight"]
    assert torch.equal(view, expected)
    view.add_(1)  # copy-on-write: the file is untouched
    assert torch.equal(load_file(shard)["layers.1.proj.weight"], expected)


def test_oversized_copy_is_streamed_in_small_windows(tmp_path):
    shard = _layer_shard(tmp_path / "s.safetensors", layers=1, rows=2048)  # 8 MiB tensor
    index = CheckpointIndex([shard])
    (_, value), = index.load(dtype=torch.float16, window_bytes=1 << 20)
    from safetensors.torch import load_file

    torch.testing.assert_close(value, load_file(shard)["layers.0.proj.weight"].half())


def _shrink_archive_default(monkeypatch, max_materialized_bytes=64):
    """Make DataShoal's archive default smaller than the fixture tensor.

    Model-weight reads must not inherit that default, and the regression needs
    no >1 GiB fixture to observe it.
    """

    from dataclasses import replace

    from datashoal.safetensors import TensorLimits
    from datashoal.torch_ranges import CheckpointIndex as DataShoalIndex

    small = replace(TensorLimits(), max_materialized_bytes=max_materialized_bytes)
    monkeypatch.setattr(DataShoalIndex.__init__, "__kwdefaults__", {"limits": small})
    # `SafeTensorsHandle` keeps its own copy of the default, so shrink it too;
    # otherwise the handle would still read with the 1 GiB archive budget.
    from datashoal import _compat_safetensors

    monkeypatch.setattr(_compat_safetensors, "_DEFAULT_LIMITS", small)
    return small


def test_checkpoint_index_uses_the_model_weight_materialization_budget(tmp_path, monkeypatch):
    """A model weight above the 1 GiB archive default must still materialize.

    Apertus 1.5 stores a 266752 x 4096 bf16 embedding (2.04 GiB). The lazy
    shell could not read it, so `model.language_model.embed_tokens` stayed on
    `meta` and the post-quantization offload raised.
    """

    from gptqmodel.weight_loader import reader

    value = torch.arange(64, dtype=torch.float32).reshape(8, 8)
    save_file({"embed.weight": value}, str(tmp_path / "model.safetensors"))
    _shrink_archive_default(monkeypatch)

    index = reader.CheckpointIndex([str(tmp_path / "model.safetensors")])
    # `dtype` forces an owning copy, the path that enforced the old budget.
    [(ref, tensor)] = index.load(["embed.weight"], dtype=torch.float16, zero_copy=False)
    assert ref.wire.nbytes == value.numel() * value.element_size() == 256
    torch.testing.assert_close(tensor, value.half())

    assert index.limits.max_materialized_bytes == reader.MODEL_WEIGHT_MATERIALIZATION_BYTES
    assert ref.limits.max_materialized_bytes == index.limits.max_materialized_bytes


def test_explicit_materialization_limit_is_not_overridden(tmp_path):
    from dataclasses import replace

    from datashoal.safetensors import TensorLimits

    from gptqmodel.weight_loader import reader

    value = torch.arange(64, dtype=torch.float32).reshape(8, 8)
    save_file({"embed.weight": value}, str(tmp_path / "model.safetensors"))
    index = reader.CheckpointIndex(
        [str(tmp_path / "model.safetensors")],
        limits=replace(TensorLimits(), max_materialized_bytes=64),
    )
    assert index.limits.max_materialized_bytes == 64
    with pytest.raises(ValueError, match="max_materialized_bytes"):
        list(index.load(["embed.weight"], dtype=torch.float16, zero_copy=False))


def test_safe_open_uses_the_model_weight_materialization_budget(tmp_path, monkeypatch):
    from gptqmodel.weight_loader import safe_open

    value = torch.arange(64, dtype=torch.float32).reshape(8, 8)
    save_file({"embed.weight": value}, str(tmp_path / "model.safetensors"))
    _shrink_archive_default(monkeypatch)

    with safe_open(str(tmp_path / "model.safetensors")) as handle:
        tensor = handle.get_tensor("embed.weight")
    torch.testing.assert_close(tensor, value)


def test_misaligned_tensor_offsets_are_read_correctly(tmp_path):
    state = {"a.odd": torch.arange(3, dtype=torch.uint8), "b.weight": torch.randn(5, 3), "c.bias": torch.randn(7).double()}
    save_file(state, str(tmp_path / "m.safetensors"))
    index = CheckpointIndex([str(tmp_path / "m.safetensors")])
    got = {ref.name: t for ref, t in index.load(granularity="tensor")}
    for name, value in state.items():
        assert torch.equal(got[name], value)


@pytest.mark.parametrize("modules", [[], ()])
def test_empty_module_selection_loads_no_checkpoint_tensors(tmp_path, modules):
    checkpoint = tmp_path / "model.safetensors"
    save_file({"left.weight": torch.full((2, 2), 3.0), "right.weight": torch.full((2, 2), 7.0)}, checkpoint)
    target = nn.ModuleDict({
        "left": nn.Linear(2, 2, bias=False),
        "right": nn.Linear(2, 2, bias=False),
    })
    with torch.no_grad():
        for parameter in target.parameters():
            parameter.zero_()
    loader = WeightLoader(Placement.single("cpu"), strict=True)
    report = loader.load(target, checkpoint, modules=modules)

    assert report.loaded == report.missing == report.unexpected == report.offloaded == []
    assert all(torch.count_nonzero(parameter).item() == 0 for parameter in target.parameters())

    report = loader.load(target, checkpoint, modules=["left"])
    assert report.loaded == ["left.weight"]
    assert torch.equal(target["left"].weight, torch.full((2, 2), 3.0))
    assert torch.count_nonzero(target["right"].weight).item() == 0


@linux_only
def test_module_scoped_load_maps_only_that_layer(tmp_path):
    torch.manual_seed(0)
    reference = Tiny(dim=512, layers=4, tie=False)  # ~1 MiB per layer
    _save(reference, str(tmp_path))
    shard = str(tmp_path / "model.safetensors")
    model = _meta_model(dim=512, layers=4, tie=False)
    report = WeightLoader(Placement.single("cpu")).load(model, str(tmp_path), modules=["layers.2"])
    assert set(report.loaded) == {n for n in reference.state_dict() if n.startswith("layers.2.")}
    assert not report.missing  # missing is scoped too
    assert model.layers[1].proj.weight.device.type == "meta"
    torch.testing.assert_close(model.layers[2].proj.weight, reference.layers[2].proj.weight)
    layer_bytes = sum(t.numel() * t.element_size() for t in reference.layers[2].state_dict().values())
    assert 0 < mapped_bytes(shard) <= layer_bytes + 4 * 4096  # this layer only, never the whole shard
    model.layers[2].to_empty(device="cpu")  # layer replaced -> its mappings go away
    gc.collect()
    assert mapped_bytes(shard) == 0


@linux_only
@pytest.mark.skipif(CUDA_COUNT < 1, reason="needs CUDA")
def test_gpu_load_holds_no_mapping(tmp_path):
    reference = Tiny()
    _save(reference, str(tmp_path))
    model = _meta_model()
    WeightLoader(Placement.single("cuda:0")).load(model, str(tmp_path))
    assert mapped_bytes(str(tmp_path / "model.safetensors")) == 0


def test_offload_store_accepts_pathlike(tmp_path):
    index = offload_weight(torch.arange(4.0), "p", tmp_path, index={})
    assert torch.equal(load_offloaded_weight(tmp_path / "p.dat", index["p"]), torch.arange(4.0))


# ------------------------------------------------------- drop-in safe_open
from safetensors import safe_open as upstream_safe_open  # noqa: E402

from gptqmodel.weight_loader import safe_open as wl_safe_open  # noqa: E402


def test_safe_open_matches_upstream(tmp_path):
    tensors = {"big": torch.randn(1024, 512), "small": torch.arange(10), "h": torch.randn(3).half()}
    path = str(tmp_path / "m.safetensors")
    save_file(tensors, path, metadata={"format": "pt", "k": "v"})
    with wl_safe_open(path, framework="pt", device="cpu") as ours, upstream_safe_open(path, framework="pt") as theirs:
        assert sorted(ours.keys()) == sorted(theirs.keys())
        assert ours.metadata() == theirs.metadata()
        for name in theirs.keys():
            assert torch.equal(ours.get_tensor(name), theirs.get_tensor(name))
            assert ours.get_slice(name).get_shape() == theirs.get_slice(name).get_shape()
            assert ours.get_slice(name).get_dtype() == theirs.get_slice(name).get_dtype()
        assert torch.equal(ours.get_slice("big")[10:20], theirs.get_slice("big")[10:20])
        assert torch.equal(ours.get_slice("big")[:, 3:7], theirs.get_slice("big")[:, 3:7])
        assert torch.equal(ours.get_slice("big")[5], theirs.get_slice("big")[5])


@linux_only
def test_safe_open_maps_only_what_is_alive(tmp_path):
    path = _layer_shard(tmp_path / "s.safetensors")  # 8 x 2 MiB
    with wl_safe_open(path) as handle:
        one = handle.get_tensor("layers.6.proj.weight")
        rows = handle.get_slice("layers.2.proj.weight")[0:64]  # 64 rows = 256 KiB
    assert mapped_bytes(path) <= 2 * 2**20 + 256 * 1024 + 4 * 4096
    del one, rows
    gc.collect()
    assert mapped_bytes(path) == 0


@linux_only
def test_safe_open_small_tensors_are_copies(tmp_path):
    save_file({"tiny": torch.randn(16)}, str(tmp_path / "t.safetensors"))
    with wl_safe_open(str(tmp_path / "t.safetensors")) as handle:
        tiny = handle.get_tensor("tiny")
    assert mapped_bytes(str(tmp_path / "t.safetensors")) == 0 and tiny.numel() == 16


def test_safe_open_falls_back_to_copy_when_mmap_fails(tmp_path, monkeypatch):
    path = _layer_shard(tmp_path / "s.safetensors", layers=1)
    from datashoal import torch_ranges as reader

    real = reader.mmap.mmap
    calls = {"n": 0}

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError(12, "Cannot allocate memory")
        return real(*args, **kwargs)

    monkeypatch.setattr(reader.mmap, "mmap", flaky)
    with wl_safe_open(path) as handle:
        value = handle.get_tensor("layers.0.proj.weight")
    with upstream_safe_open(path, framework="pt") as theirs:
        assert torch.equal(value, theirs.get_tensor("layers.0.proj.weight"))


def test_safe_open_refuses_unsafe_file(tmp_path):
    save_file({"a": torch.ones(2)}, str(tmp_path / "a.safetensors"))
    with open(tmp_path / "a.safetensors", "ab") as handle:
        handle.write(b"junk")
    with pytest.raises(UnsafeCheckpointError):
        wl_safe_open(str(tmp_path / "a.safetensors"))


@pytest.mark.skipif(CUDA_COUNT < 1, reason="needs CUDA")
def test_safe_open_device(tmp_path):
    save_file({"a": torch.randn(4, 4)}, str(tmp_path / "a.safetensors"))
    with wl_safe_open(str(tmp_path / "a.safetensors"), device="cuda:0") as handle:
        assert handle.get_tensor("a").device == torch.device("cuda:0")
    with wl_safe_open(str(tmp_path / "a.safetensors"), device=0) as handle:
        assert handle.get_tensor("a").device == torch.device("cuda:0")


@pytest.mark.skipif(CUDA_COUNT < 1, reason="needs CUDA")
def test_rules_on_a_module_list_dispatch_to_its_children(tmp_path):
    """A ModuleList's forward never runs, so its hooks must live on the children."""

    from gptqmodel.utils.model import simple_dispatch_model

    torch.manual_seed(0)
    reference = Tiny()
    _save(reference, str(tmp_path))
    ids = torch.randint(0, 32, (2, 5))
    for placement in (
        Placement({"": "cuda:0", "layers": "cpu>cuda:0"}),
        Placement({"": "cpu", "layers": "cuda:0"}),
    ):
        model = _meta_model()
        WeightLoader(placement).load(model, str(tmp_path))
        WeightLoader(placement).dispatch(model)
        torch.testing.assert_close(model(ids).cpu(), reference(ids))

        # The quantized-load path: tensors loaded to their storage, then dispatched.
        dispatched = _meta_model()
        WeightLoader(placement).load(dispatched, str(tmp_path))
        simple_dispatch_model(dispatched, placement)
        # simple_dispatch_model has no root input hook: inputs go to the embedding device.
        torch.testing.assert_close(dispatched(ids.to(dispatched.embed.weight.device)).cpu(), reference(ids))


def test_accel_auto_without_a_visible_accelerator_binds_to_cpu(monkeypatch):
    """#6165: a CPU-only host (or a CUDA wheel with no visible device) loads on CPU."""

    from gptqmodel.weight_loader import device as wl_device
    from gptqmodel.weight_loader import planner

    monkeypatch.setattr(planner, "accelerator_count", lambda: 0)
    bound = Placement({"": "accel"}).bind(Tiny())
    assert bound.resolve("layers.0.proj.weight") == Target.parse("cpu")

    monkeypatch.setattr(wl_device.torch.accelerator, "current_accelerator", lambda: torch.device("cuda"))
    monkeypatch.setattr(wl_device.torch.accelerator, "device_count", lambda: 0)
    assert wl_device.accelerator_type() is None
    with pytest.raises(PlacementError, match="no accelerator"):
        Target.parse("accel:0")  # an explicit ordinal still fails loudly


@pytest.mark.parametrize(
    "dtype_name, wire",
    [
        ("float8_e4m3fnuz", "F8_E4M3FNUZ"),
        ("float8_e5m2fnuz", "F8_E5M2FNUZ"),
        ("float8_e4m3fn", "F8_E4M3"),  # control: the OCP spelling kept working
    ],
)
def test_safe_open_reads_float8_variants_bit_exactly(tmp_path, dtype_name, wire):
    """#6529: safetensors writes FNUZ float8 natively; the loader must not call it unsafe."""

    dtype = getattr(torch, dtype_name, None)
    if dtype is None:
        pytest.skip(f"torch has no {dtype_name}")
    torch.manual_seed(0)
    # Values spanning the format's range so a wrong reinterpretation changes bits.
    value = (torch.randn(16, 8) * 4).to(dtype)
    path = str(tmp_path / "model.safetensors")
    save_file({"w": value}, path)
    with open(path, "rb") as handle:
        header = json.loads(handle.read(int.from_bytes(handle.read(8), "little")))
    assert header["w"]["dtype"] == wire

    with wl_safe_open(path) as handle:
        loaded = handle.get_tensor("w")
    assert loaded.dtype == dtype
    assert torch.equal(loaded.view(torch.uint8), value.view(torch.uint8))


class _WeightNormHead(nn.Module):
    """A ModuleList container plus a torch ``weight_norm`` layer (TTS heads, #6510)."""

    def __init__(self, dim=8):
        super().__init__()
        from torch.nn.utils.parametrizations import weight_norm

        self.layers = nn.ModuleList(nn.Linear(dim, dim) for _ in range(2))
        self.head = weight_norm(nn.Linear(dim, dim))

    def forward(self, x):
        for layer in self.layers:
            x = torch.relu(layer(x))
        return self.head(x)


def test_weight_norm_parametrization_list_keeps_its_placement_rule(tmp_path):
    """#6510: ``ParametrizationList`` subclasses ``ModuleList`` yet owns ``original0/1`` itself.

    The quantized-load path expands container rules to their children; doing so
    for a parametrization list dropped the only rule covering its tensors.
    """

    from torch.nn.utils.parametrize import ParametrizationList

    from gptqmodel.utils.model import placement_entries, simple_dispatch_model

    torch.manual_seed(0)
    reference = _WeightNormHead()
    with torch.no_grad():
        # A non-unit magnitude so a missing / re-initialized g is visible in the output.
        reference.head.parametrizations.weight.original0.mul_(torch.linspace(0.5, 2.0, 8).unsqueeze(1))
    state = {k: v.contiguous() for k, v in reference.state_dict().items()}
    assert {"head.parametrizations.weight.original0", "head.parametrizations.weight.original1"} <= set(state)
    save_file(state, str(tmp_path / "model.safetensors"), metadata={"format": "pt"})

    torch.manual_seed(1)
    model = _WeightNormHead()
    container = model.head.parametrizations.weight
    assert isinstance(container, ParametrizationList) and isinstance(container, nn.ModuleList)

    # The layer-wise map the quantized loader builds: one rule per tensor owner.
    layerwise = {
        "layers": "cpu",
        "head.parametrizations.weight": "cpu",
        "head.bias": "cpu",
    }
    entries = placement_entries(model, Placement(layerwise))
    # A pure ModuleList still expands to its children (control) ...
    assert "layers" not in entries and {"layers.0", "layers.1"} <= set(entries)
    # ... but the tensor-owning parametrization list keeps its own rule.
    assert "head.parametrizations.weight" in entries

    placement = Placement(entries)
    for name, _ in model.named_parameters():
        placement.resolve(name)
    report = WeightLoader(placement).load(model, str(tmp_path))
    assert not report.unexpected
    simple_dispatch_model(model, placement)
    for key, value in reference.state_dict().items():
        torch.testing.assert_close(model.state_dict()[key], value, atol=0, rtol=0)
    x = torch.randn(3, 8)
    with torch.no_grad():
        torch.testing.assert_close(model(x), reference(x), atol=0, rtol=0)


def test_explicit_index_limits_public_loads_to_its_declared_weights(tmp_path):
    from gptqmodel.weight_loader import checkpoint_files, load_state_dict, read_checkpoint

    declared = torch.full((2, 2), 3.0)
    extra = torch.full((2, 2), 7.0)
    shared = tmp_path / "shared.safetensors"
    save_file({"left.weight": declared, "right.weight": extra}, shared)
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"left.weight": shared.name}}), encoding="utf-8")

    assert checkpoint_files(src=index) == [str(shared)]
    assert set(load_state_dict(src=shared)) == {"left.weight", "right.weight"}
    loader = WeightLoader(Placement.single("cpu"))
    indexed = read_checkpoint(src=index)
    assert set(loader.read(src=index)) == {"left.weight"}
    assert set(indexed) == {"left.weight"}
    assert torch.equal(indexed["left.weight"], declared)
    with pytest.raises(KeyError, match="right.weight"):
        read_checkpoint(index, ["right.weight"])
    assert set(read_checkpoint(shared)) == {"left.weight", "right.weight"}

    for load in (loader.load, load_into_existing):
        target = nn.ModuleDict({
            "left": nn.Linear(2, 2, bias=False),
            "right": nn.Linear(2, 2, bias=False),
        })
        with torch.no_grad():
            target["right"].weight.zero_()
        report = load(target, src=index)
        assert report.loaded == ["left.weight"]
        assert report.missing == ["right.weight"]
        assert torch.equal(target["left"].weight, declared)
        assert torch.count_nonzero(target["right"].weight).item() == 0


@pytest.mark.parametrize("single_name", ["model.safetensors", "pytorch_model.safetensors"])
def test_checkpoint_session_uses_weight_loader_layout_precedence(tmp_path, single_name):
    from gptqmodel.weight_loader import CheckpointSession, read_checkpoint

    save_file({"weight": torch.tensor([1.0])}, tmp_path / single_name)
    shard = tmp_path / "model-00001-of-00001.safetensors"
    save_file({"weight": torch.tensor([2.0])}, shard)
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(
        json.dumps({"weight_map": {"weight": shard.name}}),
        encoding="utf-8",
    )

    session = CheckpointSession(src=tmp_path)
    assert session.weight_map == {"weight": single_name}
    assert session.read(["weight"])["weight"].item() == 1.0
    assert read_checkpoint(str(tmp_path), ["weight"])["weight"].item() == 1.0

    direct = CheckpointSession(src=shard)
    assert direct.weight_map == {"weight": shard.name}
    assert direct.read(["weight"])["weight"].item() == 2.0

    explicit = CheckpointSession(src=index)
    assert explicit.read(["weight"])["weight"].item() == 2.0


def test_checkpoint_session_explicit_index_disambiguates_directory(tmp_path):
    from gptqmodel.weight_loader import CheckpointSession

    for name, value in (("left", 1.0), ("right", 2.0)):
        shard = tmp_path / f"{name}.safetensors"
        save_file({"weight": torch.tensor([value])}, shard)
        (tmp_path / f"{name}.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"weight": shard.name}}), encoding="utf-8",
        )

    with pytest.raises(ValueError, match="more than one"):
        CheckpointSession(src=tmp_path)
    session = CheckpointSession(src=tmp_path / "right.safetensors.index.json")
    assert session.read(["weight"])["weight"].item() == 2.0


@pytest.mark.parametrize("duplicate", [False, True])
def test_checkpoint_session_header_index_rejects_ambiguous_inventory(tmp_path, duplicate):
    from gptqmodel.weight_loader import CheckpointSession

    a = tmp_path / "a.safetensors"
    b = tmp_path / "b.safetensors"
    save_file({"weight": torch.tensor([1.0])}, a)
    name = "weight" if duplicate else "extra"
    save_file({name: torch.tensor([2.0])}, b)
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"weight": a.name, "other": b.name}}), encoding="utf-8")

    error = "appears in both" if duplicate else "declare different tensor names"
    with pytest.raises(ValueError, match=error):
        CheckpointSession(src=index, index_from_shard_headers=True)


@pytest.mark.parametrize("placed", [False, True], ids=["in-place", "placement"])
@pytest.mark.parametrize("reverse", [False, True], ids=["released-first", "canonical-first"])
def test_rejects_two_checkpoint_sources_for_one_runtime_owner(tmp_path, placed, reverse):
    source_names = ("released.weight", "canonical.weight")
    values = {source_names[0]: 3.0, source_names[1]: 7.0}
    order = source_names[::-1] if reverse else source_names
    weight_map = {}
    for index, name in enumerate(order):
        shard = f"model-{index + 1:05d}-of-00002.safetensors"
        save_file({name: torch.full((2, 2), values[name])}, str(tmp_path / shard))
        weight_map[name] = shard
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    model = torch.nn.Linear(2, 2, bias=False)
    before = model.weight.detach().clone()

    def convert(_name):
        return "weight"

    with pytest.raises(ValueError, match="multiple checkpoint tensors.*weight"):
        if placed:
            WeightLoader(Placement.single("cpu"), strict=True, key_converter=convert).load(model, tmp_path)
        else:
            load_into_existing(model, tmp_path, strict=True, key_converter=convert)
    assert torch.equal(model.weight, before)


@pytest.mark.parametrize("invalid_shape", [False, True], ids=["missing-owner", "invalid-shape"])
def test_inplace_validation_errors_preserve_existing_tensors(tmp_path, invalid_shape):
    model = torch.nn.Linear(2, 2)
    with torch.no_grad():
        model.bias.fill_(1)
    before = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    state = {"bias": torch.full((2,), 7.0)}
    if invalid_shape:
        state["weight"] = torch.zeros(1, 2)
    checkpoint = tmp_path / "model.safetensors"
    save_file(state, str(checkpoint))

    with pytest.raises((RuntimeError, ValueError), match="missing|shape"):
        load_into_existing(model, checkpoint, strict=True)
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, before[name]), name


@pytest.mark.parametrize("in_place", [False, True], ids=["placement", "in-place"])
def test_integral_dtype_mismatch_is_rejected(tmp_path, in_place):
    """A packed integer tensor must not be silently stored under another dtype.

    The slot declares int32; an int16 checkpoint tensor has no lossless cast
    (the words are bit fields), so the load must fail instead of replacing the
    buffer and decoding a different layout.
    """

    model = nn.Module()
    model.register_buffer("qweight", torch.zeros(2, 2, dtype=torch.int32))
    checkpoint = tmp_path / "model.safetensors"
    save_file({"qweight": torch.zeros(2, 2, dtype=torch.int16)}, str(checkpoint))

    with pytest.raises(ValueError, match=r"qweight.*torch\.int16.*torch\.int32"):
        if in_place:
            load_into_existing(model, str(checkpoint))
        else:
            WeightLoader(Placement.single("cpu")).load(model, str(tmp_path))

    assert model.qweight.dtype is torch.int32


def test_partial_reload_snapshot_does_not_invent_tied_head(tmp_path):
    from gptqmodel.utils.tied_weights import tied_weights_keys

    model = _DeclaredTiedModel(tie=False)
    model.config.tie_word_embeddings = True
    save_file(
        {"lm_head.weight": torch.ones_like(model.lm_head.weight)},
        str(tmp_path / "model.safetensors"),
    )
    WeightLoader(Placement({"": "cpu"}), strict=True).load(model, tmp_path, modules=["lm_head"])
    assert model.lm_head.weight is not model.embed.weight
    assert tied_weights_keys(model) == {}
