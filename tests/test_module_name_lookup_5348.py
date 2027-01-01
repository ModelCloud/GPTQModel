# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for #5348: name lookups must not scan the model per linear.

Disk offload and shell materialization each recovered a module's dotted name by
walking ``named_modules()`` from the root.  That ran three times per quantized
linear, so per-layer cost grew with model depth and expert count.  Callers that
already hold the name must pass it through; the full scan stays only as a
fallback for stale or missing names.
"""

import sys
from types import SimpleNamespace

import torch
from tokenizers import Tokenizer, models
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

import gptqmodel.models.base as base_mod
import gptqmodel.utils.model as model_utils
import gptqmodel.utils.offload as offload_mod
from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, OffloadConfig, QuantizeConfig
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.quantization.config import AutoDtypeCast
from gptqmodel.utils.load_policy import PlacementConfig
from gptqmodel.weight_loader.filebacked import is_file_backed


class _NestedModel(torch.nn.Module):
    def __init__(self, layers: int = 3) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList(
            [torch.nn.Linear(4, 4, bias=False) for _ in range(layers)]
        )


def _record_offload(monkeypatch):
    recorded = {}

    def fake_offload_disk(*, module, name, **kwargs):
        recorded["module"] = module
        recorded["name"] = name

    monkeypatch.setattr(offload_mod, "_offload_disk", fake_offload_disk)
    return recorded


def test_offload_to_disk_uses_known_module_name(monkeypatch, tmp_path):
    model = _NestedModel()
    recorded = _record_offload(monkeypatch)

    def unexpected_scan(*args, **kwargs):
        raise AssertionError("offload scanned named_modules() despite a known name")

    monkeypatch.setattr(model_utils, "_scan_module_name", unexpected_scan)

    offload_mod.offload_to_disk(
        model=model,
        module=model.layers[1],
        module_name="layers.1",
        disk_path=str(tmp_path),
    )

    assert recorded == {"module": model.layers[1], "name": "layers.1"}


def test_offload_to_disk_uses_named_module_full_name(monkeypatch, tmp_path):
    model = _NestedModel()
    named = NamedModule(
        model.layers[2],
        name="2",
        full_name="layers.2",
        layer_index=2,
    )
    recorded = _record_offload(monkeypatch)

    def unexpected_scan(*args, **kwargs):
        raise AssertionError("offload scanned named_modules() despite NamedModule.full_name")

    monkeypatch.setattr(model_utils, "_scan_module_name", unexpected_scan)

    offload_mod.offload_to_disk(
        model=model,
        module=named,
        disk_path=str(tmp_path),
    )

    assert recorded == {"module": model.layers[2], "name": "layers.2"}


def test_offload_to_disk_falls_back_for_stale_name(monkeypatch, tmp_path):
    model = _NestedModel()
    recorded = _record_offload(monkeypatch)
    scans = []

    def counted_scan(root, module, *, allow_root):
        scans.append(module)
        return "layers.1"

    monkeypatch.setattr(model_utils, "_scan_module_name", counted_scan)

    offload_mod.offload_to_disk(
        model=model,
        module=model.layers[1],
        module_name="layers.2",
        disk_path=str(tmp_path),
    )

    assert scans == [model.layers[1]]
    assert recorded["name"] == "layers.1"


def test_resolve_qualified_name_uses_known_path(monkeypatch):
    model = _NestedModel()

    def unexpected_scan(*args, **kwargs):
        raise AssertionError("resolved a valid path with a full named_modules() scan")

    monkeypatch.setattr(model_utils, "_scan_module_name", unexpected_scan)

    assert (
        model_utils.get_module_name(model, model.layers[1], "layers.1", allow_root=False)
        == "layers.1"
    )


def test_resolve_qualified_name_falls_back_for_stale_path(monkeypatch):
    model = _NestedModel()
    scans = []
    original = model_utils._scan_module_name

    def counted_scan(root, obj, *, allow_root):
        scans.append(obj)
        return original(root, obj, allow_root=allow_root)

    monkeypatch.setattr(model_utils, "_scan_module_name", counted_scan)

    assert (
        model_utils.get_module_name(model, model.layers[1], "layers.2", allow_root=False)
        == "layers.1"
    )
    assert scans == [model.layers[1]]


def test_replace_live_submodule_uses_known_path(monkeypatch):
    model = _NestedModel()
    replacement = torch.nn.Linear(4, 4, bias=False)

    def unexpected_scan(*args, **kwargs):
        raise AssertionError("replacement scanned named_modules() despite a known path")

    monkeypatch.setattr(model_utils, "_scan_module_name", unexpected_scan)

    base_mod.BaseQModel._replace_live_submodule(
        SimpleNamespace(model=model),
        model.layers[1],
        replacement,
        module_path="layers.1",
    )

    assert model.layers[1] is replacement


def _build_tiny_llama_source(source) -> None:
    config = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=32,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    config._attn_implementation = "eager"
    model = LlamaForCausalLM(config).eval()
    model.save_pretrained(source)

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            models.WordLevel({"[PAD]": 0, "[UNK]": 1, "a": 2}, unk_token="[UNK]")
        ),
        pad_token="[PAD]",
        unk_token="[UNK]",
    )
    tokenizer.save_pretrained(source)


def test_quantize_does_not_scan_named_modules_per_linear(monkeypatch, tmp_path):
    """A tiny disk-offloaded quantization must not pay one full-tree scan per linear."""

    scans = {"offload": 0, "qualified": 0}
    original_scan = model_utils._scan_module_name
    buckets = {
        "gptqmodel.utils.offload": "offload",
        "gptqmodel.utils.structure": "qualified",
        "gptqmodel.models.base": "qualified",
    }

    def counted_scan(*args, **kwargs):
        # Frame 1 is get_module_name; frame 2 is the module that asked for the name.
        bucket = buckets.get(sys._getframe(2).f_globals.get("__name__"))
        if bucket is not None:
            scans[bucket] += 1
        return original_scan(*args, **kwargs)

    monkeypatch.setattr(model_utils, "_scan_module_name", counted_scan)

    source = tmp_path / "source"
    _build_tiny_llama_source(source)
    qcfg = QuantizeConfig(
        bits=4,
        group_size=32,
        desc_act=False,
        placement=PlacementConfig(device="cpu"),
        offload=OffloadConfig(enabled=True, path=str(tmp_path / 'offload')),
        auto_dtype_cast=AutoDtypeCast.OFF,
    )
    qmodel = GPTQModel.load(str(source), quantization=qcfg, dtypes=DtypeConfig(compute=torch.float16))
    qmodel.quantize(
        CalibrationConfig(
            dataset=[
                {
                    "input_ids": [1, 3, 5, 7, 9, 11, 13, 15],
                    "attention_mask": [1] * 8,
                }
            ],
            batch_size=1,
            min_length=1,
        ),
        backend=BACKEND.GPTQ_TORCH,
    )

    assert scans["offload"] == 0, (
        "disk offload recovered names with full-tree scans: "
        f"{scans['offload']} calls"
    )
    # Endpoint modules may still fall back once; the count must not scale with
    # the number of quantized linears (14 in this model).
    assert scans["qualified"] <= 2, (
        "shell materialization recovered names with full-tree scans: "
        f"{scans['qualified']} calls"
    )


# The dotted-path helpers in utils/model.py replaced per-file copies. The oracles
# below are the removed bodies from origin/main 126e83fb3, kept to pin that the
# shared helpers return the same objects and raise the same errors.


def _old_get_submodule(root, path):  # utils.offload.get_submodule == utils.model.recurse_getattr
    m = root
    for part in path.split("."):
        m = getattr(m, part)
    return m


def _old_recurse_setattr(module, name, value):  # utils.model.recurse_setattr
    if "." not in name:
        setattr(module, name, value)
    else:
        name, rest = name.split(".", 1)
        _old_recurse_setattr(getattr(module, name), rest, value)


def _old_set_submodule(root, path, new_mod):  # utils.offload.set_submodule
    parts = path.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


def _old_parent_and_leaf(root, dotted):  # utils.structure._get_parent_and_leaf_by_path
    if "." in dotted:
        parent_path, leaf = dotted.rsplit(".", 1)
        return root.get_submodule(parent_path), leaf
    return root, dotted


def _old_scan(root, obj, reject_root, error=ValueError):
    # utils.model.get_module_name, utils.offload.get_module_fullname (error=Exception)
    # and utils.structure._get_qualified_name (reject_root=True).
    for name, mod in root.named_modules():
        if mod is obj:
            if not name and reject_root:
                raise ValueError("root")
            return name
    raise error("missing")


def _old_resolve_offload(model, module, module_name):  # utils.offload._resolve_offload_module_name
    target = module.module if isinstance(module, NamedModule) else module
    candidate = module_name
    if candidate is None and isinstance(module, NamedModule):
        candidate = module.full_name
    if candidate:
        try:
            resolved = _old_get_submodule(model, candidate)
        except (AttributeError, IndexError, KeyError):
            resolved = None
        if isinstance(resolved, NamedModule):
            resolved = resolved.module
        if resolved is target:
            return candidate
    return _old_scan(model, target, reject_root=False, error=Exception)


def _old_resolve_qualified(root, obj, module_path):  # utils.structure._resolve_qualified_name
    if module_path is not None:
        if not module_path:
            if obj is root:
                return ""
        else:
            try:
                resolved = root.get_submodule(module_path)
            except (AttributeError, IndexError, KeyError):
                resolved = None
            if resolved is obj:
                return module_path
    return _old_scan(root, obj, reject_root=True)


class _Block(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn = torch.nn.Module()
        self.attn.q_proj = torch.nn.Linear(4, 4)
        self.attn.k_proj = torch.nn.Linear(4, 4)
        self.experts = torch.nn.ModuleList([torch.nn.Linear(64, 64) for _ in range(2)])  # >4 KiB: really offloaded
        self.norm = torch.nn.LayerNorm(4)


def _path_fixture(tmp_path):
    """ModuleList indices, a meta layer, a disk-offloaded leaf, a tied weight, a shared alias and an installed NamedModule."""
    root = torch.nn.Module()
    root.embed = torch.nn.Embedding(8, 4)
    root.layers = torch.nn.ModuleList([_Block(), _Block()])
    with torch.device("meta"):
        root.layers.append(_Block())
    root.lm_head = torch.nn.Linear(4, 8, bias=False)
    root.lm_head.weight = root.embed.weight
    root.shared = root.layers[0].attn
    k_proj = root.layers[1].attn.k_proj
    root.layers[1].attn.k_proj = NamedModule(k_proj, name="attn.k_proj", full_name="layers.1.attn.k_proj", layer_index=1)
    offload_mod.offload_to_disk(model=root, module=root.layers[0].experts[1], disk_path=str(tmp_path))
    assert is_file_backed(root.layers[0].experts[1]) and root.layers[2].norm.weight.is_meta
    return root


def _outcome(fn, *args, **kwargs):
    try:
        result = fn(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001 - the error type is the observable result
        return ("raise", type(exc))
    items = result if isinstance(result, tuple) else (result,)
    return ("ok", tuple(item if isinstance(item, str) else id(item) for item in items))


def _probe_paths(root):
    paths = {name for name, _ in root.named_modules(remove_duplicate=False)}
    paths |= {name for name, _ in root.named_parameters(remove_duplicate=False)}
    paths |= {"missing", "layers.7", "layers.0.missing.q_proj", "layers..attn", "layers.0."}
    return sorted(paths)


def test_dotted_path_helpers_match_replaced_helpers(tmp_path, monkeypatch):
    monkeypatch.setattr(model_utils, "log", SimpleNamespace(warning=lambda *args, **kwargs: None))
    root = _path_fixture(tmp_path / "a")
    paths = _probe_paths(root)

    for path in paths:
        assert _outcome(model_utils.get_module, root, path, strict=True) == _outcome(_old_get_submodule, root, path), path
        assert _outcome(model_utils.get_module_parent, root, path) == _outcome(_old_parent_and_leaf, root, path), path
        for old_set in (_old_recurse_setattr, _old_set_submodule):
            old_root, new_root = _path_fixture(tmp_path / "old" / path), _path_fixture(tmp_path / "new" / path)
            old_value, new_value = torch.nn.Identity(), torch.nn.Identity()
            old = _outcome(old_set, old_root, path, old_value)
            new = _outcome(model_utils.set_module, new_root, path, new_value)
            assert (old[0], old[1] if old[0] == "raise" else None) == (new[0], new[1] if new[0] == "raise" else None), path
            assert [n for n, m in old_root.named_modules(remove_duplicate=False) if m is old_value] == [
                n for n, m in new_root.named_modules(remove_duplicate=False) if m is new_value
            ], path

    modules = list({id(m): m for _, m in root.named_modules(remove_duplicate=False)}.values())
    modules += [
        torch.nn.Linear(4, 4),
        NamedModule(root.layers[0].attn.q_proj, name="attn.q_proj", full_name="layers.0.attn.q_proj", layer_index=0),
        NamedModule(root.layers[0].attn.q_proj, name="attn.q_proj", full_name="layers.1.attn.q_proj", layer_index=0),
    ]
    for module in modules:
        for hint in [None, *paths]:
            old_offload = _outcome(_old_resolve_offload, root, module, hint)
            if old_offload == ("raise", Exception):
                old_offload = ("raise", ValueError)  # the offload miss now raises ValueError, a subclass
            assert _outcome(model_utils.get_module_name, root, module, hint, unwrap_named=True) == old_offload
            assert _outcome(model_utils.get_module_name, root, module, hint, allow_root=False) == _outcome(
                _old_resolve_qualified, root, module, hint
            )
        assert _outcome(model_utils.get_module_name, root, module) == _outcome(_old_scan, root, module, False)


def test_dotted_path_helpers_differ_only_on_malformed_paths(tmp_path, monkeypatch):
    """Pin the only old/new differences: inputs no in-tree caller produces."""

    monkeypatch.setattr(model_utils, "log", SimpleNamespace(warning=lambda *args, **kwargs: None))
    root = _path_fixture(tmp_path)
    root.holder = SimpleNamespace(proj=root.lm_head)  # a module reachable only through a non-Module attribute
    value = torch.nn.Identity()

    # A leading dot: the old getattr walk tried attribute "", the shared parent lookup uses get_submodule("").
    assert _outcome(_old_set_submodule, root, ".extra", value) == ("raise", AttributeError)
    model_utils.set_module(root, ".extra", value)
    assert root.extra is value
    # A prefix through a non-Module: get_submodule refuses it instead of writing onto the plain object.
    assert _outcome(_old_set_submodule, root, "lm_head.weight.data", value) == ("raise", TypeError)
    assert _outcome(model_utils.set_module, root, "lm_head.weight.data", value) == ("raise", AttributeError)
    assert _outcome(model_utils.set_module, root, "holder.proj", value) == ("raise", AttributeError)
    _old_set_submodule(root, "holder.proj", value)
    assert root.holder.proj is value
    # Offload names: such a hint now falls back to the canonical named_modules() path.
    root.holder.proj = root.lm_head
    assert _old_resolve_offload(root, root.lm_head, "holder.proj") == "holder.proj"
    assert model_utils.get_module_name(root, root.lm_head, "holder.proj", unwrap_named=True) == "lm_head"
