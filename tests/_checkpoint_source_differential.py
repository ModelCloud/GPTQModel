# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""TEMPORARY pytest plugin: run every CheckpointSource operation side by side with
the frozen LazyTurtle (tests/_lazy_turtle_reference.py) and record any difference.

Use: pytest -p tests._checkpoint_source_differential <tests>
Report: written to $GPTQMODEL_DIFF_REPORT (JSON) at session end.

Deleted together with the reference once CheckpointSource is proven identical.
"""

from __future__ import annotations

import collections
import copy
import functools
import json
import os
import traceback

import torch

from gptqmodel.weight_loader import plan as plan_module
from gptqmodel.weight_loader import translate as translate_module
from gptqmodel.weight_loader.source import CheckpointSource
from gptqmodel.weight_loader.translate import CheckpointTranslator
from tests import _lazy_turtle_reference as reference_module
from tests._lazy_turtle_reference import LazyTurtle as ReferenceTurtle


# Tests monkeypatch the new modules' globals (the HF conversion-map import, the
# tensor transform). Route the reference through the same, looked up per call,
# so both sides always see the same patched collaborators.
reference_module.import_module = lambda name: translate_module.import_module(name)
ReferenceTurtle._transform_checkpoint_tensor = staticmethod(
    lambda *args, **kwargs: plan_module.transform_checkpoint_tensor(*args, **kwargs)
)


COUNTS = collections.Counter()
MISMATCHES: list[dict] = []
_CURRENT_TEST = {"id": None}
_DEPTH = {"n": 0}


def _norm_message(exc: BaseException) -> tuple[str, str]:
    return type(exc).__name__, str(exc).replace("LazyTurtle", "CheckpointSource")


def _record(kind: str, ok: bool, detail=None):
    COUNTS[(kind, "same" if ok else "DIFF")] += 1
    if not ok:
        MISMATCHES.append({"test": _CURRENT_TEST["id"], "kind": kind, "detail": str(detail)[:2000]})


def _tensor_signature(tensor):
    if tensor is None:
        return None
    if not isinstance(tensor, torch.Tensor):
        return ("obj", repr(tensor)[:200])
    if tensor.device.type == "meta":
        return ("meta", str(tensor.dtype), tuple(tensor.shape))
    return (str(tensor.device), str(tensor.dtype), tuple(tensor.shape))


def _same_tensor(a, b) -> bool:
    if _tensor_signature(a) != _tensor_signature(b):
        return False
    if not isinstance(a, torch.Tensor) or a.device.type == "meta":
        return True
    a, b = a.detach().cpu(), b.detach().cpu()
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    if a.numel() == 0:
        return True
    return torch.equal(a.contiguous().reshape(-1).view(torch.uint8), b.contiguous().reshape(-1).view(torch.uint8))


def _module_state(module: torch.nn.Module):
    params = list(module.named_parameters(remove_duplicate=False))
    buffers = list(module.named_buffers(remove_duplicate=False))
    groups = collections.defaultdict(list)
    for name, tensor in params:
        groups[id(tensor)].append(name)
    ties = sorted(tuple(sorted(names)) for names in groups.values() if len(names) > 1)
    return dict(params), dict(buffers), ties


def _compare_modules(kind, new_module, ref_module):
    np, nb, nties = _module_state(new_module)
    rp, rb, rties = _module_state(ref_module)
    problems = []
    if set(np) != set(rp):
        problems.append(("param names", sorted(set(np) ^ set(rp))[:10]))
    if set(nb) != set(rb):
        problems.append(("buffer names", sorted(set(nb) ^ set(rb))[:10]))
    for name in set(np) & set(rp):
        if not _same_tensor(np[name], rp[name]):
            problems.append(("param", name, _tensor_signature(np[name]), _tensor_signature(rp[name])))
    for name in set(nb) & set(rb):
        if not _same_tensor(nb[name], rb[name]):
            problems.append(("buffer", name, _tensor_signature(nb[name]), _tensor_signature(rb[name])))
    if nties != rties:
        problems.append(("ties", nties[:5], rties[:5]))
    _record(kind, not problems, problems[:10])


def _path_of(root, sub):
    for name, module in root.named_modules(remove_duplicate=False):
        if module is sub:
            return name
    return None


def _ref_of(obj):
    return getattr(obj, "_diff_ref", None)


# ----------------------------------------------------------------------- init
_orig_init = CheckpointSource.__init__


@functools.wraps(_orig_init)
def _init(self, *, session, config, model_init_kwargs=None, module_tree=None, hf_conversion_map_reversed=None,
          target_model=None, checkpoint_aliases=(), zero_pad_row_suffixes=()):
    _orig_init(self, session=session, config=config, model_init_kwargs=model_init_kwargs, module_tree=module_tree,
               hf_conversion_map_reversed=hf_conversion_map_reversed, target_model=target_model,
               checkpoint_aliases=checkpoint_aliases, zero_pad_row_suffixes=zero_pad_row_suffixes)
    self._diff_ref = None
    self.translator._diff_ref = None
    try:
        ref = ReferenceTurtle(
            model_local_path=session.root, config=config, model_init_kwargs=model_init_kwargs,
            module_tree=module_tree, hf_conversion_map_reversed=hf_conversion_map_reversed,
            target_model=target_model, checkpoint_aliases=checkpoint_aliases,
            zero_pad_row_suffixes=zero_pad_row_suffixes,
        )
    except Exception as exc:  # the new source was built; the reference must be too
        _record("init", False, f"reference failed: {_norm_message(exc)}")
        return
    self._diff_ref = ref
    self.translator._diff_ref = ref
    _record("init.weight_map", dict(ref._weight_map) == dict(session.weight_map))
    _record("init.tied_weights_keys",
            getattr(ref, "tied_weights_keys", None) == getattr(self, "tied_weights_keys", None),
            (getattr(ref, "tied_weights_keys", None), getattr(self, "tied_weights_keys", None)))
    _record("init.renamings", repr(ref._runtime_to_checkpoint_renamings) == repr(self.translator._runtime_to_checkpoint_renamings))
    _record("init.converters", repr(ref._runtime_to_checkpoint_converters) == repr(self.translator._runtime_to_checkpoint_converters))


CheckpointSource.__init__ = _init


# --------------------------------------------------------- value comparisons
def _wrap_value(cls, name, owner_attr=None, kind=None):
    original = getattr(cls, name)

    @functools.wraps(original)
    def wrapper(self, *args, **kwargs):
        ref = _ref_of(self)
        if ref is None or _DEPTH["n"]:
            return original(self, *args, **kwargs)
        _DEPTH["n"] += 1
        try:
            try:
                new = ("ok", original(self, *args, **kwargs))
            except Exception as exc:
                new = ("raise", exc)
            try:
                ref_value = ("ok", getattr(ref, name)(*args, **kwargs))
            except Exception as exc:
                ref_value = ("raise", exc)
        finally:
            _DEPTH["n"] -= 1
        label = kind or name
        if new[0] == "raise" or ref_value[0] == "raise":
            ok = new[0] == ref_value[0] == "raise" and _norm_message(new[1]) == _norm_message(ref_value[1])
            _record(label + ".raise", ok, (new[0], _norm_message(new[1]) if new[0] == "raise" else None,
                                          ref_value[0], _norm_message(ref_value[1]) if ref_value[0] == "raise" else None))
        else:
            a, b = new[1], ref_value[1]
            if isinstance(a, dict):
                ok = set(a) == set(b) and all(_same_tensor(a[k], b[k]) for k in a)
            else:
                ok = repr(a) == repr(b)
            _record(label, ok, (repr(a)[:300], repr(b)[:300]))
        if new[0] == "raise":
            raise new[1]
        return new[1]

    setattr(cls, name, wrapper)


for _name in ("_resolve_checkpoint_tensor_source", "_resolve_concat_checkpoint_tensor_sources",
              "_resolve_checkpoint_tensor_name", "_resolve_checkpoint_module_path",
              "_all_runtime_to_checkpoint_candidates"):
    _wrap_value(CheckpointTranslator, _name)
for _name in ("checkpoint_source_aliases", "has_checkpoint_tensor", "is_no_placement_tensor"):
    _wrap_value(CheckpointSource, _name)


# ------------------------------------------------------- mutating operations
def _wrap_materialize(name, module_args):
    original = getattr(CheckpointSource, name)

    @functools.wraps(original)
    def wrapper(self, *args, **kwargs):
        ref = _ref_of(self)
        if ref is None or args:
            return original(self, *args, **kwargs)
        root_key, sub_key = module_args
        root = kwargs.get(root_key)
        sub = kwargs.get(sub_key) if sub_key else None
        try:
            ref_root = copy.deepcopy(root)
            sub_path = _path_of(root, sub) if sub is not None else ""
            ref_sub = ref_root.get_submodule(sub_path) if sub is not None and sub_path is not None else None
        except Exception:
            COUNTS[(name, "skipped:copy")] += 1
            return original(self, *args, **kwargs)
        if sub is not None and ref_sub is None:
            COUNTS[(name, "skipped:path")] += 1
            return original(self, *args, **kwargs)
        ref_kwargs = dict(kwargs)
        ref_kwargs[root_key] = ref_root
        if sub_key:
            ref_kwargs[sub_key] = ref_sub
        try:
            result = ("ok", original(self, *args, **kwargs))
        except Exception as exc:
            result = ("raise", exc)
        try:
            ref_result = ("ok", getattr(ref, name)(**ref_kwargs))
        except Exception as exc:
            ref_result = ("raise", exc)
        if result[0] == "raise" or ref_result[0] == "raise":
            ok = result[0] == ref_result[0] == "raise" and _norm_message(result[1]) == _norm_message(ref_result[1])
            _record(name + ".raise", ok, (result[0], _norm_message(result[1]) if result[0] == "raise" else None,
                                          ref_result[0],
                                          _norm_message(ref_result[1]) if ref_result[0] == "raise" else None,
                                          traceback.format_exception(ref_result[1])[-3:] if ref_result[0] == "raise" else None))
        else:
            _compare_modules(name + ".module", sub if sub is not None else root, ref_sub if sub is not None else ref_root)
            if name == "sync_all_meta" or not isinstance(result[1], torch.nn.Module):
                _record(name + ".return", repr(result[1]) == repr(ref_result[1]), (result[1], ref_result[1]))
        if result[0] == "raise":
            raise result[1]
        return result[1]

    setattr(CheckpointSource, name, wrapper)


_wrap_materialize("materialize_submodule", ("target_model", "target_submodule"))
_wrap_materialize("materialize_direct_meta_tensors", ("target_model", "target_submodule"))
_wrap_materialize("sync_all_meta", ("shell_model", None))


_orig_raw = CheckpointSource.checkpoint_tensors_for_submodule


@functools.wraps(_orig_raw)
def _raw(self, *args, **kwargs):
    ref = _ref_of(self)
    try:
        new = ("ok", _orig_raw(self, *args, **kwargs))
    except Exception as exc:
        new = ("raise", exc)
    if ref is not None:
        try:
            old = ("ok", ref.checkpoint_tensors_for_submodule(*args, **kwargs))
        except Exception as exc:
            old = ("raise", exc)
        if new[0] == "ok" and old[0] == "ok":
            a, b = new[1], old[1]
            ok = isinstance(a, dict) == isinstance(b, dict) and (
                not isinstance(a, dict) or (set(a) == set(b) and all(_same_tensor(a[k], b[k]) for k in a)))
            _record("checkpoint_tensors_for_submodule", ok, (sorted(a)[:8] if isinstance(a, dict) else a,
                                                             sorted(b)[:8] if isinstance(b, dict) else b))
        else:
            _record("checkpoint_tensors_for_submodule.raise",
                    new[0] == old[0] and (new[0] == "ok" or _norm_message(new[1]) == _norm_message(old[1])),
                    (new, old))
    if new[0] == "raise":
        raise new[1]
    return new[1]


CheckpointSource.checkpoint_tensors_for_submodule = _raw


def pytest_runtest_setup(item):
    _CURRENT_TEST["id"] = item.nodeid


def pytest_sessionfinish(session, exitstatus):
    report = {
        "counts": {f"{k[0]}|{k[1]}": v for k, v in sorted(COUNTS.items())},
        "mismatches": MISMATCHES,
    }
    path = os.environ.get("GPTQMODEL_DIFF_REPORT", "checkpoint_source_differential.json")
    with open(path, "w") as handle:
        json.dump(report, handle, indent=1, default=str)
