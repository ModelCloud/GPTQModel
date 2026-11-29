# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

"""
Usage:
  # Focus on mixers/MLP, show params/buffers, depth limit
  `filter` "self_attn|linear_attn|mlp" --show-params --max-depth 4

  # Control MoE collapsing:
  #   - collapse any ModuleList whose name matches the regex and whose children are numeric
  #   - show the first N experts and collapse the rest
  `experts-regex` "(^|\\.)experts($|\\.)" --experts-show 1
  `no-collapse-experts`  # disable collapsing

Flags semantics:
- show_params/show_buffers: print detailed lines for parameters and (optionally) buffers.
- show_all: print detailed lines for BOTH parameters AND buffers (names included), overriding the other two.
- filter_regex: planned hook (compiled but not applied; keep for future filtering of node names).

Notes:
- Detects shared submodules and avoids re-printing them.
- Collapsing is generic: any numeric-indexed ModuleList whose qualified name matches `experts-regex`.
- Large layer stacks are capped to the first 4 children by default.
"""

import atexit
import copy
import gc
import hashlib
import inspect
import json
import os
import re
import shutil
import tempfile
import threading
import weakref
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from importlib import import_module
from typing import Any, Dict, Iterable, Optional, Set, Tuple

import pcre
import torch
from safetensors import safe_open
from torch import nn

from ..utils.logger import setup_logger
from .checkpoint_paths import validate_relative_checkpoint_path
from .p2p import safe_move_to
from .tied_weights import (
    retie_tied_weights,
    snapshot_tied_weights_keys,
    tensors_equal_in_chunks,
)
from .torch import as_torch_device


# =========================
#   ANSI color helpers
# =========================
RESET = "\033[0m"
DIM = "\033[2m"
FG_GRAY = "\033[90m"
FG_CYAN = "\033[36m"
FG_YELLOW = "\033[33m"

log = setup_logger()

def _maybe(s: str, code: str, *, color: bool) -> str:
    return f"{code}{s}{RESET}" if color else s

# =========================
#   Dtype size registry
# =========================
_DTYPE_BYTES: Dict[object, float] = {
    torch.float32: 4, torch.float: 4,
    torch.bfloat16: 2,
    torch.float16: 2, torch.half: 2,
    torch.uint8: 1, torch.int8: 1,
    torch.int16: 2, torch.short: 2,
    torch.int32: 4, torch.int: 4,
    torch.bool: 1,
}
for _dtype_name in (
    *[
        name
        for name in (
            "float8_e4m3fn",
            "float8_e5m2",
            "float8_e4m3fnuz",
            "float8_e5m2fnuz",
            "float8_e8m0fnu",
        )
        if hasattr(torch, name)
    ],
    *[name for name in ("float4_e2m1fn_x2",) if hasattr(torch, name)],
):
    _DTYPE_BYTES[getattr(torch, _dtype_name)] = 1

class _FakeDType:
    """Sentinel dtype for experimental 4-bit formats."""
    def __init__(self, name: str): self.name = name
    def __repr__(self): return self.name
    def __str__(self): return self.name

MXFP4 = _FakeDType("MXFP4")
NVFP4 = _FakeDType("NVFP4")
_DTYPE_BYTES[MXFP4] = 0.5
_DTYPE_BYTES[NVFP4] = 0.5

def _elem_size(d) -> float:
    return _DTYPE_BYTES.get(d, 0.0)

# =========================
#   Formatting helpers
# =========================
def human_count(n: int) -> str:
    if n < 0: return str(n)
    if n < 1_000: return str(n)
    for label, scale in (("T", 1_000_000_000_000),
                         ("B", 1_000_000_000),
                         ("M", 1_000_000),
                         ("K", 1_000)):
        if n >= scale:
            return f"{n/scale:.2f}{label}"
    return str(n)

def _human_bytes(n: float) -> str:
    if n <= 0: return "0B"
    for unit in ["B","KB","MB","GB","TB","PB"]:
        if n < 1024:
            return f"{n:.0f}{unit}" if unit == "B" else f"{n:.2f}{unit}"
        n /= 1024.0
    return f"{n:.2f}PB"

# =========================
#   Counting & summaries
# =========================
def _param_summary(mod: nn.Module, *, recurse: bool = True) -> Tuple[int, int]:
    if recurse:
        p = sum(p.numel() for p in mod.parameters())
        b = sum(b.numel() for b in mod.buffers())
    else:
        p = sum(p.numel() for _, p in mod.named_parameters(recurse=False))
        b = sum(b.numel() for _, b in mod.named_buffers(recurse=False))
    return p, b

def _counts_for_module(mod: nn.Module) -> Tuple[int, int]:
    return _param_summary(mod, recurse=False)

def _summarize_module_tensors(mod: nn.Module, *, recurse: bool = False):
    dev_counts: Dict[str, int] = {}
    dtype_set: Set[object] = set()
    total_elems = 0
    alloc_bytes = 0.0
    est_bytes = 0.0

    def _iter_tensors() -> Iterable[torch.Tensor]:
        for _, t in mod.named_parameters(recurse=recurse): yield t
        for _, t in mod.named_buffers(recurse=recurse): yield t

    for t in _iter_tensors():
        if t is None: continue
        is_meta = bool(getattr(t, "is_meta", False) or (hasattr(t, "device") and t.device.type == "meta"))
        dev_key = "meta" if is_meta else (str(t.device) if hasattr(t, "device") else "-")
        n = t.numel()
        total_elems += n
        dev_counts[dev_key] = dev_counts.get(dev_key, 0) + n
        dt = getattr(t, "dtype", None)
        dtype_set.add(dt)
        esize = (t.element_size() if (not is_meta and hasattr(t, "element_size")) else _elem_size(dt)) or 0.0
        if not is_meta:
            alloc_bytes += n * esize
        est_bytes += n * esize

    if not dev_counts:
        device_str = "-"
    elif len(dev_counts) == 1:
        device_str = next(iter(dev_counts.keys()))
    else:
        top = sorted(dev_counts.items(), key=lambda kv: kv[1], reverse=True)[:2]
        device_str = "mixed[" + ", ".join(k for k, _ in top) + ("" if len(dev_counts) <= 2 else ", …") + "]"

    if not dtype_set:
        dtype_str = "-"
    elif len(dtype_set) == 1:
        d = next(iter(dtype_set))
        dtype_str = (str(d).replace("torch.", "")) if d is not None else "-"
    else:
        dnames = [(str(d).replace("torch.", "")) if d is not None else "-" for d in list(dtype_set)[:3]]
        dtype_str = "mixed[" + ", ".join(dnames) + ("" if len(dtype_set) <= 3 else ", …") + "]"

    return device_str, dtype_str, total_elems, alloc_bytes, est_bytes

def _annotate(mod: nn.Module, *, color: bool = True) -> str:
    device_str, dtype_str, _n, alloc_b, est_b = _summarize_module_tensors(mod, recurse=False)
    base = f"[{device_str} | {dtype_str} | ~{_human_bytes(alloc_b)}]"
    if est_b > alloc_b:
        base = base[:-1] + f" (est~{_human_bytes(est_b)})]"
    return _maybe(base, DIM, color=color)

# =========================
#   Printing functions
# =========================
def _format_line(prefix: str, trunk: str, qual_name: str, mod: nn.Module, show_counts: bool, color: bool) -> str:
    cls = mod.__class__.__name__
    left = _maybe(prefix + trunk, FG_GRAY, color=color)
    name = _maybe(qual_name, FG_CYAN, color=color)
    klass = _maybe(cls, DIM, color=color)
    if show_counts:
        p, b = _counts_for_module(mod)
        counts = _maybe(f"(P={human_count(p)} B={human_count(b)})", FG_YELLOW, color=color)
        return f"{left}{name}: {klass}  {counts}"
    else:
        return f"{left}{name}: {klass}"

def _print_params(indent: str, mod: nn.Module, *, include_buffers: bool, color: bool):
    def _line(kind: str, name: str, t: torch.Tensor) -> str:
        dev = "meta" if (getattr(t, "is_meta", False) or t.device.type == "meta") else str(t.device)
        dt = str(getattr(t, "dtype", None)).replace("torch.", "")
        esize = t.element_size() if (not getattr(t, "is_meta", False) and hasattr(t, "device") and t.device.type != "meta") else _elem_size(getattr(t, "dtype", None))
        sizeb = t.numel() * (esize or 0.0)
        kind_c = _maybe(kind, FG_CYAN, color=color)
        name_c = _maybe(name, FG_GRAY, color=color)
        size_y = _maybe(_human_bytes(sizeb), FG_YELLOW, color=color)
        return f"{indent}{kind_c}: {name_c}  shape={tuple(t.shape)} dtype={dt} device={dev} ~{size_y}"

    for n, p in mod.named_parameters(recurse=False): print(_line("param", n, p))
    if include_buffers:
        for n, b in mod.named_buffers(recurse=False): print(_line("buffer", n, b))

# =========================
#   Main tree printer
# =========================
def print_module_tree(
    model: nn.Module,
    *,
    root_name: str = "model",
    max_depth: Optional[int] = None,
    filter_regex: Optional[str] = None,
    show_params: bool = False,
    show_buffers: bool = False,
    show_all: bool = True,   # If True: show detailed lines for BOTH params and buffers (names included)
    color: bool = True,
    collapse_experts: bool = True,
    experts_regex: str = r"(^|\.)experts($|\.)",
    experts_show: int = 1,
    layers_regex: str = r"(^|\.)((model_)?layers|layer|h|blocks|block)($|\.)",
    layers_show: Optional[int] = 4,
):
    """
    Pretty-print a module tree with sizes, devices, dtypes, and optional param/buffer details.
    Visual/UI features:
      • Depth-based colors for module names (each level cycles its own color)
      • Distinct colors for dtype tokens and device tokens
      • Params/Buffers are indented one level deeper under each module for clarity
    """

    # ------------------------------------------------------------------
    # Depth color palette (portable 16-color ANSI for consistent display)
    # ------------------------------------------------------------------
    DEPTH_COLORS = [
        "\033[36m",  # cyan
        "\033[33m",  # yellow
        "\033[35m",  # magenta
        "\033[32m",  # green
        "\033[34m",  # blue
        "\033[31m",  # red
    ]
    def depth_color(depth: int) -> str:
        return DEPTH_COLORS[depth % len(DEPTH_COLORS)]

    # ------------------------------------------------------------------
    # Token color maps (dtype/device) — 16-color ANSI with clear labels
    # ------------------------------------------------------------------
    DTYPE_COLOR = {
        "float32": "\033[36m",        # cyan
        "float":   "\033[36m",        # cyan (alias)
        "bfloat16":"\033[35m",        # magenta
        "float16": "\033[33m",        # yellow
        "half":    "\033[33m",        # yellow (alias)
        "MXFP4":   "\033[36m",        # cyan (sentinel 4-bit)
        "NVFP4":   "\033[36m",        # cyan (sentinel 4-bit)
        "int8":    "\033[31m",        # red
        "uint8":   "\033[31m",        # red
        "int16":   "\033[31m",        # red
        "short":   "\033[31m",        # red
        "int32":   "\033[31m",        # red
        "int":     "\033[31m",        # red
        "bool":    "\033[37m",        # white/gray
        "-":       "\033[37m",        # white/gray (unknown)
    }
    for _dtype_name in (
        *[
            name
            for name in (
                "float8_e4m3fn",
                "float8_e5m2",
                "float8_e4m3fnuz",
                "float8_e5m2fnuz",
                "float8_e8m0fnu",
            )
            if hasattr(torch, name)
        ],
        *[name for name in ("float4_e2m1fn_x2",) if hasattr(torch, name)],
    ):
        DTYPE_COLOR[_dtype_name] = "\033[34m" if _dtype_name.startswith("float8_") else "\033[36m"
    DEVICE_COLOR = {
        "cpu":          "\033[37m",  # white/gray
        "cuda":         "\033[32m",  # green
        "xpu":          "\033[34m",  # blue
        "npu":          "\033[35m",  # magenta
        "mps":          "\033[33m",  # yellow
        "hip":          "\033[31m",  # red
        "privateuseone":"\033[36m",  # cyan
        "meta":         "\033[90m",  # dim gray
        "-":            "\033[37m",  # white/gray (unknown)
    }

    def color_dtype(dtype_name: str) -> str:
        code = DTYPE_COLOR.get(dtype_name, "")
        return f"{code}{dtype_name}{RESET}" if (color and code) else dtype_name

    def color_device(device_str: str) -> str:
        # Accept full device strings like "cuda:0" -> key "cuda"
        key = device_str.split(":")[0] if device_str else "-"
        code = DEVICE_COLOR.get(key, "")
        return f"{code}{device_str}{RESET}" if (color and code) else device_str

    # ------------------------------------------------------------------
    # Local helpers (annotation + param printing with colored tokens)
    # ------------------------------------------------------------------
    def colorize_annotation(annot: str) -> str:
        """
        _annotate(mod) returns strings like:
          "[cuda:0 | float16 | ~123MB]" or "[mixed[cuda:0, cpu] | mixed[float16, bfloat16] | ~...]"
        We color the device token(s) and dtype token(s) in-place.
        """
        if not color or "[" not in annot or "]" not in annot:
            return annot
        try:
            # extract inside [...] and split by ' | '
            left = annot[:annot.find("[")]
            inner = annot[annot.find("[")+1 : annot.rfind("]")]
            right = annot[annot.rfind("]")+1:]
            parts = [p.strip() for p in inner.split("|")]
            if len(parts) >= 2:
                # devices
                dev = parts[0]
                if dev.startswith("mixed[") and dev.endswith("]"):
                    items = dev[6:-1]
                    colored = ", ".join(color_device(s.strip()) for s in items.split(","))
                    parts[0] = f"mixed[{colored}]"
                else:
                    parts[0] = color_device(dev)

                # dtypes
                dt = parts[1]
                if dt.startswith("mixed[") and dt.endswith("]"):
                    items = dt[6:-1]
                    colored = ", ".join(color_dtype(s.strip()) for s in items.split(","))
                    parts[1] = f"mixed[{colored}]"
                else:
                    parts[1] = color_dtype(dt)

                return left + "[" + " | ".join(parts) + "]" + right
        except Exception:
            return annot
        return annot

    def print_params_with_colors(indent: str, mod: nn.Module, *, include_buffers: bool):
        """
        Local printer for params/buffers with colored dtype/device tokens and sizes.
        Mirrors _print_params but adds coloring.
        """
        def _line(kind: str, name: str, t: torch.Tensor) -> str:
            # device
            is_meta = bool(getattr(t, "is_meta", False) or (hasattr(t, "device") and t.device.type == "meta"))
            dev_str = "meta" if is_meta else (str(t.device) if hasattr(t, "device") else "-")
            dev_col = color_device(dev_str)

            # dtype
            dt_raw = getattr(t, "dtype", None)
            dt_name = (str(dt_raw).replace("torch.", "")) if dt_raw is not None else "-"
            dt_col = color_dtype(dt_name)

            # size
            if not is_meta and hasattr(t, "element_size"):
                esize = t.element_size()
            else:
                esize = _elem_size(dt_raw) or 0.0
            sizeb = t.numel() * (esize or 0.0)

            kind_c = _maybe(kind, FG_CYAN, color=color)  # "param"/"buffer" label (cyan)
            name_c = _maybe(name, FG_GRAY, color=color)  # parameter/buffer name (gray)
            size_y = _maybe(_human_bytes(sizeb), FG_YELLOW, color=color)  # size (yellow)
            return f"{indent}{kind_c}: {name_c}  shape={tuple(t.shape)} dtype={dt_col} device={dev_col} ~{size_y}"

        for n, p in mod.named_parameters(recurse=False):
            print(_line("param", n, p))
        if include_buffers:
            for n, b in mod.named_buffers(recurse=False):
                print(_line("buffer", n, b))

    # ------------------------------------------------------------------
    # Setup + utilities
    # ------------------------------------------------------------------
    _ = pcre.compile(filter_regex) if filter_regex else None  # reserved for future
    experts_path_re = pcre.compile(experts_regex)
    layers_name_re = pcre.compile(layers_regex) if layers_show is not None else None
    seen: Set[int] = set()

    total_p = sum(p.numel() for p in model.parameters())
    total_b = sum(b.numel() for b in model.buffers())  # fixed loop variable

    def numeric_children(container: nn.Module):
        if not isinstance(container, (nn.ModuleList, nn.Sequential)):
            return None
        children = list(container.named_children())
        if not children:
            return None
        if not all(name.isdigit() for name, _ in children):
            return None
        return children

    def collapse_spec(qual_name: str, container: nn.Module):
        children = numeric_children(container)
        if children is None:
            return None

        total_children = len(children)
        if experts_path_re.search(qual_name):
            if not collapse_experts:
                return None

            show_count = max(0, experts_show)
            if total_children > show_count:
                return children, show_count, "expert"
            return None

        if layers_name_re is None or not layers_name_re.search(qual_name):
            return None

        show_count = max(0, layers_show)
        if total_children > show_count:
            return children, show_count, "layer"
        return None

    def _format_line(prefix: str, trunk: str, qual_name: str, mod: nn.Module,
                     show_counts: bool, depth: int) -> str:
        cls = mod.__class__.__name__
        left = _maybe(prefix + trunk, FG_GRAY, color=color)          # tree trunk (gray)
        name = _maybe(qual_name, depth_color(depth), color=color)    # module name (depth-based color)
        klass = _maybe(cls, DIM, color=color)                        # class name (dim)
        if show_counts:
            p, b = _counts_for_module(mod)
            counts = _maybe(f"(P={human_count(p)} B={human_count(b)})", FG_YELLOW, color=color)  # counts (yellow)
            return f"{left}{name}: {klass}  {counts}"
        else:
            return f"{left}{name}: {klass}"

    # ------------------------------------------------------------------
    # Recursive printer
    # ------------------------------------------------------------------
    def rec(mod: nn.Module, name: str, depth: int, prefix: str, is_last: bool):
        if max_depth is not None and depth > max_depth:
            return
        mod_id = id(mod)
        shared = "" if mod_id not in seen else "  ↩ shared ref"
        seen.add(mod_id)

        trunk = "└─ " if is_last else "├─ "
        line = _format_line(prefix, trunk, name, mod, show_counts=True, depth=depth)
        annot = colorize_annotation(_annotate(mod, color=color))
        print(line + " " + annot + shared)
        if shared:
            return

        # child base indent (same depth as module trunk)
        indent = prefix + ("   " if is_last else "│  ")
        # params/buffers indent: one level deeper so they clearly nest under the module
        param_indent = indent + ("   " if is_last else "│  ")

        if show_all:
            print_params_with_colors(param_indent, mod, include_buffers=True)
        elif show_params or show_buffers:
            print_params_with_colors(param_indent, mod, include_buffers=show_buffers)

        collapse = collapse_spec(name, mod)
        if collapse is not None:
            children, show_count, item_label = collapse
            shown_children = children[:max(0, min(show_count, len(children)))]
            for i, (child_name, child) in enumerate(shown_children):
                child_is_last = (i == len(shown_children) - 1) and (len(shown_children) == len(children))
                rec(child, f"{name}.{child_name}", depth + 1, indent, child_is_last)

            if len(shown_children) < len(children) and len(children) > 0:
                p_one, b_one = _param_summary(children[0][1], recurse=True)
                collapsed = (
                    f"• … collapsed (repeats {len(shown_children)}..{len(children)-1}, "
                    f"per-{item_label} P={human_count(p_one)} B={human_count(b_one)})"
                )
                print(_maybe(indent + collapsed, DIM, color=color))
            return

        children = list(mod.named_children())
        n = len(children)
        for i, (child_name, child) in enumerate(children):
            last = (i == n - 1)
            rec(child, f"{name}.{child_name}" if name else child_name, depth + 1, indent, last)

    # ------------------------------------------------------------------
    # Root print + recursion
    # ------------------------------------------------------------------
    root_line = _format_line("", "", root_name, model, show_counts=True, depth=0)
    root_annot = colorize_annotation(_annotate(model, color=color))
    print(root_line + " " + root_annot)

    # Root params/buffers appear one level deeper than child trunks
    root_trunk_indent = "   "
    root_param_indent = root_trunk_indent + "   "

    if show_all:
        print_params_with_colors(root_param_indent, model, include_buffers=True)
    elif show_params or show_buffers:
        print_params_with_colors(root_param_indent, model, include_buffers=show_buffers)

    children_root = list(model.named_children())
    for i, (child_name, child) in enumerate(children_root):
        last = (i == len(children_root) - 1)
        rec(child, f"{root_name}.{child_name}", 1, "", last)

    # Footer totals
    print("\nTotal parameters:", human_count(total_p), " | Total buffers:", human_count(total_b))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total_p - trainable
    print("Trainable:", human_count(trainable), " | Frozen:", human_count(frozen))


def _get_qualified_name(root: torch.nn.Module, obj: torch.nn.Module) -> str:
    for name, mod in root.named_modules():
        if mod is obj:
            if not name:
                raise ValueError("Provided module is the root; expected a submodule.")
            return name
    raise ValueError("Could not find the given module within the target model.")


def _resolve_qualified_name(
    root: torch.nn.Module,
    obj: torch.nn.Module,
    module_path: Optional[str] = None,
) -> str:
    """Return ``obj``'s dotted path, trusting a caller-provided path when valid.

    ``_get_qualified_name`` walks the whole tree.  The quantization loop already
    holds the dotted path (``NamedModule.full_name``) and calling the scan once
    per module makes per-layer cost grow with model depth.  Resolve the supplied
    path directly and keep the full scan only as a fallback for stale or
    missing names.
    """

    if module_path is not None:
        if not module_path:
            # An explicit empty path names the root itself. The quantizer
            # materializes the root when a checkpoint has no layer-wise shards.
            if obj is root:
                return ""
            log.warning(
                "Provided empty module path does not name the target module; "
                "falling back to a full named_modules() lookup."
            )
        else:
            try:
                resolved = root.get_submodule(module_path)
            except (AttributeError, IndexError, KeyError):
                resolved = None
            if resolved is obj:
                return module_path
            log.warning(
                "Provided module path `%s` does not resolve to the target module; "
                "falling back to a full named_modules() lookup.",
                module_path,
            )
    return _get_qualified_name(root, obj)


def _get_parent_and_leaf_by_path(root: torch.nn.Module, dotted: str):
    if "." in dotted:
        parent_path, leaf = dotted.rsplit(".", 1)
        parent = root.get_submodule(parent_path)
    else:
        parent, leaf = root, dotted
    return parent, leaf

def _ensure_target_storage_on_device_(param: torch.nn.Parameter, device: torch.device) -> torch.nn.Parameter:
    """Make sure `param`'s storage is on `device` without using set_ across devices."""
    # meta -> allocate fresh on device
    if getattr(param, "is_meta", False) or param.device.type == "meta":
        return torch.nn.Parameter(torch.empty_like(param, device=device), requires_grad=False)
    # already on device -> keep
    if param.device == device:
        return param
    # CPU or wrong GPU -> rebind data storage on target device
    # Allocate new storage on the target device; a direct peer copy on an
    # asymmetric ROCm link can segfault, so use the direction-aware helper.
    param.data = safe_move_to(param.data, device, copy=True)  # keeps Parameter identity
    return param


def _publish_checkpoint_param_(
    *,
    target_submodule: torch.nn.Module,
    rel_name: str,
    target_param: torch.nn.Parameter,
    source: torch.Tensor,
    tensor_device: torch.device,
    non_blocking: bool,
) -> torch.nn.Parameter:
    """Fill a materialized parameter before publishing it on the module.

    A lazy shell owns meta parameters. Installing freshly allocated storage on
    the module and copying the checkpoint values in a second step leaves
    ``torch.empty`` memory behind when an interrupt lands between the two.
    Run-exit recovery uses ``is_meta`` as its only "not loaded" test, so that
    module is then treated as materialized and the in-session model forwards
    with uninitialized weights (#5088).

    Build and fill the replacement first; only then swap it onto the module.
    An interrupt during the copy leaves the old meta parameter in place, which
    the existing recovery already re-materializes.
    """

    replacement = _ensure_target_storage_on_device_(target_param, tensor_device)
    if source.dtype != replacement.dtype:
        source = source.to(dtype=replacement.dtype)
    replacement.detach().copy_(
        source, non_blocking=(non_blocking and source.is_pinned())
    )
    if replacement is not target_param:
        t_parent, leaf = _get_parent_and_leaf_by_path(target_submodule, rel_name)
        setattr(t_parent, leaf, replacement)
    return replacement


class _SplitDimWithInterleave(int):
    """Integer split dimension carrying a preceding HF Interleave operation.

    Keeping this as an ``int`` preserves the private resolver's four-item return
    contract while allowing materialization to reproduce checkpoint conversion
    pipelines such as Inkling's ``Interleave -> Chunk``.
    """

    def __new__(cls, split_dim: int, *, interleave_dim: int, interleave_inverse: bool):
        value = super().__new__(cls, split_dim)
        value.interleave_dim = interleave_dim
        value.interleave_inverse = interleave_inverse
        return value


def _split_dim_cache_key(split_dim: Optional[int]) -> tuple[Optional[int], Optional[int], Optional[bool]]:
    """Keep Interleave metadata distinct when a split dimension is used as a cache key."""
    if split_dim is None:
        return None, None, None
    return (
        int(split_dim),
        getattr(split_dim, "interleave_dim", None),
        getattr(split_dim, "interleave_inverse", None),
    )


@dataclass(frozen=True)
class _MoEAliasSpec:
    """MoE alias groups derived entirely from the model definition's `module_tree`."""

    runtime_root_path: tuple[str, ...]
    root_alias_paths: tuple[tuple[str, ...], ...]
    runtime_experts_path: tuple[str, ...]
    expert_alias_paths: tuple[tuple[str, ...], ...]
    runtime_leaf_groups: tuple[tuple[str, ...], ...]
    leaf_alias_groups: tuple[tuple[tuple[str, ...], ...], ...]


@dataclass
class _LazyWeightRenaming:
    """Lightweight 1:1 renaming rule that mirrors `transformers.WeightRenaming` matching semantics."""

    source_patterns: list[str] | str
    target_patterns: list[str] | str
    # Applied to a digit captured by the target pattern when the rule is used
    # in reverse (runtime -> checkpoint), where a checkpoint list can be offset
    # from the runtime layer index (e.g. Inkling 2 Mini's attention-residual
    # queries start at layer 1).
    index_offset: int = 0
    # Transformers scopes a submodule's conversion map to that submodule:
    # `scope_prefix` is the module path with one root `base_model_prefix`
    # removed, and a rule only applies to keys below that prefix. The prefix is
    # re-attached to the renamed key.
    scope_prefix: Optional[str] = None
    base_model_prefix: Optional[str] = None

    def __post_init__(self) -> None:
        self.source_patterns = self._coerce_patterns(self.source_patterns)
        self.target_patterns = self._coerce_patterns(self.target_patterns)
        if len(self.source_patterns) != 1 or len(self.target_patterns) != 1:
            raise ValueError("_LazyWeightRenaming expects exactly one source and one target pattern.")

    @staticmethod
    def _coerce_patterns(patterns: list[str] | tuple[str, ...] | str | None) -> list[str]:
        if isinstance(patterns, str):
            return [patterns]
        if isinstance(patterns, (list, tuple)):
            return [pattern for pattern in patterns if isinstance(pattern, str)]
        return []

    @staticmethod
    def _extract_capturing_groups(pattern: str) -> list[str]:
        groups: list[str] = []
        stack: list[tuple[int, bool]] = []
        escaped = False
        in_char_class = False

        for index, ch in enumerate(pattern):
            if escaped:
                escaped = False
                continue
            if ch == "\\":
                escaped = True
                continue
            if ch == "[" and not in_char_class:
                in_char_class = True
                continue
            if ch == "]" and in_char_class:
                in_char_class = False
                continue
            if in_char_class:
                continue

            if ch == "(":
                is_capturing = not (index + 1 < len(pattern) and pattern[index + 1] == "?")
                stack.append((index, is_capturing))
                continue

            if ch == ")" and stack:
                start, is_capturing = stack.pop()
                if is_capturing:
                    groups.append(pattern[start : index + 1])

        return groups

    @classmethod
    def _process_target_pattern(cls, pattern: str) -> tuple[str, list[str]]:
        # Mirror HF reverse-mapping prep: strip anchors/lookarounds, then turn
        # capturing groups into reusable backreference placeholders.
        pattern = pattern.removeprefix("^")
        pattern = pattern.removesuffix("$")
        pattern = re.sub(r"\(\?.+?\)?\)", "", pattern)
        pattern = pattern.replace(r"\.", ".")

        captured_groups = cls._extract_capturing_groups(pattern)
        for group_index, captured_group in enumerate(captured_groups, start=1):
            pattern = pattern.replace(captured_group, fr"\{group_index}", 1)

        return pattern, captured_groups

    @staticmethod
    def _process_source_pattern(source_pattern: str, target_pattern: str) -> str:
        if target_pattern.startswith("^"):
            source_pattern = f"^{source_pattern}" if not source_pattern.startswith("^") else source_pattern
        if target_pattern.endswith("$"):
            source_pattern = f"{source_pattern}$" if not source_pattern.endswith("$") else source_pattern
        return source_pattern

    def _prepared_patterns(self) -> tuple[list[str], list[str], re.Pattern]:
        # Derive the regex lazily so the object only stores the original
        # source/target patterns, not cached match state.
        processed_targets: list[str] = []
        target_capturing_groups: list[list[str]] = []
        for pattern in self.target_patterns:
            processed_pattern, captured_groups = self._process_target_pattern(pattern)
            processed_targets.append(processed_pattern)
            target_capturing_groups.append(captured_groups)

        unique_capturing_groups = {
            tuple(captured_groups)
            for captured_groups in target_capturing_groups
            if captured_groups
        }
        if len(unique_capturing_groups) > 1:
            raise ValueError(
                f"Multiple different capturing groups found in target_patterns: {unique_capturing_groups}. "
                f"All target patterns must use the same capturing group pattern."
            )
        unique_capturing_groups_seq = list(unique_capturing_groups.pop()) if unique_capturing_groups else []

        processed_sources: list[str] = []
        for i, pattern in enumerate(self.source_patterns):
            processed_pattern = pattern
            backrefs = {int(match) for match in re.findall(r"\\(\d+)", processed_pattern)}
            if backrefs:
                if not unique_capturing_groups_seq:
                    raise ValueError(
                        f"Source pattern '{pattern}' contains \\1 backreference, but no capturing groups "
                        f"found in target_patterns."
                    )
                max_index = max(backrefs)
                if max_index > len(unique_capturing_groups_seq):
                    raise ValueError(
                        f"Source pattern '{pattern}' references \\{max_index}, but target_patterns only "
                        f"define {len(unique_capturing_groups_seq)} capturing group(s)."
                    )
                for group_index, captured_group in enumerate(unique_capturing_groups_seq, start=1):
                    processed_pattern = processed_pattern.replace(fr"\{group_index}", captured_group)
            processed_pattern = self._process_source_pattern(processed_pattern, self.target_patterns[i])
            processed_sources.append(processed_pattern)

        branches = []
        for i, source_pattern in enumerate(processed_sources):
            group_name = f"g{i}"
            pattern = source_pattern.replace(".*.", r"\..*\.")
            branches.append(f"(?P<{group_name}>{pattern})")
        compiled_sources = re.compile("|".join(branches))

        return processed_sources, processed_targets, compiled_sources

    def _shift_group(self, value: str) -> str:
        if self.index_offset and value.isdigit():
            return str(int(value) + self.index_offset)
        return value

    def rename_source_key(self, source_key: str) -> tuple[str, str | None]:
        key_to_match = source_key
        prefix: Optional[str] = None
        if self.scope_prefix is not None:
            scope_prefix = f"{self.scope_prefix}." if self.scope_prefix else ""
            base_model_prefix = f"{self.base_model_prefix}." if self.base_model_prefix else ""
            if base_model_prefix + scope_prefix and source_key.startswith(base_model_prefix + scope_prefix):
                prefix = base_model_prefix + scope_prefix
            elif source_key.startswith(scope_prefix):
                prefix = scope_prefix
            else:
                return source_key, None
            key_to_match = source_key.removeprefix(prefix)

        _, processed_targets, compiled_sources = self._prepared_patterns()
        match_object = compiled_sources.search(key_to_match)
        if match_object is None:
            return source_key, None

        matching_group_name = next(name for name, val in match_object.groupdict().items() if val is not None)
        source_pattern_that_matched = self.source_patterns[int(matching_group_name[1:])]
        replacement = processed_targets[0]
        if re.search(r"\\\d", replacement):
            group_start = compiled_sources.groupindex[matching_group_name]
            max_group_index = len(match_object.groups())
            replacement = re.sub(
                r"\\(\d+)",
                lambda m: self._shift_group(
                    match_object.group(group_start + int(m.group(1)))
                    if (group_start + int(m.group(1))) <= max_group_index
                    and match_object.group(group_start + int(m.group(1))) is not None
                    else m.group(0)
                ),
                replacement,
            )
        renamed_key = key_to_match.replace(match_object.group(0), replacement, 1)
        if prefix is not None:
            renamed_key = prefix + renamed_key
        return renamed_key, source_pattern_that_matched


@dataclass
class _LazyWeightConverter:
    """Runtime->checkpoint key hints for HF `WeightConverter` entries.

    LazyTurtle only materializes the tensors needed by the current shell module,
    so it cannot run HF's full many-key conversion pipeline eagerly. This stores
    enough metadata to resolve direct converted tensors and ERNIE split expert
    leaves back to their checkpoint sources.
    """

    source_patterns: list[str] | str
    target_patterns: list[str] | str
    operations: list[Any]

    def __post_init__(self) -> None:
        self.source_patterns = _LazyWeightRenaming._coerce_patterns(self.source_patterns)
        self.target_patterns = _LazyWeightRenaming._coerce_patterns(self.target_patterns)
        self.operations = list(self.operations or [])

    @property
    def operation_names(self) -> tuple[str, ...]:
        return tuple(type(operation).__name__ for operation in self.operations)

    def iter_direct_renamings(self) -> Iterable[_LazyWeightRenaming]:
        if not self.operations:
            return

        if len(self.source_patterns) == 1 and len(self.target_patterns) == 1:
            yield _LazyWeightRenaming(self.source_patterns[0], self.target_patterns[0])
            return

        if len(self.source_patterns) == len(self.target_patterns):
            for source_pattern, target_pattern in zip(self.source_patterns, self.target_patterns):
                yield _LazyWeightRenaming(source_pattern, target_pattern)


@dataclass(frozen=True)
class _LazyCheckpointAssembly:
    """Describe how per-expert checkpoint tensors become one runtime tensor."""

    groups: tuple[tuple[int, ...], ...]
    merge_dim: int
    concat_dim: Optional[int]


# A shard holding several model layers is re-opened and its header re-parsed
# once per layer it contains; the tensor bytes themselves are read once. The
# layout is fixed per checkpoint, so a process only needs to hear it once.
_NON_LAYERWISE_SHARD_WARNING_LOCK = threading.Lock()
_NON_LAYERWISE_SHARD_WARNING_EMITTED = False

# Path segments that conventionally introduce a decoder/encoder layer index in
# Hugging Face checkpoints. Used only when the model's `module_tree` does not
# describe the checkpoint naming scheme.
_LAYER_CONTAINER_SEGMENTS = frozenset(
    {
        "block",
        "blocks",
        "decoder_block",
        "decoder_blocks",
        "decoder_layer",
        "decoder_layers",
        "encoder_block",
        "encoder_blocks",
        "encoder_layer",
        "encoder_layers",
        "h",
        "layer",
        "layers",
        "transformer_block",
        "transformer_blocks",
        "transformer_layer",
        "transformer_layers",
    }
)


def reset_non_layerwise_shard_warning() -> None:
    """Allow the one-shot checkpoint shard-layout warning to fire again."""

    global _NON_LAYERWISE_SHARD_WARNING_EMITTED
    with _NON_LAYERWISE_SHARD_WARNING_LOCK:
        _NON_LAYERWISE_SHARD_WARNING_EMITTED = False


def _build_module_init_template(
    owner_module: nn.Module,
    *,
    fallback_config: Any = None,
    target_model: Optional[nn.Module] = None,
) -> Optional[nn.Module]:
    """Construct a CPU template module for init-only buffers missing from checkpoints."""

    config_source = getattr(owner_module, "config", None)
    if config_source is None and target_model is not None:
        config_source = getattr(target_model, "config", None)
    if config_source is None:
        config_source = fallback_config

    module_type = type(owner_module)
    try:
        signature = inspect.signature(module_type)
    except (TypeError, ValueError):
        return None

    params = list(signature.parameters.values())
    if not params:
        return None

    args = []
    kwargs = {}

    for param in params:
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue

        if param.name == "config":
            if config_source is None:
                return None
            value = copy.deepcopy(config_source)
        elif param.name == "device":
            value = torch.device("cpu")
        elif hasattr(owner_module, param.name):
            # Some remote-code modules rebuild buffers from constructor attributes instead of config.
            raw_value = getattr(owner_module, param.name)
            if isinstance(raw_value, torch.Tensor) and raw_value.device.type == "meta":
                scalar_attr_name = f"scalar_{param.name}"
                if hasattr(owner_module, scalar_attr_name):
                    raw_value = getattr(owner_module, scalar_attr_name)
                elif param.default is not inspect.Parameter.empty:
                    continue
                else:
                    return None
            value = copy.deepcopy(raw_value)
        elif param.default is not inspect.Parameter.empty:
            continue
        else:
            return None

        if param.kind is inspect.Parameter.POSITIONAL_ONLY:
            args.append(value)
        else:
            kwargs[param.name] = value

    try:
        return module_type(*args, **kwargs)
    except Exception as exc:
        log.debug(
            "LazyTurtle: failed to build template for `%s`: %s",
            module_type.__name__,
            exc,
        )
        return None


def restore_init_owned_rotary_buffers(model: nn.Module) -> int:
    """Rebuild rotary buffers that transformers 5 materialized uninitialized.

    transformers 5 initializes models on the meta device and materializes every
    non-persistent buffer that the checkpoint does not own with
    ``torch.empty_like`` (``PreTrainedModel._move_missing_keys_from_meta_to_device``).
    Its default ``_init_weights`` re-derives a native rotary module's ``inv_freq``
    only when the module exposes ``original_inv_freq``; a model class that
    overrides ``_init_weights`` (most legacy remote-code families) never gets
    that restore. The rotary buffers then hold uninitialized memory, which
    silently corrupts every native baseline (issue #4093 item 10).

    Rebuild each affected module's direct non-persistent buffers from a CPU
    constructor template. Meta shells are left to LazyTurtle, which restores
    them when the owning module is materialized.
    """

    from transformers import PreTrainedModel

    uses_default_init_weights = (
        getattr(type(model), "_init_weights", None) is PreTrainedModel._init_weights
    )
    fallback_config = getattr(model, "config", None)
    restored = 0

    for module in model.modules():
        if not isinstance(getattr(module, "inv_freq", None), torch.Tensor):
            continue
        if uses_default_init_weights and hasattr(module, "original_inv_freq"):
            # transformers' default `_init_weights` already re-derived these.
            continue
        non_persistent = getattr(module, "_non_persistent_buffers_set", None)
        if not non_persistent:
            continue
        direct_buffers = dict(module.named_buffers(recurse=False))
        if any(buffer.is_meta for buffer in direct_buffers.values()):
            # Lazy shell: LazyTurtle restores on materialization.
            continue
        template = _build_module_init_template(
            module,
            fallback_config=fallback_config,
        )
        if template is None:
            continue
        template_buffers = dict(template.named_buffers(recurse=False))
        for name in non_persistent:
            buffer = direct_buffers.get(name)
            source = template_buffers.get(name)
            if buffer is None or source is None or buffer.is_meta:
                continue
            module.register_buffer(
                name,
                safe_move_to(source, buffer.device, dtype=buffer.dtype),
                persistent=False,
            )
            restored += 1

    return restored


# ---------------------------------------------------------------------------
# LazyTurtle pickle-checkpoint conversion cache
# ---------------------------------------------------------------------------
#
# Converting a `.bin`/`.pt` checkpoint to safetensors materializes a full model
# copy on disk.  That copy must live at least as long as every LazyTurtle that
# reads from it, be shared by concurrent turtles for the same source, and be
# removed as soon as the last one is released (issue #4205).  The cache below
# owns those directories; turtles hold a refcounted lease backed by a
# `weakref.finalize` callback so garbage collection releases the directory even
# when callers never call `close()`.

_CONVERSION_COMPLETE_MARKER = ".lazyturtle-complete"
_CONVERSION_CACHE: Dict[tuple, "_ConvertedCheckpoint"] = {}
_CONVERSION_CACHE_LOCK = threading.Lock()
_CONVERSION_PATH_LOCKS: Dict[str, threading.RLock] = {}
# Only these model-init kwargs select the conversion output location.  The
# configured GPTQModel offload path arrives as `offload_to_disk_path`; the
# transformers spelling is accepted for callers that reuse HF kwargs.
_CONVERSION_OFFLOAD_KWARGS = ("offload_to_disk_path", "offload_folder")


@dataclass
class _ConvertedCheckpoint:
    path: str
    refcount: int = 0


def _normalize_conversion_root(value: Any) -> Optional[str]:
    if value is None:
        return None
    try:
        value = os.fspath(value)
    except TypeError:
        return None
    if not isinstance(value, str):
        return None
    value = value.strip()
    if not value or value == "auto":
        return None
    return os.path.abspath(os.path.expanduser(value))


def _conversion_stable_json(value: Any) -> str:
    def _default(obj: Any) -> str:
        if isinstance(obj, torch.dtype):
            return str(obj)
        if isinstance(obj, bytes):
            return obj.hex()
        if isinstance(obj, type):
            return f"{obj.__module__}.{obj.__qualname__}"
        if callable(obj):
            return f"{getattr(obj, '__module__', '')}.{getattr(obj, '__qualname__', type(obj).__qualname__)}"
        return repr(obj)

    try:
        return json.dumps(value, sort_keys=True, default=_default)
    except Exception:
        return repr(value)


def _conversion_path_lock(path: str) -> threading.RLock:
    with _CONVERSION_CACHE_LOCK:
        lock = _CONVERSION_PATH_LOCKS.get(path)
        if lock is None:
            lock = threading.RLock()
            _CONVERSION_PATH_LOCKS[path] = lock
        return lock


def _conversion_is_complete(path: str) -> bool:
    if os.path.islink(path) or not os.path.isdir(path):
        return False
    return os.path.isfile(os.path.join(path, _CONVERSION_COMPLETE_MARKER))


def _perform_conversion(path: str, convert) -> None:
    root = os.path.dirname(path)
    os.makedirs(root, exist_ok=True)
    if os.path.islink(path):
        raise RuntimeError(f"LazyTurtle: conversion target `{path}` is a symlink")
    staging = tempfile.mkdtemp(
        prefix=f".{os.path.basename(path)}.tmp-",
        dir=root,
    )
    try:
        convert(staging)
        # The marker is written inside the staging directory and published by
        # the atomic rename, so a directory without it is always partial.
        marker = os.path.join(staging, _CONVERSION_COMPLETE_MARKER)
        with open(marker, "w", encoding="utf-8") as fp:
            fp.write("ok\n")
            fp.flush()
            os.fsync(fp.fileno())
        if os.path.lexists(path):
            if os.path.islink(path) or not os.path.isdir(path):
                raise RuntimeError(f"LazyTurtle: conversion target `{path}` is unsafe")
            shutil.rmtree(path)
        os.replace(staging, path)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def _acquire_conversion(*, key: tuple, path: str, convert) -> None:
    """Ensure `path` holds a complete conversion, holding one cache refcount."""

    lock = _conversion_path_lock(path)
    with lock:
        with _CONVERSION_CACHE_LOCK:
            entry = _CONVERSION_CACHE.get(key)
            if entry is None:
                entry = _ConvertedCheckpoint(path=path)
                _CONVERSION_CACHE[key] = entry
            elif entry.path != path:
                raise RuntimeError("LazyTurtle: conversion cache path changed")
            entry.refcount += 1
        try:
            if not _conversion_is_complete(path):
                _perform_conversion(path, convert)
        except BaseException:
            _release_conversion(key, path)
            raise


def _release_conversion(key: tuple, path: str) -> None:
    lock = _conversion_path_lock(path)
    with lock:
        with _CONVERSION_CACHE_LOCK:
            entry = _CONVERSION_CACHE.get(key)
            if entry is None:
                return
            entry.refcount -= 1
            if entry.refcount > 0:
                return
            _CONVERSION_CACHE.pop(key, None)
        shutil.rmtree(path, ignore_errors=True)


def _cleanup_all_conversions() -> None:
    with _CONVERSION_CACHE_LOCK:
        paths = [entry.path for entry in _CONVERSION_CACHE.values()]
        _CONVERSION_CACHE.clear()
    for path in paths:
        shutil.rmtree(path, ignore_errors=True)


atexit.register(_cleanup_all_conversions)


def _tie_partners(tied: Optional[Dict[str, str]], name: str) -> tuple:
    """Runtime names tied to ``name`` in either direction, as ``a.b`` pairs."""

    if not isinstance(tied, dict) or "." not in name:
        return ()
    partners = []
    source = tied.get(name)
    if isinstance(source, str):
        partners.append(source)
    partners.extend(
        target
        for target, tied_source in tied.items()
        if tied_source == name and isinstance(target, str)
    )
    return tuple(partner for partner in partners if "." in partner)


class LazyTurtle:
    """Checkpoint-backed shell materializer for local dense checkpoints.

    The traditional offload path builds a meta shell model and then instantiates
    a full CPU "turtle" model from `from_pretrained()` so submodules can be
    copied over on demand. For very large local sharded checkpoints this upfront
    load is dominated by walking every shard.

    This source keeps only the checkpoint index in memory and materializes the
    requested shell submodule directly from the relevant safetensors shards. If
    a local checkpoint only provides PyTorch pickle weights (`.bin`, `.pt`,
    `.pth`, `.ckpt`), LazyTurtle converts them into safetensors once, caches the
    result per source/config for as long as any turtle needs it, and reads from
    that converted directory.
    """

    supports_reload = False
    is_lazy_checkpoint_source = True
    _FALLBACK_CHECKPOINT_EXTENSIONS = (".bin", ".pt", ".pth", ".ckpt")
    _TEMPDIR_PREFIX = "lazyturtle-"

    def __init__(
        self,
        *,
        model_local_path: str,
        config: Any,
        model_init_kwargs: Optional[Dict[str, Any]] = None,
        module_tree: Optional[Any] = None,
        hf_conversion_map_reversed: Optional[Any] = None,
        target_model: Optional[nn.Module] = None,
        offload_path: Optional[str] = None,
    ) -> None:
        self.config = copy.deepcopy(config)
        # Some tests and lightweight loaders pass a minimal config object.
        # Keep the target model's type available for model-specific aliases.
        self._model_type = getattr(self.config, "model_type", None)
        if self._model_type is None:
            self._model_type = getattr(getattr(target_model, "config", None), "model_type", None)
        self._model_init_kwargs = dict(model_init_kwargs or {})
        # Pickle-checkpoint conversions belong under the configured offload root,
        # not the system TMPDIR.  `_resolve_checkpoint_source` runs before the
        # rest of the shell is built, so resolve this first.
        self._conversion_root = _normalize_conversion_root(offload_path) or self._infer_conversion_root(
            target_model
        )
        self._conversion_leases: Dict[tuple, Any] = {}
        self.model_local_path, self._weight_map = self._resolve_checkpoint_source(
            model_local_path=model_local_path,
            target_model=target_model,
        )
        # Lazy checkpoint name resolution must come from model-definition truth.
        self._module_tree = copy.deepcopy(module_tree)
        self._module_tree_layer_prefixes, self._moe_alias_specs = self._build_moe_alias_specs(self._module_tree)
        # Resolve runtime->checkpoint aliases once up front so per-tensor
        # lookups can apply the same mapping order as HF loading.
        conversion_aliases = (
            hf_conversion_map_reversed
            if hf_conversion_map_reversed is not None
            else self.infer_hf_conversion_map_reversed(target_model=target_model)
        )
        self._base_model_prefix = getattr(target_model, "base_model_prefix", None)
        if not isinstance(self._base_model_prefix, str) or not self._base_model_prefix:
            self._base_model_prefix = None
        alias_items = self._normalize_runtime_to_checkpoint_renamings(conversion_aliases)
        self._runtime_to_checkpoint_renamings = tuple(alias_items)
        self._runtime_to_checkpoint_converters = self._normalize_runtime_to_checkpoint_converters(conversion_aliases)
        # These are needed while resolving the tie below: `_checkpoint_shard_path`
        # takes `_lock` and reads `_active_source_root`. Initializing them after
        # the snapshot call made the checkpoint comparison raise `AttributeError`,
        # which the defensive wrapper swallowed as "unknown" -- so a distinct
        # `lm_head` was never refuted (#4799, #4973).
        self._lock = threading.RLock()
        self._active_source_root: Optional[str] = None
        self._active_source_provenance: Optional[Dict[str, Any]] = None
        # Resolve tying once from the decoder config and the checkpoint itself.
        # `materialize_submodule` re-applies this snapshot instead of calling
        # `tie_weights()`, which would recompute from the wrapper config and
        # replace a checkpoint's distinct `lm_head` with the embedding (#4799).
        if target_model is not None:
            self.tied_weights_keys = snapshot_tied_weights_keys(
                target_model,
                checkpoint_has_tensor=self._checkpoint_has_parameter,
                checkpoint_tensors_equal=self._checkpoint_parameters_equal,
            )
        # Keep the same placement exclusions declared by the Transformers model.
        no_placement_params = getattr(target_model, "_no_placement_params", ())
        self._no_placement_params = tuple(
            pattern for pattern in (no_placement_params or ()) if isinstance(pattern, str) and pattern
        )
        self._native_fp32_names = weakref.WeakKeyDictionary()

    def close(self) -> None:
        """Release the converted checkpoint directory held by this turtle.

        The directory is shared with every other live turtle that reads the same
        source/config and is removed only when the last lease is released.
        """

        leases = getattr(self, "_conversion_leases", None)
        if not leases:
            return
        self._conversion_leases = {}
        for finalizer in leases.values():
            finalizer()

    def __enter__(self) -> "LazyTurtle":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def _infer_conversion_root(self, target_model: Optional[nn.Module]) -> Optional[str]:
        """Resolve the configured offload root from the turtle's load settings."""

        for key in _CONVERSION_OFFLOAD_KWARGS:
            value = (self._model_init_kwargs or {}).get(key)
            root = _normalize_conversion_root(value)
            if root is not None:
                return root
        if target_model is not None:
            for attr in ("quantize_config", "_quantize_config"):
                quantize_config = getattr(target_model, attr, None)
                if quantize_config is None:
                    continue
                root = _normalize_conversion_root(
                    getattr(quantize_config, "offload_to_disk_path", None)
                )
                if root is not None:
                    return root
        return None

    def _conversion_root_for(self, target_model: Optional[nn.Module]) -> str:
        return (
            getattr(self, "_conversion_root", None)
            or self._infer_conversion_root(target_model)
            or os.path.abspath(tempfile.gettempdir())
        )

    def _conversion_cache_digest(
        self,
        *,
        model_local_path: str,
        resolved_archive_file: str,
        target_model: Optional[nn.Module],
    ) -> str:
        model_cls = type(target_model) if target_model is not None else None
        config = getattr(self, "config", None)
        to_dict = getattr(config, "to_dict", None)
        if callable(to_dict):
            try:
                config_payload = to_dict()
            except Exception:
                config_payload = repr(config)
        else:
            config_payload = repr(config)
        load_kwargs = dict(getattr(self, "_model_init_kwargs", {}) or {})
        load_kwargs.pop("device_map", None)
        source_stat = None
        try:
            stat = os.stat(resolved_archive_file)
            source_stat = [stat.st_size, stat.st_mtime_ns]
        except OSError:
            pass
        payload = {
            "source": os.path.realpath(model_local_path),
            "archive": [os.path.realpath(resolved_archive_file), source_stat],
            "class": (
                f"{model_cls.__module__}.{model_cls.__qualname__}"
                if model_cls is not None
                else None
            ),
            "config": config_payload,
            "load_kwargs": load_kwargs,
        }
        return hashlib.sha256(_conversion_stable_json(payload).encode("utf-8")).hexdigest()[:16]

    def _register_conversion_lease(self, *, key: tuple, path: str) -> None:
        leases = getattr(self, "_conversion_leases", None)
        if leases is None:
            leases = {}
            self._conversion_leases = leases
        if key in leases:
            return
        leases[key] = weakref.finalize(self, _release_conversion, key, path)

    def configure_active_source_staging(
        self,
        root: str,
        *,
        provenance: Dict[str, Any],
    ) -> None:
        """Stage active decoder/MTP shards on fast local storage on demand."""

        if not isinstance(root, str) or not root or not os.path.isabs(root):
            raise ValueError("LazyTurtle active source staging requires an absolute root")
        if not isinstance(provenance, dict) or not provenance:
            raise ValueError("LazyTurtle active source staging requires provenance")
        os.makedirs(root, exist_ok=True)
        if os.path.islink(root) or not os.path.isdir(root):
            raise ValueError("LazyTurtle active source staging root is unsafe")
        with self._lock:
            if self._active_source_root not in {None, root}:
                raise ValueError("LazyTurtle active source staging root changed")
            if (
                self._active_source_provenance is not None
                and self._active_source_provenance != provenance
            ):
                raise ValueError("LazyTurtle active source provenance changed")
            self._active_source_root = root
            self._active_source_provenance = copy.deepcopy(provenance)

    @contextmanager
    def suspend_active_source_staging(self):
        """Read the authoritative checkpoint directly for one bounded scope.

        Active-source staging is useful while quantization repeatedly accesses
        one decoder layer, but final serialization walks every retained native
        tensor exactly once.  Copying each multi-gigabyte source shard into a
        layer-scoped staging directory during that walk can consume nearly an
        entire second model's worth of fast storage.  Suspending the cache is
        safe because the configured checkpoint remains authoritative and the
        staging tree contains no unique state.
        """

        with self._lock:
            root = self._active_source_root
            self._active_source_root = None
        try:
            yield
        finally:
            with self._lock:
                if self._active_source_root is not None:
                    raise RuntimeError(
                        "LazyTurtle active source staging changed while suspended"
                    )
                self._active_source_root = root

    @staticmethod
    def _active_source_scope(module_path: Optional[str]) -> Optional[str]:
        if not isinstance(module_path, str):
            return None
        match = re.match(r"^(?:model\.)?layers\.(\d+)(?:\.|$)", module_path)
        if match is not None:
            return f"base-{int(match.group(1)):06d}"
        match = re.match(r"^mtp\.(\d+)(?:\.|$)", module_path)
        if match is not None:
            return f"mtp-{int(match.group(1)):06d}"
        return None

    def _checkpoint_shard_path(
        self,
        shard: str,
        *,
        module_path: Optional[str],
    ) -> str:
        source_path = os.path.join(self.model_local_path, shard)
        scope = self._active_source_scope(module_path)
        root = self._active_source_root
        if root is None or scope is None:
            return source_path
        if os.path.basename(shard) != shard:
            raise ValueError("LazyTurtle checkpoint shard name is unsafe")
        scope_root = os.path.join(root, scope)
        staged_path = os.path.join(scope_root, shard)
        source_stat = os.stat(source_path, follow_symlinks=True)
        with self._lock:
            os.makedirs(scope_root, exist_ok=True)
            if os.path.islink(scope_root) or not os.path.isdir(scope_root):
                raise RuntimeError("LazyTurtle active source scope is unsafe")
            try:
                staged_stat = os.stat(staged_path, follow_symlinks=False)
            except FileNotFoundError:
                staged_stat = None
            if staged_stat is not None:
                if not os.path.isfile(staged_path) or os.path.islink(staged_path):
                    raise RuntimeError("LazyTurtle staged source shard is unsafe")
                if staged_stat.st_size != source_stat.st_size:
                    raise RuntimeError("LazyTurtle staged source shard size differs")
                return staged_path

            descriptor, temporary = tempfile.mkstemp(
                prefix=f".{shard}.", suffix=".tmp", dir=scope_root
            )
            try:
                with open(source_path, "rb", buffering=0) as source, os.fdopen(
                    descriptor, "wb", buffering=0
                ) as target:
                    shutil.copyfileobj(source, target, length=32 * 1024 * 1024)
                    target.flush()
                    os.fsync(target.fileno())
                if os.stat(temporary).st_size != source_stat.st_size:
                    raise RuntimeError("LazyTurtle staged source shard was truncated")
                os.chmod(temporary, 0o644)
                os.replace(temporary, staged_path)
                directory = os.open(scope_root, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(directory)
                finally:
                    os.close(directory)
            except BaseException:
                try:
                    os.unlink(temporary)
                except FileNotFoundError:
                    pass
                raise
        return staged_path

    def prune_active_source_scope_through(
        self, namespace: str, layer_index: int
    ) -> None:
        """Delete staged shards only after the matching output is durable."""

        root = self._active_source_root
        if root is None:
            return
        if namespace not in {"base", "mtp"}:
            raise ValueError("LazyTurtle active source namespace is invalid")
        with self._lock:
            for entry in os.scandir(root):
                match = re.fullmatch(rf"{namespace}-(\d{{6}})", entry.name)
                if match is None or int(match.group(1)) > layer_index:
                    continue
                if entry.is_symlink() or not entry.is_dir(follow_symlinks=False):
                    raise RuntimeError("LazyTurtle active source scope is unsafe")
                shutil.rmtree(entry.path)

    def prune_active_source_through(self, layer_index: int) -> None:
        self.prune_active_source_scope_through("base", layer_index)

    @classmethod
    def maybe_create(
        cls,
        *,
        model_local_path: Optional[str],
        config: Any,
        model_init_kwargs: Optional[Dict[str, Any]] = None,
        module_tree: Optional[Any] = None,
        hf_conversion_map_reversed: Optional[Any] = None,
        target_model: Optional[nn.Module] = None,
        offload_path: Optional[str] = None,
    ) -> Optional["LazyTurtle"]:
        if not model_local_path or not os.path.isdir(model_local_path):
            return None

        try:
            return cls(
                model_local_path=model_local_path,
                config=config,
                model_init_kwargs=model_init_kwargs,
                module_tree=module_tree,
                hf_conversion_map_reversed=hf_conversion_map_reversed,
                target_model=target_model,
                offload_path=offload_path,
            )
        except Exception as exc:
            # Every caller treats `None` as a hard failure ("can't open model
            # path ... for offload_to_disk"), so swallowing the construction
            # error only replaced the real cause with a misleading one. Surface
            # it with the path and the original exception chained.
            raise RuntimeError(
                f"LazyTurtle: cannot open `{model_local_path}` as a lazy checkpoint source: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

    def eval(self) -> "LazyTurtle":
        return self

    def _prepare_native_fp32_slots(self, target_model, target_submodule, module_path, *, recurse=True):
        from ..nn_modules.qlinear import BaseQuantLinear
        from .model import _native_fp32_checkpoint_names

        names = self._native_fp32_names.get(target_model)
        if names is None:
            if not (getattr(target_model, "_keep_in_fp32_modules", None)
                    or getattr(target_model, "_keep_in_fp32_modules_strict", None)):
                self._native_fp32_names[target_model] = frozenset()
                return
            dtype = self._model_init_kwargs.get("dtype", self._model_init_kwargs.get("torch_dtype"))
            if dtype in (None, "auto"):
                dtype = getattr(target_model, "dtype", None)
                if dtype is None:
                    dtype = next((value.dtype for value in target_model.parameters() if value.is_floating_point()), None)
            names = frozenset(_native_fp32_checkpoint_names(target_model, dtype))
            self._native_fp32_names[target_model] = names
        if not names:
            return

        # Resolve the root's policy once, but check current owners after packed
        # modules replace dense linears. Packed payloads retain their own ABI.
        modules = target_submodule.named_modules() if recurse else [("", target_submodule)]
        for relative, module in modules:
            prefix = ".".join(part for part in (module_path, relative) if part)
            slots = {**module._parameters, **module._buffers}
            selected = [(name, value) for name, value in slots.items()
                        if (f"{prefix}.{name}" if prefix else name) in names
                        and isinstance(value, torch.Tensor) and value.is_floating_point()]
            if not selected:
                continue
            ancestors = [target_model]
            if prefix:
                ancestors.extend(target_model.get_submodule(".".join(prefix.split(".")[:end]))
                                 for end in range(1, len(prefix.split(".")) + 1))
            if any(isinstance(owner, BaseQuantLinear) or getattr(owner, "MODEL_DTYPE_BUFFERS", None) is not None
                   for owner in ancestors):
                continue
            for name, value in selected:
                if value.dtype != torch.float32:
                    converted = value.to(dtype=torch.float32)
                    if name in module._parameters:
                        converted = nn.Parameter(converted, requires_grad=value.requires_grad)
                        converted.__dict__.update(value.__dict__)
                        module.register_parameter(name, converted)
                    else:
                        persistent = name not in module._non_persistent_buffers_set
                        module.register_buffer(name, converted, persistent=persistent)

    def materialize_submodule(
        self,
        *,
        target_model: torch.nn.Module,
        target_submodule: torch.nn.Module,
        device: torch.device,
        non_blocking: bool = False,
        module_path: Optional[str] = None,
        recurse: bool = True,
        tie_weights: bool = True,
        show_progress: bool = True,
        skip_module_types: tuple[type, ...] = (),
    ) -> torch.nn.Module:
        module_path = _resolve_qualified_name(
            target_model, target_submodule, module_path
        )

        # Build only the ancestor chain plus the descendant subtree for the target
        # module. _resolve_prefer_transposed_hint only needs these entries, so a full
        # target_model.named_modules() scan is avoided on every materialize call.
        modules_by_name: Optional[Dict[str, torch.nn.Module]] = None
        if module_path is not None:
            modules_by_name = {"": target_model}
            parts = module_path.split(".")
            for i in range(len(parts)):
                prefix = ".".join(parts[: i + 1])
                try:
                    modules_by_name[prefix] = target_model.get_submodule(prefix)
                except (AttributeError, IndexError, KeyError):
                    break
            modules_by_name[module_path] = target_submodule
            if recurse:
                for subname, submod in target_submodule.named_modules():
                    full_name = ".".join(part for part in (module_path, subname) if part)
                    modules_by_name[full_name] = submod
        elif recurse:
            modules_by_name = dict(target_model.named_modules())

        with self._lock:
            loaded_entries = self._copy_checkpoint_tensors_into_submodule(
                target_model=target_model,
                target_submodule=target_submodule,
                module_path=module_path,
                device=device,
                recurse=recurse,
                non_blocking=non_blocking,
                modules_by_name=modules_by_name,
                show_progress=show_progress,
                skip_module_types=skip_module_types,
            )
        if tie_weights and loaded_entries > 0 and hasattr(target_model, "tie_weights"):
            # Re-apply the pairs this checkpoint really ties. Calling
            # `tie_weights()` here recomputes the mapping from the wrapper
            # config and ties an untied `lm_head` to the embedding (#4799).
            retie_tied_weights(target_model)
        return target_submodule

    def _convert_checkpoint_source_to_safetensors(
        self,
        *,
        model_local_path: str,
        target_model: Optional[nn.Module],
    ) -> str:
        from .model import get_checkpoints

        _, resolved_archive_file, _ = get_checkpoints(
            model_local_path,
            extensions=list(self._FALLBACK_CHECKPOINT_EXTENSIONS),
            possible_model_basenames=["model", "pytorch_model"],
        )
        root = self._conversion_root_for(target_model)
        digest = self._conversion_cache_digest(
            model_local_path=model_local_path,
            resolved_archive_file=resolved_archive_file,
            target_model=target_model,
        )
        key = (root, digest)
        # Keep the process id in the name so two processes loading the same
        # source never share a directory that one of them may delete.
        path = os.path.join(root, f"{self._TEMPDIR_PREFIX}{os.getpid()}-{digest}")

        def _convert(staging_dir: str) -> None:
            # Keep a last-resort interpreter-exit cleanup in addition to the
            # refcounted lease, so a crash in an unrelated finalizer cannot
            # strand a model-sized directory.
            atexit.register(shutil.rmtree, path, ignore_errors=True)
            log.info(
                "LazyTurtle: no safetensors found under `%s`; converting `%s` into cached safetensors at `%s`.",
                model_local_path,
                resolved_archive_file,
                path,
            )
            self._export_checkpoint_to_safetensors(
                model_local_path=model_local_path,
                target_model=target_model,
                output_dir=staging_dir,
            )

        _acquire_conversion(key=key, path=path, convert=_convert)
        self._register_conversion_lease(key=key, path=path)
        return path

    def _export_checkpoint_to_safetensors(
        self,
        *,
        model_local_path: str,
        target_model: Optional[nn.Module],
        output_dir: str,
    ) -> None:
        model_cls = type(target_model) if target_model is not None else None
        if model_cls is None or not callable(getattr(model_cls, "from_pretrained", None)):
            raise TypeError("LazyTurtle: transformers-based fallback requires a target model class with from_pretrained().")

        load_kwargs = dict(self._model_init_kwargs)
        load_kwargs.pop("device_map", None)
        # The temporary safetensors export needs a full CPU materialization pass,
        # not the shell/offload settings used by the lazy runtime itself.
        load_kwargs["low_cpu_mem_usage"] = False

        loaded_model = None
        try:
            try:
                loaded_model = model_cls.from_pretrained(
                    model_local_path,
                    config=copy.deepcopy(self.config),
                    **load_kwargs,
                )
            except TypeError:
                loaded_model = model_cls.from_pretrained(
                    model_local_path,
                    **load_kwargs,
                )

            if not callable(getattr(loaded_model, "save_pretrained", None)):
                raise TypeError(
                    f"LazyTurtle: `{model_cls.__name__}` does not provide save_pretrained(), "
                    "cannot convert checkpoint via transformers full-model load."
                )
            loaded_model.save_pretrained(output_dir, safe_serialization=True)
        finally:
            if loaded_model is not None:
                del loaded_model
            gc.collect()

    def _resolve_checkpoint_source(
        self,
        *,
        model_local_path: str,
        target_model: Optional[nn.Module],
    ) -> tuple[str, Dict[str, str]]:
        try:
            weight_map = self._load_weight_map(model_local_path)
            return model_local_path, weight_map
        except FileNotFoundError:
            # Keep the fast path untouched for native safetensors models and only
            # pay the conversion cost when the local checkpoint is pickle-based.
            tempdir = self._convert_checkpoint_source_to_safetensors(
                model_local_path=model_local_path,
                target_model=target_model,
            )
            weight_map = self._load_weight_map(tempdir)
            return tempdir, weight_map

    def _checkpoint_has_parameter(self, parameter_name: str) -> Optional[bool]:
        """Return whether the checkpoint stores one runtime parameter name."""

        if "." not in parameter_name:
            return None
        module_path, rel_name = parameter_name.rsplit(".", 1)
        try:
            source_name, expert_index, split_index, split_dim = self._resolve_checkpoint_tensor_source(
                module_path, rel_name
            )
        except Exception:  # pragma: no cover - defensive: exotic alias tables
            return None
        if expert_index is not None or split_index is not None or split_dim is not None:
            # A fused/sliced source is not a plain parameter of this module.
            return None
        return source_name is not None

    def _checkpoint_parameters_equal(
        self,
        target_name: str,
        source_name: str,
    ) -> Optional[bool]:
        """Compare two runtime parameter names in the checkpoint, if both exist.

        A checkpoint that stores a separate `lm_head.weight` with values
        different from the embedding carries a real head; tying it would replace
        that head. Values are compared in row chunks so a large vocabulary does
        not have to be materialized twice.
        """

        if "." not in target_name or "." not in source_name:
            return None
        target_module, target_rel = target_name.rsplit(".", 1)
        source_module, source_rel = source_name.rsplit(".", 1)
        try:
            target_checkpoint, target_expert, target_split, target_dim = self._resolve_checkpoint_tensor_source(
                target_module, target_rel
            )
            source_checkpoint, source_expert, source_split, source_dim = self._resolve_checkpoint_tensor_source(
                source_module, source_rel
            )
        except Exception:  # pragma: no cover - defensive: exotic alias tables
            return None
        if (
            target_checkpoint is None
            or source_checkpoint is None
            or target_expert is not None
            or source_expert is not None
            or target_split is not None
            or source_split is not None
            or target_dim is not None
            or source_dim is not None
        ):
            return None
        target_shard = self._weight_map.get(target_checkpoint)
        source_shard = self._weight_map.get(source_checkpoint)
        if target_shard is None or source_shard is None:
            return None
        try:
            with safe_open(
                self._checkpoint_shard_path(target_shard, module_path=target_module),
                framework="pt",
                device="cpu",
            ) as target_handle, safe_open(
                self._checkpoint_shard_path(source_shard, module_path=source_module),
                framework="pt",
                device="cpu",
            ) as source_handle:
                return tensors_equal_in_chunks(
                    target_handle.get_slice(target_checkpoint),
                    source_handle.get_slice(source_checkpoint),
                )
        except Exception:  # pragma: no cover - defensive: unreadable shard
            return None

    def has_checkpoint_tensor(
        self,
        *,
        target_model: nn.Module,
        target_submodule: nn.Module,
        rel_name: str = "weight",
        module_path: Optional[str] = None,
    ) -> bool:
        """Return whether the checkpoint owns `rel_name` for one shell submodule.

        This resolves the same runtime-to-checkpoint aliases as the
        materializers but never loads a tensor, so callers can decide whether a
        lazily loaded module has an independent source weight at all. A tied
        embedding model omits `lm_head.weight` from the checkpoint, which is
        exactly the case the shell cannot discover through parameter identity.
        """

        path = _resolve_qualified_name(
            target_model, target_submodule, module_path
        )
        with self._lock:
            source_name, _expert_index, _split_index, _split_dim = (
                self._resolve_checkpoint_tensor_source(path, rel_name)
            )
            return source_name is not None

    def checkpoint_tensors_for_submodule(
        self,
        *,
        target_model: nn.Module,
        target_submodule: nn.Module,
        recurse: bool = False,
        module_path: Optional[str] = None,
    ) -> Dict[str, torch.Tensor]:
        """Load checkpoint tensors for one shell submodule without mutating it."""

        path = _resolve_qualified_name(
            target_model, target_submodule, module_path
        )
        with self._lock:
            tensors = self._load_checkpoint_tensors_for_module_path(
                module_path=path,
                recurse=recurse,
            )

            # Floatx checkpoints commonly keep a packed ``weight`` and its
            # scale as direct leaves of the source projection. When the HF
            # shell renames that projection (for example DeepSeek-V4
            # ``gate_proj`` -> ``w1``), resolving only the runtime module
            # prefix yields no tensors even though per-parameter resolution
            # succeeds. Resolve the raw source weight explicitly so the auto
            # decoder sees the packed representation.
            if "weight" not in tensors:
                self._load_fused_mx_weight_tensors(path, tensors)
            if "weight" not in tensors:
                source_name, expert_index, split_index, split_dim = self._resolve_checkpoint_tensor_source(
                    path,
                    "weight",
                )
                if (
                    source_name is not None
                    and expert_index is None
                    and split_index is None
                    and split_dim is None
                ):
                    raw_names = [source_name]
                    if source_name.endswith(".weight"):
                        source_prefix = source_name[:-len(".weight")]
                        for suffix in (
                            "scale",
                            "scale_inv",
                            "scale_2",
                            "weight_scale",
                            "weight_scale_inv",
                            "weight_scale_2",
                        ):
                            candidate = f"{source_prefix}.{suffix}"
                            if candidate in self._weight_map:
                                raw_names.append(candidate)

                    grouped_names: Dict[str, list[str]] = {}
                    for raw_name in raw_names:
                        shard = self._weight_map.get(raw_name)
                        if shard is not None:
                            grouped_names.setdefault(shard, []).append(raw_name)

                    for shard, names in grouped_names.items():
                        shard_path = self._checkpoint_shard_path(
                            shard, module_path=path
                        )
                        with safe_open(shard_path, framework="pt", device="cpu") as handler:
                            for raw_name in names:
                                if raw_name == source_name:
                                    tensors["weight"] = handler.get_tensor(raw_name)
                                    continue
                                leaf_name = raw_name.rsplit(".", 1)[-1]
                                tensors[leaf_name] = handler.get_tensor(raw_name)
                elif source_name is not None:
                    # Defused experts have no direct checkpoint prefix. Reuse
                    # the ordinary materializer's fused slicing/transpose rules
                    # when reloading a dense source for an inline tier upgrade.
                    shard_path = self._checkpoint_shard_path(
                        self._weight_map[source_name], module_path=path
                    )
                    with safe_open(shard_path, framework="pt", device="cpu") as handler:
                        raw_weight = handler.get_tensor(source_name)
                        if not raw_weight.is_floating_point() or raw_weight.element_size() < 2:
                            raise RuntimeError(
                                f"Fused quantization source requires dense weights: {source_name}"
                            )
                        weight = self._transform_checkpoint_tensor(
                            raw_weight,
                            expert_index=expert_index,
                            split_index=split_index,
                            split_dim=split_dim,
                            expected_shape=tuple(target_submodule.weight.shape),
                            prefer_transposed=self._resolve_prefer_transposed_hint(
                                target_model=target_model,
                                module_path=path,
                                rel_name="weight",
                                modules_by_name={
                                    prefix: target_model.get_submodule(prefix)
                                    for prefix in (
                                        ".".join(path.split(".")[:count])
                                        for count in range(1, len(path.split(".")) + 1)
                                    )
                                },
                            ),
                        )
                        if weight is None:
                            raise RuntimeError(
                                f"Fused quantization source shape mismatch: {source_name} -> {path}"
                            )
                        tensors["weight"] = weight.clone()

            # A defused expert bias lives on the fused checkpoint projection
            # (``gate_up_proj_bias`` / ``down_proj_bias``) rather than under the
            # per-expert module prefix, so resolve it like the fused weight.
            if (
                "bias" not in tensors
                and getattr(target_submodule, "bias", None) is not None
            ):
                source_name, expert_index, split_index, split_dim = (
                    self._resolve_checkpoint_tensor_source(path, "bias")
                )
                if source_name is not None:
                    with safe_open(
                        self._checkpoint_shard_path(
                            self._weight_map[source_name], module_path=path
                        ),
                        framework="pt",
                        device="cpu",
                    ) as handler:
                        raw_bias = handler.get_tensor(source_name)
                    bias = self._transform_checkpoint_tensor(
                        raw_bias,
                        expert_index=expert_index,
                        split_index=split_index,
                        split_dim=split_dim,
                        expected_shape=tuple(target_submodule.bias.shape),
                    )
                    if bias is None:
                        raise RuntimeError(
                            f"Fused quantization source shape mismatch: "
                            f"{source_name} -> {path}.bias"
                        )
                    tensors["bias"] = bias

            # Normalize the direct ``.scale`` spelling used by native
            # DeepSeek-V4 checkpoints to the names consumed by GPTQModel's
            # generic floatx decoder. Preserve the source spelling too for
            # provenance/debug reports.
            companion_aliases = {
                "scale": "weight_scale",
                "scale_inv": "weight_scale_inv",
                "scale_2": "weight_scale_2",
            }
            for source_leaf, decoder_leaf in companion_aliases.items():
                if source_leaf in tensors and decoder_leaf not in tensors:
                    tensors[decoder_leaf] = tensors[source_leaf]

            return tensors

    def checkpoint_source_aliases(self, runtime_name: str) -> tuple[str, ...]:
        """Return every source-checkpoint spelling of one runtime tensor name.

        Exposes the same runtime -> checkpoint alias chain the materializers use
        (declared renamings, the reversed Hugging Face conversion map,
        base-model-prefix variants and one-to-one converter aliases) so a caller
        can decide whether a source index entry belongs to the loaded model
        without loading it (#5029).
        """

        if not isinstance(runtime_name, str) or not runtime_name:
            return ()
        with self._lock:
            return tuple(self._all_runtime_to_checkpoint_candidates(runtime_name))

    def sync_all_meta(
        self,
        *,
        shell_model: nn.Module,
        require_class_match: bool = True,
        verify_shapes: bool = True,
        tie_after: bool = True,
        skip_module_types: tuple[type, ...] = (),
    ) -> int:
        del require_class_match, verify_shapes

        materialized = 0
        param_cache: Dict[tuple[str, torch.dtype, bool], nn.Parameter] = {}
        buffer_cache: Dict[tuple[str, torch.dtype], torch.Tensor] = {}
        modules = list(shell_model.named_modules())
        progress = log.pb(range(len(modules))).manual().set(show_left_steps=False)
        progress.title(f"Syncing lazy checkpoint writes ({len(modules)} modules)")
        progress.subtitle("Preparing module writes")
        progress.draw(force=True)
        # Large MoE shells can contain tens of thousands of leaf modules. A
        # pair of logbar redraws for every leaf makes Docker JSON logging the
        # dominant cost even though most packed shells have no native META
        # tensor to restore. Keep roughly 200 visible checkpoints while still
        # visiting and validating every module.
        progress_interval = max(1, len(modules) // 200)

        try:
            with self._lock, torch.inference_mode():
                self._prepare_native_fp32_slots(shell_model, shell_model, "")
                for idx, (qname, shell_sub) in enumerate(modules):
                    if isinstance(shell_sub, skip_module_types):
                        continue
                    module_label = qname or "<root>"
                    draw_progress = (
                        idx % progress_interval == 0
                        or idx + 1 == len(modules)
                    )
                    if draw_progress:
                        progress.current_iter_step = idx
                        progress.subtitle(
                            f"Writing {module_label} ({idx + 1}/{len(modules)})"
                        )
                        progress.draw()
                    synced = self._materialize_direct_meta_tensors(
                        shell_sub=shell_sub,
                        module_path=qname,
                        param_cache=param_cache,
                        buffer_cache=buffer_cache,
                    )
                    materialized += synced
                    if draw_progress:
                        progress.current_iter_step = idx + 1
                        progress.subtitle(
                            f"Wrote {module_label} (+{synced}, total {materialized})"
                        )
                        progress.draw()
        finally:
            progress.close()

        if tie_after and hasattr(shell_model, "tie_weights"):
            try:
                # Re-apply only the pairs the checkpoint really ties; a
                # composite wrapper's default flag must not replace a distinct
                # `lm_head` (#4799).
                retie_tied_weights(shell_model)
                log.info("Module: Re-tied embedding weights on shell model after lazy sync")
            except Exception as exc:
                log.info(f"Module: tie_weights failed: {exc}")

        log.info("Module: Total direct tensors materialized from lazy checkpoint source: %s", materialized)
        return materialized

    def materialize_direct_meta_tensors(
        self,
        *,
        target_model: nn.Module,
        target_submodule: nn.Module,
        device: Optional[torch.device] = None,
        module_path: Optional[str] = None,
    ):
        """Materialize only direct meta params/buffers for one shell submodule."""

        if device is not None:
            device = as_torch_device(device)
            if device.type == "meta":
                raise ValueError("materialize_direct_meta_tensors() does not support meta target devices.")

        path = _resolve_qualified_name(
            target_model, target_submodule, module_path
        )
        with self._lock, torch.inference_mode():
            self._prepare_native_fp32_slots(target_model, target_submodule, path, recurse=False)
            self._materialize_direct_meta_tensors(
                shell_sub=target_submodule,
                module_path=path,
                param_cache={},
                buffer_cache={},
                device=device,
            )
            direct_buffers = dict(target_submodule.named_buffers(recurse=False))
            nonpersistent = getattr(
                target_submodule,
                "_non_persistent_buffers_set",
                set(),
            )
            # Non-persistent buffers are absent from the checkpoint, so the
            # recursive path rebuilds them from a constructor template whenever
            # they are meta or not on the requested device. Match that here
            # instead of only rebuilding meta tensors.
            restore_device = device
            if restore_device is None:
                # A materialized direct parameter anchors this module's
                # execution device before any init-only buffer does.
                resolved = next(
                    (
                        param.device
                        for param in target_submodule.parameters(recurse=False)
                        if not _is_meta_tensor(param)
                    ),
                    None,
                )
                if resolved is None:
                    resolved = next(
                        (
                            buffer.device
                            for buffer in direct_buffers.values()
                            if not _is_meta_tensor(buffer)
                        ),
                        None,
                    )
                restore_device = resolved if resolved is not None else torch.device("cpu")
            missing_nonpersistent_buffers = [
                (name, name)
                for name, buffer in direct_buffers.items()
                if name in nonpersistent
                and (_is_meta_tensor(buffer) or buffer.device != restore_device)
            ]
            if missing_nonpersistent_buffers:
                self._restore_missing_nonpersistent_buffers(
                    target_model=target_model,
                    target_submodule=target_submodule,
                    t_bufs=direct_buffers,
                    missing_nonpersistent_buffers=missing_nonpersistent_buffers,
                    device=restore_device,
                )
            return target_submodule

    def _load_weight_map(self, model_local_path: str) -> Dict[str, str]:
        from .model import get_checkpoints

        is_sharded, resolved_archive_file, _ = get_checkpoints(
            model_local_path,
            extensions=[".safetensors"],
            possible_model_basenames=["model", "pytorch_model"],
        )

        if is_sharded:
            with open(resolved_archive_file, encoding="utf-8") as fp:
                index = json.load(fp)
            weight_map = index.get("weight_map", {})
            if not isinstance(weight_map, dict) or not weight_map:
                raise ValueError(f"Invalid safetensors index: {resolved_archive_file}")
            # Shard names are later joined to an output directory. Reject an
            # absolute or `..` entry here so every consumer sees a contained
            # relative name; HF blob symlinks are resolved by the reader.
            for filename in weight_map.values():
                validate_relative_checkpoint_path(filename, kind="checkpoint weight_map shard")
            return {str(name): str(filename) for name, filename in weight_map.items()}

        shard_name = os.path.basename(resolved_archive_file)
        with safe_open(resolved_archive_file, framework="pt", device="cpu") as handler:
            keys = list(handler.keys())
        if not keys:
            raise ValueError(f"No tensors found in safetensors file: {resolved_archive_file}")
        return {str(name): shard_name for name in keys}

    @staticmethod
    def _join_tensor_name(module_path: str, rel_name: str) -> str:
        if not module_path:
            return rel_name
        if not rel_name:
            return module_path
        return f"{module_path}.{rel_name}"

    @staticmethod
    def _coerce_patterns(patterns: Any) -> list[str]:
        if isinstance(patterns, str):
            return [patterns]
        if isinstance(patterns, (list, tuple)):
            return [pattern for pattern in patterns if isinstance(pattern, str)]
        return []

    @classmethod
    def _extract_weight_renaming_patterns(cls, entry: Any) -> Optional[tuple[str, str]]:
        operations = getattr(entry, "operations", None)
        if operations:
            # LazyTurtle only needs reversible key renames here, not tensor ops.
            return None

        source_patterns = getattr(entry, "_original_source_patterns", getattr(entry, "source_patterns", None))
        target_patterns = getattr(entry, "_original_target_patterns", getattr(entry, "target_patterns", None))
        source_patterns = cls._coerce_patterns(source_patterns)
        target_patterns = cls._coerce_patterns(target_patterns)
        if len(source_patterns) != 1 or len(target_patterns) != 1:
            return None
        return source_patterns[0], target_patterns[0]

    @classmethod
    def _extract_weight_converter_patterns(cls, entry: Any) -> Optional[tuple[list[str], list[str], list[Any]]]:
        operations = getattr(entry, "operations", None)
        if not operations:
            return None

        source_patterns = getattr(entry, "_original_source_patterns", getattr(entry, "source_patterns", None))
        target_patterns = getattr(entry, "_original_target_patterns", getattr(entry, "target_patterns", None))
        source_patterns = cls._coerce_patterns(source_patterns)
        target_patterns = cls._coerce_patterns(target_patterns)
        if not source_patterns or not target_patterns:
            return None
        return source_patterns, target_patterns, list(operations)

    @classmethod
    def _normalize_runtime_to_checkpoint_renamings(cls, raw_aliases: Optional[Any]) -> tuple[_LazyWeightRenaming, ...]:
        renamings: list[_LazyWeightRenaming] = []
        if raw_aliases is None:
            return ()

        if isinstance(raw_aliases, dict):
            # Backward compatibility for older runtime->checkpoint prefix maps.
            for runtime_prefix, checkpoint_prefix in raw_aliases.items():
                if not isinstance(runtime_prefix, str) or not isinstance(checkpoint_prefix, str):
                    continue
                runtime_prefix = runtime_prefix.strip(".")
                checkpoint_prefix = checkpoint_prefix.strip(".")
                if not runtime_prefix:
                    continue
                renamings.append(_LazyWeightRenaming(runtime_prefix, checkpoint_prefix))
            return tuple(renamings)

        if not isinstance(raw_aliases, (list, tuple)):
            return ()

        for entry in raw_aliases:
            patterns = cls._extract_weight_renaming_patterns(entry)
            if patterns is None:
                continue
            # New path: consume reversed WeightRenaming-style entries directly.
            runtime_pattern, checkpoint_pattern = patterns
            renamings.append(
                _LazyWeightRenaming(
                    runtime_pattern,
                    checkpoint_pattern,
                    index_offset=int(getattr(entry, "index_offset", 0) or 0),
                    scope_prefix=getattr(entry, "scope_prefix", None),
                    base_model_prefix=getattr(entry, "base_model_prefix", None),
                )
            )

        return tuple(renamings)

    @classmethod
    def _normalize_runtime_to_checkpoint_converters(cls, raw_aliases: Optional[Any]) -> tuple[_LazyWeightConverter, ...]:
        converters: list[_LazyWeightConverter] = []
        if raw_aliases is None or isinstance(raw_aliases, dict) or not isinstance(raw_aliases, (list, tuple)):
            return ()

        for entry in raw_aliases:
            if isinstance(entry, _LazyWeightConverter):
                converters.append(entry)
                continue

            patterns = cls._extract_weight_converter_patterns(entry)
            if patterns is None:
                continue
            runtime_patterns, checkpoint_patterns, operations = patterns
            converters.append(_LazyWeightConverter(runtime_patterns, checkpoint_patterns, operations))

        return tuple(converters)

    @classmethod
    def _iter_hf_conversion_pairs(cls, conversion_mapping: Optional[Any]) -> Iterable[tuple[str, str]]:
        if isinstance(conversion_mapping, dict):
            for checkpoint_pattern, runtime_prefix in conversion_mapping.items():
                if isinstance(checkpoint_pattern, str) and isinstance(runtime_prefix, str):
                    yield checkpoint_pattern, runtime_prefix
            return

        if not isinstance(conversion_mapping, (list, tuple)):
            return

        for entry in conversion_mapping:
            patterns = cls._extract_weight_renaming_patterns(entry)
            if patterns is not None:
                yield patterns

    @classmethod
    def reverse_hf_conversion_map(cls, conversion_mapping: Optional[Any]) -> Optional[list[_LazyWeightRenaming | _LazyWeightConverter]]:
        """Invert HF checkpoint conversion entries for LazyTurtle lookup."""
        reversed_map: list[_LazyWeightRenaming | _LazyWeightConverter] = []
        if isinstance(conversion_mapping, dict):
            for checkpoint_pattern, runtime_prefix in cls._iter_hf_conversion_pairs(conversion_mapping):
                reversed_map.append(_LazyWeightRenaming(runtime_prefix, checkpoint_pattern))
            return reversed_map or None

        if not isinstance(conversion_mapping, (list, tuple)):
            return None

        for entry in conversion_mapping:
            converter_patterns = cls._extract_weight_converter_patterns(entry)
            if converter_patterns is not None:
                checkpoint_patterns, runtime_patterns, operations = converter_patterns
                reversed_map.append(_LazyWeightConverter(runtime_patterns, checkpoint_patterns, operations))
                continue

            renaming_patterns = cls._extract_weight_renaming_patterns(entry)
            if renaming_patterns is None:
                continue
            checkpoint_pattern, runtime_prefix = renaming_patterns
            reversed_map.append(
                _LazyWeightRenaming(
                    runtime_prefix,
                    checkpoint_pattern,
                    index_offset=-int(getattr(entry, "offset", 0) or 0),
                    scope_prefix=getattr(entry, "scope_prefix", None),
                    base_model_prefix=getattr(entry, "base_model_prefix", None),
                )
            )
        return reversed_map or None

    @classmethod
    def convert_hf_checkpoint_key(
        cls,
        key: str,
        conversion_mapping: Optional[Any],
        *,
        to_runtime: bool = False,
    ) -> str:
        """Apply one reversible key rename from a model's HF conversion map."""
        if to_runtime:
            conversion_mapping = cls.reverse_hf_conversion_map(conversion_mapping)

        for renaming in cls._normalize_runtime_to_checkpoint_renamings(conversion_mapping):
            converted, _ = renaming.rename_source_key(key)
            if converted != key:
                return converted
        return key

    @classmethod
    def _hf_conversion_lookup_keys(
        cls,
        *,
        target_model: Optional[nn.Module] = None,
        model_type: Optional[str] = None,
    ) -> tuple[str, ...]:
        """Ordered keys for the transformers checkpoint-conversion registry.

        Transformers registers some mappings under the config ``model_type`` and
        others under the model class name (for example ``GPTNeoXForCausalLM``
        owns the ``embed_out.`` -> ``lm_head.`` rename). Config ``architectures``
        carries the same class names for checkpoints that were saved with them.
        """
        config = getattr(target_model, "config", None)
        # An explicit definition alias wins, then the config ``model_type``.
        # Some Transformers 5.22 maps are registered under the class name only
        # (for example GPT-NeoX), so the model class and ``config.architectures``
        # are queried as additional keys.
        candidates: list[Any] = [model_type, getattr(config, "model_type", None)]
        if target_model is not None:
            candidates.append(type(target_model).__name__)
        architectures = getattr(config, "architectures", None)
        if isinstance(architectures, (list, tuple)):
            candidates.extend(architectures)

        keys: list[str] = []
        for candidate in candidates:
            if isinstance(candidate, str) and candidate and candidate not in keys:
                keys.append(candidate)
        return tuple(keys)

    @classmethod
    def infer_hf_conversion_map_reversed(
        cls,
        *,
        target_model: Optional[nn.Module] = None,
        model_type: Optional[str] = None,
    ) -> Optional[Any]:
        lookup_keys = cls._hf_conversion_lookup_keys(target_model=target_model, model_type=model_type)
        get_checkpoint_conversion_mapping = None
        try:
            conversion_mapping_module = import_module("transformers.conversion_mapping")
        except Exception:
            conversion_mapping_module = None
        if conversion_mapping_module is not None:
            get_checkpoint_conversion_mapping = getattr(
                conversion_mapping_module,
                "get_checkpoint_conversion_mapping",
                None,
            )
        if not callable(get_checkpoint_conversion_mapping):
            get_checkpoint_conversion_mapping = None

        root_lookup_key = None
        reversed_map = cls.reverse_hf_conversion_map(getattr(target_model, "_checkpoint_conversion_mapping", None))
        if reversed_map is None and lookup_keys and get_checkpoint_conversion_mapping is not None:
            for lookup_key in lookup_keys:
                reversed_map = cls.reverse_hf_conversion_map(get_checkpoint_conversion_mapping(lookup_key))
                if reversed_map is not None:
                    root_lookup_key = lookup_key
                    break

        if target_model is None:
            return reversed_map
        scoped = cls._scoped_submodule_renamings(
            target_model,
            get_checkpoint_conversion_mapping,
            root_lookup_key=root_lookup_key,
        )
        if scoped:
            # Submodule-scoped rules rewrite runtime names first; the top-level
            # rules then map the result to the checkpoint namespace.
            reversed_map = scoped + list(reversed_map or ())
        return reversed_map

    @classmethod
    def _scoped_submodule_renamings(
        cls,
        target_model: nn.Module,
        get_checkpoint_conversion_mapping,
        *,
        root_lookup_key: Optional[str] = None,
    ) -> list[_LazyWeightRenaming]:
        """Reverse the conversion maps Transformers applies inside nested submodules.

        Transformers' ``get_model_conversion_mapping`` looks up every
        ``PreTrainedModel`` submodule by class name first and then by its
        ``config.model_type``, and scopes the resulting transforms to that
        submodule (for example the ``lfm3`` map rewrites
        ``self_attn.gate_proj`` inside ``model.language_model`` and the
        ``lfm3_vl_vision`` map rewrites ``patchifier``/``q_layernorm`` inside
        ``model.vision_tower``). LazyTurtle must resolve checkpoint names the
        same way or those weights stay on the meta device.

        Each rule keeps the submodule prefix on the renamed key and applies the
        map's pattern to the remainder, mirroring
        ``WeightTransform._scoped_match``. Only 1:1 renames are scoped;
        LazyTurtle cannot replay tensor operations per key.
        """

        if get_checkpoint_conversion_mapping is None or not isinstance(target_model, nn.Module):
            return []

        base_model_prefix = getattr(target_model, "base_model_prefix", None)
        if not isinstance(base_model_prefix, str):
            base_model_prefix = ""

        seen_identifiers: dict[str, list[str]] = defaultdict(list)
        if root_lookup_key:
            # The root model's map is applied unscoped by
            # `infer_hf_conversion_map_reversed`; mark the identifier it was
            # found under so nested modules do not duplicate the same rules.
            seen_identifiers[root_lookup_key].append("")
        root_class = type(target_model).__name__
        renamings: list[_LazyWeightRenaming] = []

        for module_name, submodule in target_model.named_modules():
            class_name = type(submodule).__name__
            if not module_name or class_name == root_class:
                continue
            config = getattr(submodule, "config", None)
            model_type = getattr(config, "model_type", None) if config is not None else None

            def claimed(identifier: str) -> bool:
                # An ancestor's unscoped transforms already cover this subtree.
                return any(
                    seen == "" or module_name.startswith(seen + ".")
                    for seen in seen_identifiers[identifier]
                )

            if claimed(class_name):
                continue
            conversions = get_checkpoint_conversion_mapping(class_name)
            found_via_class = conversions is not None
            if not found_via_class:
                # Class-specific maps take priority; only deduplicate
                # `model_type` hits the way Transformers does.
                if model_type and claimed(model_type):
                    continue
                if model_type is not None:
                    conversions = get_checkpoint_conversion_mapping(model_type)
            if conversions is None:
                continue

            scope_prefix = module_name.removeprefix(base_model_prefix) if base_model_prefix else module_name
            scope_prefix = scope_prefix.removeprefix(".")
            for entry in conversions:
                patterns = cls._extract_weight_renaming_patterns(entry)
                if patterns is None:
                    continue
                checkpoint_pattern, runtime_pattern = patterns
                renamings.append(
                    _LazyWeightRenaming(
                        runtime_pattern,
                        checkpoint_pattern,
                        index_offset=-int(getattr(entry, "offset", 0) or 0),
                        scope_prefix=scope_prefix,
                        base_model_prefix=base_model_prefix or None,
                    )
                )
            seen_identifiers[class_name].append(module_name)
            if not found_via_class and model_type:
                seen_identifiers[model_type].append(module_name)

        return renamings

    @staticmethod
    def _parse_module_spec(module_spec: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Split one module-tree token into ordered aliases and `:flag` suffixes."""

        parts = module_spec.split(":") if isinstance(module_spec, str) else [str(module_spec)]
        aliases = tuple(alias for alias in parts[0].split("|") if alias) if parts else (str(module_spec),)
        if not aliases:
            aliases = (str(module_spec),)
        flags = tuple(part for part in parts[1:] if part)
        return aliases, flags

    @staticmethod
    def _expand_path_aliases(path_aliases: tuple[tuple[str, ...], ...]) -> tuple[tuple[str, ...], ...]:
        """Expand a sequence of aliased path segments into every concrete path variant."""

        paths: list[tuple[str, ...]] = [()]
        for segment_aliases in path_aliases:
            next_paths: list[tuple[str, ...]] = []
            for prefix in paths:
                for alias in segment_aliases:
                    candidate = prefix + (alias,)
                    if candidate not in next_paths:
                        next_paths.append(candidate)
            paths = next_paths
        return tuple(paths)

    @classmethod
    def _iter_module_tree_variants(cls, module_tree: Optional[Any]) -> tuple[list[Any], ...]:
        if not isinstance(module_tree, list):
            return ()
        if module_tree and all(isinstance(item, (list, tuple)) for item in module_tree):
            return tuple(list(item) for item in module_tree)
        return (list(module_tree),)

    @classmethod
    def _build_moe_alias_specs(cls, module_tree: Optional[Any]) -> tuple[tuple[tuple[str, ...], ...], tuple[_MoEAliasSpec, ...]]:
        """Extract runtime/checkpoint MoE aliases directly from the model definition's `module_tree`."""

        if not isinstance(module_tree, list):
            return (), ()

        layer_prefixes: list[tuple[str, ...]] = []
        specs: list[_MoEAliasSpec] = []
        seen_specs: set[
            tuple[
                tuple[str, ...],
                tuple[tuple[str, ...], ...],
                tuple[str, ...],
                tuple[tuple[str, ...], ...],
                tuple[tuple[tuple[str, ...], ...], ...],
            ]
        ] = set()

        def walk(node: Any, path: tuple[Any, ...], moe_root: Optional[tuple[tuple[str, ...], ...]]) -> None:
            if isinstance(node, dict):
                for raw_key, value in node.items():
                    if raw_key == "#":
                        walk(value, path + ("#",), moe_root)
                        continue
                    if not isinstance(raw_key, str):
                        continue
                    aliases, flags = cls._parse_module_spec(raw_key)
                    next_path = path + (aliases,)
                    next_moe_root = next_path if "moe" in flags and moe_root is None else moe_root
                    walk(value, next_path, next_moe_root)
                return

            if isinstance(node, (tuple, list)) and all(isinstance(item, str) for item in node):
                if moe_root is None or "#" not in path:
                    return

                placeholder_index = path.index("#")
                experts_path_aliases = tuple(path[:placeholder_index])
                grouped: Dict[int, list[tuple[str, ...]]] = {}
                for raw_leaf in node:
                    leaf_aliases, flags = cls._parse_module_spec(raw_leaf)
                    group_index = 0
                    for flag in flags:
                        if flag.isdigit():
                            group_index = int(flag)
                            break
                    grouped.setdefault(group_index, []).append(leaf_aliases)

                if not grouped:
                    return

                leaf_alias_groups = tuple(tuple(grouped[group]) for group in sorted(grouped))
                runtime_root_path = tuple(segment[0] for segment in moe_root)
                runtime_experts_path = tuple(segment[0] for segment in experts_path_aliases)
                runtime_leaf_groups = tuple(
                    tuple(leaf_aliases[0] for leaf_aliases in group)
                    for group in leaf_alias_groups
                )
                root_alias_paths = cls._expand_path_aliases(moe_root)
                expert_alias_paths = cls._expand_path_aliases(experts_path_aliases)
                spec_key = (
                    runtime_root_path,
                    root_alias_paths,
                    runtime_experts_path,
                    expert_alias_paths,
                    leaf_alias_groups,
                )
                if spec_key in seen_specs:
                    return
                seen_specs.add(spec_key)
                specs.append(
                    _MoEAliasSpec(
                        runtime_root_path=runtime_root_path,
                        root_alias_paths=root_alias_paths,
                        runtime_experts_path=runtime_experts_path,
                        expert_alias_paths=expert_alias_paths,
                        runtime_leaf_groups=runtime_leaf_groups,
                        leaf_alias_groups=leaf_alias_groups,
                    )
                )
                return

            if isinstance(node, (tuple, list)):
                for item in node:
                    walk(item, path, moe_root)

        for tree_variant in cls._iter_module_tree_variants(module_tree):
            layer_prefix: list[str] = []
            for item in tree_variant:
                if item == "#":
                    break
                if isinstance(item, str):
                    layer_prefix.append(item.split(":", 1)[0])
            if layer_prefix:
                prefix_tuple = tuple(layer_prefix)
                if prefix_tuple not in layer_prefixes:
                    layer_prefixes.append(prefix_tuple)

            found_hash = False
            for item in tree_variant:
                if item == "#":
                    found_hash = True
                    continue
                if not found_hash:
                    continue
                walk(item, (), None)

        return tuple(layer_prefixes), tuple(specs)

    def _split_layer_relative_path(self, name: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Return `(layer_prefix_with_index, relative_parts)` for a runtime or checkpoint tensor path."""

        parts = tuple(part for part in name.split(".") if part)
        prefixes = getattr(self, "_module_tree_layer_prefixes", ()) or ()
        for prefix in prefixes:
            if not prefix:
                continue
            max_start = len(parts) - len(prefix)
            for start in range(max_start + 1):
                end = start + len(prefix)
                if parts[start:end] != prefix:
                    continue
                if end >= len(parts) or not parts[end].isdigit():
                    continue
                return parts[start : end + 1], parts[end + 1 :]
        return (), parts

    @staticmethod
    def _fallback_layer_key(name: str) -> Optional[str]:
        """Infer a layer key from a checkpoint path without `module_tree` prefixes."""

        parts = tuple(part for part in name.split(".") if part)
        for index in range(1, len(parts)):
            if parts[index].isdigit() and parts[index - 1] in _LAYER_CONTAINER_SEGMENTS:
                return ".".join(parts[: index + 1])
        return None

    def checkpoint_layer_key(self, name: str) -> Optional[str]:
        """Return the layer that owns checkpoint tensor `name`, if any.

        Tensors that are not owned by a layer (embeddings, the language
        model head, model-level norms, ...) return `None` and are ignored by the
        shard-layout check.
        """

        layer_head, _ = self._split_layer_relative_path(name)
        if layer_head:
            return ".".join(layer_head)
        return self._fallback_layer_key(name)

    def checkpoint_shard_layer_groups(self) -> Dict[str, frozenset[str]]:
        """Map every checkpoint shard to the layers whose tensors it stores."""

        groups: Dict[str, set[str]] = {}
        for tensor_name, shard_name in self._weight_map.items():
            bucket = groups.setdefault(shard_name, set())
            layer_key = self.checkpoint_layer_key(tensor_name)
            if layer_key is not None:
                bucket.add(layer_key)
        return {shard_name: frozenset(layer_keys) for shard_name, layer_keys in groups.items()}

    def warn_if_checkpoint_shards_are_not_layerwise(self) -> None:
        """Warn once per process when a shard stores tensors from several layers.

        LazyTurtle is only used by the quantization offload path, so this check
        intentionally stays out of the inference load path. The warning is
        advisory: a failure while inspecting the index must never disable lazy
        loading.
        """

        global _NON_LAYERWISE_SHARD_WARNING_EMITTED

        try:
            shard_groups = self.checkpoint_shard_layer_groups()
        except Exception as exc:  # never let an advisory break lazy loading
            log.debug("LazyTurtle: checkpoint shard-layout check skipped: %s", exc)
            return

        multi_layer_shards = {
            shard_name: layer_keys
            for shard_name, layer_keys in shard_groups.items()
            if len(layer_keys) > 1
        }
        if not multi_layer_shards:
            return

        with _NON_LAYERWISE_SHARD_WARNING_LOCK:
            if _NON_LAYERWISE_SHARD_WARNING_EMITTED:
                return
            _NON_LAYERWISE_SHARD_WARNING_EMITTED = True

        example_shard, example_layers = max(
            multi_layer_shards.items(),
            key=lambda item: len(item[1]),
        )

        log.warning(
            "LazyTurtle: loading this checkpoint for quantization, but its shards are not layer-wise: "
            "%s. The same shard is re-opened and its header re-parsed once per layer it "
            "holds, while its tensor data is read once; re-shard so each layer has its "
            "own file to avoid the repeated header I/O.",
            self._format_shard_layout_detail(
                shard_groups=shard_groups,
                multi_layer_shards=multi_layer_shards,
                example_shard=example_shard,
                example_layer_count=len(example_layers),
            ),
        )

    @staticmethod
    def _format_shard_layout_detail(
        *,
        shard_groups: Dict[str, frozenset[str]],
        multi_layer_shards: Dict[str, frozenset[str]],
        example_shard: str,
        example_layer_count: int,
    ) -> str:
        """Describe the offending shards, keeping the count grammar-correct."""

        if len(shard_groups) == 1:
            return f"`{example_shard}` holds {example_layer_count} model layers"
        verb = "holds" if len(multi_layer_shards) == 1 else "hold"
        return (
            f"{len(multi_layer_shards)} of {len(shard_groups)} safetensors files {verb} multiple "
            f"model layers (e.g. `{example_shard}` holds {example_layer_count})"
        )

    def _module_tree_name_aliases(self, name: str) -> list[str]:
        """Generate checkpoint-name candidates from MoE aliases declared in `module_tree`."""

        if not self._moe_alias_specs or not name:
            return []

        layer_head, rel_parts = self._split_layer_relative_path(name)
        if not rel_parts:
            return []

        aliases: list[str] = []
        seen = {name}

        for spec in self._moe_alias_specs:
            if tuple(rel_parts[: len(spec.runtime_root_path)]) == spec.runtime_root_path:
                tail = rel_parts[len(spec.runtime_root_path) :]
                for root_alias in spec.root_alias_paths:
                    alias = ".".join(layer_head + root_alias + tail)
                    if alias not in seen:
                        seen.add(alias)
                        aliases.append(alias)

            if len(rel_parts) < len(spec.runtime_experts_path) + 2:
                continue
            if tuple(rel_parts[: len(spec.runtime_experts_path)]) != spec.runtime_experts_path:
                continue

            expert_index = rel_parts[len(spec.runtime_experts_path)]
            runtime_leaf = rel_parts[len(spec.runtime_experts_path) + 1]
            if not expert_index.isdigit():
                continue

            for group_index, runtime_group in enumerate(spec.runtime_leaf_groups):
                if runtime_leaf not in runtime_group:
                    continue
                leaf_index = runtime_group.index(runtime_leaf)
                tail = rel_parts[len(spec.runtime_experts_path) + 2 :]
                for expert_alias_path in spec.expert_alias_paths:
                    for leaf_alias in spec.leaf_alias_groups[group_index][leaf_index]:
                        alias = ".".join(layer_head + expert_alias_path + (expert_index, leaf_alias) + tail)
                        if alias not in seen:
                            seen.add(alias)
                            aliases.append(alias)
                break

        return aliases

    @staticmethod
    def _candidate_module_paths(module_path: str, *, allow_empty: bool = False) -> list[str]:
        """Return progressively stripped module path aliases for checkpoint lookup."""

        if not module_path:
            return [""]

        parts = module_path.split(".")
        candidates: list[str] = []
        for drop_count in range(len(parts) + 1):
            candidate = ".".join(parts[drop_count:])
            if not candidate and not allow_empty:
                continue
            if candidate in candidates:
                continue
            candidates.append(candidate)
        return candidates

    def _runtime_to_checkpoint_alias_candidates(self, name: str) -> list[str]:
        """Return `name` plus the result of applying runtime->checkpoint renamings once.

        This handles model families whose execution shell layout does not match
        the serialized checkpoint layout. For example, Qwen2-VL runs with
        `model.language_model.layers.0...` in memory while the checkpoint stores
        the same tensors as `model.layers.0...`.
        """

        if not name:
            return [name]

        candidates: list[str] = []
        seen: set[str] = set()
        base_prefix = self._base_model_prefix

        def add(candidate: str) -> None:
            if candidate and candidate not in seen:
                seen.add(candidate)
                candidates.append(candidate)

        def add_with_base_prefix_variants(candidate: str) -> None:
            add(candidate)
            if not base_prefix:
                return
            prefix = f"{base_prefix}."
            if candidate.startswith(prefix):
                stripped = candidate[len(prefix):]
                add(stripped)
            else:
                add(f"{prefix}{candidate}")

        # Start with the runtime name as-is plus its base-prefix variant so
        # rules authored in bare namespaces (e.g. `layers.*`) can still match
        # shell paths rooted at `model.layers.*`, and vice versa.
        add_with_base_prefix_variants(name)

        # Apply the reversed HF renaming chain once in both directions:
        # 1) declared order
        # 2) reverse order
        #
        # Some model families (e.g. DeepSeek-V4) build a runtime key through
        # multiple forward renamings where a generic rule runs before a more
        # specific one. Inversion must therefore also try the opposite order
        # to recover checkpoint keys reliably.
        initial_candidates = list(candidates)

        def apply_chain(name_in: str, renamings: list[_LazyWeightRenaming]) -> None:
            states: list[str] = [name_in]
            seen_states: set[str] = {name_in}
            add_with_base_prefix_variants(name_in)
            for renaming in renamings:
                current_states = list(states)
                for state in current_states:
                    renamed, _ = renaming.rename_source_key(state)
                    if renamed == state or renamed in seen_states:
                        continue
                    seen_states.add(renamed)
                    states.append(renamed)
                    add_with_base_prefix_variants(renamed)

        forward_chain = list(self._runtime_to_checkpoint_renamings)
        reverse_chain = list(reversed(self._runtime_to_checkpoint_renamings))
        for candidate in initial_candidates:
            apply_chain(candidate, forward_chain)
            apply_chain(candidate, reverse_chain)

        # Some Qwen4 text checkpoints store PLE tensors at the model root even
        # though the runtime module lives inside its decoder layer.
        for candidate in tuple(candidates):
            root_alias = self._qwen4_exp_root_checkpoint_alias(candidate)
            if root_alias is not None:
                add(root_alias)

        # DeepSeek-V4 has two overlapping conversion rules for the indexer:
        # the generic rule swaps `indexer.compressor` with
        # `compressor.indexer`, while the leaf rule renames `wq_b` to
        # `q_b_proj`.  Applying either rule independently (or in either
        # declared order) misses the checkpoint spelling used by the model:
        # `indexer.compressor.wq_b`.  Add the composed form explicitly so
        # lazy lookup follows the same model-specific compatibility aliases
        # as the eager Transformers loader.
        for candidate in tuple(candidates):
            deepseek_v4_alias = self._deepseek_v4_compressor_indexer_alias(candidate)
            if deepseek_v4_alias is not None:
                add(deepseek_v4_alias)
        return candidates

    def _deepseek_v4_compressor_indexer_alias(self, name: str) -> Optional[str]:
        """Map the nested DeepSeek-V4 indexer projection to its checkpoint key."""

        if self._model_type != "deepseek_v4":
            return None

        marker = ".compressor.indexer.q_b_proj."
        if marker not in name:
            return None
        return name.replace(marker, ".indexer.compressor.wq_b.", 1)

    def _qwen4_exp_root_checkpoint_alias(self, name: str) -> Optional[str]:
        """Map a layer-local Qwen4 PLE tensor to its root checkpoint key."""

        if getattr(self.config, "model_type", None) not in {"qwen4_exp", "qwen4_exp_text"}:
            return None

        parts = name.split(".")
        for index, part in enumerate(parts[:-3]):
            if (
                part != "layers"
                or index + 4 >= len(parts)
                or not parts[index + 1].isdigit()
                or parts[index + 2 : index + 4] != ["ple", "ple_embedding"]
            ):
                continue

            suffix = parts[index + 4 :]
            if suffix and suffix[0] == "ngram_embedding":
                # N-gram shards use model.ngram_embedding.* at checkpoint root.
                root_name = "ngram_embedding"
                suffix = suffix[1:]
            else:
                # PLE buffers use model.ple_embedding.* at checkpoint root.
                root_name = "ple_embedding"
            return ".".join(parts[:index] + [root_name] + suffix)

        return None

    def _converter_direct_alias_candidates(self, name: str) -> list[str]:
        if not name:
            return []

        candidates: list[str] = []
        for converter in self._runtime_to_checkpoint_converters:
            # This ERNIE op is many-to-many; it needs expert-index math instead
            # of a direct string rewrite.
            if "ErnieFuseAndSplitTextVisionExperts" in converter.operation_names:
                continue
            for renaming in converter.iter_direct_renamings():
                renamed, _ = renaming.rename_source_key(name)
                if renamed != name and renamed not in candidates:
                    candidates.append(renamed)
        return candidates

    def _all_runtime_to_checkpoint_candidates(self, name: str) -> list[str]:
        candidates = self._runtime_to_checkpoint_alias_candidates(name)
        for candidate in tuple(candidates):
            # Include aliases derived from simple WeightConverter entries
            # such as Transpose-backed one-to-one gate renames.
            for converted in self._converter_direct_alias_candidates(candidate):
                if converted not in candidates:
                    candidates.append(converted)
                for aliased in self._runtime_to_checkpoint_alias_candidates(converted):
                    if aliased not in candidates:
                        candidates.append(aliased)
        return candidates

    def _is_qwen4_exp_ngram_embedding(self, module_path: str, rel_name: str) -> bool:
        """Return whether this is the Qwen4 PLE n-gram embedding table."""

        config = self.config
        model_type = getattr(config, "model_type", None)
        if model_type not in {"qwen4_exp", "qwen4_exp_text"}:
            return False
        return self._join_tensor_name(module_path, rel_name).endswith(
            ".ple.ple_embedding.ngram_embedding.weight"
        )

    def _can_zero_pad_qwen4_exp_ngram_embedding(
        self,
        module_path: str,
        rel_name: str,
        source_shape: tuple[int, ...],
        target_shape: tuple[int, ...],
        concat_dim: int,
    ) -> bool:
        """Allow a shorter Qwen4 checkpoint table to keep the shell shape."""

        return (
            concat_dim == 0
            and self._is_qwen4_exp_ngram_embedding(module_path, rel_name)
            and len(source_shape) == len(target_shape)
            and source_shape[1:] == target_shape[1:]
            and source_shape[0] < target_shape[0]
        )

    def _append_qwen4_exp_ngram_padding(
        self,
        *,
        module_path: str,
        rel_name: str,
        parts: list[torch.Tensor],
        target_shape: Optional[tuple[int, ...]],
        concat_dim: int,
    ) -> bool:
        """Pad rows unused by checkpoints with fixed per-head vocab sizes.

        Current Transformers derives prime-sized heads, which can make its
        embedding shell slightly larger than an older fixed-size checkpoint.
        """

        if not parts or target_shape is None or concat_dim >= parts[0].ndim:
            return False

        source_shape = list(parts[0].shape)
        for part in parts[1:]:
            if part.ndim != len(source_shape) or any(
                left != right
                for axis, (left, right) in enumerate(zip(source_shape, part.shape))
                if axis != concat_dim
            ):
                return False
            source_shape[concat_dim] += part.shape[concat_dim]
        source_shape = tuple(source_shape)
        if not self._can_zero_pad_qwen4_exp_ngram_embedding(
            module_path,
            rel_name,
            source_shape,
            target_shape,
            concat_dim,
        ):
            return False

        padding_shape = list(target_shape)
        padding_shape[0] -= source_shape[0]
        parts.append(parts[0].new_zeros(padding_shape))
        return True

    @staticmethod
    def _fused_checkpoint_requests(
        runtime_name: str,
    ) -> list[tuple[str, Optional[int], Optional[int], Optional[int]]]:
        """Describe fused checkpoint tensors that could back one runtime tensor name.

        Each entry is `(fused_name, expert_index, split_index, split_dim)`.
        `fused_name` is expressed relative to the provided `runtime_name`.
        """

        parts = runtime_name.split(".")
        for expert_pos, part in enumerate(parts):
            if part != "experts" or expert_pos + 3 >= len(parts):
                continue
            if not parts[expert_pos + 1].isdigit():
                continue

            expert_index = int(parts[expert_pos + 1])
            proj_name = parts[expert_pos + 2]
            tensor_name = parts[expert_pos + 3]

            fused_leaf = None
            split_index = None
            split_dim = None

            if proj_name in {"gate_proj", "up_proj"}:
                split_index = 0 if proj_name == "gate_proj" else 1
                if tensor_name == "weight":
                    fused_leaf = "gate_up_proj"
                    split_dim = 1
                elif tensor_name == "bias":
                    fused_leaf = "gate_up_proj_bias"
                    split_dim = 0
            elif proj_name == "down_proj":
                if tensor_name == "weight":
                    fused_leaf = "down_proj"
                elif tensor_name == "bias":
                    fused_leaf = "down_proj_bias"

            if fused_leaf is None:
                return []

            fused_parts = parts[: expert_pos + 1] + [fused_leaf]
            candidates = [(".".join(fused_parts), expert_index, split_index, split_dim)]
            if proj_name in {"gate_proj", "up_proj"}:
                separate_leaf = proj_name if tensor_name == "weight" else f"{proj_name}_bias"
                separate_parts = parts[: expert_pos + 1] + [separate_leaf]
                candidates.append((".".join(separate_parts), expert_index, None, None))
            return candidates

        if len(parts) < 2:
            return []

        proj_name = parts[-2]
        tensor_name = parts[-1]
        if proj_name not in {"gate_proj", "up_proj"} or tensor_name not in {"weight", "bias"}:
            return []

        fused_parts = list(parts)
        fused_parts[-2] = "gate_up_proj"
        split_index = 0 if proj_name == "gate_proj" else 1
        return [(".".join(fused_parts), None, split_index, 0)]

    def _checkpoint_tensor_candidates(self, module_path: str, rel_name: str) -> list[str]:
        """Generate checkpoint key candidates for a runtime tensor without fused fallback semantics."""

        candidates: list[str] = []
        seen: set[str] = set()

        def add_candidate(candidate_name: str) -> None:
            # Keep module-tree aliases attached to the fully resolved tensor key.
            # Some HF mappings rewrite nested relative names (for example
            # `spatial_linear.ln` -> `spatial_linear.3`), so alias expansion has
            # to happen after `module_path` and `rel_name` are joined.
            if candidate_name not in seen:
                seen.add(candidate_name)
                candidates.append(candidate_name)
            for alias in self._module_tree_name_aliases(candidate_name):
                if alias in seen:
                    continue
                seen.add(alias)
                candidates.append(alias)

        for candidate_path in self._candidate_module_paths(module_path, allow_empty=True):
            for aliased_path in self._all_runtime_to_checkpoint_candidates(candidate_path):
                candidate_name = self._join_tensor_name(aliased_path, rel_name)
                for aliased_name in self._all_runtime_to_checkpoint_candidates(candidate_name):
                    add_candidate(aliased_name)

        return candidates

    @staticmethod
    def _resolve_fused_tensor_metadata_from_resolved_name(
        *,
        runtime_name: str,
        checkpoint_name: str,
    ) -> tuple[Optional[str], Optional[int], Optional[int], Optional[int]]:
        """Recover fused split metadata when aliasing already resolved a leaf to its checkpoint tensor."""

        for fused_name, expert_index, split_index, split_dim in LazyTurtle._fused_checkpoint_requests(runtime_name):
            if checkpoint_name == fused_name or checkpoint_name.endswith(f".{fused_name}"):
                return checkpoint_name, expert_index, split_index, split_dim
        return None, None, None, None

    def _resolve_checkpoint_module_path(self, module_path: str) -> str:
        """Resolve a shell module path to the checkpoint path when wrappers add extra roots."""

        candidates = self._runtime_to_checkpoint_alias_candidates(module_path)
        for aliased in tuple(candidates):
            # Apply declared runtime->checkpoint aliases before the generic
            # prefix-stripping fallback so nested shell paths such as
            # `model.language_model.layers.0` can correctly resolve to
            # checkpoint paths like `model.layers.0`.
            candidates.extend(self._module_tree_name_aliases(aliased))
            for candidate_path in self._candidate_module_paths(aliased):
                candidates.extend(self._runtime_to_checkpoint_alias_candidates(candidate_path))

        seen: set[str] = set()
        for candidate in candidates:
            if candidate in seen:
                continue
            seen.add(candidate)
            prefix = f"{candidate}."
            if any(full_name.startswith(prefix) for full_name in self._weight_map):
                return candidate
        return module_path

    def _resolve_checkpoint_tensor_name(self, module_path: str, rel_name: str) -> str:
        """Resolve a tensor name against checkpoint paths declared by `module_tree` and shell path prefixes."""

        full_name = self._join_tensor_name(module_path, rel_name)
        for candidate in self._checkpoint_tensor_candidates(module_path, rel_name):
            # `_resolve_checkpoint_tensor_name()` is intentionally limited to
            # direct checkpoint keys; fused tensors are source-level fallbacks.
            if candidate in self._weight_map and self._resolve_fused_tensor_metadata_from_resolved_name(
                runtime_name=full_name,
                checkpoint_name=candidate,
            )[0] is None:
                return candidate
        return full_name

    def _checkpoint_indices_for_wildcard_pattern(self, wildcard_name: str) -> list[int]:
        aliases = self._all_runtime_to_checkpoint_candidates(wildcard_name)
        indices: set[int] = set()
        for alias in aliases:
            # HF expert mappings use one `*` for the expert index.
            pattern = "^" + re.escape(alias).replace(r"\*", r"(\d+)") + "$"
            compiled = re.compile(pattern)
            for checkpoint_name in self._weight_map:
                match = compiled.match(checkpoint_name)
                if match is not None:
                    indices.add(int(match.group(1)))
        return sorted(indices)

    def _resolve_ernie_text_vision_expert_tensor_name(
        self,
        module_path: str,
        rel_name: str,
    ) -> tuple[Optional[str], Optional[int], Optional[int], Optional[int]]:
        combined_name = self._join_tensor_name(module_path, rel_name)
        for converter in self._runtime_to_checkpoint_converters:
            if "ErnieFuseAndSplitTextVisionExperts" not in converter.operation_names:
                continue

            target_count = len(converter.source_patterns)
            if target_count == 0:
                continue

            for modality_index, runtime_pattern in enumerate(converter.source_patterns):
                marker = ".experts."
                if marker not in runtime_pattern:
                    continue
                modality_prefix = runtime_pattern.split(marker, 1)[0]
                runtime_marker = f"{modality_prefix}.experts."
                marker_index = combined_name.find(runtime_marker)
                if marker_index < 0:
                    continue

                prefix = combined_name[:marker_index]
                suffix = combined_name[marker_index + len(runtime_marker):]
                expert_index_text, sep, leaf_name = suffix.partition(".")
                if not sep or not expert_index_text.isdigit():
                    continue

                runtime_expert_index = int(expert_index_text)
                source_pattern = None
                if leaf_name.startswith("gate_proj."):
                    source_pattern = next(
                        (pattern for pattern in converter.target_patterns if ".gate_proj." in pattern),
                        None,
                    )
                elif leaf_name.startswith("up_proj."):
                    source_pattern = next(
                        (pattern for pattern in converter.target_patterns if ".up_proj." in pattern),
                        None,
                    )
                elif leaf_name.startswith("down_proj."):
                    source_pattern = next(
                        (pattern for pattern in converter.target_patterns if ".down_proj." in pattern),
                        None,
                    )
                if source_pattern is None or "*" not in source_pattern:
                    continue

                wildcard_name = f"{prefix}{source_pattern}"
                source_indices = self._checkpoint_indices_for_wildcard_pattern(wildcard_name)
                if not source_indices:
                    continue

                # HF splits the original expert list into text and vision halves
                # before fusing gate/up. Map the runtime modality-local index
                # back to the original checkpoint expert index.
                chunk_size = (len(source_indices) + target_count - 1) // target_count
                source_position = modality_index * chunk_size + runtime_expert_index
                if source_position >= len(source_indices):
                    continue

                checkpoint_expert_index = source_indices[source_position]
                checkpoint_name = f"{prefix}{source_pattern.replace('*', str(checkpoint_expert_index))}"
                for candidate in self._all_runtime_to_checkpoint_candidates(checkpoint_name):
                    if candidate in self._weight_map:
                        return candidate, None, None, None

        return None, None, None, None

    def _resolve_converter_tensor_source(
        self,
        module_path: str,
        rel_name: str,
    ) -> tuple[Optional[str], Optional[int], Optional[int], Optional[int]]:
        combined_name = self._join_tensor_name(module_path, rel_name)

        # Converter patterns may reference fused runtime names (e.g. `experts.gate_up_proj`)
        # while the shell path is already defused (`experts.<idx>.gate_proj.weight`).
        # Build both candidates so reversed conversion rules can still resolve to
        # checkpoint keys such as `experts.*.w1.weight / w3.weight / w2.weight`.
        runtime_candidates: list[tuple[str, Optional[int], Optional[int], Optional[int]]] = [
            (combined_name, None, None, None)
        ]
        for fused_rel_name, expert_index, split_index, split_dim in self._fused_checkpoint_requests(rel_name):
            fused_name = self._join_tensor_name(module_path, fused_rel_name)
            fused_candidate = (fused_name, expert_index, split_index, split_dim)
            if fused_candidate not in runtime_candidates:
                runtime_candidates.append(fused_candidate)
        # The expert index may be part of module_path, so inspect the full tensor name too.
        for fused_name, expert_index, split_index, split_dim in self._fused_checkpoint_requests(combined_name):
            fused_candidate = (fused_name, expert_index, split_index, split_dim)
            if fused_candidate not in runtime_candidates:
                runtime_candidates.append(fused_candidate)

        for converter in self._runtime_to_checkpoint_converters:
            if "ErnieFuseAndSplitTextVisionExperts" in converter.operation_names:
                continue

            for source_index, runtime_pattern in enumerate(converter.source_patterns):
                for runtime_name, fused_expert_index, fused_split_index, fused_split_dim in runtime_candidates:
                    selected_source_index = source_index
                    if len(converter.target_patterns) == 1:
                        checkpoint_pattern = converter.target_patterns[0]
                    elif (
                        len(converter.source_patterns) == 1
                        and fused_split_index is not None
                        and fused_split_index < len(converter.target_patterns)
                    ):
                        # Reversed merge+concat style mappings (e.g. DeepSeek-V4
                        # w1/w3 -> gate_up_proj) expose one runtime fused source
                        # pattern and multiple checkpoint targets. Use the defused
                        # split index (gate=0, up=1) to pick the right checkpoint
                        # pattern for the current leaf tensor.
                        selected_source_index = fused_split_index
                        checkpoint_pattern = converter.target_patterns[fused_split_index]
                    elif source_index < len(converter.target_patterns):
                        checkpoint_pattern = converter.target_patterns[source_index]
                    else:
                        continue

                    renamed, matched_pattern = _LazyWeightRenaming(
                        runtime_pattern,
                        checkpoint_pattern,
                    ).rename_source_key(runtime_name)
                    if matched_pattern is None or renamed == runtime_name:
                        continue

                    split_index = None
                    split_dim = None
                    resolved_expert_index = None
                    if len(converter.target_patterns) == 1:
                        # One checkpoint tensor can hold every expert and both gate/up projections.
                        resolved_expert_index = fused_expert_index
                        split_index = fused_split_index
                        split_dim = fused_split_dim

                    chunk_operation = next(
                        (
                            operation
                            for operation in converter.operations
                            if type(operation).__name__ == "Chunk"
                        ),
                        None,
                    )
                    if chunk_operation is not None and len(converter.source_patterns) > 1:
                        # Chunk converters share one checkpoint tensor across
                        # multiple runtime tensors; preserve the selected slice.
                        split_index = selected_source_index
                        split_dim = getattr(chunk_operation, "dim", 0)

                    interleave_operation = next(
                        (
                            operation
                            for operation in converter.operations
                            if type(operation).__name__ == "Interleave"
                        ),
                        None,
                    )
                    if interleave_operation is not None and split_dim is not None:
                        # Inkling deinterleaves w13 before selecting the gate/up slice.
                        split_dim = _SplitDimWithInterleave(
                            split_dim,
                            interleave_dim=getattr(interleave_operation, "dim", 0),
                            interleave_inverse=bool(getattr(interleave_operation, "inverse", False)),
                        )

                    renamed_variants = [renamed]
                    if "*" in renamed and fused_expert_index is not None:
                        renamed_variants.insert(0, renamed.replace("*", str(fused_expert_index), 1))
                        # The expert index is encoded in the checkpoint key, not
                        # stored as the leading axis of the checkpoint tensor.
                        resolved_expert_index = None

                    for renamed_variant in renamed_variants:
                        for candidate in self._runtime_to_checkpoint_alias_candidates(renamed_variant):
                            if self._resolve_fused_tensor_metadata_from_resolved_name(
                                runtime_name=runtime_name,
                                checkpoint_name=candidate,
                            )[0] is not None:
                                continue
                            if candidate in self._weight_map:
                                return candidate, resolved_expert_index, split_index, split_dim

        return None, None, None, None

    def _resolve_concat_checkpoint_tensor_sources(
        self,
        module_path: str,
        rel_name: str,
    ) -> Optional[tuple[list[str], int | _LazyCheckpointAssembly]]:
        """Resolve one fused runtime tensor backed by several split checkpoint tensors."""

        combined_name = self._join_tensor_name(module_path, rel_name)

        for converter in self._runtime_to_checkpoint_converters:
            operation_names = converter.operation_names
            if "Concatenate" not in operation_names and "MergeModulelist" not in operation_names:
                continue
            if len(converter.source_patterns) != 1:
                continue

            runtime_pattern = converter.source_patterns[0]
            if _LazyWeightRenaming(runtime_pattern, runtime_pattern).rename_source_key(combined_name)[1] is None:
                continue

            merge_operation = next(
                (
                    operation
                    for operation in converter.operations
                    if type(operation).__name__ == "MergeModulelist"
                ),
                None,
            )
            if merge_operation is not None:
                # MergeModulelist first stacks each wildcard source pattern by
                # expert index. A following Concatenate then joins those
                # stacked projection groups, e.g. w1/w3 -> gate_up_proj.
                source_groups: list[list[str]] = []
                for checkpoint_pattern in converter.target_patterns:
                    renamed, matched_pattern = _LazyWeightRenaming(
                        runtime_pattern,
                        checkpoint_pattern,
                    ).rename_source_key(combined_name)
                    if matched_pattern is None or renamed == combined_name or "*" not in renamed:
                        source_groups = []
                        break

                    source_indices = self._checkpoint_indices_for_wildcard_pattern(renamed)
                    if not source_indices:
                        source_groups = []
                        break

                    resolved_group: list[str] = []
                    for source_index in source_indices:
                        source_name = renamed.replace("*", str(source_index), 1)
                        resolved_name = next(
                            (
                                candidate
                                for candidate in self._all_runtime_to_checkpoint_candidates(source_name)
                                if candidate in self._weight_map
                            ),
                            None,
                        )
                        if resolved_name is None:
                            resolved_group = []
                            break
                        resolved_group.append(resolved_name)

                    if not resolved_group:
                        source_groups = []
                        break
                    source_groups.append(resolved_group)

                if source_groups:
                    group_size = len(source_groups[0])
                    if all(len(group) == group_size for group in source_groups):
                        flattened_names: list[str] = []
                        groups: list[tuple[int, ...]] = []
                        for group in source_groups:
                            start = len(flattened_names)
                            flattened_names.extend(group)
                            groups.append(tuple(range(start, len(flattened_names))))

                        concat_operation = next(
                            (
                                operation
                                for operation in converter.operations
                                if type(operation).__name__ == "Concatenate"
                            ),
                            None,
                        )
                        return flattened_names, _LazyCheckpointAssembly(
                            groups=tuple(groups),
                            merge_dim=getattr(merge_operation, "dim", 0),
                            concat_dim=(
                                getattr(concat_operation, "dim", 0)
                                if concat_operation is not None
                                else None
                            ),
                        )

                if "Concatenate" not in operation_names:
                    continue

            concat_operation = next(
                operation
                for operation in converter.operations
                if type(operation).__name__ == "Concatenate"
            )
            checkpoint_patterns = list(converter.target_patterns)
            num_shards_attribute = getattr(concat_operation, "num_shards_attribute", None)
            if len(checkpoint_patterns) == 1 and "*" in checkpoint_patterns[0] and num_shards_attribute:
                # Qwen4-Exp stores one PLE embedding as config-counted shard names.
                text_config = self.config
                get_text_config = getattr(text_config, "get_text_config", None)
                if callable(get_text_config):
                    text_config = get_text_config()
                else:
                    text_config = getattr(text_config, "text_config", text_config)
                num_shards = getattr(text_config, num_shards_attribute, None)
                if not isinstance(num_shards, int) or num_shards <= 0:
                    continue
                checkpoint_patterns = [
                    checkpoint_patterns[0].replace("*", str(index))
                    for index in range(num_shards)
                ]
            elif len(checkpoint_patterns) < 2:
                continue

            checkpoint_names = []
            for checkpoint_pattern in checkpoint_patterns:
                renamed, matched_pattern = _LazyWeightRenaming(
                    runtime_pattern,
                    checkpoint_pattern,
                ).rename_source_key(combined_name)
                if matched_pattern is None or renamed == combined_name:
                    checkpoint_names = []
                    break

                resolved_name = None
                for candidate in self._runtime_to_checkpoint_alias_candidates(renamed):
                    if candidate in self._weight_map:
                        resolved_name = candidate
                        break
                if resolved_name is None:
                    checkpoint_names = []
                    break
                checkpoint_names.append(resolved_name)

            if len(checkpoint_names) != len(checkpoint_patterns):
                continue

            concat_dim = getattr(concat_operation, "dim", 0)
            return checkpoint_names, concat_dim

        return None

    @staticmethod
    def _assembly_concat_dim(assembly: int | _LazyCheckpointAssembly) -> Optional[int]:
        if isinstance(assembly, _LazyCheckpointAssembly):
            return assembly.concat_dim
        return assembly

    @staticmethod
    def _assemble_checkpoint_tensor_parts(
        parts: list[torch.Tensor],
        assembly: int | _LazyCheckpointAssembly,
    ) -> torch.Tensor:
        """Apply ordinary concatenation or MergeModulelist-style assembly."""

        if not isinstance(assembly, _LazyCheckpointAssembly):
            return torch.cat(parts, dim=assembly).contiguous()

        merged_groups = [
            torch.stack([parts[index] for index in group], dim=assembly.merge_dim).contiguous()
            for group in assembly.groups
        ]
        if assembly.concat_dim is None:
            if len(merged_groups) != 1:
                raise ValueError("MergeModulelist assembly without Concatenate produced multiple groups")
            return merged_groups[0]
        return torch.cat(merged_groups, dim=assembly.concat_dim).contiguous()

    def _materialization_device_for_tensor(
        self,
        module_path: str,
        rel_name: str,
        default_device: torch.device,
    ) -> torch.device:
        """Prevent layer materialization from moving an excluded tensor off CPU."""

        if self.is_no_placement_tensor(module_path, rel_name):
            return torch.device("cpu")
        return as_torch_device(default_device)

    def is_no_placement_tensor(self, module_path: str, rel_name: str) -> bool:
        """Check Transformers' accelerator placement exclusions."""

        full_name = self._join_tensor_name(module_path, rel_name)
        for pattern in self._no_placement_params:
            if full_name == pattern or full_name.endswith(f".{pattern}"):
                return True
        return False

    def _resolve_direct_checkpoint_tensor_source(
        self,
        module_path: str,
        rel_name: str,
    ) -> tuple[Optional[str], Optional[int], Optional[int], Optional[int]]:
        # Reuse direct-name resolution so alias handling stays in one place.
        full_name = self._resolve_checkpoint_tensor_name(module_path, rel_name)
        if full_name in self._weight_map:
            return full_name, None, None, None
        return None, None, None, None

    def _resolve_fused_checkpoint_tensor_source(
        self,
        module_path: str,
        rel_name: str,
    ) -> tuple[Optional[str], Optional[int], Optional[int], Optional[int]]:
        # Fused fallback is separate from direct key lookup because a runtime
        # leaf like `gate_proj.weight` should keep its own logical name.
        for fused_rel_name, expert_index, split_index, split_dim in self._fused_checkpoint_requests(rel_name):
            for candidate_path in self._candidate_module_paths(module_path, allow_empty=True):
                # Text-only shells can run under `model.layers.*` while their
                # checkpoint still stores fused experts under
                # `model.language_model.layers.*`. Apply the same runtime->
                # checkpoint alias expansion here that direct tensor lookups use,
                # otherwise defused expert leaves stay on meta because
                # `gate_proj/up_proj/down_proj` never find the fused source.
                for aliased_path in self._all_runtime_to_checkpoint_candidates(candidate_path):
                    candidate_name = self._join_tensor_name(aliased_path, fused_rel_name)
                    fused_candidates = self._all_runtime_to_checkpoint_candidates(candidate_name)
                    for fused_candidate in tuple(fused_candidates):
                        for alias in self._module_tree_name_aliases(fused_candidate):
                            if alias not in fused_candidates:
                                fused_candidates.append(alias)
                    for fused_candidate in fused_candidates:
                        if fused_candidate in self._weight_map:
                            return fused_candidate, expert_index, split_index, split_dim
        return None, None, None, None

    @staticmethod
    def _slice_fused_mx_checkpoint_tensor(
        tensor: torch.Tensor,
        *,
        expert_index: Optional[int],
        split_index: Optional[int],
        split_dim: Optional[int],
    ) -> Optional[torch.Tensor]:
        """Select one expert/split from a fused MXFP4 blocks or scales tensor."""

        if expert_index is not None:
            if tensor.shape[0] <= expert_index:
                return None
            tensor = tensor[expert_index]
            if split_dim is not None and split_dim > 0:
                split_dim -= 1
        if split_index is not None and split_dim is not None:
            if tensor.shape[split_dim] % 2:
                return None
            tensor = tensor.chunk(2, dim=split_dim)[split_index]
        return tensor.contiguous()

    def _load_fused_mx_weight_tensors(
        self,
        module_path: str,
        tensors: Dict[str, torch.Tensor],
    ) -> bool:
        """Fill ``tensors`` from a defused expert's fused MXFP4 blocks/scales.

        HF GPT-OSS checkpoints store each fused expert projection as
        ``<leaf>_blocks`` (E2M1 nibbles grouped in 16-byte/32-value blocks) and
        ``<leaf>_scales`` (E8M0), not as a dense ``<leaf>`` tensor. A defused
        per-expert linear has no checkpoint prefix of its own, so the generic
        materializer cannot find its weight and the module stays on meta.
        Resolve the fused source, select the expert (and gate/up half), and
        present the packed bytes and scales in the layout the generic FP4
        decoder consumes.
        """

        combined_name = self._join_tensor_name(module_path, "weight")
        for fused_name, expert_index, split_index, split_dim in self._fused_checkpoint_requests(
            combined_name
        ):
            candidates = [fused_name]
            for alias in self._all_runtime_to_checkpoint_candidates(fused_name):
                if alias not in candidates:
                    candidates.append(alias)
            for candidate in tuple(candidates):
                for alias in self._module_tree_name_aliases(candidate):
                    if alias not in candidates:
                        candidates.append(alias)
            for candidate in candidates:
                blocks_name = f"{candidate}_blocks"
                scales_name = f"{candidate}_scales"
                if (
                    blocks_name not in self._weight_map
                    or scales_name not in self._weight_map
                ):
                    continue
                raw_tensors: Dict[str, torch.Tensor] = {}
                names_by_shard: Dict[str, list[str]] = {}
                for name in (blocks_name, scales_name):
                    names_by_shard.setdefault(self._weight_map[name], []).append(
                        name
                    )
                for shard, names in names_by_shard.items():
                    with safe_open(
                        self._checkpoint_shard_path(shard, module_path=module_path),
                        framework="pt",
                        device="cpu",
                    ) as handler:
                        for name in names:
                            raw_tensors[name] = handler.get_tensor(name)
                raw_blocks = raw_tensors[blocks_name]
                raw_scales = raw_tensors[scales_name]
                blocks = self._slice_fused_mx_checkpoint_tensor(
                    raw_blocks,
                    expert_index=expert_index,
                    split_index=split_index,
                    split_dim=split_dim,
                )
                scales = self._slice_fused_mx_checkpoint_tensor(
                    raw_scales,
                    expert_index=expert_index,
                    split_index=split_index,
                    split_dim=split_dim,
                )
                if blocks is None or scales is None or blocks.ndim < 2:
                    raise RuntimeError(
                        f"Fused MXFP4 quantization source shape mismatch: "
                        f"{blocks_name} -> {module_path}"
                    )
                # MX blocks carry 16 bytes (32 values) per block column; the
                # generic FP4 decoder consumes the packed 2-D bytes.
                tensors["weight"] = blocks.reshape(blocks.shape[0], -1)
                tensors["weight_scale"] = scales
                return True
        return False

    @staticmethod
    def _transform_checkpoint_tensor(
        tensor: torch.Tensor,
        *,
        expert_index: Optional[int],
        split_index: Optional[int],
        split_dim: Optional[int],
        expected_shape: Optional[tuple[int, ...]] = None,
        prefer_transposed: Optional[bool] = None,
    ) -> Optional[torch.Tensor]:
        """Slice fused checkpoint tensors into the tensor layout expected by the shell module."""

        interleave_dim = getattr(split_dim, "interleave_dim", None)
        interleave_inverse = bool(getattr(split_dim, "interleave_inverse", False))
        effective_split_dim = int(split_dim) if split_dim is not None else None

        def apply_interleave(candidate: torch.Tensor, dim: int) -> Optional[torch.Tensor]:
            """Apply HF's two-way Interleave operation without changing tensor shape."""
            if dim < 0:
                dim += candidate.ndim
            if dim < 0 or dim >= candidate.ndim or candidate.shape[dim] % 2:
                return None

            shape = list(candidate.shape)
            if interleave_inverse:
                shape[dim : dim + 1] = [2, shape[dim] // 2]
            else:
                shape[dim : dim + 1] = [shape[dim] // 2, 2]
            return candidate.reshape(shape).transpose(dim, dim + 1).reshape(candidate.shape).contiguous()

        # If a converter acts on the leading expert axis, it must run before
        # selecting an expert. Other dimensions can be adjusted after slicing,
        # avoiding a copy of the complete packed expert tensor.
        if expert_index is not None and interleave_dim == 0:
            tensor = apply_interleave(tensor, interleave_dim)
            if tensor is None:
                return None
            interleave_dim = None

        if expert_index is not None:
            if tensor.shape[0] <= expert_index:
                return None
            # Fused expert checkpoints store the expert axis first; peel it off before
            # reasoning about split dimensions or transpose decisions.
            tensor = tensor[expert_index].contiguous()
            # Removing the expert axis shifts positive converter dimensions left.
            if interleave_dim is not None and interleave_dim > 0:
                interleave_dim -= 1
            if effective_split_dim is not None and effective_split_dim > 0:
                effective_split_dim -= 1

        if interleave_dim is not None:
            tensor = apply_interleave(tensor, interleave_dim)
            if tensor is None:
                return None

        if expected_shape is None:
            if split_index is not None:
                if effective_split_dim is None or tensor.shape[effective_split_dim] % 2 != 0:
                    return None
                tensor = tensor.chunk(2, dim=effective_split_dim)[split_index].contiguous()
            return tensor

        expected_shape = tuple(expected_shape)

        def try_candidate(candidate: torch.Tensor, *, used_transpose: bool) -> Optional[torch.Tensor]:
            if split_index is None:
                if tuple(candidate.shape) == expected_shape:
                    return candidate.contiguous()
                return None

            preferred_dims: list[int] = []
            mapped_split_dim = effective_split_dim
            if (
                used_transpose
                and candidate.ndim == 2
                and effective_split_dim is not None
                and 0 <= effective_split_dim < 2
            ):
                # The resolver hint is expressed in the checkpoint's native layout.
                # Once we transpose a 2D candidate, the split dimension flips too.
                mapped_split_dim = 1 - effective_split_dim
            if mapped_split_dim is not None and 0 <= mapped_split_dim < candidate.ndim:
                preferred_dims.append(mapped_split_dim)
            preferred_dims.extend(dim for dim in range(candidate.ndim) if dim not in preferred_dims)

            for dim in preferred_dims:
                split_counts = []
                expected_dim = expected_shape[dim] if dim < len(expected_shape) else None
                if expected_dim:
                    inferred_split_count = candidate.shape[dim] // expected_dim
                    if (
                        inferred_split_count > 1
                        and candidate.shape[dim] % expected_dim == 0
                        and inferred_split_count not in split_counts
                    ):
                        split_counts.append(inferred_split_count)
                if 2 not in split_counts:
                    split_counts.append(2)

                for split_count in split_counts:
                    if split_index >= split_count or candidate.shape[dim] % split_count != 0:
                        continue
                    split_tensor = candidate.chunk(split_count, dim=dim)[split_index].contiguous()
                    if tuple(split_tensor.shape) == expected_shape:
                        return split_tensor

            return None

        # Some checkpoints store expert projections as (out, in) while others store
        # them as (in, out). Try one layout at a time so the transpose copy is only
        # materialized when the first candidate cannot satisfy the target shape.
        if tensor.ndim == 2 and prefer_transposed is True:
            # Honor explicit layout hints first; fall back only if shape/split checks fail.
            transposed = tensor.transpose(0, 1).contiguous()
            matched = try_candidate(transposed, used_transpose=True)
            if matched is not None:
                return matched
            return try_candidate(tensor, used_transpose=False)

        # Most checkpoint tensors already match the shell shape; avoid an eager transpose copy.
        matched = try_candidate(tensor, used_transpose=False)
        if matched is not None or tensor.ndim != 2 or tensor.shape[0] == tensor.shape[1]:
            return matched

        # Last resort for rectangular weights whose checkpoint layout is opposite of the shell.
        transposed = tensor.transpose(0, 1).contiguous()
        return try_candidate(transposed, used_transpose=True)

    @staticmethod
    def _resolve_prefer_transposed_hint(
        *,
        target_model: nn.Module,
        module_path: str,
        rel_name: str,
        modules_by_name: Dict[str, nn.Module],
    ) -> Optional[bool]:
        rel_parent, _, _leaf = rel_name.rpartition(".")
        current_path = module_path
        if rel_parent:
            current_path = LazyTurtle._join_tensor_name(module_path, rel_parent)

        # Expert containers usually expose `is_transposed`; leaf Linear modules do not.
        # Walk upward until we find the nearest owner that carries the layout hint.
        while True:
            owner = target_model if not current_path else modules_by_name.get(current_path)
            if owner is not None and hasattr(owner, "is_transposed"):
                value = getattr(owner, "is_transposed")
                if isinstance(value, bool):
                    return value

            if not current_path:
                break
            current_path = current_path.rpartition(".")[0]

        return None

    def _resolve_checkpoint_tensor_source(
        self,
        module_path: str,
        rel_name: str,
    ) -> tuple[Optional[str], Optional[int], Optional[int], Optional[int]]:
        """Resolve a target tensor name to its checkpoint source and optional fused split index."""

        # Keep the resolution order explicit: converter-specific mappings first,
        # then plain direct keys, then structural fused fallbacks.
        resolved = self._resolve_converter_tensor_source(module_path, rel_name)
        if resolved[0] is not None:
            return resolved

        resolved = self._resolve_ernie_text_vision_expert_tensor_name(module_path, rel_name)
        if resolved[0] is not None:
            return resolved

        resolved = self._resolve_direct_checkpoint_tensor_source(module_path, rel_name)
        if resolved[0] is not None:
            return resolved

        resolved = self._resolve_fused_checkpoint_tensor_source(module_path, rel_name)
        if resolved[0] is not None:
            return resolved

        # Direct-meta rematerialization often visits a leaf Linear whose relative name is
        # just `weight` / `bias`. Retry resolution with the full module path so leaf-only
        # materialization can still map back to fused expert checkpoint tensors.
        combined_name = self._join_tensor_name(module_path, rel_name)
        resolved = self._resolve_fused_checkpoint_tensor_source("", combined_name)
        if resolved[0] is not None:
            return resolved

        # A tied checkpoint may store the shared tensor under only one member of
        # the pair. Fall back to the partner of a declared tie, in either
        # direction, so the member the checkpoint omits is materialized from the
        # one it stores instead of staying on meta (#5399). The snapshot is
        # still being resolved on the first pass, so `tied_weights_keys` is unset
        # and this lookup is inert then.
        tied = getattr(self, "tied_weights_keys", None)
        for partner in _tie_partners(tied, combined_name):
            partner_module, partner_rel = partner.rsplit(".", 1)
            resolved = self._resolve_direct_checkpoint_tensor_source(
                partner_module, partner_rel
            )
            if resolved[0] is not None:
                return resolved
        return resolved

    @staticmethod
    def _materialization_issue_message(
        *,
        phase: str,
        kind: str,
        module_path: str,
        rel_name: str,
        reason: str,
        full_name: Optional[str] = None,
        source_shape: Optional[tuple[int, ...]] = None,
        target_shape: Optional[tuple[int, ...]] = None,
        expert_index: Optional[int] = None,
        split_index: Optional[int] = None,
        split_dim: Optional[int] = None,
    ) -> str:
        """Build a consistent error message for checkpoint-backed materialization failures."""

        details = []
        if full_name is not None:
            details.append(f"checkpoint={full_name}")
        if source_shape is not None:
            details.append(f"source_shape={source_shape}")
        if target_shape is not None:
            details.append(f"target_shape={target_shape}")
        if expert_index is not None:
            details.append(f"expert_index={expert_index}")
        if split_index is not None:
            details.append(f"split_index={split_index}")
        if split_dim is not None:
            details.append(f"split_dim={split_dim}")

        suffix = f" ({', '.join(details)})" if details else ""
        return (
            f"LazyTurtle: {phase} {kind} `{rel_name}` under `{module_path or '<root>'}`: "
            f"{reason}{suffix}"
        )

    def _load_checkpoint_tensors_for_module_path(
        self,
        *,
        module_path: str,
        recurse: bool,
    ) -> Dict[str, torch.Tensor]:
        """Return raw checkpoint tensors keyed by submodule-relative names."""

        resolved_module_path = self._resolve_checkpoint_module_path(module_path)
        prefix = f"{resolved_module_path}."
        grouped_names: Dict[str, list[tuple[str, str]]] = {}
        for full_name, shard in self._weight_map.items():
            if not full_name.startswith(prefix):
                continue

            rel_name = full_name[len(prefix):]
            if not rel_name:
                continue
            if not recurse and "." in rel_name:
                continue

            grouped_names.setdefault(shard, []).append((rel_name, full_name))

        tensors: Dict[str, torch.Tensor] = {}
        for shard, names in grouped_names.items():
            shard_path = self._checkpoint_shard_path(
                shard, module_path=module_path
            )
            with safe_open(shard_path, framework="pt", device="cpu") as handler:
                for rel_name, full_name in names:
                    tensors[rel_name] = handler.get_tensor(full_name)
        return tensors

    def _decode_mimo_checkpoint_tensor(
        self,
        full_name: str,
        tensor: torch.Tensor,
        *,
        target_dtype: Optional[torch.dtype],
    ) -> torch.Tensor:
        """Decode MiMo storage before shape checks and dense shell copies."""

        from .mimo import decode_mimo_weight, is_mimo_encoded_weight

        if not is_mimo_encoded_weight(self.config, full_name, tensor):
            return tensor

        def lookup(name: str) -> Optional[torch.Tensor]:
            shard = self._weight_map.get(name)
            if shard is None:
                return None
            source_path = os.path.join(self.model_local_path, shard)
            with safe_open(source_path, framework="pt", device="cpu") as handler:
                return handler.get_tensor(name)

        return decode_mimo_weight(
            self.config,
            full_name,
            tensor,
            lookup,
            target_dtype=target_dtype,
        )

    def _copy_checkpoint_tensors_into_submodule(
        self,
        *,
        target_model: nn.Module,
        target_submodule: nn.Module,
        module_path: str,
        device: torch.device,
        recurse: bool,
        non_blocking: bool,
        modules_by_name: Optional[Dict[str, nn.Module]] = None,
        show_progress: bool = True,
        skip_module_types: tuple[type, ...] = (),
    ) -> int:
        """Materialize checkpoint tensors into a shell submodule and rebuild missing init-only buffers."""

        self._prepare_native_fp32_slots(target_model, target_submodule, module_path, recurse=recurse)
        t_params = dict(target_submodule.named_parameters(recurse=recurse))
        t_bufs = dict(target_submodule.named_buffers(recurse=recurse))
        # `skip_module_types` names module classes that own a packed
        # quantization payload rather than a dense checkpoint tensor (for
        # example a `weight` buffer holding FP8 codes). Materializing those
        # leaves by checkpoint name would replace the packed payload with the
        # source tensor, so they are left exactly as their owner holds them.
        skipped_module_paths = _skipped_submodule_paths(target_submodule, skip_module_types)
        if modules_by_name is None:
            # Fall back to a full model scan when the caller has not supplied a
            # targeted ancestor+descendant map.
            modules_by_name = dict(target_model.named_modules())
        missing_nonpersistent_buffers: list[tuple[str, str]] = []

        grouped_names: Dict[str, list[tuple[str, str, str, Optional[int], Optional[int], Optional[int]]]] = {}
        concat_entries: list[tuple[str, str, list[str], int | _LazyCheckpointAssembly]] = []
        for rel_name in t_params:
            if _is_skipped_tensor_path(rel_name, skipped_module_paths):
                continue
            concat_source = self._resolve_concat_checkpoint_tensor_sources(module_path, rel_name)
            if concat_source is not None:
                full_names, concat_dim = concat_source
                concat_entries.append(("param", rel_name, full_names, concat_dim))
                continue

            full_name, expert_index, split_index, split_dim = self._resolve_checkpoint_tensor_source(module_path, rel_name)
            if full_name is None:
                continue
            shard = self._weight_map.get(full_name)
            if shard is None:
                raise RuntimeError(
                    self._materialization_issue_message(
                        phase="submodule materialization",
                        kind="param",
                        module_path=module_path,
                        rel_name=rel_name,
                        reason="checkpoint tensor mapping resolved to a missing shard",
                        full_name=full_name,
                        target_shape=tuple(t_params[rel_name].shape),
                        expert_index=expert_index,
                        split_index=split_index,
                        split_dim=split_dim,
                    )
                )
            grouped_names.setdefault(shard, []).append(("param", rel_name, full_name, expert_index, split_index, split_dim))

        for rel_name, target_buffer in list(t_bufs.items()):
            if _is_skipped_tensor_path(rel_name, skipped_module_paths):
                continue
            concat_source = self._resolve_concat_checkpoint_tensor_sources(module_path, rel_name)
            if concat_source is not None:
                full_names, concat_dim = concat_source
                concat_entries.append(("buffer", rel_name, full_names, concat_dim))
                continue

            full_name, expert_index, split_index, split_dim = self._resolve_checkpoint_tensor_source(module_path, rel_name)
            if full_name is None:
                full_name = self._resolve_checkpoint_tensor_name(module_path, rel_name)
                expert_index = None
                split_index = None
                split_dim = None
            shard = self._weight_map.get(full_name)
            if shard is None:
                t_parent, leaf = _get_parent_and_leaf_by_path(target_submodule, rel_name)
                non_persistent = leaf in getattr(t_parent, "_non_persistent_buffers_set", set())
                if non_persistent:
                    if (
                        getattr(target_buffer, "is_meta", False)
                        or target_buffer.device.type == "meta"
                        or target_buffer.device != device
                    ):
                        missing_nonpersistent_buffers.append((rel_name, leaf))
                    continue
                if getattr(target_buffer, "is_meta", False) or target_buffer.device.type == "meta":
                    if leaf in getattr(t_parent, "_buffers", {}):
                        del t_parent._buffers[leaf]
                continue
            grouped_names.setdefault(shard, []).append(("buffer", rel_name, full_name, expert_index, split_index, split_dim))

        total_entries = sum(len(entries) for entries in grouped_names.values()) + len(concat_entries)
        progress = None
        loaded_entries = 0
        if total_entries and show_progress:
            progress = log.pb(range(total_entries)).manual().set(show_left_steps=False)
            module_label = module_path or "<root>"
            progress.title(f"Loading checkpoint tensors ({total_entries})")
            progress.subtitle(f"{module_label}: 0/{total_entries}")
            progress.draw(force=True)

        try:
            with torch.inference_mode():
                for kind, rel_name, full_names, concat_dim in concat_entries:
                    if progress is not None:
                        progress.current_iter_step = loaded_entries
                        progress.subtitle(f"{rel_name}: {loaded_entries + 1}/{total_entries}")
                        progress.draw()

                    target_tensor = t_params.get(rel_name) if kind == "param" else t_bufs.get(rel_name)
                    expected_shape = tuple(target_tensor.shape) if target_tensor is not None else None
                    parts = []
                    for full_name in full_names:
                        shard = self._weight_map.get(full_name)
                        if shard is None:
                            raise RuntimeError(
                                self._materialization_issue_message(
                                    phase="submodule materialization",
                                    kind=kind,
                                    module_path=module_path,
                                    rel_name=rel_name,
                                    reason="checkpoint tensor mapping resolved to a missing shard",
                                    full_name=full_name,
                                    target_shape=expected_shape,
                                )
                            )
                        shard_path = self._checkpoint_shard_path(
                            shard, module_path=module_path
                        )
                        with safe_open(shard_path, framework="pt", device="cpu") as handler:
                            parts.append(self._decode_mimo_checkpoint_tensor(
                                full_name,
                                handler.get_tensor(full_name),
                                target_dtype=(
                                    target_tensor.dtype
                                    if target_tensor is not None else None
                                ),
                            ))

                    assembly_concat_dim = self._assembly_concat_dim(concat_dim)
                    if assembly_concat_dim is not None:
                        self._append_qwen4_exp_ngram_padding(
                            module_path=module_path,
                            rel_name=rel_name,
                            parts=parts,
                            target_shape=expected_shape,
                            concat_dim=assembly_concat_dim,
                        )
                    try:
                        tensor = self._assemble_checkpoint_tensor_parts(parts, concat_dim)
                    except Exception as exc:
                        raise RuntimeError(
                            self._materialization_issue_message(
                                phase="submodule materialization",
                                kind=kind,
                                module_path=module_path,
                                rel_name=rel_name,
                                reason=f"checkpoint tensors could not be concatenated: {exc}",
                                full_name=", ".join(full_names),
                                target_shape=expected_shape,
                            )
                        ) from exc

                    if expected_shape is not None and tuple(tensor.shape) != expected_shape:
                        raise RuntimeError(
                            self._materialization_issue_message(
                                phase="submodule materialization",
                                kind=kind,
                                module_path=module_path,
                                rel_name=rel_name,
                                reason="concatenated checkpoint tensor shape does not match target tensor",
                                full_name=", ".join(full_names),
                                source_shape=tuple(tensor.shape),
                                target_shape=expected_shape,
                            )
                        )

                    if kind == "param":
                        tensor_device = self._materialization_device_for_tensor(module_path, rel_name, device)
                        target_param = t_params.get(rel_name)
                        if target_param is None:
                            raise RuntimeError(
                                self._materialization_issue_message(
                                    phase="submodule materialization",
                                    kind=kind,
                                    module_path=module_path,
                                    rel_name=rel_name,
                                    reason="target tensor disappeared before materialization",
                                    full_name=", ".join(full_names),
                                    source_shape=tuple(tensor.shape),
                                )
                            )
                        _publish_checkpoint_param_(
                            target_submodule=target_submodule,
                            rel_name=rel_name,
                            target_param=target_param,
                            source=tensor.detach(),
                            tensor_device=tensor_device,
                            non_blocking=non_blocking,
                        )
                    else:
                        target_buffer = t_bufs.get(rel_name)
                        t_parent, leaf = _get_parent_and_leaf_by_path(target_submodule, rel_name)
                        persistent = leaf not in getattr(t_parent, "_non_persistent_buffers_set", set())
                        source = tensor.detach()
                        if target_buffer is None:
                            new_buffer = safe_move_to(source, device)
                            t_parent.register_buffer(leaf, new_buffer, persistent=persistent)
                            t_bufs[rel_name] = new_buffer
                        elif getattr(target_buffer, "is_meta", False) or target_buffer.device.type == "meta":
                            new_buffer = torch.empty_like(target_buffer, device=device)
                            new_buffer.copy_(
                                source.to(dtype=new_buffer.dtype),
                                non_blocking=(non_blocking and source.is_pinned()),
                            )
                            t_parent.register_buffer(leaf, new_buffer, persistent=persistent)
                            t_bufs[rel_name] = new_buffer
                        else:
                            if source.dtype != target_buffer.dtype:
                                source = source.to(dtype=target_buffer.dtype)
                            target_buffer.copy_(source, non_blocking=(non_blocking and source.is_pinned()))

                    loaded_entries += 1
                    if progress is not None:
                        progress.current_iter_step = loaded_entries
                        progress.draw()

                for shard, entries in grouped_names.items():
                    shard_path = self._checkpoint_shard_path(
                        shard, module_path=module_path
                    )
                    with safe_open(shard_path, framework="pt", device="cpu") as handler:
                        for kind, rel_name, full_name, expert_index, split_index, split_dim in entries:
                            if progress is not None:
                                progress.current_iter_step = loaded_entries
                                progress.subtitle(f"{rel_name}: {loaded_entries + 1}/{total_entries}")
                                progress.draw()
                            target_tensor = t_params.get(rel_name) if kind == "param" else t_bufs.get(rel_name)
                            expected_shape = tuple(target_tensor.shape) if target_tensor is not None else None
                            prefer_transposed = self._resolve_prefer_transposed_hint(
                                target_model=target_model,
                                module_path=module_path,
                                rel_name=rel_name,
                                modules_by_name=modules_by_name,
                            )
                            checkpoint_tensor = self._decode_mimo_checkpoint_tensor(
                                full_name,
                                handler.get_tensor(full_name),
                                target_dtype=(
                                    target_tensor.dtype
                                    if target_tensor is not None else None
                                ),
                            )
                            tensor = self._transform_checkpoint_tensor(
                                checkpoint_tensor,
                                expert_index=expert_index,
                                split_index=split_index,
                                split_dim=split_dim,
                                expected_shape=expected_shape,
                                prefer_transposed=prefer_transposed,
                            )
                            if tensor is None:
                                raise RuntimeError(self._materialization_issue_message(
                                    phase="submodule materialization",
                                    kind=kind,
                                    module_path=module_path,
                                    rel_name=rel_name,
                                    reason="checkpoint tensor could not be reshaped into the target layout",
                                    full_name=full_name,
                                    source_shape=tuple(checkpoint_tensor.shape),
                                    target_shape=expected_shape,
                                    expert_index=expert_index,
                                    split_index=split_index,
                                    split_dim=split_dim,
                                ))
                            if kind == "param":
                                tensor_device = self._materialization_device_for_tensor(module_path, rel_name, device)
                                target_param = t_params.get(rel_name)
                                if target_param is None:
                                    raise RuntimeError(self._materialization_issue_message(
                                        phase="submodule materialization",
                                        kind=kind,
                                        module_path=module_path,
                                        rel_name=rel_name,
                                        reason="target tensor disappeared before materialization",
                                        full_name=full_name,
                                        source_shape=tuple(tensor.shape),
                                        expert_index=expert_index,
                                        split_index=split_index,
                                        split_dim=split_dim,
                                    ))
                                if target_param.shape != tensor.shape:
                                    raise RuntimeError(self._materialization_issue_message(
                                        phase="submodule materialization",
                                        kind=kind,
                                        module_path=module_path,
                                        rel_name=rel_name,
                                        reason="target tensor shape does not match the transformed checkpoint tensor",
                                        full_name=full_name,
                                        source_shape=tuple(tensor.shape),
                                        target_shape=tuple(target_param.shape),
                                        expert_index=expert_index,
                                        split_index=split_index,
                                        split_dim=split_dim,
                                    ))
                                _publish_checkpoint_param_(
                                    target_submodule=target_submodule,
                                    rel_name=rel_name,
                                    target_param=target_param,
                                    source=tensor.detach(),
                                    tensor_device=tensor_device,
                                    non_blocking=non_blocking,
                                )
                            else:
                                target_buffer = t_bufs.get(rel_name)
                                t_parent, leaf = _get_parent_and_leaf_by_path(target_submodule, rel_name)
                                persistent = leaf not in getattr(t_parent, "_non_persistent_buffers_set", set())

                                source = tensor.detach()
                                if target_buffer is None:
                                    new_buffer = safe_move_to(source, device)
                                    t_parent.register_buffer(leaf, new_buffer, persistent=persistent)
                                    t_bufs[rel_name] = new_buffer
                                else:
                                    if tuple(target_buffer.shape) != tuple(source.shape):
                                        raise RuntimeError(self._materialization_issue_message(
                                            phase="submodule materialization",
                                            kind=kind,
                                            module_path=module_path,
                                            rel_name=rel_name,
                                            reason="target tensor shape does not match the transformed checkpoint tensor",
                                            full_name=full_name,
                                            source_shape=tuple(source.shape),
                                            target_shape=tuple(target_buffer.shape),
                                            expert_index=expert_index,
                                            split_index=split_index,
                                            split_dim=split_dim,
                                        ))

                                    if getattr(target_buffer, "is_meta", False) or target_buffer.device.type == "meta":
                                        new_buffer = torch.empty_like(target_buffer, device=device)
                                        new_buffer.copy_(
                                            source.to(dtype=new_buffer.dtype),
                                            non_blocking=(non_blocking and source.is_pinned()),
                                        )
                                        t_parent.register_buffer(leaf, new_buffer, persistent=persistent)
                                        t_bufs[rel_name] = new_buffer
                                    elif target_buffer.device != device:
                                        new_buffer = torch.empty_like(target_buffer, device=device)
                                        new_buffer.copy_(
                                            source.to(dtype=new_buffer.dtype),
                                            non_blocking=(non_blocking and source.is_pinned()),
                                        )
                                        t_parent.register_buffer(leaf, new_buffer, persistent=persistent)
                                        t_bufs[rel_name] = new_buffer
                                    else:
                                        if source.dtype != target_buffer.dtype:
                                            source = source.to(dtype=target_buffer.dtype)
                                        target_buffer.copy_(source, non_blocking=(non_blocking and source.is_pinned()))

                            loaded_entries += 1
                            if progress is not None:
                                progress.current_iter_step = loaded_entries
                                progress.draw()
        finally:
            if progress is not None:
                progress.close()

        self._restore_missing_nonpersistent_buffers(
            target_model=target_model,
            target_submodule=target_submodule,
            t_bufs=t_bufs,
            missing_nonpersistent_buffers=missing_nonpersistent_buffers,
            device=device,
        )
        return loaded_entries

    def _build_nonpersistent_buffer_template(
        self,
        *,
        owner_module: nn.Module,
        target_model: nn.Module,
    ) -> Optional[nn.Module]:
        """Construct a CPU template module for init-only buffers missing from checkpoint shards."""

        return _build_module_init_template(
            owner_module,
            fallback_config=self.config,
            target_model=target_model,
        )

    def _restore_missing_nonpersistent_buffers(
        self,
        *,
        target_model: nn.Module,
        target_submodule: nn.Module,
        t_bufs: Dict[str, torch.Tensor],
        missing_nonpersistent_buffers: list[tuple[str, str]],
        device: torch.device,
    ) -> None:
        """Restore constructor-owned buffers that are intentionally absent from checkpoints."""

        owner_templates: Dict[str, Optional[nn.Module]] = {}
        for rel_name, leaf in missing_nonpersistent_buffers:
            parent_rel_path, _, _ = rel_name.rpartition(".")
            owner_module = target_submodule if not parent_rel_path else dict(target_submodule.named_modules()).get(parent_rel_path)
            if owner_module is None:
                continue

            current_buffer = t_bufs.get(rel_name)
            if (
                current_buffer is not None
                and not getattr(current_buffer, "is_meta", False)
                and current_buffer.device.type != "meta"
            ):
                source_buffer = current_buffer.detach()
            else:
                if parent_rel_path not in owner_templates:
                    owner_templates[parent_rel_path] = self._build_nonpersistent_buffer_template(
                        owner_module=owner_module,
                        target_model=target_model,
                    )
                template = owner_templates[parent_rel_path]
                if template is None:
                    continue
                source_buffer = dict(template.named_buffers(recurse=False)).get(leaf)
                if source_buffer is None:
                    continue
                source_buffer = source_buffer.detach()

            target_dtype = source_buffer.dtype if current_buffer is None else current_buffer.dtype
            materialized = safe_move_to(source_buffer, device, dtype=target_dtype)
            owner_module.register_buffer(leaf, materialized, persistent=False)
            t_bufs[rel_name] = materialized

    def _materialize_direct_meta_tensors(
        self,
        *,
        shell_sub: nn.Module,
        module_path: str,
        param_cache: Dict[
            tuple[str, Optional[int], Optional[int], Optional[int | _LazyCheckpointAssembly], torch.dtype, bool],
            nn.Parameter,
        ],
        buffer_cache: Dict[
            tuple[str, Optional[int], Optional[int], Optional[int | _LazyCheckpointAssembly], torch.dtype],
            torch.Tensor,
        ],
        device: Optional[torch.device] = None,
    ) -> int:
        synced = 0

        with torch.inference_mode():
            for name, shell_param in dict(shell_sub.named_parameters(recurse=False)).items():
                if not _is_meta_tensor(shell_param):
                    continue

                concat_source = self._resolve_concat_checkpoint_tensor_sources(module_path, name)
                if concat_source is not None:
                    full_names, concat_dim = concat_source
                    parts = []
                    for full_name in full_names:
                        shard = self._weight_map.get(full_name)
                        if shard is None:
                            raise RuntimeError(self._materialization_issue_message(
                                phase="direct-meta sync",
                                kind="param",
                                module_path=module_path,
                                rel_name=name,
                                reason="checkpoint tensor mapping resolved to a missing shard",
                                full_name=full_name,
                                target_shape=tuple(shell_param.shape),
                            ))
                        source_path = self._checkpoint_shard_path(
                            shard, module_path=module_path
                        )
                        with safe_open(source_path, framework="pt", device="cpu") as handler:
                            parts.append(self._decode_mimo_checkpoint_tensor(
                                full_name,
                                handler.get_tensor(full_name),
                                target_dtype=shell_param.dtype,
                            ))

                    assembly_concat_dim = self._assembly_concat_dim(concat_dim)
                    if assembly_concat_dim is not None:
                        self._append_qwen4_exp_ngram_padding(
                            module_path=module_path,
                            rel_name=name,
                            parts=parts,
                            target_shape=tuple(shell_param.shape),
                            concat_dim=assembly_concat_dim,
                        )
                    try:
                        source_param = self._assemble_checkpoint_tensor_parts(parts, concat_dim)
                    except Exception as exc:
                        raise RuntimeError(self._materialization_issue_message(
                            phase="direct-meta sync",
                            kind="param",
                            module_path=module_path,
                            rel_name=name,
                            reason=f"checkpoint tensors could not be concatenated: {exc}",
                            full_name=", ".join(full_names),
                            target_shape=tuple(shell_param.shape),
                        )) from exc

                    if shell_param.shape != source_param.shape:
                        raise RuntimeError(self._materialization_issue_message(
                            phase="direct-meta sync",
                            kind="param",
                            module_path=module_path,
                            rel_name=name,
                            reason="concatenated checkpoint tensor shape does not match target tensor",
                            full_name=", ".join(full_names),
                            source_shape=tuple(source_param.shape),
                            target_shape=tuple(shell_param.shape),
                        ))

                    cache_key = (",".join(full_names), None, None, concat_dim, shell_param.dtype, shell_param.requires_grad)
                    new_param = param_cache.get(cache_key)
                    if new_param is None:
                        source_param = source_param.to(device=device, dtype=shell_param.dtype)
                        new_param = nn.Parameter(
                            source_param.clone(),
                            requires_grad=shell_param.requires_grad,
                        )
                        param_cache[cache_key] = new_param

                    shell_sub.register_parameter(name, new_param)
                    synced += 1
                    continue

                full_name, expert_index, split_index, split_dim = self._resolve_checkpoint_tensor_source(module_path, name)
                if full_name is None:
                    continue
                shard = self._weight_map.get(full_name)
                if shard is None:
                    raise RuntimeError(self._materialization_issue_message(
                        phase="direct-meta sync",
                        kind="param",
                        module_path=module_path,
                        rel_name=name,
                        reason="checkpoint tensor mapping resolved to a missing shard",
                        full_name=full_name,
                        target_shape=tuple(shell_param.shape),
                        expert_index=expert_index,
                        split_index=split_index,
                        split_dim=split_dim,
                    ))

                source_path = self._checkpoint_shard_path(
                    shard, module_path=module_path
                )
                with safe_open(source_path, framework="pt", device="cpu") as handler:
                    checkpoint_param = self._decode_mimo_checkpoint_tensor(
                        full_name,
                        handler.get_tensor(full_name),
                        target_dtype=shell_param.dtype,
                    )
                source_param = self._transform_checkpoint_tensor(
                    checkpoint_param,
                    expert_index=expert_index,
                    split_index=split_index,
                    split_dim=split_dim,
                    expected_shape=tuple(shell_param.shape),
                    prefer_transposed=getattr(shell_sub, "is_transposed", None),
                )
                if source_param is None:
                    raise RuntimeError(self._materialization_issue_message(
                        phase="direct-meta sync",
                        kind="param",
                        module_path=module_path,
                        rel_name=name,
                        reason="checkpoint tensor could not be reshaped into the target layout",
                        full_name=full_name,
                        source_shape=tuple(checkpoint_param.shape),
                        target_shape=tuple(shell_param.shape),
                        expert_index=expert_index,
                        split_index=split_index,
                        split_dim=split_dim,
                    ))

                if shell_param.shape != source_param.shape:
                    raise RuntimeError(self._materialization_issue_message(
                        phase="direct-meta sync",
                        kind="param",
                        module_path=module_path,
                        rel_name=name,
                        reason="target tensor shape does not match the transformed checkpoint tensor",
                        full_name=full_name,
                        source_shape=tuple(source_param.shape),
                        target_shape=tuple(shell_param.shape),
                        expert_index=expert_index,
                        split_index=split_index,
                        split_dim=split_dim,
                    ))

                cache_key = (full_name, expert_index, split_index, split_dim, shell_param.dtype, shell_param.requires_grad)
                new_param = param_cache.get(cache_key)
                if new_param is None:
                    source_param = source_param.to(device=device, dtype=shell_param.dtype)
                    new_param = nn.Parameter(
                        source_param.clone(),
                        requires_grad=shell_param.requires_grad,
                    )
                    param_cache[cache_key] = new_param

                shell_sub.register_parameter(name, new_param)
                synced += 1

            for name, shell_buffer in list(dict(shell_sub.named_buffers(recurse=False)).items()):
                if not _is_meta_tensor(shell_buffer):
                    continue

                concat_source = self._resolve_concat_checkpoint_tensor_sources(module_path, name)
                if concat_source is not None:
                    full_names, concat_dim = concat_source
                    parts = []
                    for full_name in full_names:
                        shard = self._weight_map.get(full_name)
                        if shard is None:
                            raise RuntimeError(self._materialization_issue_message(
                                phase="direct-meta sync",
                                kind="buffer",
                                module_path=module_path,
                                rel_name=name,
                                reason="checkpoint tensor mapping resolved to a missing shard",
                                full_name=full_name,
                                target_shape=tuple(shell_buffer.shape),
                            ))
                        source_path = self._checkpoint_shard_path(
                            shard, module_path=module_path
                        )
                        with safe_open(source_path, framework="pt", device="cpu") as handler:
                            parts.append(self._decode_mimo_checkpoint_tensor(
                                full_name,
                                handler.get_tensor(full_name),
                                target_dtype=shell_buffer.dtype,
                            ))

                    try:
                        source_buffer = self._assemble_checkpoint_tensor_parts(parts, concat_dim)
                    except Exception as exc:
                        raise RuntimeError(self._materialization_issue_message(
                            phase="direct-meta sync",
                            kind="buffer",
                            module_path=module_path,
                            rel_name=name,
                            reason=f"checkpoint tensors could not be concatenated: {exc}",
                            full_name=", ".join(full_names),
                            target_shape=tuple(shell_buffer.shape),
                        )) from exc

                    if shell_buffer.shape != source_buffer.shape:
                        raise RuntimeError(self._materialization_issue_message(
                            phase="direct-meta sync",
                            kind="buffer",
                            module_path=module_path,
                            rel_name=name,
                            reason="concatenated checkpoint tensor shape does not match target tensor",
                            full_name=", ".join(full_names),
                            source_shape=tuple(source_buffer.shape),
                            target_shape=tuple(shell_buffer.shape),
                        ))

                    persistent = name not in getattr(shell_sub, "_non_persistent_buffers_set", set())
                    cache_key = (",".join(full_names), None, None, concat_dim, shell_buffer.dtype)
                    new_buffer = buffer_cache.get(cache_key)
                    if new_buffer is None:
                        source_buffer = source_buffer.to(device=device, dtype=shell_buffer.dtype)
                        new_buffer = source_buffer.clone()
                        buffer_cache[cache_key] = new_buffer

                    shell_sub.register_buffer(name, new_buffer, persistent=persistent)
                    synced += 1
                    continue

                full_name, expert_index, split_index, split_dim = self._resolve_checkpoint_tensor_source(module_path, name)
                if full_name is None:
                    continue
                shard = self._weight_map.get(full_name)
                if shard is None:
                    raise RuntimeError(self._materialization_issue_message(
                        phase="direct-meta sync",
                        kind="buffer",
                        module_path=module_path,
                        rel_name=name,
                        reason="checkpoint tensor mapping resolved to a missing shard",
                        full_name=full_name,
                        target_shape=tuple(shell_buffer.shape),
                        expert_index=expert_index,
                        split_index=split_index,
                        split_dim=split_dim,
                    ))

                source_path = self._checkpoint_shard_path(
                    shard, module_path=module_path
                )
                with safe_open(source_path, framework="pt", device="cpu") as handler:
                    checkpoint_buffer = self._decode_mimo_checkpoint_tensor(
                        full_name,
                        handler.get_tensor(full_name),
                        target_dtype=shell_buffer.dtype,
                    )
                source_buffer = self._transform_checkpoint_tensor(
                    checkpoint_buffer,
                    expert_index=expert_index,
                    split_index=split_index,
                    split_dim=split_dim,
                    expected_shape=tuple(shell_buffer.shape),
                    prefer_transposed=getattr(shell_sub, "is_transposed", None),
                )
                if source_buffer is None:
                    raise RuntimeError(self._materialization_issue_message(
                        phase="direct-meta sync",
                        kind="buffer",
                        module_path=module_path,
                        rel_name=name,
                        reason="checkpoint tensor could not be reshaped into the target layout",
                        full_name=full_name,
                        source_shape=tuple(checkpoint_buffer.shape),
                        target_shape=tuple(shell_buffer.shape),
                        expert_index=expert_index,
                        split_index=split_index,
                        split_dim=split_dim,
                    ))

                if shell_buffer.shape != source_buffer.shape:
                    raise RuntimeError(self._materialization_issue_message(
                        phase="direct-meta sync",
                        kind="buffer",
                        module_path=module_path,
                        rel_name=name,
                        reason="target tensor shape does not match the transformed checkpoint tensor",
                        full_name=full_name,
                        source_shape=tuple(source_buffer.shape),
                        target_shape=tuple(shell_buffer.shape),
                        expert_index=expert_index,
                        split_index=split_index,
                        split_dim=split_dim,
                    ))

                persistent = name not in getattr(shell_sub, "_non_persistent_buffers_set", set())
                cache_key = (full_name, expert_index, split_index, split_dim, shell_buffer.dtype)
                new_buffer = buffer_cache.get(cache_key)
                if new_buffer is None:
                    source_buffer = source_buffer.to(device=device, dtype=shell_buffer.dtype)
                    new_buffer = source_buffer.clone()
                    buffer_cache[cache_key] = new_buffer

                shell_sub.register_buffer(name, new_buffer, persistent=persistent)
                synced += 1

        return synced

def alias_from_turtle_for_submodule(
    target_model: torch.nn.Module,
    turtle_model: "LazyTurtle",
    target_submodule: torch.nn.Module,
    device: torch.device,
    non_blocking: bool = False,
    module_path: Optional[str] = None,
    tie_weights: bool = True,
    skip_module_types: tuple[type, ...] = (),
) -> torch.nn.Module:
    # Lazy turtle supports materialization from checkpoint storage into CPU or accelerator devices.
    # A model may intentionally defer tie_weights() until both a capture branch
    # and its checkpoint-owner branch have been materialized.
    assert device not in [None, torch.device("meta")]
    if not hasattr(turtle_model, "materialize_submodule"):
        raise TypeError(
            f"Expected LazyTurtle-compatible source, got `{type(turtle_model).__name__}`."
        )

    return turtle_model.materialize_submodule(
        target_model=target_model,
        target_submodule=target_submodule,
        device=device,
        non_blocking=non_blocking,
        module_path=module_path,
        tie_weights=tie_weights,
        **({"skip_module_types": skip_module_types} if skip_module_types else {}),
    )


def alias_direct_meta_from_turtle_for_submodule(
    target_model: torch.nn.Module,
    turtle_model: "LazyTurtle",
    target_submodule: torch.nn.Module,
    *,
    device: Optional[torch.device] = None,
    module_path: Optional[str] = None,
):
    """Materialize only direct meta params/buffers for one shell submodule."""

    if not hasattr(turtle_model, "materialize_direct_meta_tensors"):
        raise TypeError(
            f"Expected LazyTurtle-compatible source, got `{type(turtle_model).__name__}`."
        )

    return turtle_model.materialize_direct_meta_tensors(
        target_model=target_model,
        target_submodule=target_submodule,
        device=device,
        module_path=module_path,
    )

def _is_meta_tensor(t: torch.Tensor) -> bool:
    return bool(getattr(t, "is_meta", False)) or (hasattr(t, "device") and t.device.type == "meta")


def _skipped_submodule_paths(
    submodule: nn.Module,
    skip_module_types: tuple[type, ...],
) -> tuple[str, ...]:
    """Return the relative paths of submodules whose tensors must not be aliased."""

    if not skip_module_types:
        return ()
    return tuple(
        name
        for name, candidate in submodule.named_modules()
        if isinstance(candidate, skip_module_types)
    )


def _is_skipped_tensor_path(rel_name: str, skipped_module_paths: tuple[str, ...]) -> bool:
    """Return whether a relative tensor name is owned by a skipped submodule."""

    if not skipped_module_paths:
        return False
    owner_path, _, _ = rel_name.rpartition(".")
    return any(
        owner_path == skipped or owner_path.startswith(f"{skipped}.")
        for skipped in skipped_module_paths
    )


def alias_all_from_turtle_if_meta(
    shell_model: nn.Module,
    turtle_model: Optional["LazyTurtle"],
    *,
    require_class_match: bool = True,
    verify_shapes: bool = True,
    tie_after: bool = True,
    skip_module_types: tuple[type, ...] = (),
) -> int:
    """
    Materialize any remaining direct meta tensors in `shell_model` from the lazy turtle source.
    """
    if turtle_model is None:
        return 0

    if not hasattr(turtle_model, "sync_all_meta"):
        raise TypeError(
            f"Expected LazyTurtle-compatible source, got `{type(turtle_model).__name__}`."
        )
    return turtle_model.sync_all_meta(
        shell_model=shell_model,
        require_class_match=require_class_match,
        verify_shapes=verify_shapes,
        tie_after=tie_after,
        **({"skip_module_types": skip_module_types} if skip_module_types else {}),
    )
