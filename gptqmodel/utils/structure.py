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

import copy
import inspect
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Optional, Set, Tuple

import pcre
import torch
from torch import nn

from ..utils.logger import setup_logger
from .p2p import safe_move_to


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


def _nearest_ancestor_config(
    owner_module: nn.Module,
    target_model: Optional[nn.Module],
    owner_path: str,
) -> Any:
    """Find the closest config along the caller's registered owner path."""

    if target_model is None or not owner_path:
        return None
    module = target_model
    nearest_config = None
    try:
        for child_name in owner_path.split("."):
            config = getattr(module, "config", None)
            if config is not None:
                nearest_config = config
            module = module.get_submodule(child_name)
    except AttributeError:
        return None
    return nearest_config if module is owner_module else None


def _build_module_init_template(
    owner_module: nn.Module,
    *,
    owner_path: str,
    fallback_config: Any = None,
    target_model: Optional[nn.Module] = None,
) -> Optional[nn.Module]:
    """Construct a CPU template module for init-only buffers missing from checkpoints."""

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
            config_source = getattr(owner_module, "config", None)
            if config_source is None:
                config_source = _nearest_ancestor_config(owner_module, target_model, owner_path)
            if config_source is None:
                config_source = getattr(target_model, "config", None)
            if config_source is None:
                config_source = fallback_config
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
            "CheckpointSource: failed to build template for `%s`: %s",
            module_type.__name__,
            exc,
        )
        return None



class NonPersistentBufferError(RuntimeError):
    """A non-persistent buffer cannot be rebuilt safely from its owner."""

    def __init__(self, owner_path: str, buffer_name: str, reason: str):
        self.owner_path = owner_path
        self.buffer_name = buffer_name
        self.reason = reason
        qualified = f"{owner_path}.{buffer_name}" if owner_path else buffer_name
        owner_label = owner_path or "<root>"
        super().__init__(
            f"Unable to restore non-persistent buffer `{qualified}` "
            f"owned by `{owner_label}`: {reason}"
        )


@dataclass(frozen=True)
class NonPersistentBufferRequest:
    """One non-persistent buffer that a loader must materialize."""

    owner_path: str
    owner_module: nn.Module
    name: str
    buffer: torch.Tensor


_SCRATCH_BUFFER_OWNER = "scratch"


def _is_meta_buffer(tensor: torch.Tensor) -> bool:
    return bool(getattr(tensor, "is_meta", False)) or tensor.device.type == "meta"


def _buffer_storage_key(tensor: torch.Tensor) -> int:
    try:
        return int(tensor.untyped_storage()._cdata)
    except Exception:
        return id(tensor)


def _flat_storage_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """Return a 1-D view covering the tensor's complete underlying storage."""

    storage = tensor.untyped_storage()
    element_size = tensor.element_size()
    length = storage.nbytes() // element_size
    flat = torch.empty(0, dtype=tensor.dtype, device=tensor.device)
    return flat.set_(storage, 0, (length,), (1,))


def _declared_non_persistent_buffer_owner(owner_module: nn.Module, name: str) -> Any:
    owners = getattr(owner_module, "NON_PERSISTENT_BUFFER_OWNERS", None)
    if isinstance(owners, Mapping) and name in owners:
        return owners[name]
    owner_hook = getattr(owner_module, "non_persistent_buffer_owner", None)
    if callable(owner_hook):
        return owner_hook(name)
    return None


def _resolve_owned_non_persistent_buffer(
    request: NonPersistentBufferRequest,
    *,
    target_model: Optional[nn.Module],
    device: torch.device,
    placeholder: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    owner = _declared_non_persistent_buffer_owner(request.owner_module, request.name)
    if owner is None:
        return None
    target = request.buffer
    if owner == _SCRATCH_BUFFER_OWNER:
        if placeholder is not None:
            placeholder.zero_()
            return placeholder
        return torch.zeros(tuple(target.shape), dtype=target.dtype, device=device)
    initializer = owner
    if isinstance(owner, str):
        initializer = getattr(request.owner_module, owner, None)
        if not callable(initializer) and target_model is not None:
            initializer = getattr(target_model, owner, None)
        if not callable(initializer):
            raise NonPersistentBufferError(
                request.owner_path,
                request.name,
                f"declared initializer `{owner}` was not found",
            )
    elif not callable(owner):
        raise NonPersistentBufferError(
            request.owner_path,
            request.name,
            f"invalid non-persistent buffer owner declaration: {owner!r}",
        )
    if placeholder is None:
        placeholder = torch.empty(tuple(target.shape), dtype=target.dtype, device=device)
    try:
        result = initializer(placeholder)
    except Exception as exc:
        raise NonPersistentBufferError(
            request.owner_path,
            request.name,
            f"initializer failed: {exc}",
        ) from exc
    if result is None:
        result = placeholder
    if not isinstance(result, torch.Tensor):
        raise NonPersistentBufferError(
            request.owner_path,
            request.name,
            "initializer did not return a tensor or fill the buffer",
        )
    return result


def _resolve_owner_non_persistent_sources(
    owner_module: nn.Module,
    names: list[str],
    *,
    owner_path: str,
    target_model: Optional[nn.Module],
    fallback_config: Any,
) -> tuple[dict[str, Any], str]:
    rebuilder = getattr(owner_module, "rebuild_non_persistent_buffers", None)
    if callable(rebuilder):
        try:
            values = rebuilder()
        except Exception as exc:
            raise NonPersistentBufferError(
                owner_path,
                names[0],
                f"rebuild_non_persistent_buffers() failed: {exc}",
            ) from exc
        if values is None:
            return {}, "rebuild_non_persistent_buffers() returned no buffers"
        if not isinstance(values, Mapping):
            raise NonPersistentBufferError(
                owner_path,
                names[0],
                "rebuild_non_persistent_buffers() must return a mapping of buffer name to tensor",
            )
        return dict(values), "rebuild_non_persistent_buffers() did not return this buffer"

    with torch.device("cpu"):
        template = _build_module_init_template(
            owner_module,
            owner_path=owner_path,
            fallback_config=fallback_config,
            target_model=target_model,
        )
    if template is None:
        return {}, "no explicit rebuilder and constructor template could not be built"
    return (
        dict(template.named_buffers(recurse=False, remove_duplicate=False)),
        "constructor template did not provide this buffer",
    )


def _validate_non_persistent_source(
    source: Any,
    target: torch.Tensor,
    *,
    owner_path: str,
    name: str,
    missing_reason: str,
) -> torch.Tensor:
    if source is None:
        raise NonPersistentBufferError(owner_path, name, missing_reason)
    if not isinstance(source, torch.Tensor):
        raise NonPersistentBufferError(
            owner_path, name, "rebuilt value is not a tensor"
        )
    if _is_meta_buffer(source):
        raise NonPersistentBufferError(
            owner_path, name, "rebuilt value is still on meta"
        )
    if tuple(source.shape) != tuple(target.shape):
        raise NonPersistentBufferError(
            owner_path,
            name,
            f"rebuilt shape {tuple(source.shape)} does not match target shape {tuple(target.shape)}",
        )
    return source


def _required_storage_elements(
    tensors: Sequence[torch.Tensor],
    dtype: torch.dtype,
) -> int:
    required_bytes = 0
    alignment = torch.empty((), dtype=dtype).element_size()
    for tensor in tensors:
        extent = tensor.storage_offset()
        if tensor.numel() > 0:
            extent += sum(
                (size - 1) * stride
                for size, stride in zip(tensor.shape, tensor.stride())
            ) + 1
        required_bytes = max(required_bytes, extent * tensor.element_size())
        alignment = max(alignment, tensor.element_size())
    required_bytes = (
        (required_bytes + alignment - 1) // alignment
    ) * alignment
    base_element_size = torch.empty((), dtype=dtype).element_size()
    return (required_bytes + base_element_size - 1) // base_element_size


def _same_buffer_view(left: torch.Tensor, right: torch.Tensor) -> bool:
    return (
        left.dtype == right.dtype
        and left.shape == right.shape
        and left.stride() == right.stride()
        and left.storage_offset() == right.storage_offset()
    )


def _prepare_alias_base(
    source: torch.Tensor,
    target: torch.Tensor,
    group: Sequence[NonPersistentBufferRequest],
    *,
    resolved_device: torch.device,
    owner_path: str,
    name: str,
) -> tuple[torch.Tensor, bool]:
    """Build a shared base storage for one alias group.

    Returns ``(base, allocated)``. When ``allocated`` is true, ``base`` is a
    fresh storage with the source copied into the target's view, so sibling
    sources may still need to populate their own regions.
    """

    required = _required_storage_elements(
        [request.buffer for request in group], target.dtype
    )
    source_elements = (
        source.untyped_storage().nbytes() // source.element_size()
    )
    if (
        source_elements >= required
        and _same_buffer_view(source, target)
        and not (source.is_conj() or source.is_neg())
    ):
        # A factory can return a view of live checkpoint-owned storage.
        return safe_move_to(_flat_storage_tensor(source.detach()), resolved_device, copy=True), False

    base = torch.zeros(required, dtype=target.dtype, device=resolved_device)
    view = _alias_view(base, target, owner_path=owner_path, name=name)
    view.copy_(safe_move_to(source.detach(), resolved_device))
    return base, True


def _alias_view(
    base: torch.Tensor,
    target: torch.Tensor,
    *,
    owner_path: str,
    name: str,
) -> torch.Tensor:
    if base.dtype != target.dtype:
        try:
            base = base.view(target.dtype)
        except RuntimeError as exc:
            raise NonPersistentBufferError(
                owner_path, name, f"alias dtype view failed: {exc}"
            ) from exc
    if (
        tuple(base.shape) == tuple(target.shape)
        and base.stride() == target.stride()
        and base.storage_offset() == target.storage_offset()
    ):
        return base
    total_elements = base.untyped_storage().nbytes() // base.element_size()
    required = target.storage_offset()
    if target.numel() > 0:
        required += sum(
            (size - 1) * stride for size, stride in zip(target.shape, target.stride())
        ) + 1
    if required > total_elements:
        raise NonPersistentBufferError(
            owner_path,
            name,
            "alias view exceeds the resolved buffer storage",
        )
    return torch.as_strided(
        base, tuple(target.shape), target.stride(), target.storage_offset()
    )


def resolve_non_persistent_buffers(
    requests: Sequence[NonPersistentBufferRequest],
    *,
    target_model: Optional[nn.Module] = None,
    fallback_config: Any = None,
    device: Optional[torch.device] = None,
) -> list[torch.Tensor]:
    """Resolve non-persistent buffers once per alias group without publishing.

    The caller registers the returned tensors only after every group succeeds,
    so a failure leaves no partially restored alias group. Template construction
    and owner factories run with the caller's RNG state restored.
    """
    if not requests:
        return []

    rng_state = (
        torch.random.get_rng_state() if any(_is_meta_buffer(request.buffer) for request in requests) else None
    )
    try:
        # Lazy materializers call this under `torch.inference_mode()`. Derived
        # buffers are owned by the module, not by the load transaction, so build
        # normal tensors that an initializer or scratch consumer can mutate later.
        with torch.inference_mode(False), torch.no_grad(), torch.device("cpu"):
            return _resolve_non_persistent_buffers(
                requests,
                target_model=target_model,
                fallback_config=fallback_config,
                device=device,
            )
    finally:
        if rng_state is not None:
            torch.random.set_rng_state(rng_state)


def _resolve_non_persistent_buffers(
    requests: Sequence[NonPersistentBufferRequest],
    *,
    target_model: Optional[nn.Module],
    fallback_config: Any,
    device: Optional[torch.device],
) -> list[torch.Tensor]:
    if not requests:
        return []

    groups: dict[int, list[int]] = {}
    for index, request in enumerate(requests):
        groups.setdefault(_buffer_storage_key(request.buffer), []).append(index)

    group_has_materialized = {
        key: any(not _is_meta_buffer(requests[i].buffer) for i in indices)
        for key, indices in groups.items()
    }

    owner_names: dict[int, list[str]] = {}
    owner_modules: dict[int, tuple[nn.Module, str]] = {}
    for key, indices in groups.items():
        if group_has_materialized[key]:
            continue
        for index in indices:
            request = requests[index]
            if (
                _declared_non_persistent_buffer_owner(
                    request.owner_module, request.name
                )
                is not None
            ):
                continue
            owner_id = id(request.owner_module)
            owner_modules.setdefault(
                owner_id, (request.owner_module, request.owner_path)
            )
            names = owner_names.setdefault(owner_id, [])
            if request.name not in names:
                names.append(request.name)

    owner_sources: dict[int, tuple[dict[str, Any], str]] = {}
    for owner_id, names in owner_names.items():
        owner_module, owner_path = owner_modules[owner_id]
        owner_sources[owner_id] = _resolve_owner_non_persistent_sources(
            owner_module,
            names,
            owner_path=owner_path,
            target_model=target_model,
            fallback_config=fallback_config,
        )

    resolved: list[Optional[torch.Tensor]] = [None] * len(requests)

    for key, indices in groups.items():
        group = [requests[i] for i in indices]
        has_materialized = group_has_materialized[key]
        if device is not None:
            resolved_device = torch.device(device)
        elif has_materialized:
            resolved_device = next(
                request.buffer.device
                for request in group
                if not _is_meta_buffer(request.buffer)
            )
        else:
            resolved_device = torch.device("cpu")

        if has_materialized:
            if all(
                not _is_meta_buffer(request.buffer)
                and request.buffer.device == resolved_device
                for request in group
            ):
                for index, request in zip(indices, group):
                    resolved[index] = request.buffer
                continue

            materialized = next(
                request
                for request in group
                if not _is_meta_buffer(request.buffer)
            )
            base = _flat_storage_tensor(materialized.buffer.detach())
            if base.device != resolved_device:
                # Move the complete shared storage once. Moving one alias view
                # would truncate storage needed by its siblings.
                base = safe_move_to(base, resolved_device)
            for index, request in zip(indices, group):
                if (
                    not _is_meta_buffer(request.buffer)
                    and request.buffer.device == base.device
                ):
                    resolved[index] = request.buffer
                else:
                    resolved[index] = _alias_view(
                        base,
                        request.buffer,
                        owner_path=request.owner_path,
                        name=request.name,
                    )
            continue

        representative_position = next(
            (
                position
                for position, request in enumerate(group)
                if _declared_non_persistent_buffer_owner(request.owner_module, request.name) is not None
            ),
            None,
        )
        has_declared_owner = representative_position is not None
        if representative_position is None:
            # An alias may only be registered on the shell. Use a member for
            # which the owner actually supplied a value.
            representative_position = next(
                (
                    position
                    for position, request in enumerate(group)
                    if owner_sources[id(request.owner_module)][0].get(request.name) is not None
                ),
                0,
            )

        representative = group[representative_position]
        rebuild_device = torch.device("cpu")
        if has_declared_owner:
            source = _resolve_owned_non_persistent_buffer(
                representative,
                target_model=target_model,
                device=rebuild_device,
            )
            missing_reason = "initializer did not produce a value"
        else:
            sources, missing_reason = owner_sources[id(representative.owner_module)]
            source = sources.get(representative.name)
        source = _validate_non_persistent_source(
            source,
            representative.buffer,
            owner_path=representative.owner_path,
            name=representative.name,
            missing_reason=missing_reason,
        )
        base, allocated_base = _prepare_alias_base(
            source,
            representative.buffer,
            group,
            resolved_device=rebuild_device,
            owner_path=representative.owner_path,
            name=representative.name,
        )

        for position, request in enumerate(group):
            if position == representative_position:
                continue
            view = _alias_view(
                base,
                request.buffer,
                owner_path=request.owner_path,
                name=request.name,
            )
            owned = _resolve_owned_non_persistent_buffer(
                request,
                target_model=target_model,
                device=rebuild_device,
                placeholder=view,
            )
            if owned is not None:
                _validate_non_persistent_source(
                    owned,
                    request.buffer,
                    owner_path=request.owner_path,
                    name=request.name,
                    missing_reason="initializer did not produce a value",
                )
                if owned.untyped_storage()._cdata != view.untyped_storage()._cdata:
                    raise NonPersistentBufferError(
                        request.owner_path,
                        request.name,
                        "initializer replaced an aliased buffer instead of filling it",
                    )
                continue

            sources, missing_reason = owner_sources[id(request.owner_module)]
            alias_source = sources.get(request.name)
            same_view = _same_buffer_view(request.buffer, representative.buffer)
            if alias_source is None:
                if allocated_base and not same_view:
                    raise NonPersistentBufferError(request.owner_path, request.name, missing_reason)
                continue
            alias_source = _validate_non_persistent_source(
                alias_source,
                request.buffer,
                owner_path=request.owner_path,
                name=request.name,
                missing_reason=missing_reason,
            )
            if has_declared_owner and (not allocated_base or same_view):
                continue
            if (
                allocated_base
                or _buffer_storage_key(alias_source) != _buffer_storage_key(source)
                or not _same_buffer_view(alias_source, request.buffer)
                or alias_source.is_conj()
                or alias_source.is_neg()
            ):
                view.copy_(safe_move_to(alias_source.detach(), rebuild_device))

        base = safe_move_to(base, resolved_device)
        for index, request in zip(indices, group):
            resolved[index] = _alias_view(
                base,
                request.buffer,
                owner_path=request.owner_path,
                name=request.name,
            )

    if any(tensor is None for tensor in resolved):
        raise RuntimeError("Non-persistent buffer resolver left an unresolved slot")
    return [tensor for tensor in resolved if tensor is not None]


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
    constructor template. Meta shells are left to CheckpointSource, which restores
    them when the owning module is materialized.
    """

    from gptqmodel.models.ports.runtime import PreTrainedModel

    uses_default_init_weights = (
        getattr(type(model), "_init_weights", None) is PreTrainedModel._init_weights
    )
    fallback_config = getattr(model, "config", None)
    restored = 0

    for module_path, module in model.named_modules():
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
            # Lazy shell: CheckpointSource restores on materialization.
            continue
        template = _build_module_init_template(
            module,
            owner_path=module_path,
            fallback_config=fallback_config,
            target_model=model,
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













