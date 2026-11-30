# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Indexed loading of the original FP8/FP4 DeepSeek V4.1 shards."""

import json
import math
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open
from transformers.utils.hub import cached_file, cached_files, extract_commit_hash

from ....exllamav3.q4nx import Q4NX_MULTIPLIER
from ....quantization.config import METHOD
from ....quantization.dtype import is_fp4_packed_dtype
from ....utils.artifact_security import validate_safetensors_file, validate_template_files
from ....utils.backend import BACKEND
from ....utils.checkpoint_paths import assert_source_read_allowed
from ....utils.macaq_triton import TRITON_AVAILABLE
from ....utils.marlin import marlin_runtime_available, marlin_runtime_error
from ....utils.offload import _read_safetensors_header
from ....utils.torch import as_torch_device
from ....utils.vram import compute_module_sizes
from ..._const import DEVICE, normalize_device
from ...writer import _torch_dtype_from_safetensors_name
from .layers import V41MarlinLinear, V41NativeMXLinear, V41PackedLinear


def _runtime_key(name):
    if name.startswith(("layers.", "mtp.")):
        layer, index, leaf = name.split(".", 2)
        for branch in ("attn", "ffn"):
            prefix = f"hc_{branch}_"
            if leaf.startswith(prefix):
                return f"{layer}.{index}.{branch}_hc.{leaf[len(prefix):]}"
    return name


def _checkpoint_tensors(index, expected):
    shards = defaultdict(dict)
    mapped = set()
    for source, shard in index["weight_map"].items():
        target = _runtime_key(source)
        if Path(shard).name != shard or "\\" in shard or not shard.endswith(".safetensors"):
            raise ValueError(f"Invalid DeepSeek V4.1 shard name {shard!r}")
        if target in mapped or target not in expected:
            raise ValueError(f"Unexpected DeepSeek V4.1 checkpoint tensor {source}")
        shards[shard][source] = target
        mapped.add(target)
    missing = set(expected) - mapped
    if missing:
        raise ValueError(f"Missing DeepSeek V4.1 checkpoint tensor {min(missing)} ({len(missing)} missing)")
    return shards


def _device_projection_backend(device, backend):
    if backend == BACKEND.TORCH or normalize_device(device) != DEVICE.CUDA:
        return BACKEND.TORCH
    capability = torch.cuda.get_device_capability(device)
    if backend != BACKEND.MARLIN and capability[0] in (10, 11, 12):
        return BACKEND.TRITON
    return BACKEND.MARLIN if capability >= (8, 0) else BACKEND.TORCH


_HEAD_UNITS = ("norm", "head")


def _placement_units(model):
    """Placement units in module order: ``layers.N`` / ``mtp.N`` each, else top-level children and root tensors."""

    units = []
    for name, _ in model.named_parameters(recurse=False):
        units.append(name)
    for name, child in model.named_children():
        if child is None:
            continue
        if name in ("layers", "mtp"):
            units.extend(f"{name}.{index}" for index in range(len(child)))
        else:
            units.append(name)
    return units


def _placement_devices(budget):
    """Devices (and byte budgets) the V4.1 placement may use."""

    if budget is None:
        count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        return [torch.device("cuda", index) for index in range(count)] or [torch.device("cpu")], None
    from ....weight_loader import Target

    devices, budgets = [], []
    for label, size in budget.budgets:
        if label == "disk":
            raise ValueError("DeepSeek V4.1 requires memory for its packed weights. Disk offload is unavailable.")
        devices.append(torch.device("cpu") if label == "cpu" else Target.parse(label).execution)
        budgets.append(size)
    if not devices:
        raise ValueError("DeepSeek V4.1 placement budget names no device.")
    return devices, budgets


def _infer_placements(model, budget, backend):
    """GPT-QModel's explicit V4.1 placement, as ``unit -> device`` strings.

    * Without a budget the decoder layers are split into contiguous, near-equal
      runs over every visible CUDA device; embeddings, vision and root tensors
      go to the first device, MTP layers, norm and head to the last.
    * With :meth:`Placement.budget` the units are packed in module order onto
      the listed devices, never splitting a unit and never exceeding a budget.
      A model that does not fit raises instead of spilling.
    """

    source_scales = []
    try:
        # Budget for the per-row Marlin scales wherever a layer could land on a
        # compatible GPU. This only changes the meta size estimate.
        if any(_device_projection_backend(i, backend) == BACKEND.MARLIN for i in range(torch.cuda.device_count())):
            for module in model.modules():
                if isinstance(module, V41PackedLinear) and not module.fp4 and module.marlin_aligned:
                    source_scales.append((module, module.scale))
                    module.scale = module.scale.new_empty((module.out_features, module.scale.size(1)))
        units = _placement_units(model)
        devices, budgets = _placement_devices(budget)
        assignment = {}
        if budgets is None:
            layers = [unit for unit in units if unit.startswith("layers.")]
            first, last = devices[0], devices[-1]
            slots = len(devices)
            for position, unit in enumerate(layers):
                assignment[unit] = devices[position * slots // len(layers)]
            for unit in units:
                if unit in assignment:
                    continue
                tail = unit.startswith("mtp.") or unit in _HEAD_UNITS
                assignment[unit] = last if tail else first
            return {unit: str(device) for unit, device in assignment.items()}

        sizes = compute_module_sizes(model)
        slot = 0
        used = 0
        for unit in units:
            size = sizes.get(unit, 0)
            while slot < len(devices) and used + size > budgets[slot]:
                slot, used = slot + 1, 0
            if slot == len(devices):
                raise ValueError(
                    f"DeepSeek V4.1 does not fit {budget}: `{unit}` "
                    f"({size} bytes) has no device left. Raise a budget or pass an explicit placement."
                )
            assignment[unit] = str(devices[slot])
            used += size
        return assignment
    finally:
        for module, scale in source_scales:
            module.scale = scale


def _get_placements(model, expected, device, placement, backend):
    """``(published unit map, tensor -> device)`` from ``device`` / ``placement``.

    No placement and no device, or ``accel:auto``: the explicit V4.1 split.
    A budget: budget packing. Otherwise the placement's rules, per tensor.
    """

    from ....utils.importer import coerce_placement

    placement = coerce_placement(placement)
    root = placement.rules.get("") if placement is not None else None
    if placement is None and device is not None:
        units = {"": str(as_torch_device(device))}
    elif placement is None or (root is not None and root.is_policy and len(placement.rules) == 1):
        units = _infer_placements(model, root if root is not None and root.is_budget else None, backend)
    else:
        if not placement.is_bound:
            raise ValueError("DeepSeek V4.1 binds only whole-model policies (`accel:auto` or a budget).")
        units = None

    tensor_devices = {}
    layer_devices = {}
    for name in expected:
        if units is not None:
            path = name
            while path not in units and path:
                path = path.rpartition(".")[0]
            if path not in units:
                raise ValueError(f"DeepSeek V4.1 placement has no device for {name}")
            target = as_torch_device(units[path])
        else:
            resolved = placement.resolve(name)
            if resolved.offloaded:
                raise ValueError(
                    f"DeepSeek V4.1 requires memory for its packed weights; `{name}` is placed at {resolved} (offload)."
                )
            target = as_torch_device(resolved.execution)
        tensor_devices[name] = target
        parts = name.split(".")
        unit = ".".join(parts[:2]) if parts[0] in ("layers", "mtp") else parts[0]
        if layer_devices.setdefault(unit, target) != target:
            raise ValueError(f"DeepSeek V4.1 requires a single device for {unit}")
    if units is None:
        units = {unit: str(device_) for unit, device_ in layer_devices.items()}
    return units, tensor_devices


def _read_tensor(shard, source, template, device):
    value = shard.get_tensor(source)
    if value.shape != template.shape:
        raise ValueError(f"DeepSeek V4.1 tensor {source} has shape {tuple(value.shape)}, expected {tuple(template.shape)}")
    target_dtype = template.dtype
    if target_dtype == torch.int8 and is_fp4_packed_dtype(value.dtype):
        value = value.view(torch.int8)
    elif target_dtype == torch.float8_e8m0fnu and value.dtype == torch.uint8:
        value = value.view(torch.float8_e8m0fnu)
    if value.dtype != target_dtype and not (
        target_dtype in (torch.bfloat16, torch.float32) and value.dtype in (torch.bfloat16, torch.float32)
    ):
        raise ValueError(f"DeepSeek V4.1 tensor {source} has dtype {value.dtype}, expected {target_dtype}")
    if source.endswith(".q4nx") and value.item() != Q4NX_MULTIPLIER - (1 << 32):
        raise ValueError(f"DeepSeek V4.1 tensor {source} has an invalid Q4NX marker")
    return value.to(device=device, dtype=target_dtype)


@contextmanager
def _read_engram_shard_ranges(path):
    """Read the resident tensors beside an Engram table without read-ahead over the table."""
    base, header = _read_safetensors_header(path)
    with open(path, "rb") as stream:
        def get_tensor(name):
            entry = header[name]
            dtype = _torch_dtype_from_safetensors_name(entry["dtype"])
            shape = tuple(entry["shape"])
            start, end = entry["data_offsets"]
            if start < 0 or end - start != math.prod(shape) * dtype.itemsize:
                raise ValueError(f"Invalid DeepSeek V4.1 checkpoint extent for {name}")
            if end == start:
                return torch.empty(shape, dtype=dtype)
            stream.seek(base + start)
            payload = bytearray(end - start)
            if stream.readinto(payload) != len(payload):
                raise ValueError(f"Truncated DeepSeek V4.1 checkpoint tensor {name}")
            return torch.frombuffer(payload, dtype=dtype).reshape(shape)

        yield SimpleNamespace(get_tensor=get_tensor)


def _configure_projection_backends(model, placements, backend):
    selected = {}
    if backend == BACKEND.TORCH:
        return selected
    device_backends = {}
    for name, module in model.named_modules():
        if not isinstance(module, V41PackedLinear):
            continue
        target = placements[f"{name}.weight"]
        if target not in device_backends:
            device_backends[target] = _device_projection_backend(target, backend)
        selected_backend = device_backends[target]
        if selected_backend == BACKEND.TRITON:
            if not TRITON_AVAILABLE:
                raise RuntimeError(f"DeepSeek V4.1 requires Triton for hardware MX on {target}.")
            selected[name] = V41NativeMXLinear
        elif selected_backend == BACKEND.MARLIN and module.marlin_aligned:
            selected[name] = V41MarlinLinear
        elif backend == BACKEND.MARLIN:
            group_width = module.out_features // module.groups
            raise ValueError(
                f"DeepSeek V4.1 Marlin requires NVIDIA CUDA SM 8.0+ and tile-aligned dimensions. "
                f"Projection {name} has N={group_width}, K={module.in_features} on {target}."
            )
    if V41MarlinLinear in selected.values() and not marlin_runtime_available(torch.bfloat16):
        raise RuntimeError(f"DeepSeek V4.1 requires Marlin on this CUDA device. {marlin_runtime_error(torch.bfloat16)}")
    return selected


def load_checkpoint(checkpoint, *, selection, dtype, device, placement, backend, loader, kernel=None):
    index_name = "model.safetensors.index.json"
    index_path = Path(cached_file(checkpoint, index_name, **selection))
    assert_source_read_allowed(str(index_path.parent), str(index_path), kind="checkpoint index")
    validate_template_files(index_path.parent)
    revision = extract_commit_hash(str(index_path), None)
    if revision is not None:
        selection = {**selection, "revision": revision}
    config = loader.load_config(checkpoint, **selection)
    specs = config.gptqmodel_v41_projections or {}
    quantization = getattr(config, "quantization_config", {})
    method = quantization.get("quant_method")
    if specs and method not in (METHOD.GPTQ, METHOD.EXL3):
        raise ValueError("DeepSeek V4.1 packed projections require a GPTQ or EXL3 checkpoint configuration")
    packed_exl3 = bool(specs) and method == METHOD.EXL3
    if backend in (BACKEND.EXL3_EXLLAMA_V3, BACKEND.EXL3_TORCH) and not packed_exl3:
        raise ValueError("The DeepSeek V4.1 EXL3 backend requires packed Q4NX projections")
    if backend == BACKEND.MARLIN and packed_exl3:
        raise ValueError("DeepSeek V4.1 packed Q4NX projections require AUTO, TORCH, or an EXL3 backend")
    source_backend = BACKEND.TORCH if backend == BACKEND.EXL3_TORCH else backend
    format_config = config.gptqmodel_v41_source_quantization if specs else quantization
    format_config = format_config or {}
    if (
        format_config.get("quant_method") != "fp8"
        or format_config.get("expert_dtype") != "fp4"
        or format_config.get("scale_fmt") != "ue8m0"
        or tuple(format_config.get("weight_block_size", ())) != (32, 32)
        or format_config.get("activation_scheme") != "dynamic"
    ):
        raise ValueError("DeepSeek V4.1 Flash requires the published block-32 FP8 / FP4 checkpoint format")

    if dtype in (None, "auto"):
        dtype = config.dtype or torch.bfloat16
    if dtype != torch.bfloat16:
        raise ValueError("DeepSeek V4.1 Flash uses the checkpoint's bfloat16 compute dtype")
    config.dtype = dtype

    with torch.device("meta"):
        model = loader.from_config(config, dtype=dtype)
        if specs:
            from .gptq import _SOURCE_LINEAR_TYPES, _quantizable_path, make_gptq_projection

            for path, spec in specs.items():
                if not packed_exl3 and not _quantizable_path(path):
                    raise ValueError(f"DeepSeek V4.1 GPTQ checkpoint cannot replace {path}")
                source = model.get_submodule(path)
                if not isinstance(source, _SOURCE_LINEAR_TYPES):
                    raise ValueError(f"DeepSeek V4.1 cannot load packed projection {path}")
                if packed_exl3:
                    from .exl3 import make_q4nx_projection

                    projection = make_q4nx_projection(source, path, spec, backend, kernel)
                else:
                    projection = make_gptq_projection(source, spec)
                model.set_submodule(path, projection)
    expected = model.state_dict(keep_vars=True)
    mapped_tables = {
        f"layers.{index}.engram.embed": model.layers[index].engram.embed
        for index in config.text_config.engram_layer_ids
    }
    mapped_keys = {f"{prefix}.{leaf}" for prefix in mapped_tables for leaf in ("weight", "scale")}
    index = json.loads(index_path.read_text(encoding="utf-8"))
    shards = _checkpoint_tensors(index, expected.keys() | mapped_keys)
    published, placements = _get_placements(model, expected, device, placement, source_backend)
    if backend == BACKEND.EXL3_EXLLAMA_V3:
        for path in specs:
            target = placements[f"{path}.trellis"]
            if normalize_device(target) != DEVICE.CUDA or torch.cuda.get_device_capability(target) < (8, 0):
                raise ValueError(f"DeepSeek V4.1 Q4NX projection {path} requires NVIDIA CUDA SM80+")
    projection_classes = _configure_projection_backends(model, placements, source_backend)
    files = {Path(path).name: path for path in cached_files(checkpoint, list(shards), **selection)}
    for filename in files.values():
        validate_safetensors_file(index_path.parent, filename)
    if packed_exl3:
        expected_markers = {path + ".q4nx" for path in specs}
        actual_markers = {
            name for filename in files.values() for name in _read_safetensors_header(filename)[1]
            if name.endswith(".q4nx")
        }
        if missing := expected_markers - actual_markers:
            raise ValueError(f"Missing DeepSeek V4.1 checkpoint tensor {min(missing)}")
        if extra := actual_markers - expected_markers:
            raise ValueError(f"Unexpected DeepSeek V4.1 checkpoint tensor {min(extra)}")
    weight_map = index["weight_map"]
    table_shards = {weight_map[name] for name in mapped_keys}
    for prefix, table in mapped_tables.items():
        table.bind(files[weight_map[prefix + ".weight"]], files[weight_map[prefix + ".scale"]], prefix)
    for name, tensors in shards.items():
        resident = {source: target for source, target in tensors.items() if target not in mapped_keys}
        if not resident:
            continue
        filename = files[name]
        reader = _read_engram_shard_ranges(filename) if name in table_shards else safe_open(
            filename, framework="pt", device="cpu",
        )
        with reader as shard:
            for source, target in resident.items():
                value = _read_tensor(shard, source, expected[target], placements[target])
                parent, _, leaf = target.rpartition(".")
                module = model.get_submodule(parent)
                if isinstance(expected[target], torch.nn.Parameter):
                    value = torch.nn.Parameter(value, requires_grad=False)
                setattr(module, leaf, value)
                projection_class = projection_classes.get(parent)
                if projection_class is not None and not (module.weight.is_meta or module.scale.is_meta):
                    model.set_submodule(parent, projection_class(module))
    model.hf_device_map = published
    model.source_weight_map = weight_map
    model.source_shards = files
    for path in specs:
        model.get_submodule(path).post_init()
    if packed_exl3:
        from .exl3 import bind_q4nx_routing

        bind_q4nx_routing(model, specs)
    return model.eval(), str(index_path.parent), selection
