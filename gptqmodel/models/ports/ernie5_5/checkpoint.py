# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Indexed safetensors ingress for ERNIE 5.5 Flash."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import torch

from gptqmodel.weight_loader import safe_open
from gptqmodel_torch.ernie5_5.checkpoint import runtime_key as _runtime_key

from ....quantization.config import FORMAT
from ....utils.artifact_security import validate_safetensors_file, validate_template_files
from ....utils.checkpoint_paths import assert_source_read_allowed, native_load_options
from ....utils.hub import cached_file, cached_files, extract_commit_hash
from ....utils.torch import as_torch_device
from ....utils.vram import compute_module_sizes
from .gptq import _quantizable_path, make_gptq_projection


_SOURCE_FORMAT = {
    "quant_method": "fp8",
    "fmt": "e4m3",
    "expert_dtype": "mxfp4",
    "scale_fmt": "ue8m0",
    "activation_scheme": "dynamic",
    "weight_block_size": [128, 128],
}


def _is_source_format(config):
    if not isinstance(config, dict):
        return False
    for key, value in _SOURCE_FORMAT.items():
        if config.get(key) != value:
            return False
    return True


def _weight_map(index):
    if not isinstance(index, dict) or not isinstance(index.get("weight_map"), dict):
        raise ValueError("Invalid ERNIE checkpoint index")
    return index["weight_map"]


def _checkpoint_tensors(weight_map, expected):
    shards = defaultdict(dict)
    direct = set()
    alpha = defaultdict(set)
    for source, shard in weight_map.items():
        if not isinstance(source, str) or not isinstance(shard, str):
            raise ValueError("Invalid ERNIE checkpoint index entry")
        if Path(shard).name != shard or "\\" in shard or not shard.endswith(".safetensors"):
            raise ValueError(f"Invalid ERNIE shard name {shard!r}")
        if shard in (".", "..") or ".." in Path(shard).parts:
            raise ValueError(f"Invalid ERNIE shard name {shard!r}")
        spec = _runtime_key(source)
        target = spec.key
        if target not in expected:
            raise ValueError(f"Unexpected ERNIE checkpoint tensor {source}")
        if spec.alpha_slot is not None:
            if spec.alpha_slot not in (0, 1, 2) or spec.alpha_slot in alpha[target]:
                raise ValueError(f"Duplicate or invalid ERNIE alpha slot for {target}")
            alpha[target].add(spec.alpha_slot)
        else:
            if target in direct:
                raise ValueError(f"Duplicate ERNIE checkpoint owner for {target}")
            direct.add(target)
        shards[shard][source] = (target, spec)
    mapped = direct | alpha.keys()
    mixed = direct & alpha.keys()
    if mixed:
        raise ValueError(f"Mixed merged and separate ERNIE scales for {min(mixed)}")
    for target, slots in alpha.items():
        if slots != {0, 1, 2}:
            raise ValueError(f"Partial ERNIE alpha triple for {target}")
    missing = set(expected) - mapped
    if missing:
        raise ValueError(f"Missing ERNIE checkpoint tensor {min(missing)} ({len(missing)} missing)")
    return shards


def _validate_quantization(config, specs):
    quantization = config.quantization_config or {}
    if specs:
        if quantization.get("quant_method") != "gptq":
            raise ValueError("ERNIE GPTQ projections require a GPTQ checkpoint configuration")
        if quantization.get("format", quantization.get("checkpoint_format")) not in (
            FORMAT.GPTQ.value, FORMAT.GPTQ_V2.value,
        ):
            raise ValueError("ERNIE GPTQ projections require GPTQ or GPTQ_V2 storage")
        source = config.gptqmodel_ernie_source_quantization
        if not _is_source_format(source):
            raise ValueError("ERNIE GPTQ checkpoint must retain its FP8/MXFP4 source quantization metadata")
    else:
        if not _is_source_format(quantization):
            raise ValueError("ERNIE 5.5 requires dynamic 128x128 FP8 and MXFP4 source weights")
        if not config.gptqmodel_ernie_source_quantization:
            config.gptqmodel_ernie_source_quantization = dict(quantization)


def _placement_units(model):
    units = []
    for name, _ in model.named_parameters(recurse=False):
        units.append(name)
    for name, child in model.named_children():
        if child is None:
            continue
        if name == "layers":
            units.extend(f"{name}.{index}" for index in range(len(child)))
        elif name == "mtp":
            for child_name, nested in child.named_children():
                if child_name == "layers":
                    units.extend(f"mtp.layers.{index}" for index in range(len(nested)))
                else:
                    units.append(f"mtp.{child_name}")
        else:
            units.append(name)
    return units


def _placement_devices(budget):
    if budget is None:
        count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        return [torch.device("cuda", index) for index in range(count)] or [torch.device("cpu")], None
    from ....weight_loader import Target

    devices, budgets = [], []
    for label, size in budget.budgets:
        if label == "disk":
            raise ValueError("ERNIE requires memory for packed weights; disk offload is unavailable")
        devices.append(torch.device("cpu") if label == "cpu" else Target.parse(label).execution)
        budgets.append(size)
    if not devices:
        raise ValueError("ERNIE placement budget names no device")
    return devices, budgets


def _infer_placements(model, budget):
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
            tail = unit.startswith("mtp.") or unit in ("final_layernorm", "lm_head", "mhc_contract")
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
                f"ERNIE 5.5 does not fit {budget}: `{unit}` ({size} bytes) has no device left"
            )
        assignment[unit] = str(devices[slot])
        used += size
    return assignment


def _get_placements(model, expected, device, placement):
    from ....utils.importer import coerce_placement

    placement = coerce_placement(placement)
    root = placement.rules.get("") if placement is not None else None
    if placement is None and device is not None:
        units = {"": str(as_torch_device(device))}
    elif placement is None or (root is not None and root.is_policy and len(placement.rules) == 1):
        units = _infer_placements(model, root if root is not None and root.is_budget else None)
    else:
        if not placement.is_bound:
            raise ValueError("ERNIE 5.5 binds only whole-model policies (`accel:auto` or a budget)")
        placement.check_rules(model)
        units = None
    tensor_devices = {}
    layer_devices = {}
    for name in expected:
        if units is not None:
            path = name
            while path not in units and path:
                path = path.rpartition(".")[0]
            if path not in units:
                raise ValueError(f"ERNIE placement has no device for {name}")
            target = as_torch_device(units[path])
        else:
            resolved = placement.resolve(name)
            if resolved.offloaded:
                raise ValueError(f"ERNIE requires memory for `{name}`; it is placed at {resolved} (offload)")
            target = as_torch_device(resolved.execution)
        tensor_devices[name] = target
        parts = name.split(".")
        if parts[:2] == ["mtp", "layers"]:
            unit = ".".join(parts[:3])
        elif parts[0] in ("layers", "mtp"):
            unit = ".".join(parts[:2])
        else:
            unit = parts[0]
        if layer_devices.setdefault(unit, target) != target:
            raise ValueError(f"ERNIE requires a single device for {unit}")
    if units is None:
        units = {unit: str(device_) for unit, device_ in layer_devices.items()}
    return units, tensor_devices


def _validate_scale_bytes(value):
    if value.dtype != torch.uint8:
        raw = value.view(torch.uint8)
    else:
        raw = value
    if (raw == 255).any():
        raise ValueError("ERNIE scale uses invalid UE8M0 code 255")


def _read_tensor(shard, source, template, device, *, transpose=False):
    value = shard.get_tensor(source)
    if transpose:
        value = value.transpose(-1, -2)
    target_dtype = template.dtype
    if tuple(value.shape) != tuple(template.shape):
        raise ValueError(
            f"ERNIE tensor {source} has shape {tuple(value.shape)}, expected {tuple(template.shape)}"
        )
    if target_dtype in (torch.bfloat16, torch.float32):
        if value.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(f"ERNIE tensor {source} has unsupported floating dtype {value.dtype}")
        return value.to(device=device, dtype=target_dtype)
    if target_dtype == torch.float8_e4m3fn:
        if value.dtype != torch.float8_e4m3fn:
            raise ValueError(f"ERNIE tensor {source} has dtype {value.dtype}, expected E4M3")
        return value.to(device=device)
    if target_dtype == torch.float8_e8m0fnu:
        if value.dtype in (torch.uint8, torch.int8):
            value = value.view(torch.float8_e8m0fnu)
        elif value.dtype != torch.float8_e8m0fnu:
            raise ValueError(f"ERNIE scale {source} has unsupported dtype {value.dtype}")
        _validate_scale_bytes(value)
        return value.to(device=device)
    if target_dtype == torch.uint8:
        if value.dtype in (torch.int8, torch.uint8):
            return value.view(torch.uint8).to(device=device)
        raise ValueError(f"ERNIE packed tensor {source} has unsupported dtype {value.dtype}")
    if target_dtype == torch.int8:
        if value.dtype in (torch.int8, torch.uint8):
            return value.view(torch.int8).to(device=device)
        raise ValueError(f"ERNIE packed tensor {source} has unsupported dtype {value.dtype}")
    if value.dtype != target_dtype:
        raise ValueError(f"ERNIE tensor {source} has dtype {value.dtype}, expected {target_dtype}")
    return value.to(device=device)


def load_checkpoint(checkpoint, *, selection, dtype, device, placement, backend, loader, kernel=None):
    index_name = "model.safetensors.index.json"
    index_path = Path(cached_file(checkpoint, index_name, **selection))
    assert_source_read_allowed(str(index_path.parent), str(index_path), kind="checkpoint index")
    validate_template_files(index_path.parent)
    revision = extract_commit_hash(str(index_path), None)
    if revision is not None:
        selection = {**selection, "revision": revision}
    config = loader.load_config(checkpoint, **native_load_options(selection))
    specs = config.gptqmodel_ernie_projections
    _validate_quantization(config, specs)

    if dtype in (None, "auto"):
        dtype = config.dtype or torch.bfloat16
    if isinstance(dtype, str):
        if dtype.lower() in ("bfloat16", "bf16"):
            dtype = torch.bfloat16
        else:
            raise ValueError("ERNIE 5.5 requires bfloat16 compute; FP32 and other compute dtypes are rejected")
    if dtype != torch.bfloat16:
        raise ValueError("ERNIE 5.5 requires bfloat16 compute; FP32 and other compute dtypes are rejected")
    config.dtype = dtype

    weight_map = _weight_map(json.loads(index_path.read_text(encoding="utf-8")))
    with torch.device("meta"):
        model = loader.build(config, dtype=dtype)
        if specs:
            for path, spec in specs.items():
                if not _quantizable_path(path):
                    raise ValueError(f"ERNIE GPTQ checkpoint cannot replace {path}")
                try:
                    source = model.get_submodule(path)
                except AttributeError as exc:
                    raise ValueError(f"ERNIE GPTQ checkpoint names missing projection {path}") from exc
                output_groups = None
                if path.endswith(".wkv_b") and f"{path}.projections.1.qweight" in weight_map:
                    # Previous ERNIE exports packed each MLA head separately.
                    output_groups = config.hybrid_mla_num_attention_heads
                model.set_submodule(path, make_gptq_projection(source, spec, output_groups=output_groups))
    expected = model.state_dict(keep_vars=True)
    shards = _checkpoint_tensors(weight_map, set(expected))
    published, placements = _get_placements(model, expected, device, placement)
    files = {Path(path).name: path for path in cached_files(checkpoint, list(shards), **selection)}
    for filename in files.values():
        validate_safetensors_file(index_path.parent, filename)

    pending_alpha = defaultdict(dict)
    for shard_name, tensors in shards.items():
        filename = files[shard_name]
        with safe_open(filename, framework="pt", device="cpu") as shard:
            actual = set(shard.keys())
            mapped = set(tensors)
            if actual != mapped:
                missing_keys = sorted(mapped - actual)
                extra_keys = sorted(actual - mapped)
                raise ValueError(
                    f"ERNIE shard {shard_name} tensor set differs from index: "
                    f"missing={missing_keys[:3]} unexpected={extra_keys[:3]}"
                )
            for source, (target, spec) in tensors.items():
                template = expected[target]
                if spec.alpha_slot is not None:
                    if template.shape != (3,) or template.dtype not in (torch.float32, torch.bfloat16):
                        raise ValueError(f"ERNIE alpha target {target} must have three slots")
                    raw = shard.get_tensor(source)
                    if raw.numel() != 1:
                        raise ValueError(f"ERNIE alpha tensor {source} must contain one element")
                    if raw.dtype not in (torch.bfloat16, torch.float32):
                        raise ValueError(f"ERNIE alpha tensor {source} has unsupported dtype {raw.dtype}")
                    value = raw.reshape(())
                else:
                    value = _read_tensor(shard, source, template, placements[target], transpose=spec.transpose)
                    if target.endswith(".qzeros_format") and value.item() != 2:
                        raise ValueError(f"ERNIE GPTQ tensor {source} requires the v2 zero-point convention")
                if spec.alpha_slot is None:
                    parent, _, leaf = target.rpartition(".")
                    module = model.get_submodule(parent)
                    if isinstance(template, torch.nn.Parameter):
                        value = torch.nn.Parameter(value, requires_grad=False)
                    setattr(module, leaf, value)
                else:
                    # Defer stacking until all three scalar slots are read.
                    pending_alpha[target][spec.alpha_slot] = value
    for target, slots in pending_alpha.items():
        template = expected[target]
        value = torch.stack([slots[0], slots[1], slots[2]]).to(device=placements[target], dtype=template.dtype)
        parent, _, leaf = target.rpartition(".")
        module = model.get_submodule(parent)
        if isinstance(template, torch.nn.Parameter):
            value = torch.nn.Parameter(value, requires_grad=False)
        setattr(module, leaf, value)

    for path in specs:
        model.get_submodule(path).post_init()
    from gptqmodel_torch.placement_traits import update_placement

    model.hf_device_map = published
    update_placement(model, execution_devices=frozenset(map(str, published.values())))
    return model.eval(), str(index_path.parent), selection
