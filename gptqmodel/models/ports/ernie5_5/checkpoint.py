# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Strict indexed loading for the published ERNIE 5.5 Flash checkpoint."""

import json
from collections import defaultdict
from pathlib import Path

import torch
from torch import nn

from gptqmodel.weight_loader import safe_open

from ....quantization.config import METHOD
from ....utils.artifact_security import validate_safetensors_file, validate_template_files
from ....utils.checkpoint_paths import assert_source_read_allowed
from ....utils.hub import cached_file, cached_files, extract_commit_hash
from ....utils.torch import as_torch_device
from ....utils.vram import compute_module_sizes


_ATTN_RENAMES = {
    "linear_q_down_proj": "wq_a",
    "linear_q_up_proj": "wq_b",
    "q_layernorm": "q_norm",
    "gate_proj": "gate",
    "linear_kv_proj": "wkv",
    "kv_layernorm": "kv_norm",
    "o_proj": "wo_b",
    "q_a_proj": "wq_a",
    "q_a_layernorm": "q_norm",
    "q_b_proj": "wq_b",
    "kv_a_proj_with_mqa": "wkv_a",
    "kv_a_layernorm": "kv_norm",
    "kv_b_proj": "wkv_b",
    "vha_postmix_U": "vha_u",
    "vha_postmix_V": "vha_v",
}


def _map_expert_leaf(leaf):
    if leaf.startswith("w1."):
        return "gate." + leaf[3:]
    if leaf.startswith("w3."):
        return "up." + leaf[3:]
    if leaf.startswith("w2."):
        return "down." + leaf[3:]
    return leaf


def _map_moe_field(field):
    if field.startswith("experts."):
        rest = field[len("experts.") :]
        expert, _, leaf = rest.partition(".")
        return f"experts.{expert}.{_map_expert_leaf(leaf)}"
    if field.startswith("shared_experts."):
        rest = field[len("shared_experts.") :]
        return "shared_experts." + _map_expert_leaf(rest)
    if field == "gate.weight":
        return "router.weight"
    if field == "gate.weight_1":
        return "router.weight_1"
    if field == "gate.routed_scaling_factor_param":
        return "router.routed_scaling_factor"
    if field == "e_score_correction_bias":
        return "router.e_score_correction_bias"
    return field


def _map_attention(suffix):
    if suffix in ("self_attn.vha_postmix_U", "self_attn.vha_postmix_V"):
        return "self_attn." + _ATTN_RENAMES[suffix.rsplit(".", 1)[-1]]
    if suffix == "self_attn.linear_o_group_proj":
        return "self_attn.wo_a.weight"
    if suffix == "self_attn.linear_o_group_proj_scale_inv":
        return "self_attn.wo_a.scale"
    if suffix.startswith("self_attn."):
        field = suffix[len("self_attn.") :]
        if field.startswith("core_attention."):
            core = field[len("core_attention.") :]
            if core in ("attn_sink", "softmax_offset"):
                return "self_attn.attn_sink"
            if core.startswith("compressor."):
                leaf = core[len("compressor.") :]
                if leaf == "linear_wkv.weight":
                    return "self_attn.compressor.wkv.weight"
                if leaf == "linear_wgate.weight":
                    return "self_attn.compressor.wgate.weight"
                return "self_attn.compressor." + leaf
            if core.startswith("indexer."):
                leaf = core[len("indexer.") :]
                if leaf.endswith(".weight_scale_inv"):
                    return "self_attn.indexer." + leaf[: -len("_scale_inv")]
                return "self_attn.indexer." + leaf
            return None
        base, dot, leaf = field.rpartition(".")
        if not dot:
            base, leaf = field, ""
        if base in _ATTN_RENAMES:
            mapped = _ATTN_RENAMES[base]
            return "self_attn." + mapped + (("." + leaf) if dot else "")
        return None
    return None


def _scale_target(target):
    if target.endswith(".weight"):
        return target[:-7] + ".scale"
    return target


def _map_layer_suffix(suffix):
    if suffix in ("input_layernorm.weight", "post_attention_layernorm.weight"):
        return suffix, "identity"
    if suffix.endswith(".weight_scale_inv"):
        base = suffix[: -len(".weight_scale_inv")]
        mapped = _map_layer_suffix(base + ".weight")
        if mapped is None:
            return None
        target, transform = mapped
        return _scale_target(target), transform
    mapped = _map_attention(suffix)
    if mapped is not None:
        return mapped, "identity"
    if suffix.startswith("block_sparse_moe."):
        return "mlp." + _map_moe_field(suffix[len("block_sparse_moe.") :]), "identity"
    if suffix.startswith(("mlp.gate_proj.", "mlp.up_proj.", "mlp.down_proj.")):
        parts = suffix.split(".")
        target = {"gate_proj": "gate", "up_proj": "up", "down_proj": "down"}[parts[1]]
        return "mlp." + target + "." + ".".join(parts[2:]), "identity"
    if suffix.startswith("mlp."):
        return suffix, "identity"
    if suffix in (
        "self_attention_hyper_connection.mapping_proj.weight",
        "mlp_hyper_connection.mapping_proj.weight",
    ):
        kind = "attn_hc" if suffix.startswith("self") else "ffn_hc"
        return f"{kind}.fn", "transpose"
    for branch, kind in (
        ("self_attention_hyper_connection", "attn_hc"),
        ("mlp_hyper_connection", "ffn_hc"),
    ):
        if suffix == f"{branch}.bias":
            return f"{kind}.base", "identity"
        for slot, name in enumerate(("alpha_pre", "alpha_post", "alpha_res")):
            if suffix == f"{branch}.{name}":
                return f"{kind}.scale", ("alpha", slot)
    return None


def source_to_runtime(name):
    if name == "model.embed_tokens.weight":
        return "token_embedding.weight", "identity"
    if name == "model.norm.weight":
        return "final_layernorm.weight", "identity"
    if name == "model.lm_head.multimax_ranges":
        return "lm_head.multimax_ranges", "identity"
    if name == "model.lm_head.multimax_ts":
        return "lm_head.multimax_ts", "identity"
    if name == "model.mhc_contract.hc_head_fn":
        return "mhc_contract.fn", "transpose"
    if name == "model.mhc_contract.hc_head_base":
        return "mhc_contract.base", "identity"
    if name == "model.mhc_contract.hc_head_scale":
        return "mhc_contract.scale", "identity"
    if name.startswith("model.layers."):
        rest = name[len("model.layers.") :]
        index, _, suffix = rest.partition(".")
        if not index.isdigit():
            raise ValueError(f"Invalid ERNIE layer key {name}")
        mapped = _map_layer_suffix(suffix)
        if mapped is None:
            raise ValueError(f"Unsupported ERNIE layer tensor {name}")
        target, transform = mapped
        return f"layers.{index}.{target}", transform
    if name.startswith("model.mtp."):
        rest = name[len("model.mtp.") :]
        if rest.startswith("feature_projection."):
            if rest == "feature_projection.weight_scale_inv":
                return "mtp.feature_projection.scale", "identity"
            return "mtp." + rest, "identity"
        if rest == "norm.weight":
            return "mtp.final_layernorm.weight", "identity"
        if rest.startswith("feature_norm."):
            return "mtp." + rest, "identity"
        if rest == "mhc_contract.hc_head_fn":
            return "mtp.mhc_contract.fn", "transpose"
        if rest == "mhc_contract.hc_head_base":
            return "mtp.mhc_contract.base", "identity"
        if rest == "mhc_contract.hc_head_scale":
            return "mtp.mhc_contract.scale", "identity"
        if rest.startswith("markov_head."):
            transform = "transpose" if rest == "markov_head.markov_w1.weight" else "identity"
            return "mtp." + rest, transform
        if rest.startswith("confidence_head."):
            return "mtp." + rest, "identity"
        index, _, suffix = rest.partition(".")
        if not index.isdigit():
            raise ValueError(f"Invalid ERNIE draft key {name}")
        mapped = _map_layer_suffix(suffix)
        if mapped is None:
            raise ValueError(f"Unsupported ERNIE draft tensor {name}")
        target, transform = mapped
        return f"mtp.layers.{index}.{target}", transform
    if name.startswith("mtp.norm."):
        return name.replace("mtp.norm.", "mtp.final_layernorm.", 1), "identity"
    base, _, leaf = name.partition(".")
    legacy_roots = {"embed": "token_embedding", "norm": "final_layernorm", "head": "lm_head"}
    if base in legacy_roots:
        return f"{legacy_roots[base]}.{leaf}", "identity"
    if base in ("layers", "mtp", "token_embedding", "final_layernorm", "lm_head", "mhc_contract"):
        return name, "identity"
    raise ValueError(f"Unsupported ERNIE checkpoint tensor {name}")


def _checkpoint_tensors(index, expected):
    shards = defaultdict(dict)
    mapped = set()
    slots = defaultdict(set)
    for source, shard in index["weight_map"].items():
        target, transform = source_to_runtime(source)
        if Path(shard).name != shard or "\\" in shard or not shard.endswith(".safetensors"):
            raise ValueError(f"Invalid ERNIE shard name {shard!r}")
        if target not in expected:
            raise ValueError(f"Unexpected ERNIE checkpoint tensor {source}")
        slot = transform[1] if isinstance(transform, tuple) and transform[0] == "alpha" else None
        if target in mapped and (slot is None or target not in slots):
            raise ValueError(f"Duplicate ERNIE checkpoint tensor {source}")
        if slot is not None:
            if slot in slots[target]:
                raise ValueError(f"Duplicate ERNIE hyper-connection scale slot {source}")
            slots[target].add(slot)
        shards[shard][source] = (target, transform)
        mapped.add(target)
    missing = set(expected) - mapped
    if missing:
        raise ValueError(f"Missing ERNIE checkpoint tensor {min(missing)} ({len(missing)} missing)")
    for target in slots:
        if slots[target] != {0, 1, 2}:
            raise ValueError(f"ERNIE hyper-connection scale {target} must have pre, post, and residual entries")
    return shards


def _validate_quantization(config):
    specs = config.gptqmodel_ernie_projections
    if specs:
        if config.checkpoint_quantization.get("quant_method") != METHOD.GPTQ.value:
            raise ValueError("ERNIE packed projections require GPTQ checkpoint quantization")
        source = config.gptqmodel_ernie_source_quantization or {}
    else:
        source = config.checkpoint_quantization
    if (
        source.get("quant_method") != "fp8"
        or source.get("fmt") != "e4m3"
        or source.get("expert_dtype") != "mxfp4"
        or source.get("scale_fmt") != "ue8m0"
        or tuple(source.get("weight_block_size", ())) != (128, 128)
        or source.get("activation_scheme") != "dynamic"
    ):
        raise ValueError("ERNIE 5.5 requires dynamic block-128 FP8 with MXFP4 experts and UE8M0 scales")


def _validate_tensor(source, value, slot, transform):
    if isinstance(transform, tuple) and transform[0] == "alpha":
        if value.numel() != 1 or value.dtype not in (torch.float32, torch.bfloat16):
            raise ValueError(f"ERNIE scale {source} must be a scalar floating value")
        return
    if transform == "transpose":
        if value.ndim != 2:
            raise ValueError(f"ERNIE transposed tensor {source} must be rank two")
        value = value.t()
    if value.shape != slot.shape:
        raise ValueError(f"ERNIE tensor {source} has shape {tuple(value.shape)}, expected {tuple(slot.shape)}")
    expected = slot.dtype
    if expected == torch.float8_e4m3fn:
        if value.dtype != torch.float8_e4m3fn:
            raise ValueError(f"ERNIE FP8 tensor {source} has dtype {value.dtype}")
    elif expected == torch.int8:
        if value.dtype not in (torch.int8, torch.uint8):
            raise ValueError(f"ERNIE MXFP4 tensor {source} has dtype {value.dtype}")
    elif expected == torch.float8_e8m0fnu:
        if value.dtype not in (torch.uint8, torch.float8_e8m0fnu):
            raise ValueError(f"ERNIE E8M0 scale {source} has dtype {value.dtype}")
    elif expected in (torch.bfloat16, torch.float32):
        if value.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(f"ERNIE tensor {source} has dtype {value.dtype}")
    elif expected in (torch.int8, torch.int16, torch.int32, torch.int64, torch.float16):
        if value.dtype != expected:
            raise ValueError(f"ERNIE tensor {source} has dtype {value.dtype}, expected {expected}")
    else:
        raise ValueError(f"ERNIE tensor {source} targets unsupported dtype {expected}")


def _convert(value, slot, transform):
    if isinstance(transform, tuple) and transform[0] == "alpha":
        return value.to(torch.float32).reshape(())
    if transform == "transpose":
        value = value.t()
    if slot.dtype == torch.int8:
        return value.view(torch.int8)
    if slot.dtype == torch.float8_e8m0fnu and value.dtype == torch.uint8:
        value = value.view(torch.float8_e8m0fnu)
    if slot.dtype in (torch.bfloat16, torch.float32):
        value = value.to(slot.dtype)
    elif slot.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.float16):
        value = value.to(slot.dtype)
    return value


_HEAD_UNITS = ("final_layernorm", "lm_head")


def _placement_units(model):
    units = []
    for name, _ in model.named_parameters(recurse=False):
        units.append(name)
    for name, child in model.named_children():
        if child is None:
            continue
        if name == "layers":
            units.extend(f"layers.{index}" for index in range(len(child)))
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
            raise ValueError("ERNIE 5.5 requires memory for its packed weights. Disk offload is unavailable.")
        devices.append(torch.device("cpu") if label == "cpu" else Target.parse(label).execution)
        budgets.append(size)
    if not devices:
        raise ValueError("ERNIE 5.5 placement budget names no device.")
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
                f"ERNIE 5.5 does not fit {budget}: `{unit}` "
                f"({size} bytes) has no device left. Raise a budget or pass an explicit placement.",
            )
        assignment[unit] = str(devices[slot])
        used += size
    return assignment


def _device_targets(model, expected, device, placement):
    from ....utils.importer import coerce_placement

    placement = coerce_placement(placement)
    root = placement.rules.get("") if placement is not None else None
    if placement is None and device is not None:
        units = {"": str(as_torch_device(device))}
    elif placement is None or (root is not None and root.is_policy and len(placement.rules) == 1):
        units = _infer_placements(model, root if root is not None and root.is_budget else None)
    else:
        if not placement.is_bound:
            raise ValueError("ERNIE 5.5 binds only whole-model policies (`accel:auto` or a budget).")
        placement.check_rules(model)
        units = None

    targets = {}
    published = {}
    for name in expected:
        if units is not None:
            path = name
            while path not in units and path:
                path = path.rpartition(".")[0]
            if path not in units:
                raise ValueError(f"ERNIE 5.5 placement has no device for {name}")
            target = as_torch_device(units[path])
        else:
            resolved = placement.resolve(name)
            if resolved.offloaded:
                raise ValueError(f"ERNIE 5.5 tensor {name} is placed at an offloaded target")
            target = as_torch_device(resolved.execution)
        targets[name] = target
        parts = name.split(".")
        if parts[0] == "layers":
            unit = ".".join(parts[:2])
        elif parts[:2] == ["mtp", "layers"]:
            unit = ".".join(parts[:3])
        elif parts[0] == "mtp":
            unit = ".".join(parts[:2])
        else:
            unit = parts[0]
        if published.setdefault(unit, str(target)) != str(target):
            raise ValueError(f"ERNIE 5.5 requires a single device for {unit}")
    if units is None:
        units = published
    return units, targets


def load_checkpoint(checkpoint, *, selection, dtype, device, placement, backend, loader, kernel=None):
    del backend, kernel
    index_path = Path(cached_file(checkpoint, "model.safetensors.index.json", **selection))
    assert_source_read_allowed(str(index_path.parent), str(index_path), kind="checkpoint index")
    validate_template_files(index_path.parent)
    revision = extract_commit_hash(str(index_path), None)
    if revision is not None:
        selection = {**selection, "revision": revision}
    config = loader.load_config(checkpoint, **selection)
    _validate_quantization(config)
    if dtype in (None, "auto"):
        dtype = config.dtype or torch.bfloat16
    if dtype != torch.bfloat16:
        raise ValueError("ERNIE 5.5 Flash uses the checkpoint's bfloat16 compute dtype")
    config.dtype = dtype
    with torch.device("meta"):
        model = loader.from_config(config, dtype=dtype)
        specs = config.gptqmodel_ernie_projections
        if specs:
            from .gptq import make_gptq_projection

            for path, spec in specs.items():
                model.set_submodule(path, make_gptq_projection(model.get_submodule(path), spec))
    expected = model.state_dict(keep_vars=True)
    index = json.loads(index_path.read_text(encoding="utf-8"))
    shards = _checkpoint_tensors(index, expected.keys())
    published, targets = _device_targets(model, expected, device, placement)
    files = {Path(path).name: path for path in cached_files(checkpoint, list(shards), **selection)}
    for filename in files.values():
        validate_safetensors_file(index_path.parent, filename)
    alpha = defaultdict(dict)
    for shard, entries in shards.items():
        filename = files[shard]
        with safe_open(filename, framework="pt", device="cpu") as handle:
            for source, (target, transform) in entries.items():
                slot = expected[target]
                value = handle.get_tensor(source)
                _validate_tensor(source, value, slot, transform)
                value = _convert(value, slot, transform)
                parent, _, leaf = target.rpartition(".")
                module = model.get_submodule(parent)
                if isinstance(transform, tuple) and transform[0] == "alpha":
                    alpha[target][transform[1]] = value
                    continue
                value = value.to(device=targets[target])
                if slot.dtype == torch.float8_e8m0fnu and bool((value.view(torch.uint8) == 255).any()):
                    raise ValueError(f"ERNIE scale {source} uses the invalid E8M0 NaN code")
                if target.endswith(".qzeros_format") and value.item() != 2:
                    raise ValueError(f"ERNIE GPTQ tensor {source} requires the v2 zero-point convention")
                if isinstance(slot, nn.Parameter):
                    setattr(module, leaf, nn.Parameter(value, requires_grad=False))
                else:
                    setattr(module, leaf, value)
    for target, values in alpha.items():
        parent, _, leaf = target.rpartition(".")
        module = model.get_submodule(parent)
        packed = torch.stack([values[index].to(device=targets[target]) for index in range(3)])
        setattr(module, leaf, nn.Parameter(packed, requires_grad=False))
    specs = config.gptqmodel_ernie_projections
    if specs:
        for path in specs:
            model.get_submodule(path).post_init()
    model.hf_device_map = published
    model.source_weight_map = index["weight_map"]
    model.source_shards = files
    return model.eval(), str(index_path.parent), selection


__all__ = ["load_checkpoint", "source_to_runtime"]
