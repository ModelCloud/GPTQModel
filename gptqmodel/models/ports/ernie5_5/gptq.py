# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Projection-level GPTQ quantization for ERNIE 5.5 Flash packed projections."""

from __future__ import annotations

import math
from collections import defaultdict

import torch
from torch import nn

from gptqmodel_torch.ernie5_5.layers import PackedFP8Linear, PackedMXFP4Linear
from gptqmodel_torch.ernie5_5.ops import fp8_roundtrip
from gptqmodel_torch.forward_dtype_lock import ForwardDtypeLockMixin
from gptqmodel_torch.model_nodes import inherit_module_node

from ....looper.gptq_processor import clone_gptq_config_for_module
from ....looper.loop_processor import prepare_calibration_dataset_once
from ....nn_modules.qlinear.torch import TorchLinear
from ....quantization.config import FORMAT, METHOD, CalibrationConfig
from ....quantization.gptq import GPTQ
from ....quantization.iterative_gptq import IterativeGPTQ
from ....utils.packing import hf_pack_layer
from ....utils.torch import as_torch_device


_SOURCE_LINEAR_TYPES = (PackedFP8Linear, PackedMXFP4Linear)


def _quantizable_path(path):
    if not isinstance(path, str):
        return False
    parts = path.split(".")
    if len(parts) < 3 or parts[0] != "layers" or not parts[1].isdigit():
        return False
    branch = parts[2]
    if branch == "self_attn":
        return len(parts) == 4 and parts[3] in (
            "wq_a", "wq_b", "wkv", "wkv_a", "wkv_b", "wo_a", "wo_b"
        )
    if branch == "mlp":
        leaf = parts[3] if len(parts) > 3 else ""
        if len(parts) == 4 and leaf in (
            "gate", "up", "down", "fc1_latent_proj", "fc2_latent_proj"
        ):
            return True
        if len(parts) == 5 and leaf == "shared_experts":
            return parts[4] in ("gate", "up", "down")
        if (
            len(parts) == 6
            and leaf == "experts"
            and parts[4].isdigit()
            and str(int(parts[4])) == parts[4]
        ):
            return parts[5] in ("gate", "up", "down")
    return False


class ErnieGPTQLinear(ForwardDtypeLockMixin, nn.Module):
    """A packed GPTQ projection preserving the source output dtype policy."""

    def __init__(self, in_features, out_features, groups, rounded_input, output_fp32, spec, *, split_input):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.groups = int(groups)
        self.split_input = split_input
        self.rounded_input = bool(rounded_input)
        self.output_fp32 = bool(output_fp32)
        if self.out_features % self.groups:
            raise ValueError("ERNIE GPTQ projection groups must divide output width")
        group_width = self.out_features // self.groups
        self.projections = nn.ModuleList(
            TorchLinear(
                bits=int(spec["bits"]),
                group_size=int(spec["group_size"]),
                sym=bool(spec["sym"]),
                desc_act=bool(spec["desc_act"]),
                pack_dtype=getattr(torch, spec["pack_dtype"]),
                in_features=self.in_features,
                out_features=group_width,
                bias=False,
                format=FORMAT.GPTQ_V2,
                compile=False,
            )
            for _ in range(self.groups)
        )

    def post_init(self):
        for module in self.projections:
            module.qzero_format(format=2)
            module.post_init()

    def decoded_weight(self):
        weights = [module.dequantize_weight(dtype=torch.float32).T for module in self.projections]
        return weights[0] if self.groups == 1 else torch.cat(weights, dim=0)

    def forward(self, x):
        target_dtype = torch.float32 if self.output_fp32 else x.dtype

        if not self.split_input:
            values = fp8_roundtrip(x) if self.rounded_input else x
            out = torch.nn.functional.linear(
                values.to(target_dtype), self.decoded_weight().to(target_dtype)
            )
        else:
            if x.shape[-1] != self.in_features * self.groups:
                raise ValueError("ERNIE grouped GPTQ projection input width differs from its geometry")
            grouped = x.unflatten(-1, (self.groups, self.in_features))
            if self.rounded_input:
                grouped = fp8_roundtrip(grouped)
            parts = []
            for module, group in zip(self.projections, grouped.unbind(-2), strict=True):
                weight = module.dequantize_weight(dtype=torch.float32)
                parts.append(
                    torch.nn.functional.linear(group.to(target_dtype), weight.to(target_dtype).T)
                )
            out = torch.stack(parts, dim=-2).flatten(-2)
        return out if self.output_fp32 else out.to(x.dtype)


def make_gptq_projection(source, spec, *, output_groups=None):
    if not isinstance(spec, dict) or set(spec) != {
        "bits", "group_size", "sym", "desc_act", "pack_dtype"
    }:
        raise ValueError("Invalid ERNIE GPTQ projection specification")
    if (
        not isinstance(spec["bits"], int)
        or isinstance(spec["bits"], bool)
        or spec["bits"] <= 0
        or not isinstance(spec["group_size"], int)
        or isinstance(spec["group_size"], bool)
        or (spec["group_size"] != -1 and spec["group_size"] <= 0)
    ):
        raise ValueError("Invalid ERNIE GPTQ bit or group specification")
    if not isinstance(spec["sym"], bool) or not isinstance(spec["desc_act"], bool):
        raise ValueError("Invalid ERNIE GPTQ symmetry or descending activation specification")
    if spec["pack_dtype"] not in ("int8", "int16", "int32"):
        raise ValueError("Invalid ERNIE GPTQ pack dtype")
    if not isinstance(source, _SOURCE_LINEAR_TYPES):
        raise ValueError("ERNIE GPTQ projection must replace a packed decoder projection")
    replacement = ErnieGPTQLinear(
        source.in_features,
        source.out_features,
        source.groups if output_groups is None else output_groups,
        source.round_input,
        source.output_fp32,
        spec,
        split_input=source.groups > 1,
    )
    return inherit_module_node(source, replacement)


def _quantize_projection(path, module, inputs, config):
    destination = module.weight.device
    device = destination if config.placement.device is None else as_torch_device(config.placement.device)
    source = module.decoded_weight().to(device=device, dtype=torch.bfloat16)
    groups = module.groups
    k = module.in_features
    solver = IterativeGPTQ if config.iterative is not None else GPTQ
    storage = config.iterative_gptq_storage_config()
    spec = {
        "bits": int(config.bits),
        "group_size": int(config.group_size),
        "sym": bool(storage.sym),
        "desc_act": bool(config.desc_act),
        "pack_dtype": str(config.pack_dtype).removeprefix("torch."),
    }
    replacement = make_gptq_projection(module, spec)
    reports = []
    rows = source.chunk(groups)
    for index, weight in enumerate(rows):
        dense = nn.Linear(k, weight.size(0), bias=False, device="meta", dtype=weight.dtype)
        dense.weight = nn.Parameter(weight, requires_grad=False)
        task = solver(dense, qcfg=config)
        try:
            task.quantizer.configure(perchannel=True)
            for value in inputs:
                group = value.unflatten(-1, (groups, k))[..., index, :] if groups > 1 else value
                group = group.to(device)
                task.add_batch(fp8_roundtrip(group) if module.round_input else group, None)
            quantized, scales, zeros, group_index, seconds, loss, damp, samples = task.quantize()
            diagnostics = getattr(task, "iterative_gptq_diagnostics", None)
        finally:
            task.free()
        if not samples or not math.isfinite(loss) or not torch.isfinite(scales).all():
            raise ValueError(f"Invalid GPTQ result for ERNIE projection {path}")
        dense.weight = nn.Parameter(quantized.cpu(), requires_grad=False)
        hf_pack_layer(
            replacement.projections[index],
            dense,
            scales.cpu(),
            zeros.cpu(),
            group_index.cpu(),
            pack_impl=config.pack_impl,
            device=device,
            checkpoint_format=FORMAT.GPTQ_V2,
        )
        reports.append({"module": path, "group": index, "samples": samples, "loss": loss, "damp": damp, "duration": seconds})
        if diagnostics:
            reports[-1]["iterative_gptq_diagnostics"] = diagnostics
    replacement.to(destination)
    replacement.post_init()
    return replacement, spec, reports


@torch.no_grad()
def quantize_projections(wrapper, calibration, projections):
    config = getattr(wrapper, "quantize_config", None)
    if config is None or config.method != METHOD.GPTQ or config.format not in (FORMAT.GPTQ, FORMAT.GPTQ_V2):
        raise ValueError("ERNIE projection quantization requires a GPTQ config and GPTQ/GPTQ_V2 export")
    if wrapper.quantized:
        raise ValueError("ERNIE projection quantization requires a published source checkpoint")
    if not isinstance(calibration, CalibrationConfig) or calibration.dataset is None:
        raise TypeError("ERNIE projection quantization requires CalibrationConfig with a dataset")
    if (
        calibration.has_attn_sink_exclusion
        or calibration.has_attn_sink_weight
        or calibration.adapter_dataset is not None
    ):
        raise ValueError("ERNIE projection calibration supports supplied token rows directly")
    if (
        not isinstance(projections, (list, tuple))
        or not projections
        or any(not isinstance(path, str) or not path for path in projections)
        or len(set(projections)) != len(projections)
    ):
        raise ValueError("Specify unique ERNIE decoder projection paths")

    model = wrapper.model
    selected = {}
    for path in projections:
        if not _quantizable_path(path):
            raise ValueError(f"ERNIE preserves this weight and cannot GPTQ quantize {path}")
        try:
            module = model.get_submodule(path)
        except AttributeError as exc:
            raise ValueError(f"ERNIE projection {path} does not exist") from exc
        if not isinstance(module, _SOURCE_LINEAR_TYPES):
            raise ValueError(f"ERNIE projection {path} is not a packed decoder projection")
        resolved = clone_gptq_config_for_module(config, path)
        if resolved is None:
            continue
        if (
            resolved.gptaq is not None
            or resolved.foem is not None
            or resolved.rescomp is not None
            or resolved.jointq is not None
            or getattr(resolved, "adapter", None)
        ):
            raise ValueError("ERNIE projection quantization supports GPTQ only")
        selected[path] = module, resolved
    if not selected:
        raise ValueError("No ERNIE projections matched the quantization configuration")

    batches = prepare_calibration_dataset_once(
        calibration.bind(wrapper.prepare_dataset, batch_size=wrapper._calibration_batch_size(calibration))
    )
    activations = defaultdict(list)

    def hook(path):
        def capture(_module, args):
            activations[path].append(args[0].detach().to(device="cpu", copy=True))
        return capture

    def capture_latent(path):
        def capture(_module, _args, output):
            activations[path].append(output.detach().to(device="cpu", copy=True))
        return capture

    handles = []
    try:
        for path, (module, _) in selected.items():
            if path.endswith(".wkv_b"):
                norm = model.get_submodule(path.rsplit(".", 1)[0] + ".kv_norm")
                handles.append(norm.register_forward_hook(capture_latent(path)))
            else:
                handles.append(module.register_forward_pre_hook(hook(path)))
        for batch in batches:
            model(**batch, use_cache=False, logits_to_keep=1)
    finally:
        for handle in handles:
            handle.remove()

    replacements, specs, reports = {}, {}, []
    for path, (module, resolved) in selected.items():
        inputs = activations.pop(path, None)
        if not inputs:
            raise ValueError(f"Calibrate ERNIE projection {path} with inputs that exercise it")
        replacement, spec, report = _quantize_projection(path, module, inputs, resolved)
        replacements[path] = replacement
        specs[path] = spec
        reports.extend(report)
    for path, replacement in replacements.items():
        model.set_submodule(path, replacement)
    source = model.config.gptqmodel_ernie_source_quantization
    if not source:
        source = model.config.quantization_config or {}
        model.config.gptqmodel_ernie_source_quantization = dict(source)
    model.config.gptqmodel_ernie_projections = specs
    model.eval()
    wrapper.quantized = True
    return {config.method.value: reports}
