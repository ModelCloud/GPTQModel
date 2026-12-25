# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Projection-level GPTQ quantization for ERNIE 5.5 Flash packed projections."""

from __future__ import annotations

import math
from collections import defaultdict

import torch
from torch import nn

from gptqmodel.weight_loader import safe_open
from gptqmodel_torch.ernie5_5.layers import PackedFP8Linear, PackedMXFP4Linear
from gptqmodel_torch.ernie5_5.ops import decode_fp8, decode_mxfp4, fp8_roundtrip

from ....looper.gptq_processor import clone_gptq_config_for_module
from ....looper.loop_processor import prepare_calibration_dataset_once
from ....nn_modules.qlinear.torch import TorchLinear
from ....quantization.config import FORMAT, METHOD, CalibrationConfig
from ....quantization.gptq import GPTQ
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


def _is_rounded_input(source):
    if isinstance(source, PackedFP8Linear):
        return bool(source.round_input)
    return False


def _is_output_fp32(source):
    if isinstance(source, PackedMXFP4Linear):
        return True
    return bool(getattr(source, "output_fp32", False))


class ErnieGPTQLinear(nn.Module):
    def __init__(self, in_features, out_features, groups, rounded_input, output_fp32, bias, spec):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.groups = int(groups)
        self.rounded_input = bool(rounded_input)
        self.output_fp32 = bool(output_fp32)
        self.has_bias = bool(bias)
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
                bias=self.has_bias,
                format=FORMAT.GPTQ_V2,
                compile=False,
            )
            for _ in range(self.groups)
        )

    def post_init(self):
        for module in self.projections:
            module.qzero_format(format=2)
            module.post_init()

    def forward(self, x):
        values = fp8_roundtrip(x) if self.rounded_input else x
        target_dtype = torch.float32 if self.output_fp32 else x.dtype

        if self.groups == 1:
            weight = self.projections[0].dequantize_weight(dtype=torch.float32)
            out = torch.nn.functional.linear(
                values.to(target_dtype), weight.to(target_dtype).T
            )
        else:
            if values.shape[-1] != self.in_features * self.groups:
                raise ValueError("ERNIE grouped GPTQ projection input width differs from its geometry")
            grouped = values.unflatten(-1, (self.groups, self.in_features))
            parts = []
            for module, group in zip(self.projections, grouped.unbind(-2), strict=True):
                weight = module.dequantize_weight(dtype=torch.float32)
                parts.append(
                    torch.nn.functional.linear(group.to(target_dtype), weight.to(target_dtype).T)
                )
            out = torch.stack(parts, dim=-2).flatten(-2)
        return out if self.output_fp32 else out.to(x.dtype)


def make_gptq_projection(source, spec):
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
    groups = getattr(source, "groups", 1)
    bias = getattr(source, "bias", None)
    return ErnieGPTQLinear(
        source.in_features,
        source.out_features,
        groups,
        _is_rounded_input(source),
        _is_output_fp32(source),
        bias is not None,
        spec,
    )


def _source_name(model, name):
    return model.source_key_map.get(name, name)


def _source_weight(model, path, device):
    name = _source_name(model, f"{path}.weight")
    scales = _source_name(model, f"{path}.scale")
    if name not in model.source_weight_map:
        raise ValueError(f"Missing original ERNIE source weight for {path}")
    with safe_open(model.source_shards[model.source_weight_map[name]], framework="pt", device="cpu") as handler:
        weight = handler.get_tensor(name)
    scale = None
    if scales in model.source_weight_map:
        with safe_open(model.source_shards[model.source_weight_map[scales]], framework="pt", device="cpu") as handler:
            scale = handler.get_tensor(scales)
    module = model.get_submodule(path)
    if isinstance(module, PackedFP8Linear):
        if scale is None:
            raise ValueError(f"Missing ERNIE FP8 scale for {path}")
        if scale.dtype in (torch.uint8, torch.int8):
            scale = scale.view(torch.float8_e8m0fnu)
        dense = decode_fp8(weight, scale)
    elif isinstance(module, PackedMXFP4Linear):
        if scale is None:
            raise ValueError(f"Missing ERNIE MXFP4 scale for {path}")
        if weight.dtype != torch.uint8:
            weight = weight.view(torch.uint8)
        if scale.dtype in (torch.uint8, torch.int8):
            scale = scale.view(torch.float8_e8m0fnu)
        dense = decode_mxfp4(weight, scale)
    else:
        dense = weight.float()
    return dense.to(device=device, dtype=torch.bfloat16)


def _projection_device(module, config):
    if isinstance(module, PackedFP8Linear):
        destination = module.weight.device
    else:
        destination = module.weight.device
    return destination, destination if getattr(config, "device", None) is None else as_torch_device(config.device)


def _quantize_projection(model, path, module, inputs, config):
    destination, device = _projection_device(module, config)
    source = _source_weight(model, path, device)
    groups = getattr(module, "groups", 1)
    rounded_input = _is_rounded_input(module)
    output_fp32 = _is_output_fp32(module)
    bias = getattr(module, "bias", None)
    n, k = source.shape
    spec = {
        "bits": int(config.bits),
        "group_size": int(config.group_size),
        "sym": bool(config.sym),
        "desc_act": bool(config.desc_act),
        "pack_dtype": str(config.pack_dtype).removeprefix("torch."),
    }
    replacement = ErnieGPTQLinear(k, n, groups, rounded_input, output_fp32, bias is not None, spec)
    reports = []
    rows = source.chunk(groups)
    for index, weight in enumerate(rows):
        dense = nn.Linear(k, weight.size(0), bias=bias is not None, device="meta", dtype=weight.dtype)
        dense.weight = nn.Parameter(weight, requires_grad=False)
        if bias is not None:
            dense.bias = nn.Parameter(bias.detach().to(device), requires_grad=False)
        task = GPTQ(dense, qcfg=config)
        try:
            task.quantizer.configure(perchannel=True)
            for value in inputs:
                if groups > 1:
                    if rounded_input:
                        whole = fp8_roundtrip(value)
                    else:
                        whole = value
                    group = whole.unflatten(-1, (groups, k))[..., index, :].to(device)
                else:
                    group = (fp8_roundtrip(value) if rounded_input else value).to(device)
                task.add_batch(group, None)
            quantized, scales, zeros, group_index, seconds, loss, damp, samples = task.quantize()
        finally:
            task.free()
        if not samples or not math.isfinite(loss) or not torch.isfinite(scales).all():
            raise ValueError(f"Invalid GPTQ result for ERNIE projection {path}")
        dense.weight = nn.Parameter(quantized.cpu(), requires_grad=False)
        if dense.bias is not None:
            dense.bias = nn.Parameter(dense.bias.cpu(), requires_grad=False)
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
        calibration.has_attention_sink_exclusion
        or calibration.has_attention_sink_weight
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
        if f"{path}.weight" not in model.source_weight_map and _source_name(model, f"{path}.weight") not in model.source_weight_map:
            raise ValueError(f"ERNIE projection {path} has no original packed weight")
        resolved = clone_gptq_config_for_module(config, path)
        if resolved is None:
            continue
        if (
            resolved.gptaq is not None
            or resolved.foem is not None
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

    handles = []
    try:
        for path, (module, _) in selected.items():
            handles.append(module.register_forward_pre_hook(hook(path)))
        for batch in batches:
            model(**batch, use_cache=False, logits_to_keep=1)
    finally:
        for handle in handles:
            handle.remove()

    replacements, specs, reports = {}, {}, []
    try:
        for path, (module, resolved) in selected.items():
            inputs = activations.pop(path, None)
            if not inputs:
                raise ValueError(f"Calibrate ERNIE projection {path} with inputs that exercise it")
            replacement, spec, report = _quantize_projection(model, path, module, inputs, resolved)
            replacements[path] = replacement
            specs[path] = spec
            reports.extend(report)
    except Exception:
        # No live module has been replaced yet; the caller retains the source model.
        raise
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
