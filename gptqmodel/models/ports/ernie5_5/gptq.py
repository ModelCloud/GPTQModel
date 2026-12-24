# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Calibrated projection-level GPTQ for the ERNIE 5.5 source checkpoint."""

import math
from collections import defaultdict

import torch
from torch import nn

from gptqmodel_torch.ernie5_5.layers import ErniePackedLinear, fp8_roundtrip
from gptqmodel_torch.forward_dtype_lock import ForwardDtypeLockMixin
from gptqmodel_torch.model_nodes import inherit_module_node

from ....looper.gptq_processor import clone_gptq_config_for_module
from ....looper.loop_processor import prepare_calibration_dataset_once
from ....nn_modules.qlinear.torch import TorchLinear
from ....quantization.config import FORMAT, METHOD, CalibrationConfig
from ....quantization.gptq import GPTQ
from ....utils.packing import hf_pack_layer
from ....utils.torch import as_torch_device


_SPEC_FIELDS = frozenset({"bits", "group_size", "sym", "desc_act", "pack_dtype"})


def quantizable_path(path):
    if not path.startswith("layers."):
        return False
    if ".self_attn.gate" in path or ".self_attn.indexer." in path or ".self_attn.compressor." in path:
        return False
    return True


class ErnieGPTQLinear(ForwardDtypeLockMixin, nn.Module):
    def __init__(self, in_features, out_features, groups, rounded_input, bias, spec):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.groups = groups
        self.rank = out_features // groups
        self.rounded_input = rounded_input
        self.projections = nn.ModuleList(
            TorchLinear(
                bits=spec["bits"],
                group_size=spec["group_size"],
                sym=spec["sym"],
                desc_act=spec["desc_act"],
                pack_dtype=getattr(torch, spec["pack_dtype"]),
                in_features=in_features,
                out_features=self.rank,
                bias=bias,
                format=FORMAT.GPTQ_V2,
                compile=False,
            )
            for _ in range(groups)
        )

    def post_init(self):
        for module in self.projections:
            module.qzero_format(format=2)
            module.post_init()

    def forward(self, x):
        values = fp8_roundtrip(x) if self.rounded_input else x.to(torch.bfloat16)
        if len(self.projections) == 1:
            return self.projections[0](values).to(x.dtype)
        if values.shape[-2] != self.groups:
            raise ValueError("ERNIE GPTQ grouped projection input has the wrong group axis")
        return torch.cat(
            [
                module(group)
                for module, group in zip(self.projections, values.unbind(-2), strict=True)
            ],
            dim=-1,
        ).to(x.dtype)

    def decode_rows(self, start, count, dtype=None):
        target = torch.float32 if dtype is None else dtype
        group = start // self.rank
        if group >= self.groups or start != group * self.rank or count != self.rank:
            raise ValueError("ERNIE GPTQ row decoding requires one complete projection group")
        weight = self.projections[group].dequantize_weight(dtype=target)
        return weight.t().to(target)


def make_gptq_projection(source, spec):
    if not isinstance(spec, dict) or set(spec) != _SPEC_FIELDS:
        raise ValueError("Invalid ERNIE 5.5 GPTQ projection specification")
    if spec["pack_dtype"] not in ("int8", "int16", "int32"):
        raise ValueError("Invalid ERNIE 5.5 GPTQ pack dtype")
    if not isinstance(source, ErniePackedLinear):
        raise ValueError(f"ERNIE GPTQ replacement requires a packed source projection, got {type(source).__name__}")
    replacement = ErnieGPTQLinear(
        source.in_features,
        source.out_features,
        source.groups,
        source.rounded_input,
        False,
        spec,
    )
    return inherit_module_node(source, replacement)


def _projection_devices(module, config):
    resident = module.weight
    destination = resident.device
    device = destination if config.device is None else as_torch_device(config.device)
    return destination, device


def _quantize_projection(model, path, module, inputs, config):
    destination, device = _projection_devices(module, config)
    source = module.decode_weight(torch.bfloat16)
    if source.device != device:
        source = source.to(device)
    groups = module.groups
    rounded_input = module.rounded_input
    k = module.in_features
    spec = {
        "bits": int(config.bits),
        "group_size": config.group_size,
        "sym": config.sym,
        "desc_act": config.desc_act,
        "pack_dtype": str(config.pack_dtype).removeprefix("torch."),
    }
    replacement = make_gptq_projection(module, spec)
    reports = []
    for index, (kernel, weight) in enumerate(zip(replacement.projections, source.chunk(groups), strict=True)):
        dense = nn.Linear(k, weight.size(0), bias=False, device="meta", dtype=weight.dtype)
        dense.weight = nn.Parameter(weight, requires_grad=False)
        task = GPTQ(dense, qcfg=config)
        try:
            task.quantizer.configure(perchannel=True)
            for value in inputs:
                grouped = groups > 1 and value.ndim >= 3 and value.shape[-2] == groups
                group = (value[..., index, :] if grouped else value).to(device)
                task.add_batch(fp8_roundtrip(group) if rounded_input else group, None)
            quantized, scales, zeros, group_index, seconds, loss, damp, samples = task.quantize()
        finally:
            task.free()
        if not samples or not math.isfinite(loss) or not torch.isfinite(scales).all():
            raise ValueError(f"Invalid GPTQ result for ERNIE 5.5 projection {path}")
        dense.weight = nn.Parameter(quantized.cpu(), requires_grad=False)
        hf_pack_layer(
            kernel,
            dense,
            scales.cpu(),
            zeros.cpu(),
            group_index.cpu(),
            pack_impl=config.pack_impl,
            device=device,
            checkpoint_format=FORMAT.GPTQ_V2,
        )
        reports.append({
            "module": path,
            "group": index,
            "samples": samples,
            "loss": loss,
            "damp": damp,
            "duration": seconds,
        })
    replacement.to(destination)
    replacement.post_init()
    return replacement, spec, reports


@torch.no_grad()
def quantize_projections(wrapper, calibration, projections):
    config = wrapper.quantize_config
    if config is None or config.method != METHOD.GPTQ or config.format not in (FORMAT.GPTQ, FORMAT.GPTQ_V2):
        raise ValueError("ERNIE 5.5 projection quantization requires a GPTQ configuration")
    if wrapper.quantized:
        raise ValueError("ERNIE 5.5 quantization requires a published source checkpoint")
    if not isinstance(calibration, CalibrationConfig) or calibration.dataset is None:
        raise TypeError("ERNIE 5.5 quantization requires CalibrationConfig with a dataset")
    if (
        calibration.has_attention_sink_exclusion
        or calibration.has_attention_sink_weight
        or calibration.adapter_dataset is not None
    ):
        raise ValueError("ERNIE 5.5 projection calibration supports supplied token rows directly")
    if (
        not isinstance(projections, (list, tuple))
        or not projections
        or any(not isinstance(path, str) or not path for path in projections)
        or len(set(projections)) != len(projections)
    ):
        raise ValueError("Specify unique ERNIE 5.5 projection paths")

    model = wrapper.model
    selected = {}
    for path in projections:
        if not quantizable_path(path):
            raise ValueError(f"ERNIE 5.5 preserves the published weights for {path}")
        module = model.get_submodule(path)
        if not isinstance(module, ErniePackedLinear):
            raise ValueError(f"ERNIE 5.5 projection quantization does not support {path}")
        resolved = clone_gptq_config_for_module(config, path)
        if resolved is None:
            continue
        if (
            resolved.gptaq is not None
            or resolved.foem is not None
            or resolved.jointq is not None
            or resolved.adapter
        ):
            raise ValueError("ERNIE 5.5 projection quantization uses GPTQ")
        selected[path] = (module, resolved)
    if not selected:
        raise ValueError("No ERNIE 5.5 projections matched the quantization configuration")

    batches = prepare_calibration_dataset_once(
        calibration.bind(wrapper.prepare_dataset, batch_size=wrapper._calibration_batch_size(calibration))
    )
    activations = defaultdict(list)

    def hook(path):
        def capture(_module, args):
            activations[path].append(args[0].detach().to(device="cpu", copy=True))
        return capture

    def capture_handle(path, module):
        if path.endswith(".self_attn.wkv_b"):
            attention_path = path.rpartition(".")[0]
            norm = model.get_submodule(f"{attention_path}.kv_norm")

            def capture_output(_module, _args, output):
                activations[path].append(output.detach().to(device="cpu", copy=True))

            return norm.register_forward_hook(capture_output)
        return module.register_forward_pre_hook(hook(path))

    handles = []
    try:
        for path, (module, _) in selected.items():
            handles.append(capture_handle(path, module))
        for batch in batches:
            model(**batch, use_cache=False, logits_to_keep=1)
    finally:
        for handle in handles:
            handle.remove()

    replacements, specs, reports = {}, {}, []
    for path, (module, resolved) in selected.items():
        inputs = activations.pop(path, None)
        if not inputs:
            raise ValueError(f"Calibrate ERNIE 5.5 projection {path} with inputs that exercise it")
        replacement, spec, report = _quantize_projection(model, path, module, inputs, resolved)
        replacements[path] = replacement
        specs[path] = spec
        reports.extend(report)
    for path, replacement in replacements.items():
        model.set_submodule(path, replacement)
    model.config.gptqmodel_ernie_projections = specs
    model.eval()
    wrapper.quantized = True
    return {config.method.value: reports}


__all__ = ["ErnieGPTQLinear", "make_gptq_projection", "quantizable_path", "quantize_projections"]
