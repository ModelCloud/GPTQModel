# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Direct stage-local, group-aligned GPTQ INT4 reads into TorchLinear."""

from pathlib import Path
from types import SimpleNamespace

import torch

from gptqmodel_torch.stage_traits import CheckpointTraits

from ..nn_modules.qlinear import qzeros_symmetric_word, qzeros_word_for_dtype
from ..nn_modules.qlinear.torch import TorchLinear
from ..quantization.config import FORMAT
from ..weight_loader import safe_open
from .loader import _read, _restore_buffers, _slices, _source_keys
from .tensor import _reduce


def _policy(config):
    meta = getattr(config, "quantization_config", None)
    if not isinstance(meta, dict):
        raise ValueError("Direct packed loading requires explicit quantization_config")
    fmt = meta.get("checkpoint_format", meta.get("format"))
    group = meta.get("group_size")
    if (fmt not in ("gptq", "gptq_v2") or meta.get("format", fmt) != fmt
            or meta.get("quant_method") != "gptq" or meta.get("bits") != 4
            or meta.get("pack_dtype") != "int32" or meta.get("sym") is not True
            or meta.get("desc_act") is not False or meta.get("dynamic") or meta.get("lm_head")
            or group not in (16, 32, 64, 128, 256, 512, 1024)):
        raise ValueError("Direct loading requires symmetric grouped GPTQ INT4 int32 without activation order")
    return FORMAT(fmt), group


def _word(fmt):
    return qzeros_word_for_dtype(qzeros_symmetric_word(4, 32, stored=fmt == FORMAT.GPTQ), torch.int32)


def _packed_projection(checkpoint, prefix, shell, shard, fmt, group, context):
    """GPTQ stores K-packed codes and N-packed zeros. TP axes are logical [N,K]."""
    k, n = shell.in_features, shell.out_features
    axis, rank, size = (shard.axis, shard.rank, shard.size) if shard else (0, 0, 1)
    if k % group or n % 8:
        raise ValueError(f"Unaligned local GPTQ group or packed word in {prefix}")

    def read(field, shape, dtypes):
        key = f"{prefix}.{field}"
        ref = checkpoint.ref(key)
        if ref.dtype not in dtypes or tuple(ref.shape) != tuple(d * size if i == 1 - axis else d
                                                                 for i, d in enumerate(shape)):
            raise ValueError(f"Unexpected shape or dtype for {key}")
        selection = [slice(None)] * len(shape)
        if 1 - axis < len(shape):
            width = shape[1 - axis]
            selection[1 - axis] = slice(rank * width, (rank + 1) * width)
        with safe_open(str(ref.path), framework="pt", device="cpu") as handle:
            return handle.get_slice(key)[tuple(selection)].contiguous()

    groups = k // group
    g_idx = read("g_idx", (k,), (torch.int32,))
    relative = torch.arange(k, dtype=torch.int32) // group
    if not torch.equal(g_idx, relative + (rank * groups if axis == 1 else 0)):
        raise ValueError(f"Noncanonical GPTQ group map in {prefix}")
    zeros = read("qzeros", (groups, n // 8), (torch.int32,))
    marker = f"{prefix}.qzeros_format"
    if marker in checkpoint.weight_map:
        expected = 1 if fmt == FORMAT.GPTQ else 2
        if checkpoint.ref(marker).load().item() != expected:
            raise ValueError(f"Conflicting GPTQ zero-point marker in {prefix}")
    if not torch.all(zeros == _word(fmt)):
        raise ValueError(f"Unexpected symmetric zero points in {prefix}")
    scales = read("scales", (groups, n), (torch.float16, torch.bfloat16))
    if not torch.isfinite(scales).all():
        raise ValueError(f"Nonfinite GPTQ scales in {prefix}")
    local = TorchLinear(bits=4, group_size=group, sym=True, desc_act=False, in_features=k, out_features=n,
                        bias=False, format=fmt, name=prefix, register_buffers=False, compile=False)
    local.register_buffer("qweight", read("qweight", (k // 8, n), (torch.int32,)).to(context.device, copy=True))
    local.register_buffer("qzeros", torch.full_like(zeros, _word(FORMAT.GPTQ_V2), device=context.device))
    local.register_buffer("scales", scales.to(context.device, copy=True))
    local.register_buffer("g_idx", relative.to(context.device))
    local.qzero_format(2)
    if shell.bias is None:
        local.register_buffer("bias", None)
    else:
        local.register_buffer("bias", shell.bias.detach())
    if axis == 1 and size > 1:
        if getattr(shell, "reduction_bias", None) is not None:
            local.register_buffer("reduction_bias", shell.reduction_bias.detach())
        local.register_forward_hook(_reduce(context.tp_group))
    local.to(context.device)
    local.post_init()
    return local.eval()


def load_packed_checkpoint(path, context, *, dtype=None):
    """Load a standard Llama/Qwen3 GPTQ checkpoint without staging full projected weights."""
    from ..models.ports.native.auto import NativeConfig, NativeForCausalLM
    from ..weight_loader.session import CheckpointSession
    from .engine import DistributedInference

    path = Path(path)
    config = NativeConfig.load(path if path.is_dir() else path.parent, local_files_only=True)
    fmt, group = _policy(config)
    dtype = dtype or config.dtype
    storage = CheckpointTraits.resolve(config)
    if not storage.packed_slices or dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("Direct GPTQ loading requires packed projection slices and FP16/BF16")
    checkpoint = CheckpointSession(path)
    with torch.device("meta"):
        model = NativeForCausalLM.build(config, dtype=dtype).eval()
    # Normalize published projection names using the same dense model key map.
    aliases = {key.removesuffix(".qweight") + ".weight" for key in checkpoint.weight_map if key.endswith(".qweight")}
    if not aliases or aliases.intersection(checkpoint.weight_map):
        raise ValueError("Missing packed projections or conflicting dense/packed weights")
    sources = _source_keys(model, SimpleNamespace(weight_map=sorted(set(checkpoint.weight_map) | aliases)))
    packed = {name: source.removesuffix(".weight") for name, source in sources.items() if source in aliases}
    if len(packed) != len(aliases) or "lm_head.weight" in packed:
        raise ValueError("Unexpected GPTQ projection or packed output head")
    slices = _slices(model, context.topology)
    engine = DistributedInference(model, context)
    loaded = {}
    replacements = []
    for name, param in list(model.named_parameters(remove_duplicate=False)):
        owner, _, field = name.rpartition(".")
        if name in packed:
            replacements.append((owner, packed[name], slices.get(name)))
            continue
        source_name = name.removesuffix(".reduction_bias") + ".bias" if name.endswith(".reduction_bias") else name
        source = sources[source_name]
        if source not in loaded:
            loaded[source] = _read(checkpoint.ref(source), param, slices.get(source_name), context.device)
        setattr(model.get_submodule(owner), field, loaded[source])
    for owner, prefix, shard in replacements:
        shell = model.get_submodule(owner)
        model.set_submodule(owner, _packed_projection(checkpoint, prefix, shell, shard, fmt, group, context))
    _restore_buffers(model, context.device)
    return engine
