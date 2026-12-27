# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Resolve checkpoint configuration and validate INT4 tensor layout without importing model code.

Run `python -m gptqmodel_torch.checkpoint_inspection DIRECTORY` to inspect safetensors headers.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from math import prod

from ._checkpoint_registry import CONFIG_FAMILIES, LEGACY_ARCHITECTURES
from .checkpoint_metadata import checkpoint_config
from .jev_metadata import BACKBONES, published_decision_config


_FAMILIES = {key.casefold(): (key, source) for source, keys in CONFIG_FAMILIES.items() for key in keys}
# The VLM variant uses the Nemotron-Labs decoder configuration and retains its
# nested Pixtral settings at the standalone boundary.
_FAMILIES["nemotron_labs_diffusion_vlm"] = ("nemotron_labs_diffusion_vlm", _FAMILIES["nemotron_labs_diffusion"][1])
_SENSENOVA_EMBEDDING_NAMES = frozenset({
    "model.language_model.token_embedding",
    "model.token_embedding",
    "model.language_model.embed_tokens",
    "model.embed_tokens",
})


@dataclass(frozen=True)
class CheckpointConfig:
    model_type: str
    config_class: str
    config: dict


def resolve_config(payload):
    """Select a trusted family; preserve checkpoint-specific nested configuration verbatim."""
    if not isinstance(payload, dict):
        raise ValueError("Expected a checkpoint configuration object")
    if "model_type" in payload:
        key = payload["model_type"]
    else:
        names = payload.get("architectures")
        if not isinstance(names, (list, tuple)) or not names or any(not isinstance(n, str) for n in names):
            raise ValueError("Checkpoint needs a registered model_type or a declared legacy architecture")
        candidates = set(LEGACY_ARCHITECTURES.get(names[0], []))
        for name in names[1:]:
            candidates.intersection_update(LEGACY_ARCHITECTURES.get(name, []))
        if len(candidates) != 1:
            raise ValueError("Unknown or ambiguous legacy checkpoint architectures")
        key = candidates.pop()
    if key == "emu3":
        raise ValueError("The composite Emu3 model_type is unsupported by the standalone discrete-token decoder")
    if key == "deepseek_vl_v2" and payload.get("architectures") == ["DeepseekOCR2ForCausalLM"]:
        key = "deepseek_ocr2"
    schedule = payload.get("layer_types")
    if key == "mistral" and isinstance(schedule, list) and {"full_attention", "sliding_attention"}.issubset(schedule):
        key = "ministral"
    entry = _FAMILIES.get(key.casefold()) if isinstance(key, str) else None
    if entry is None:
        raise ValueError(f"Unsupported standalone decoder or unknown checkpoint model_type={key!r}")
    key, source = entry
    return CheckpointConfig(key, source, {**payload, "model_type": key})


def read_config(directory):
    """Read embedded quantization metadata or the first recognized legacy sidecar."""
    selection = resolve_config(checkpoint_config(directory))
    if selection.model_type in BACKBONES:
        decision = published_decision_config(directory, selection.config)
        if decision is not None:
            selection = resolve_config(decision)
    if "quantization_config" not in selection.config:
        for filename in ("quantize_config.json", "quant_config.json"):
            metadata = checkpoint_config(directory, filename, optional=True)
            if metadata is not None:
                selection.config["quantization_config"] = metadata
                break
    return selection


@dataclass(frozen=True)
class CheckpointLayout:
    model_type: str
    config_class: str
    format: str
    tensors: int
    stored_bytes: int
    packed_projections: int
    packed_parameters: int


def _projection_shape(name, parts, method, group_size, desc_act):
    import torch

    required = {"qweight", "qzeros", "scales"}
    if method == "gptq" and desc_act is not False:
        required.add("g_idx")
    if not required.issubset(parts):
        raise ValueError(f"{name}: missing packed tensors {sorted(required - parts.keys())}")
    if method == "awq" and "g_idx" in parts:
        raise ValueError(f"{name}: AWQ GEMM has no group-index tensor")
    weight = parts["qweight"]
    if len(weight.shape) != 2 or weight.dtype != torch.int32 or min(weight.shape) <= 0:
        raise ValueError(f"{name}.qweight requires a nonempty int32 matrix")
    a, b = weight.shape
    width, channels = (a, 8 * b) if method == "awq" else (8 * a, b)
    group = width if group_size == -1 else group_size
    if channels % 8 or (method == "awq" and width % group):
        raise ValueError(f"{name}: unaligned {method} projection {width} x {channels} with group size {group}")
    groups = (width + group - 1) // group
    for suffix, shape in (("qzeros", (groups, channels // 8)), ("scales", (groups, channels)), ("g_idx", (width,))):
        ref = parts.get(suffix)
        if ref is None:
            continue
        dtypes = {torch.float16, torch.float32, torch.bfloat16} if suffix == "scales" else {torch.int32}
        if tuple(ref.shape) != shape or ref.dtype not in dtypes:
            raise ValueError(f"{name}.{suffix}: incompatible {method} header {tuple(ref.shape)}, {ref.dtype}")
    return width * channels


def _sensenova_embedding_shape(name, parts, config, quant):
    import torch

    from .sensenova_loop_ops import awq_embedding_layout

    text = config["text_config"]
    width, vocab = text["hidden_size"], text["vocab_size"]
    _, layout = awq_embedding_layout(quant["embedding"], width, vocab)
    if parts.keys() != layout.keys():
        raise ValueError(f"{name}: expected exactly qweight, qzeros, and scales")
    for key, shape in layout.items():
        ref = parts[key]
        dtypes = {torch.float16, torch.float32, torch.bfloat16} if key == "scales" else {torch.int32}
        if tuple(ref.shape) != shape or ref.dtype not in dtypes:
            raise ValueError(f"{name}.{key}: incompatible row-major AWQ embedding header")
    return width * vocab


def inspect_checkpoint(directory):
    """Check safetensors index, packed companion tensors, shapes and dtypes for any registered family."""
    from .checkpoint import _checkpoint_index
    from .llama import packed_group_size

    selected = read_config(directory)
    if selected.model_type == "kimi_k3":
        from .kimi_k3_checkpoint import inspect_k3_projections, native_k3_quantization

        if native_k3_quantization(selected.config):
            refs = _checkpoint_index(directory, model_type=selected.model_type).refs
            layout, count, parameters = inspect_k3_projections(refs, selected.config)
            total_bytes = sum(ref.wire.nbytes for ref in refs.values())
            return CheckpointLayout(selected.model_type, selected.config_class, layout, len(refs), total_bytes,
                                    count, parameters)
    quant = selected.config.get("quantization_config")
    method = None
    if quant is not None:
        group_size = packed_group_size(selected.config)
        method = str(quant.get("quant_method") or quant.get("method")).lower()
    refs = _checkpoint_index(directory, model_type=selected.model_type).refs
    projections = {}
    total_bytes = 0
    for key, ref in refs.items():
        total_bytes += prod(ref.shape) * ref.dtype.itemsize
        name, _, leaf = key.rpartition(".")
        if leaf in {"qweight", "qzeros", "scales", "g_idx"}:
            projections.setdefault(name, {})[leaf] = ref
    # Floating-point models may contain ordinary parameters named "scales".
    projections = {k: v for k, v in projections.items() if v.keys() != {"scales"}}
    if projections and method is None:
        raise ValueError("Packed tensors require quantization metadata")
    if method is not None and not projections:
        raise ValueError("Quantized checkpoint contains no packed projections")
    count = 0
    for name, parts in projections.items():
        if f"{name}.weight" in refs:
            raise ValueError(f"{name}: both packed and dense weights are present")
        if (selected.model_type == "sensenova_loop" and name in _SENSENOVA_EMBEDDING_NAMES
                and method == "awq" and quant.get("embedding") is not None):
            count += _sensenova_embedding_shape(name, parts, selected.config, quant)
        else:
            count += _projection_shape(name, parts, method, group_size, quant.get("desc_act"))
    return CheckpointLayout(
        selected.model_type,
        selected.config_class,
        str(quant.get("checkpoint_format") or quant.get("format") or method) if quant else "dense",
        len(refs),
        total_bytes,
        len(projections),
        count,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="+")
    parser.add_argument("--config-only", action="store_true")
    args = parser.parse_args()
    failed = False
    for path in args.directory:
        try:
            result = read_config(path) if args.config_only else inspect_checkpoint(path)
            print(json.dumps({"directory": path, **asdict(result)}, sort_keys=True))
        except (ValueError, OSError) as error:
            failed = True
            print(json.dumps({"directory": path, "error": str(error)}))
    raise SystemExit(int(failed))


if __name__ == "__main__":
    main()
