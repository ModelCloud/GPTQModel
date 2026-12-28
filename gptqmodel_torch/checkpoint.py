# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Local safetensors I/O and streaming conversion of dense decoder checkpoints."""

import ctypes
import hashlib
import json
import math
import os
import shutil
import sys
from collections import defaultdict
from dataclasses import dataclass, replace
from importlib.metadata import PackageNotFoundError, version
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from datashoal import SafeTensors

from .awq_quantize import quantize_awq_weight
from .checkpoint_metadata import checkpoint_config as checkpoint_config
from .checkpoint_metadata import source_file as _source_file
from .checkpoint_metadata import unique_object as _unique_object
from .datashoal_limits import CheckpointIndex
from .dimensions import checkpoint_dimensions, model_dimensions


_SHARD_BYTES = 256 * 1024**2
_TILE_BYTES = 16 * 1024**2
_FLOAT_TYPES = {torch.float16, torch.bfloat16, torch.float32}
_EMBEDDING = "model.embed_tokens.weight"
_HEAD = "lm_head.weight"
_MINIMAX_TEXT01_RELEASE_SHARD_MAP_SHA256 = "f13e308a51eb1e484d1fade699ec816a594a8d6bcbada173aca8526028231157"
_MINIMAX_TEXT01_RELEASE_EMBEDDING_SHAPE = (200064, 6144)
_OVIS26_MOE_RELEASE_SHARD_MAP_SHA256 = "3720b58265b47feca93559639771645f29f36dee4e4ab1d9bd0bb59ae589fddb"
_OVIS26_FINAL_VISION_NORM = frozenset(
    "visual_tokenizer.vit.vision_model.post_layernorm." + name for name in ("weight", "bias")
)
# The runtime module is the canonical ``final_layernorm`` while the released
# archive keeps ``post_layernorm``. Both spellings name the same
# preserved-but-unused norm, so non-finite archival bytes are allowed for
# either; the index-integrity check above still compares against the released
# spelling only.
_OVIS26_PRESERVED_VISION_NORM = _OVIS26_FINAL_VISION_NORM | frozenset(
    "visual_tokenizer.vit.vision_model.final_layernorm." + name for name in ("weight", "bias")
)
_BRUMBY_RELEASE_VOCAB_SHAPE = (151936, 5120)
_BLT_RELEASE_HASH_SHAPE = (3000012, 1024)
_MOLMO3_RELEASE_VOCAB_SHAPES = ((152064, 2560), (152064, 4096))
_AUXILIARY = (
    "generation_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer.model",
    "spiece.model",
    "sentencepiece.bpe.model",
    "source.spm",
    "target.spm",
    "qwen.tiktoken",
    "emu3.tiktoken",
    "emu3_vision_tokens.txt",
    "tiktoken.model",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
    "chat_template.json",
    "vocab.json",
    "target_vocab.json",
    "merges.txt",
)


def _release_weight_budget(index, model_type):
    # Allow the exact vocabulary matrices published above the normal per-weight copy limit.
    if model_type == "minimax":
        names, shapes = (_EMBEDDING,), (_MINIMAX_TEXT01_RELEASE_EMBEDDING_SHAPE,)
    elif model_type == "brumby":
        names, shapes = (_EMBEDDING, _HEAD), (_BRUMBY_RELEASE_VOCAB_SHAPE,)
    elif model_type == "blt":
        names, shapes = ("model.encoder_hash_tok_embedding.weight",), (_BLT_RELEASE_HASH_SHAPE,)
    elif model_type == "molmo3":
        names = ("model.language_model.embed_tokens.weight", _HEAD)
        shapes = _MOLMO3_RELEASE_VOCAB_SHAPES
    else:
        return index
    for name in names:
        ref = index.refs.get(name)
        if (
            ref is not None and ref.shape in shapes and ref.dtype == torch.float32
            and ref.wire.nbytes > ref.limits.max_materialized_bytes
        ):
            limits = replace(ref.limits, max_materialized_bytes=ref.wire.nbytes)
            index.refs[name] = replace(ref, limits=limits)
    return index


def _ovis26_archive_norm(name, shape, dtype):
    return name in _OVIS26_PRESERVED_VISION_NORM and shape == (1152,) and dtype == torch.bfloat16


def _weight_map_digest(weight_map):
    return hashlib.sha256(json.dumps(weight_map, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _checkpoint_index(directory, *, unindexed_fp8_scales=False, model_type=None):
    directory = Path(directory)
    index_file = _source_file(directory, "model.safetensors.index.json")
    if not index_file.is_file():
        index = CheckpointIndex([os.fspath(_source_file(directory, "model.safetensors"))])
        return _release_weight_budget(index, model_type)
    data = json.loads(index_file.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    weight_map = data.get("weight_map") if isinstance(data, dict) else None
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("Expected a nonempty safetensors weight_map")
    members = defaultdict(set)
    for name, filename in weight_map.items():
        if not name or not isinstance(filename, str) or not filename.endswith(".safetensors"):
            raise ValueError("Invalid name or shard in safetensors weight_map")
        members[os.fspath(_source_file(directory, filename))].add(name)
    index = CheckpointIndex(sorted(members))
    keys = set(index.keys())
    unexpected = keys.difference(weight_map)
    if unindexed_fp8_scales:
        # LongCat's released index lists the FP8 operands but omits their shard-local scales.
        for name in tuple(unexpected):
            owner = name.removesuffix("_scale_inv")
            weight, scale = index.refs.get(owner), index.refs[name]
            if (
                owner in weight_map and weight is not None and weight.path == scale.path
                and weight.dtype == torch.float8_e4m3fn and scale.dtype == torch.float32
            ):
                unexpected.remove(name)
    if (
        model_type == "ovis2_6_moe" and unexpected == _OVIS26_FINAL_VISION_NORM
        and _weight_map_digest(weight_map) == _OVIS26_MOE_RELEASE_SHARD_MAP_SHA256
        and all(Path(index.refs[name].path).name == "model-00013-of-00013.safetensors"
                and _ovis26_archive_norm(name, index.refs[name].shape, index.refs[name].dtype)
                for name in unexpected)
    ):
        # The pinned Ovis2.6 MoE index omits these two shard-local tensors.
        unexpected.clear()
    if unexpected or weight_map.keys() - keys:
        raise ValueError("Safetensors shard contents do not match the index weight_map")
    if any(
        ref.name not in members[ref.path] for ref in index.refs.values() if ref.name in weight_map
    ):
        # MiniMax-Text-01-hf@f7ce0136 lists the right keys and archives, but pairs them incorrectly.
        if model_type != "minimax" or _weight_map_digest(weight_map) != _MINIMAX_TEXT01_RELEASE_SHARD_MAP_SHA256:
            raise ValueError("Safetensors shard contents do not match the index weight_map")
    return _release_weight_budget(index, model_type)


@dataclass(frozen=True)
class TransposedCheckpointWeight:
    """Read columns of [input, output] safetensors as bounded [output, input] tiles."""

    name: str
    source: object
    first_column: int = 0
    columns: int | None = None

    @property
    def shape(self):
        return (self.columns or self.source.shape[1], self.source.shape[0])

    @property
    def dtype(self):
        return self.source.dtype

    @property
    def wire(self):
        return self.source.wire

    def load(self, *, rows=None):
        if rows is None:
            rows = (0, self.shape[0])
        start, stop = (self.first_column + row for row in rows)
        inputs, outputs = self.source.shape
        result = torch.empty((stop - start, inputs), dtype=self.dtype)
        # datashoal verifies contiguous source rows. Only retain the requested
        # output tile when traversing columns of the on-disk matrix.
        stride = max(1, _TILE_BYTES // (outputs * result.element_size()))
        for lo in range(0, inputs, stride):
            hi = min(inputs, lo + stride)
            result[:, lo:hi].copy_(self.source.load(rows=(lo, hi))[:, start:stop].T)
        return result


@dataclass(frozen=True)
class InterleavedCheckpointRows:
    """Read an alternating row partition from a validated checkpoint tensor."""

    name: str
    source: object
    offset: int
    axis: int = 0

    @property
    def shape(self):
        shape = self.source.shape
        return (*shape[:self.axis], shape[self.axis] // 2, *shape[self.axis + 1:])

    @property
    def dtype(self):
        return self.source.dtype

    @property
    def row_bytes(self):
        return 2 * math.prod(self.source.shape[1:]) * self.dtype.itemsize

    def load(self, *, rows=None):
        if self.axis == 0:
            lo, hi = rows or (0, self.shape[0])
            return self.source.load(rows=(2 * lo, 2 * hi))[self.offset::2].contiguous()
        tensor = self.source.load(rows=rows) if rows is not None else self.source.load()
        indices = (slice(None),) * self.axis + (slice(self.offset, None, 2),)
        return tensor[indices].contiguous()


@dataclass(frozen=True)
class JoinedCheckpointRows:
    """Assemble validated checkpoint parts into one contiguous tensor."""

    name: str
    parts: tuple
    shape: tuple
    dtype: torch.dtype

    def load(self):
        return self.assemble("cpu")

    def assemble(self, device, dtype=None):
        result = torch.empty(self.shape, dtype=dtype or self.dtype, device=device)
        start = 0
        for part in self.parts:
            end = start + part.shape[0]
            budget = min(part.limits.max_materialized_bytes, 16 << 20)
            if part.wire.nbytes > budget:
                row_bytes = part.wire.nbytes // part.shape[0]
                stride = max(1, budget // row_bytes)
                for lo in range(0, part.shape[0], stride):
                    hi = min(lo + stride, part.shape[0])
                    result[start + lo : start + hi].copy_(part.load(rows=(lo, hi)))
            else:
                result[start:end].copy_(part.load())
            start = end
        result[start:].zero_()
        return result


class CheckpointIndexView:
    """Expose canonical keys while validating reads against original safetensors headers."""

    def __init__(self, refs):
        self.refs = refs

    def keys(self):
        return self.refs.keys()

    def load(self, *, granularity, zero_copy=True, assembly_device="cpu", assembly_dtype=None):
        for name, ref in self.refs.items():
            assemble = getattr(ref, "assemble", None)
            if assemble is not None:
                yield replace(ref, name=name), assemble(assembly_device, assembly_dtype)
                continue
            # Load under the original header name so datashoal can verify the
            # byte interval against that tensor even when this is an alias.
            tensor = ref.load()
            yield replace(ref, name=name), tensor if zero_copy else tensor.clone()


def rename_checkpoint_keys(index, rename, family):
    """Apply a one-to-one name mapping while retaining the original tensor ranges."""
    refs = {}
    changed = False
    for name, ref in index.refs.items():
        key = rename(name)
        if key in refs:
            raise ValueError(f"Conflicting {family} checkpoint keys for {key}")
        refs[key] = ref
        changed |= key != name
    return CheckpointIndexView(refs) if changed else index


def rename_checkpoint_prefixes(index, aliases, family):
    def rename(name):
        for old, new in aliases:
            if name.startswith(old):
                return new + name[len(old):]
        return name

    return rename_checkpoint_keys(index, rename, family)


def _model_index(index, model, *, fp8_block=None):
    normalize_fp8 = getattr(model, "normalize_block_fp8_checkpoint_index", None) if fp8_block is not None else None
    if normalize_fp8 is not None:
        index = normalize_fp8(index, fp8_block)
    else:
        normalize = getattr(model, "normalize_checkpoint_index", None)
        if normalize is not None:
            index = normalize(index)
    aliases = getattr(model, "checkpoint_attention_aliases", None)
    if aliases:
        from .attention_keys import rename_attention_projection

        index = rename_checkpoint_keys(index, lambda name: rename_attention_projection(name, aliases), "attention projection")
    from .attention_keys import canonicalize_attention_key
    from .checkpoint_keys import (
        canonicalize_checkpoint_leaf,
        canonicalize_container_key,
        canonicalize_moe_router,
        checkpoint_leaf_candidates,
    )

    def canonical(name):
        # Container canonicalization runs exactly once, here at the checkpoint
        # boundary, and only when the canonical container resolves on the
        # runtime tree. Canonical names are idempotent; a family that still
        # registers the external container keeps its own name and only the
        # leaf tables run.
        def has_module(path):
            try:
                model.get_submodule(path)
            except AttributeError:
                return False
            return True

        def has_attribute(path):
            # Shared-expert banks store their projections as direct parameters
            # on one module instead of registering child linears.
            parent, _, attribute = path.rpartition(".")
            try:
                module = model.get_submodule(parent)
            except AttributeError:
                return False
            return hasattr(module, attribute)

        container = canonicalize_container_key(name, exists=has_module)
        leaf = canonicalize_checkpoint_leaf(canonicalize_attention_key(container))
        # The dense source names a parameter leaf (`weight`), while a quantized
        # shell owns packed leaves (`qweight`). Accept the first canonical
        # spelling whose owning module exists in the runtime tree.
        candidates = [
            canonicalize_moe_router(leaf),
            leaf,
            canonicalize_moe_router(container),
            container,
        ]
        # Some runtimes keep a released leaf spelling (for example a CLIP tower
        # with ``fc1``/``fc2``) while the source uses the canonical
        # ``up``/``down`` names. Offer the released spellings last so the
        # runtime's own module tree always wins.
        candidates.extend(checkpoint_leaf_candidates(leaf, model))
        for candidate in candidates:
            if candidate == name:
                # The key already uses the canonical spelling; keep it instead
                # of falling through to a released alias.
                return candidate
            module_path, _, _ = candidate.rpartition(".")
            if has_module(module_path) or has_attribute(module_path):
                return candidate
        return name

    index = rename_checkpoint_keys(index, canonical, "canonical vocabulary")
    return index


def runtime_checkpoint_key_map(model, names):
    """Map released checkpoint keys onto `model`'s runtime module tree.

    Applies the same normalization the loader uses (model-specific renames,
    attention aliases, and the canonical vocabulary) without reading any
    tensors, so callers can translate an in-memory state dict.
    """
    names = list(names)
    index = _model_index(CheckpointIndexView(dict.fromkeys(names)), model)
    return dict(zip(names, index.keys()))


def auxiliary_checkpoint_keys(index, model):
    keys = set(getattr(model, "auxiliary_tensor_keys", ())).intersection(index.keys())
    prefixes = getattr(model, "auxiliary_tensor_prefixes", ())
    if prefixes:
        keys.update(key for key in index.keys() if key.startswith(prefixes))
    return keys


def checkpoint_tensors(directory, *, model=None):
    """Yield (name, CPU tensor) from a local single-file or indexed checkpoint."""
    model_type = getattr(model, "family", None)
    if model_type is None:
        model_type = (checkpoint_config(directory, optional=True) or {}).get("model_type")
    index = _model_index(_checkpoint_index(directory, model_type=model_type), model)
    for ref, tensor in index.load(granularity="tensor"):
        yield ref.name, tensor


def checkpoint_tied_keys(model):
    """Return the checkpoint names of a shared embedding and LM head."""
    tied = getattr(model, "tied_weights", model.config.get("tie_word_embeddings", False))
    if not tied:
        return None
    embedding = getattr(model, "tied_embedding_key", None)
    head = getattr(model, "tied_head_key", None)
    if embedding is None or head is None:
        names = dict(model.named_parameters())
        if embedding is None:
            embedding = next(
                (name for name in names if name.endswith("token_embedding.weight") or name.endswith("embed_tokens.weight")),
                _EMBEDDING,
            )
        if head is None:
            head = next((name for name in names if name == _HEAD or name.endswith(".lm_head.weight")), _HEAD)
    return embedding, head


def checkpoint_float_dtype(key, dtype, keep_in_fp32):
    if key in keep_in_fp32 or key.rsplit(".", 1)[-1] in keep_in_fp32:
        return torch.float32
    return dtype


def _source_shapes(model):
    shapes = {}
    projections = set()
    for name, value in model.state_dict().items():
        prefix, _, suffix = name.rpartition(".")
        if suffix == "qweight":
            module = model.get_submodule(prefix)
            key = prefix + ".weight"
            shapes[key] = (module.out_features, module.in_features)
            projections.add(key)
        elif suffix not in {"qzeros", "scales", "g_idx"}:
            shapes[name] = tuple(value.shape)
    return shapes, projections


def _pack_projection(ref, group_size, checkpoint_format, *, row_bytes=None):
    repack = getattr(ref, "pack_projection", None)
    if repack is not None:
        return repack(group_size, checkpoint_format)
    # Eight output channels share a packed zero-point word. Keeping whole words
    # in every tile works for both AWQ GEMM and GPTQ.
    outputs = ref.shape[0]
    row_bytes = row_bytes or getattr(ref, "row_bytes", None) or max(
        ref.wire.nbytes // outputs, ref.dtype.itemsize * ref.shape[1],
    )
    step = max(8, (_TILE_BYTES // row_bytes // 8) * 8)
    if checkpoint_format == "gemm":
        pack = quantize_awq_weight
        options = {}
    else:
        from .gptq import quantize_gptq_weight

        pack = quantize_gptq_weight
        options = {"checkpoint_format": checkpoint_format}
    if outputs <= step:
        return pack(ref.load(), group_size=group_size, **options)
    packed = {}
    for lo in range(0, outputs, step):
        hi = min(lo + step, outputs)
        tile = pack(ref.load(rows=(lo, hi)), group_size=group_size, **options)
        for name, values in tile.items():
            if name == "g_idx":
                if lo == 0:
                    packed[name] = values
                continue
            stride = 8 if name == "qzeros" or (name == "qweight" and checkpoint_format == "gemm") else 1
            if lo == 0:
                packed[name] = values.new_empty(values.size(0), outputs // stride)
            packed[name][:, lo // stride : hi // stride].copy_(values)
    return packed


def _write_shards(directory, tensors):
    weight_map = {}
    pending = {}
    size = total = count = 0

    def flush():
        nonlocal count, size
        count += 1
        filename = f"model-{count:05d}.safetensors"
        SafeTensors.save(directory / filename, pending, metadata={"format": "pt"})
        weight_map.update(dict.fromkeys(pending, filename))
        pending.clear()
        size = 0

    for name, tensor in tensors:
        if pending and size + tensor.nbytes > _SHARD_BYTES:
            flush()
        pending[name] = tensor
        size += tensor.nbytes
        total += tensor.nbytes
    flush()
    if count == 1:
        (directory / "model-00001.safetensors").rename(directory / "model.safetensors")
    else:
        index = {"metadata": {"total_size": total}, "weight_map": weight_map}
        (directory / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")


def _converted_tensors(index, projections, tied_keys, group_size, checkpoint_format, *, calibrated=False, allow_nonfinite=None, prepare_projection=None):
    names = set(index.keys())
    if tied_keys and set(tied_keys) <= names:
        embed, head = (index.refs[name] for name in tied_keys)
        step = max(1, _TILE_BYTES // (embed.wire.nbytes // embed.shape[0]))
        for lo in range(0, embed.shape[0], step):
            rows = lo, min(lo + step, embed.shape[0])
            if embed.dtype != head.dtype or not torch.equal(embed.load(rows=rows), head.load(rows=rows)):
                raise ValueError("Tied embedding and language head contain different weights")
        names.remove(tied_keys[1])
    for name in sorted(names):
        ref = index.refs[name]
        if name in projections:
            if calibrated:
                continue
            values = _pack_projection(prepare_projection(ref) if prepare_projection else ref, group_size, checkpoint_format)
            for suffix, value in values.items():
                yield name.removesuffix("weight") + suffix, value
        else:
            tensor = ref.load()
            # The head may be the sole source name for tied weights.
            for tile in tensor.reshape(-1).split(max(1, _TILE_BYTES // tensor.element_size())):
                # CPU isfinite lacks E4M3FN support. Preserve the original bytes for serialization.
                finite = torch.isfinite(tile.float() if tile.dtype == torch.float8_e4m3fn else tile).all()
                if not finite and not (allow_nonfinite and allow_nonfinite(name, tile)):
                    raise ValueError(f"Non-finite dense checkpoint tensor: {ref.name}")
            yield (tied_keys[0] if tied_keys and name == tied_keys[1] else name), tensor


def _publish(stage, destination):
    """Atomically rename a completed directory without replacing any destination."""
    if os.name == "nt":
        os.rename(stage, destination)  # Windows rename always fails if the destination exists.
        return
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform.startswith("linux") and hasattr(libc, "renameat2"):
        at_fdcwd, rename_noreplace = -100, 1
        result = libc.renameat2(at_fdcwd, os.fsencode(stage), at_fdcwd, os.fsencode(destination), rename_noreplace)
    elif sys.platform == "darwin" and hasattr(libc, "renamex_np"):
        rename_excl = 4
        result = libc.renamex_np(os.fsencode(stage), os.fsencode(destination), rename_excl)
    else:
        raise NotImplementedError("This platform lacks atomic no-replace directory publication")
    if result != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), os.fspath(destination))


def quantize_llama_checkpoint(src, dst, *, group_size=128):
    """Convert a dense LlamaForCausalLM directory to a new asymmetric INT4 AWQ GEMM checkpoint."""
    return _quantize_checkpoint(
        src, dst, group_size=group_size, checkpoint_format="gemm", required_family="llama"
    )


def quantize_minimax_m3_text_checkpoint(src, dst, *, group_size=128, checkpoint_format="gemm"):
    """Extract and pack text weights from a local MiniMax M3 BF16 checkpoint."""
    return _quantize_checkpoint(
        src, dst, group_size=group_size, checkpoint_format=checkpoint_format,
        required_family="minimax_m3_vl_text",
    )


def quantize_moshi_temporal_checkpoint(
    src, dst, *, group_size=128, checkpoint_format="gemm",
    calibration_data=None, damp_percent=0.01, desc_act=False,
):
    """Extract and pack only the temporal text decoder from a local Moshi checkpoint."""
    return _quantize_checkpoint(
        src, dst, group_size=group_size, checkpoint_format=checkpoint_format, required_family="moshi",
        calibration_data=calibration_data, damp_percent=damp_percent, desc_act=desc_act,
    )


def quantize_musicgen_decoder_checkpoint(
    src, dst, *, group_size=128, checkpoint_format="gemm",
    calibration_data=None, damp_percent=0.01, desc_act=False,
):
    """Extract and pack the codebook decoder from a MusicGen or MusicGen Melody checkpoint."""
    return _quantize_checkpoint(
        src, dst, group_size=group_size, checkpoint_format=checkpoint_format, required_family="musicgen",
        calibration_data=calibration_data, damp_percent=damp_percent, desc_act=desc_act,
    )


def quantize_checkpoint(
    src, dst, *, group_size=128, checkpoint_format="gemm",
    calibration_data=None, damp_percent=0.01, desc_act=False,
):
    """Convert supported floating-point or block-FP8 safetensors to 4-bit AWQ GEMM or GPTQ.

    Supplying unpadded token ID sequences as calibration_data enables sequential
    GPTQ for supported decoders. Models with a multimodal calibration plan
    accept prepared media inputs alongside token IDs. Conversion without calibration uses RTN.
    """
    return _quantize_checkpoint(
        src, dst, group_size=group_size, checkpoint_format=checkpoint_format, required_family=None,
        calibration_data=calibration_data, damp_percent=damp_percent, desc_act=desc_act,
    )


@torch.no_grad()
def _quantize_checkpoint(
    source, destination, *, group_size, checkpoint_format, required_family,
    calibration_data=None, damp_percent=0.01, desc_act=False,
):
    if type(desc_act) is not bool:
        raise ValueError("desc_act must be a boolean")
    if type(damp_percent) not in (int, float) or not math.isfinite(damp_percent) or not 0 < damp_percent <= 1:
        raise ValueError("damp_percent must be finite and in (0, 1]")
    if calibration_data is None and (desc_act or damp_percent != 0.01):
        raise ValueError("desc_act and damp_percent require calibration_data")
    if calibration_data is not None and checkpoint_format not in ("gptq", "gptq_v2"):
        raise ValueError("Calibration requires a GPTQ checkpoint format")
    source = Path(source)
    destination = Path(destination)
    if os.path.lexists(destination):
        raise FileExistsError(destination)
    if checkpoint_format not in ("gemm", "gptq", "gptq_v2"):
        raise ValueError("checkpoint_format must be gemm, gptq or gptq_v2")
    if type(group_size) is not int or group_size not in (-1, 16, 32, 64, 128):
        raise ValueError("group_size must be one of -1, 16, 32, 64 or 128 for the standalone quantizer")
    from .checkpoint_inspection import read_config

    composite_musicgen = False
    if required_family == "musicgen":
        from .musicgen import musicgen_decoder_config

        source_config = checkpoint_config(source)
        config, composite_musicgen = musicgen_decoder_config(model_dimensions(source_config))
        required_family = config["model_type"]
    else:
        source_config = read_config(source).config
        config = model_dimensions(source_config)
    composite_moshi = (
        required_family == config["model_type"] == "moshi"
        and config.get("architectures") == ["MoshiForConditionalGeneration"]
    )
    if composite_moshi:
        config["architectures"] = ["MoshiForCausalLM"]
    composite_m3 = required_family == "minimax_m3_vl_text" and config["model_type"] == "minimax_m3_vl"
    if composite_m3:
        from .grouped_expert_config import m3_release_text_config

        config = m3_release_text_config(config)
    if config.get("model_type") == "deepseek_v41" and required_family is None:
        from .deepseek_v41.checkpoint import convert

        return convert(config, source, destination, group_size, checkpoint_format, calibration_data, source_config=source_config)
    if config.get("model_type") == "bitnet" and config.get("quantization_config") is not None:
        from .bitnet_ops import normalize_online_source

        normalize_online_source(config)
    publisher_int4 = False
    if config.get("model_type") == "kimi_k25":
        from .kimi_k25_checkpoint import publisher_quantization

        publisher_int4 = publisher_quantization(config, group_size, checkpoint_format, calibration_data)
    elif config.get("model_type") == "kimi_k3":
        from .kimi_k3_checkpoint import k3_requantization_config

        config = k3_requantization_config(config)
    fp8_block = None
    fp8_channel = False
    fp8_static_tensor = False
    raon_mxfp8 = False
    source_quant = config.get("quantization_config")
    if (
        config.get("model_type") in (
            "axk2", "bailing_hybrid", "deepseek_v3", "dots3_note", "dots3_note_text", "glm5_next", "glm_moe_dsa", "kimi_k2",
            "kolibri1", "kolibri1_1", "longcat_flash",
            "mimo_v2", "mimo_v2_flash", "minimax_m2",
            "intern_s2_preview",
        )
        and isinstance(source_quant, dict)
        and source_quant.get("quant_method") == "fp8"
    ):
        from .fp8_checkpoint import block_fp8_shape

        del config["quantization_config"]
        if config["model_type"] in ("kolibri1", "kolibri1_1"):
            # The released FP8 recipe omits fmt; the header reader still checks E4M3FN tensors.
            source_quant = {"fmt": "e4m3", **source_quant}
        fp8_block = block_fp8_shape(source_quant)
    elif (
        config["model_type"] == "raon1_mini" and isinstance(source_quant, dict)
        and source_quant.get("quant_method") == "mxfp8"
    ):
        from .raon1_mini_config import validate_mxfp8_source

        validate_mxfp8_source(config.pop("quantization_config"))
        raon_mxfp8 = True
    elif (
        config["model_type"] in ("beam", "apertus1p5") and isinstance(source_quant, dict)
        and source_quant.get("quant_method") == "compressed-tensors"
    ):
        from .fp8_checkpoint import validate_channel_fp8_config

        validate_channel_fp8_config(config.pop("quantization_config"))
        fp8_channel = True
    elif (
        config["model_type"] == "hy_v3" and isinstance(source_quant, dict) and source_quant.get("quant_method") == "fp8"
    ):
        from .fp8_checkpoint import validate_static_tensor_fp8_config

        validate_static_tensor_fp8_config(config.pop("quantization_config"))
        fp8_static_tensor = True
    elif (
        config.get("model_type") in ("gpt_oss", "ergo") and required_family is None
        and isinstance(source_quant, dict) and source_quant.get("quant_method") == "mxfp4"
    ):
        del config["quantization_config"]
    elif (
        config.get("model_type") in ("inkling2", "inkling2_loop", "inkling2_text", "inkling2_loop_text")
        and isinstance(source_quant, dict) and source_quant.get("quant_method") == "modelopt"
        and source_quant.get("quant_algo") == "NVFP4"
    ):
        del config["quantization_config"]
    if config.get("quantization_config") is not None or any(
        _source_file(source, name).exists() for name in ("quantize_config.json", "quant_config.json")
    ):
        raise ValueError("Expected a dense source checkpoint")
    method = "awq" if checkpoint_format == "gemm" else "gptq"
    quant = {
        "bits": 4,
        "group_size": group_size,
        "quant_method": method,
        "method": method,
        "format": checkpoint_format,
        "checkpoint_format": checkpoint_format,
        "sym": False,
        "desc_act": False,
        "pack_dtype": "int32",
        "lm_head": False,
    }
    if method == "awq":
        quant.update(version="gemm", zero_point=True)
    elif checkpoint_format == "gptq":
        try:
            producer_version = version("GPTQModel")
        except PackageNotFoundError:
            producer_version = "7.15.0"  # First source release of the standalone GPTQ writer.
        quant["meta"] = {"quantizer": [f"gptqmodel:{producer_version}"]}
    calibrated = calibration_data is not None
    if calibrated:
        from .calibration import calibration_plan

        plan = calibration_plan(config.get("model_type"), config=config)
        if plan is None:
            raise ValueError(f"Standalone GPTQ calibration is unsupported for {config.get('model_type')!r}")
        quant.update(desc_act=desc_act, damp_percent=damp_percent, true_sequential=True)
    config["quantization_config"] = quant
    from .llama import decoder_class

    cls = decoder_class(config, required_family=required_family)
    construct = getattr(cls, "from_dense_index", None)
    # Open weight shards early only when the decoder needs them to determine its layout.
    index = _checkpoint_index(source, model_type=config["model_type"]) if construct is not None else None
    with torch.device("meta"):
        model = cls(config) if construct is None else construct(config, index)
    shapes, projections = _source_shapes(model)
    if calibrated:
        quant["true_sequential"] = plan.is_sequential(model)
        if plan.projection_keys(model) != projections:
            raise ValueError("Calibration groups do not cover the checkpoint's packed projections")
    if index is None:
        index = _checkpoint_index(
            source, unindexed_fp8_scales=fp8_block is not None and config.get("model_type") == "longcat_flash",
            model_type=config["model_type"],
        )
    if composite_m3:
        from .minimax_m3 import m3_release_text_index

        index = m3_release_text_index(index)
    if composite_moshi:
        from .moshi import moshi_temporal_index

        index = moshi_temporal_index(index)
    if composite_musicgen:
        from .musicgen import musicgen_decoder_index

        index = musicgen_decoder_index(index)
    index = _model_index(index, model, fp8_block=fp8_block)
    if config.get("model_type") == "jev":
        # The decision-source rewrite emits the released backbone layout again.
        index = _model_index(model.source_checkpoint_index(source, index), model)
    if publisher_int4:
        from .kimi_k25_checkpoint import publisher_expert_index

        index, projections = publisher_expert_index(index, shapes, projections)
    elif fp8_block is not None:
        from .fp8_checkpoint import dequantize_block_fp8_index

        fp8_projections = projections.union(getattr(model, "unpacked_fp8_projections", ()))
        index = dequantize_block_fp8_index(
            index, fp8_projections, fp8_block, row_segments=getattr(model, "fp8_row_segments", None),
            row_orders=getattr(model, "fp8_row_orders", None),
        )
    elif fp8_channel:
        from .fp8_checkpoint import dequantize_channel_fp8_index

        index = dequantize_channel_fp8_index(index, projections)
    elif fp8_static_tensor:
        from .fp8_checkpoint import dequantize_static_tensor_fp8_index

        index = dequantize_static_tensor_fp8_index(index, projections)
    elif raon_mxfp8:
        from .fp8_checkpoint import dequantize_mxfp8_index

        index = dequantize_mxfp8_index(index, {name for name in projections if ".moe.experts." in name})
    keys = set(index.keys())
    tied_keys = checkpoint_tied_keys(model)
    auxiliary = auxiliary_checkpoint_keys(index, model)
    expected = set(shapes) | auxiliary
    if tied_keys and keys.intersection(tied_keys):
        expected -= set(tied_keys) - keys
    if keys != expected:
        raise ValueError(
            f"Invalid dense state: missing {sorted(expected - keys)}, unexpected {sorted(keys - expected)}"
        )
    # Hashing constants and expert lookup tables are stored in their declared dtype.
    integer_dtypes = {name: tensor.dtype for name, tensor in model.state_dict().items() if not tensor.is_floating_point()}
    for name, ref in index.refs.items():
        if name in auxiliary:
            continue
        permitted = (integer_dtypes[name],) if name in integer_dtypes else _FLOAT_TYPES
        if ref.shape != shapes[name] or ref.dtype not in permitted:
            raise ValueError(f"Invalid dense checkpoint tensor {name}: shape {ref.shape}, dtype {ref.dtype}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / "checkpoint"
        stage.mkdir()
        tensors = _converted_tensors(
            index, projections, tied_keys, group_size, checkpoint_format, calibrated=calibrated,
            allow_nonfinite=getattr(model, "allows_nonfinite_dense", None),
            prepare_projection=getattr(model, "prepare_dense_projection", None),
        )
        if calibrated:
            from .calibration import calibrated_decoder_tensors

            packed = calibrated_decoder_tensors(
                model, index, calibration_data, plan, group_size=group_size, checkpoint_format=checkpoint_format,
                damp_percent=damp_percent, desc_act=desc_act,
            )
            tensors = chain(tensors, packed)
        export_key = getattr(model, "checkpoint_export_key", None)
        if export_key is not None:
            tensors = ((export_key(name), tensor) for name, tensor in tensors)
        _write_shards(stage, tensors)
        packed_config = checkpoint_dimensions(getattr(model, "packed_config", config), source=source_config)
        (stage / "config.json").write_text(json.dumps(packed_config, indent=2) + "\n", encoding="utf-8")
        (stage / "quantize_config.json").write_text(json.dumps(quant, indent=2) + "\n", encoding="utf-8")
        for name in (*_AUXILIARY, *getattr(model, "auxiliary_files", ())):
            path = _source_file(source, name)
            if path.is_file():
                target = stage / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
        _publish(stage, destination)
    return destination


def split_checkpoint_rows(refs, source, targets, tail, *, drop_row_axis=False):
    """Expose contiguous output-row partitions of a validated fused dense tensor."""
    ref = refs.pop(source, None)
    if ref is None:
        return
    rows = sum(count for _, count in targets)
    if ref.shape != (rows, *tail):
        raise ValueError(f"Invalid fused projection shape for {source}: {ref.shape}")
    if drop_row_axis and any(count != 1 for _, count in targets):
        raise ValueError(f"Expected one matrix per row at {source}")
    row_bytes = ref.wire.nbytes // rows
    begin = ref.wire.begin
    for name, count in targets:
        if name in refs:
            raise ValueError(f"Conflicting projection layout for {source}")
        end = begin + count * row_bytes
        shape = tail if drop_row_axis else (count, *tail)
        refs[name] = replace(ref, wire=ref.wire._replace(shape=shape, begin=begin, end=end))
        begin = end


def split_gate_up_index(index, config, *, fused_layers=(), layers="model.layers"):
    """Expose packed-model gate and up operands as ranges of fused dense weights."""
    refs = dict(index.refs)
    inner, width = config["intermediate_size"], config["hidden_size"]
    for i in range(config["layers_hidden"]):
        prefix = f"{layers}.{i}.mlp."
        source = prefix + "gate_up_proj.weight"
        if i in fused_layers and source in refs:
            raise ValueError(f"Conflicting projection layout for {source}")
        targets = [(prefix + part + ".weight", inner) for part in ("gate_proj", "up_proj")]
        split_checkpoint_rows(refs, source, targets, (width,))
    return index if refs.keys() == index.refs.keys() else CheckpointIndexView(refs)
