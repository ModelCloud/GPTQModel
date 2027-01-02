# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

"""Safetensor-level dequantization helpers for common quant formats."""

from __future__ import annotations

import hashlib
import inspect
import json
import logging
import math
import operator
import shutil
import tempfile
from collections import defaultdict
from contextlib import ExitStack
from functools import reduce
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, Optional, Sequence, Tuple

import torch

from gptqmodel_torch.attention_keys import canonicalize_attn_key
from gptqmodel_torch.awq import _derive_awq_shifts

from .._quant_methods import SINQ_EXPORT_QUANT_METHOD
from ..quantization.awq.utils.packing_utils import _unpack_columnwise
from ..quantization.config import (
    FORMAT,
    META_FIELD_EMBEDDING_MODULES,
    METHOD,
    QUANT_CONFIG_FILENAME_COMPAT,
    MacaqConfig,
    QuantizeConfig,
    dynamic_get,
    dynamic_matching_pattern,
    quant_bits_width,
)
from ..quantization.dtype import (
    available_float4_packed_dtypes,
    available_float8_dtype_names,
    available_float8_dtypes,
    decode_e8m0_scale,
    dequantize_f4_e2m1,
    dequantize_fp8,
    quark_floatx_formats,
)
from ..quantization.nvfp4 import E4M3_MAX, decode_e4m3_codes
from ..utils.logger import setup_logger
from ..utils.planar_packing import (
    PLANAR_BITS,
    planar_pack_cols,
    planar_unpack_cols,
    planar_unpack_rows,
)
from ..utils.safe import safetensors_save_file as save_file
from ..weight_loader import safe_open  # targeted mmaps, never a whole shard


LOG = logging.getLogger(__name__)


# Method-specific layouts without a dense decoder. Other decoder families can
# share a format name or packed tensor name and would interpret the bytes
# incorrectly if the method were ignored (#4786).
_UNDECODABLE_METHODS = frozenset(
    {
        "gguf",
        "gptqmodel_gguf",
        "tetra",
        "aqlm",
        "llvq",
        "fitq",
        "cdquant",
        "owq",
        "mixllm",
        "quik",
        "rptq",
        "kronq",
        "squeezellm",
        "recast",
        "affinequant",
        "flatquant",
        "duquant",
        "gptvq",
        "spqr",
        "slim_llm",
        "exl3",
        "tt_blockfloat",
    }
)

#: Output file that records which shards a resumed export completed and the
#: checkpoint identity they were produced from. A resume must never trust an
#: output file just because its name matches the source shard (#5396).
_RESUME_MANIFEST_NAME = "gptqmodel_dequant_resume.json"
VPTQ_WEIGHT_SHAPES_FILE = "vptq_weight_shapes.json"

# Quantization-only metadata must not survive into a dense export: leaving it
# behind makes loaders interpret the dense checkpoint as quantized.
_DENSE_OUTPUT_EXCLUDED_FILES = frozenset(
    {
        "quantize_config.json",
        "quant_config.json",
        "quant_log.csv",
        VPTQ_WEIGHT_SHAPES_FILE,
        _RESUME_MANIFEST_NAME,
    }
)

# Reuse the shared dtype registries so checkpoint detection stays aligned with
# the CPU dequant kernels and config normalization paths.
_FLOAT8_DTYPES = available_float8_dtypes()
_FLOAT8_FORMAT_NAMES = frozenset(available_float8_dtype_names())
_MXFP8_DTYPES = tuple(
    dtype for dtype in _FLOAT8_DTYPES if dtype != getattr(torch, "float8_e8m0fnu", None)
)
_NVFP4_STORAGE_DTYPES = (torch.uint8, *available_float4_packed_dtypes())
_DEEPSEEK_V4_FP4_BLOCK_SIZE = 32

if TYPE_CHECKING:
    from compressed_tensors.compressors.base import BaseCompressor
    from compressed_tensors.quantization.quant_scheme import QuantizationScheme

    from gptqmodel_torch.checkpoint_keys import DenseExportFusion


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def write_json(path: Path, payload: dict) -> None:
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


_RESUME_MANIFEST_VERSION = 2
# Bump when published keys or tensor layouts change so resume=True rebuilds
# shards from older exports (#8125, #8135, #8137, #8148, #10430, #10477).
_DENSE_EXPORT_KEY_VOCABULARY = "published_v7"


def _canonical_decode_config(value: Any, *, preserve_mapping_order: bool = False) -> Any:
    """Canonicalize decode settings while keeping dynamic rule order.

    ``dynamic`` overrides resolve first-match in insertion order, so their
    mapping order is semantic. Every other mapping is order-insensitive and is
    sorted so an equivalent config serialized in another order still resumes.
    """

    if isinstance(value, dict):
        items = value.items() if preserve_mapping_order else sorted(value.items())
        return {
            key: _canonical_decode_config(item, preserve_mapping_order=key == "dynamic")
            for key, item in items
        }
    if isinstance(value, (list, tuple)):
        return [_canonical_decode_config(item) for item in value]
    return value


def _decode_config_sha256(config: dict) -> str:
    """Hash the effective config that controls decoding and export mappings."""

    payload = json.dumps(
        _canonical_decode_config(config),
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _resume_identity(
    model_path: Path,
    files: Sequence[str],
    target_dtype: torch.dtype,
    *,
    decode_config: dict,
    format_name: str,
) -> dict:
    """Describe the export a resume may continue.

    The source is identified by its resolved path and every shard's name, size
    and mtime, which is cheap (no weight hashing) and changes when the user
    points the same output directory at another checkpoint.
    """

    shards = []
    for name in sorted(files):
        try:
            stat = (model_path / name).stat()
            shards.append([name, stat.st_size, stat.st_mtime_ns])
        except OSError:
            shards.append([name, None, None])
    return {
        "version": _RESUME_MANIFEST_VERSION,
        "source": {"path": str(model_path.expanduser().resolve()), "shards": shards},
        "layout": list(files),
        "target_dtype": str(target_dtype).split(".")[-1],
        "export_key_vocabulary": _DENSE_EXPORT_KEY_VOCABULARY,
        "format": format_name,
        "decode_config_sha256": _decode_config_sha256(decode_config),
    }


def _write_resume_manifest(
    output_path: Path,
    identity: dict,
    completed: Sequence[str],
    *,
    previous_files: Iterable[str] = (),
) -> None:
    """Atomically publish progress and retain earlier shards pending cleanup."""

    payload = dict(identity)
    payload["completed"] = sorted(set(completed))
    pending_cleanup = set(previous_files).difference(completed)
    if pending_cleanup:
        payload["pending_cleanup"] = sorted(pending_cleanup)
    tmp_path = output_path / f".{_RESUME_MANIFEST_NAME}.tmp"
    write_json(tmp_path, payload)
    tmp_path.replace(output_path / _RESUME_MANIFEST_NAME)


def _is_readable_safetensors(path: Path) -> bool:
    """Validate a shard header before handing the file to ``safe_open``.

    The Rust binding aborts the process on a corrupt header instead of raising,
    so a resumed shard has to be checked in Python first (#5396).
    """

    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            raw = handle.read(8)
            if len(raw) != 8:
                return False
            header_len = int.from_bytes(raw, "little")
            if header_len <= 0 or header_len > size - 8:
                return False
            header = handle.read(header_len)
            if len(header) != header_len:
                return False
            return isinstance(json.loads(header), dict)
    except (OSError, ValueError):
        return False


def _reusable_resume_shards(output_path: Path, identity: dict) -> set:
    """Completed shards that belong to *this* export, or an empty set."""

    payload = load_json(output_path / _RESUME_MANIFEST_NAME)
    if not isinstance(payload, dict) or not payload:
        return set()
    if payload.get("version") != identity["version"]:
        return set()
    if payload.get("format") != identity["format"]:
        return set()
    if payload.get("layout") != identity["layout"]:
        LOG.warning(
            "Resume manifest at `%s` describes a different shard layout; "
            "rebuilding the export.",
            output_path / _RESUME_MANIFEST_NAME,
        )
        return set()
    if payload.get("target_dtype") != identity["target_dtype"]:
        LOG.warning(
            "Resume manifest at `%s` was written for dtype %s, not %s; "
            "rebuilding the export.",
            output_path / _RESUME_MANIFEST_NAME,
            payload.get("target_dtype"),
            identity["target_dtype"],
        )
        return set()
    if payload.get("export_key_vocabulary") != identity.get("export_key_vocabulary"):
        LOG.warning(
            "Resume manifest at `%s` was written with a different checkpoint layout; "
            "rebuilding the export.",
            output_path / _RESUME_MANIFEST_NAME,
        )
        return set()
    if payload.get("decode_config_sha256") != identity["decode_config_sha256"]:
        LOG.warning(
            "Resume manifest at `%s` was written with different quantization "
            "decode settings; rebuilding the export.",
            output_path / _RESUME_MANIFEST_NAME,
        )
        return set()
    if payload.get("source") != identity["source"]:
        LOG.warning(
            "Resume manifest at `%s` was written for a different source "
            "checkpoint; rebuilding the export.",
            output_path / _RESUME_MANIFEST_NAME,
        )
        return set()
    completed = payload.get("completed")
    if not isinstance(completed, list):
        return set()
    return {str(name) for name in completed if isinstance(name, str)}


def _previous_resume_files(output_path: Path) -> set:
    """Shard names the previous export recorded as started or completed.

    The manifest is this tool's own record, so every listed name was reserved by
    an earlier ``dequantize_model`` call into the same directory. A rebuild uses
    this to remove the previous layout's files: a stale ``model.safetensors``
    next to a new sharded index is what ``from_pretrained`` prefers, so the
    resumed directory would load the previous model (#5502).
    """

    payload = load_json(output_path / _RESUME_MANIFEST_NAME)
    if not isinstance(payload, dict):
        return set()
    files = set()
    for field in ("completed", "pending_cleanup"):
        names = payload.get(field)
        if isinstance(names, list):
            files.update(name for name in names if isinstance(name, str))
    return files


def list_safetensor_files(model_path: Path) -> Tuple[list, Optional[dict]]:
    index_path = model_path / "model.safetensors.index.json"
    if index_path.exists():
        index = load_json(index_path)
        files = sorted(set(index.get("weight_map", {}).values()))
        return files, index

    files = sorted([p.name for p in model_path.glob("*.safetensors")])
    return files, None


def finalize_for_save(tensor: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
    """Cast floating tensors, move to CPU, and use safetensors-compatible layout."""

    if torch.is_floating_point(tensor):
        tensor = tensor.to(target_dtype)

    # safetensors requires the default contiguous layout.  A 4D channels-last
    # tensor is contiguous in PyTorch's channels-last sense, but save_file()
    # rejects it because Tensor.is_contiguous() is false without a memory-format
    # argument.
    return tensor.to("cpu").contiguous()


def _finalize_decoded_weight(
    name: str,
    weight: torch.Tensor,
    target_dtype: torch.dtype,
    transpose_weight: Callable[[str], bool] | None,
) -> torch.Tensor:
    """Convert a decoded linear weight to the layout required by its published key."""
    if transpose_weight is not None and transpose_weight(name):
        if weight.ndim != 2:
            raise ValueError(f"Expected a 2-D Conv1D weight for '{name}', got shape {tuple(weight.shape)}")
        weight = weight.t()
    return finalize_for_save(weight, target_dtype)


# Bound transient dense-export decode storage to one row tile.  The final
# published weight is still the only persistent result of an export shard;
# every decoder below materializes intermediate arithmetic only for one tile
# and releases it before the next tile starts.
_DENSE_EXPORT_TILE_BYTES = 8 * 1024 * 1024


def _dense_export_row_tile(
    rows: int,
    cols: int,
    *,
    itemsize: int = 4,
    budget: int = _DENSE_EXPORT_TILE_BYTES,
) -> int:
    if rows <= 0:
        return 0
    return max(1, min(rows, budget // max(1, cols * itemsize)))


def _tiled_decoded_weight(
    name: str,
    rows: int,
    cols: int,
    target_dtype: torch.dtype,
    decode_rows: Callable[[int, int], torch.Tensor],
    *,
    device: torch.device,
    transpose: bool,
    row_tile: int | None = None,
    output_shape: tuple[int, ...] | None = None,
    budget: int = _DENSE_EXPORT_TILE_BYTES,
) -> torch.Tensor:
    """Decode a logical ``[rows, cols]`` weight one bounded row tile at a time.

    ``transpose`` writes the published ``[cols, rows]`` orientation directly so
    a Conv1D or transposed checkpoint never needs a second full-plane copy.
    """

    if row_tile is None:
        row_tile = _dense_export_row_tile(rows, cols, budget=budget)
    if transpose:
        if output_shape is not None and output_shape != (cols, rows):
            raise ValueError(f"Transposed output shape {output_shape} does not match {(cols, rows)}")
        out = torch.empty((cols, rows), dtype=target_dtype, device=device)
        for start in range(0, rows, max(1, row_tile)):
            stop = min(start + row_tile, rows)
            tile = decode_rows(start, stop)
            if tile.dtype != target_dtype:
                tile = tile.to(target_dtype)
            out[:, start:stop].copy_(tile.t())
            del tile
        return finalize_for_save(out, target_dtype)

    shape = tuple(output_shape) if output_shape is not None else (rows, cols)
    elements = 1
    for dimension in shape:
        elements *= dimension
    if elements != rows * cols:
        raise ValueError(f"Output shape {shape} does not match {rows} x {cols}")
    out = torch.empty(shape, dtype=target_dtype, device=device)
    flat = out if out.shape == (rows, cols) else out.view(rows, cols)
    for start in range(0, rows, max(1, row_tile)):
        stop = min(start + row_tile, rows)
        tile = decode_rows(start, stop)
        if tile.dtype != target_dtype:
            tile = tile.to(target_dtype)
        flat[start:stop].copy_(tile)
        del tile
    return finalize_for_save(out, target_dtype)


def _published_transpose(
    name: str, transpose_weight: Callable[[str], bool] | None
) -> bool:
    return bool(transpose_weight is not None and transpose_weight(name))


def _scale_grid_tileable(
    scale: Optional[torch.Tensor],
    rows: int,
    cols: int,
    block_shape: Optional[Tuple[int, int]],
) -> bool:
    if not isinstance(scale, torch.Tensor) or scale.ndim != 2:
        return False
    if tuple(scale.shape) == (rows, cols):
        return True
    if block_shape is None:
        return False
    block_rows, block_cols = block_shape
    if block_rows <= 0 or block_cols <= 0:
        return False
    expected = _expected_block_grid_shape((rows, cols), block_shape)
    return tuple(scale.shape) == expected or _block_scale_grid_covers_weight(
        tuple(scale.shape), (rows, cols), block_shape
    )


def _scale_tile_for_rows(
    scale: torch.Tensor,
    start: int,
    stop: int,
    rows: int,
    cols: int,
    block_shape: Optional[Tuple[int, int]],
) -> torch.Tensor:
    """Slice a 2-D elementwise or block scale grid to one output-row tile."""

    if tuple(scale.shape) == (rows, cols):
        return scale[start:stop]
    assert block_shape is not None
    block_rows, block_cols = block_shape
    row_blocks = torch.arange(
        start, stop, device=scale.device, dtype=torch.long
    ) // max(1, block_rows)
    tile = scale.index_select(0, row_blocks)
    if tile.shape[1] == cols:
        return tile
    return tile.repeat_interleave(block_cols, dim=1)[:, :cols]


def _dequantize_fp8_tiled(
    tensor: torch.Tensor,
    target_dtype: torch.dtype,
    *,
    scale_tensor: Optional[torch.Tensor],
    scale_inv: Optional[torch.Tensor],
    block_shape: Optional[Tuple[int, int]],
    scale_semantics: str,
    name: str,
    transpose_weight: Callable[[str], bool] | None,
) -> torch.Tensor:
    """Decode one 2-D FP8 weight through bounded row tiles."""

    if scale_semantics not in {"multiplier", "inverse", "heuristic"}:
        raise ValueError(
            "FP8 scale semantics must be 'multiplier', 'inverse', or 'heuristic'"
        )
    rows, cols = tensor.shape
    if scale_semantics == "inverse" and scale_inv is not None:
        mode = "reciprocal_inv"
        source = scale_inv
    elif scale_tensor is not None:
        mode = "scale"
        source = scale_tensor
    elif scale_inv is not None:
        if scale_semantics == "inverse":
            mode = "scale_inv_inverse"
            source = scale_inv
        elif scale_semantics == "heuristic":
            max_abs = (
                float(torch.max(torch.abs(scale_inv.to(torch.float32))).item())
                if scale_inv.numel()
                else 0.0
            )
            mode = "scale_inv_multiplier" if max_abs <= 1.0 else "scale_inv_inverse"
            source = scale_inv
        else:
            mode = "scale_inv_multiplier"
            source = scale_inv
    else:
        mode = "plain"
        source = None

    def decode_rows(start: int, stop: int) -> torch.Tensor:
        weight_tile = tensor[start:stop]
        if source is None:
            return dequantize_fp8(
                weight_tile,
                axis=None,
                target_dtype=target_dtype,
                scale_semantics=scale_semantics,
            )
        scale_tile = _scale_tile_for_rows(
            source, start, stop, rows, cols, block_shape
        )
        if mode == "scale":
            return dequantize_fp8(
                weight_tile,
                scale=scale_tile,
                axis=None,
                target_dtype=target_dtype,
            )
        if mode == "reciprocal_inv":
            reciprocal = torch.reciprocal(scale_tile.to(torch.float32))
            return dequantize_fp8(
                weight_tile,
                scale=reciprocal,
                axis=None,
                target_dtype=target_dtype,
            )
        return dequantize_fp8(
            weight_tile,
            scale_inv=scale_tile,
            axis=None,
            target_dtype=target_dtype,
            scale_semantics=(
                "inverse" if mode == "scale_inv_inverse" else "multiplier"
            ),
        )

    return _tiled_decoded_weight(
        name,
        rows,
        cols,
        target_dtype,
        decode_rows,
        device=tensor.device,
        transpose=_published_transpose(name, transpose_weight),
    )


def _decode_qqq_weight(
    name: str,
    module,
    target_dtype: torch.dtype,
    transpose_weight: Callable[[str], bool] | None,
) -> torch.Tensor:
    """Decode a QQQ module in bounded input-row tiles.

    ``B`` stores sixteen input rows per packed row and the group scales are
    applied before the channel scale, matching ``_dequantize_weight_for_torch``
    exactly.  The returned weight is published in ``[out, in]`` (or the
    Conv1D transposed orientation when requested).
    """

    packed = module._checkpoint_B()
    in_features = module.in_features
    out_features = module.out_features
    device = packed.device
    if in_features == 0 or out_features == 0:
        transpose = not _published_transpose(name, transpose_weight)
        shape = (in_features, out_features) if transpose else (out_features, in_features)
        return finalize_for_save(
            torch.empty(shape, dtype=target_dtype, device=device), target_dtype
        )

    s_channel = module._unpermute_scales(
        module._checkpoint_scale("s_channel"), module._scale_perm_single_i
    ).to(torch.float32)
    grouped = module.group_size != in_features
    s_group = None
    if grouped:
        if in_features % module.group_size:
            # The legacy gather tail is not row-tile aligned; keep the
            # existing full decoder for that unusual layout.
            plane, channel = module._dequantize_weight_for_torch()
            weight = (plane * channel.reshape(1, -1)).t().contiguous()
            return _finalize_decoded_weight(name, weight, target_dtype, transpose_weight)
        s_group = module._unpermute_scales(
            module._checkpoint_scale("s_group"), module._scale_perm_i
        ).to(torch.float32)

    align = math.lcm(16, module.group_size) if grouped else 16
    budget_rows = max(
        1, _DENSE_EXPORT_TILE_BYTES // max(1, out_features * 4)
    )
    row_tile = max(align, (budget_rows // align) * align)
    row_tile = min(in_features, row_tile)

    def decode_rows(start: int, stop: int) -> torch.Tensor:
        codes = module._unpack_code_rows(packed[start // 16 : stop // 16])
        if grouped:
            weight = codes.to(torch.float32)
            weight.sub_(8.0)
            group_start = start // module.group_size
            group_stop = stop // module.group_size
            tile_groups = group_stop - group_start
            weight = weight.reshape(tile_groups, module.group_size, out_features)
            weight.mul_(
                s_group[group_start:group_stop].reshape(tile_groups, 1, out_features)
            )
            weight = weight.reshape(stop - start, out_features)
            weight.round_()
            weight.clamp_(-128.0, 127.0)
        else:
            signed = codes.to(torch.int8)
            signed.bitwise_xor_(8)
            signed.sub_(8)
            weight = signed.to(torch.float32)
            weight.mul_(16.0)
        weight.mul_(s_channel.reshape(1, -1))
        return weight

    transpose = not _published_transpose(name, transpose_weight)
    return _tiled_decoded_weight(
        name,
        in_features,
        out_features,
        target_dtype,
        decode_rows,
        device=device,
        transpose=transpose,
        row_tile=row_tile,
    )


def _is_deepseek_v4_routed_expert_weight_key(
    key: str,
    *,
    model_type: Optional[str],
) -> bool:
    return (
        str(model_type or "").strip().lower() == "deepseek_v4"
        and key.endswith(".weight")
        and ".experts." in key
        and ".shared_experts." not in key
    )


def dequantize_deepseek_v4_fp4_expert(
    tensor: torch.Tensor,
    scale: torch.Tensor,
    *,
    target_dtype: torch.dtype = torch.bfloat16,
    row_chunk_size: int = 256,
) -> torch.Tensor:
    """Dequantize DeepSeek-V4 routed expert E2M1-FP4 weights.

    DeepSeek-V4-Pro stores routed experts as two FP4 nibbles packed in each I8
    element and per-row, per-32-logical-column E8M0 scales. This is distinct
    from the torchao NVFP4 layout used by other checkpoints.
    """

    if tensor.dtype != torch.int8:
        raise ValueError(
            f"DeepSeek-V4 FP4 expert weights must be int8, got {tensor.dtype}"
        )
    if tensor.ndim != 2 or scale.ndim != 2:
        raise ValueError("DeepSeek-V4 FP4 expert weight and scale tensors must be 2D")

    out_dim, packed_in_dim = tensor.shape
    logical_in_dim = packed_in_dim * 2
    if logical_in_dim % _DEEPSEEK_V4_FP4_BLOCK_SIZE != 0:
        raise ValueError(
            f"DeepSeek-V4 FP4 logical input dim {logical_in_dim} must be divisible by "
            f"{_DEEPSEEK_V4_FP4_BLOCK_SIZE}"
        )
    expected_scale_shape = (out_dim, logical_in_dim // _DEEPSEEK_V4_FP4_BLOCK_SIZE)
    if tuple(scale.shape) != expected_scale_shape:
        raise ValueError(
            f"DeepSeek-V4 FP4 scale shape {tuple(scale.shape)} does not match expected "
            f"{expected_scale_shape} for weight shape {tuple(tensor.shape)}"
        )

    from gptqmodel_torch.mx import decode_e2m1_rows

    result = torch.empty((out_dim, logical_in_dim), dtype=target_dtype, device=tensor.device)
    row_chunk_size = max(1, int(row_chunk_size))
    for start in range(0, out_dim, row_chunk_size):
        end = min(start + row_chunk_size, out_dim)
        result[start:end] = decode_e2m1_rows(tensor[start:end], scale[start:end], target_dtype)
    return result


def normalize_device(device: Optional[str]) -> Optional[str]:
    if device is None:
        return None
    device = device.strip()
    if device.lower() == "cpu":
        return None

    dev = torch.device(device)
    if dev.type != "cuda":
        raise ValueError(f"Unsupported device type: {device}")

    if dev.index is None:
        return "cuda:0"
    return f"cuda:{dev.index}"


class _ShardTensorLookup:
    """Resolve tensors by name across sharded safetensors using the HF weight map."""

    def __init__(
        self,
        *,
        model_path: Path,
        device: str,
        weight_map: Optional[dict],
    ) -> None:
        self.model_path = model_path
        self.device = device
        self.weight_map = weight_map or {}
        self._stack = ExitStack()
        self._readers: Dict[str, object] = {}
        self._keys: Dict[str, set[str]] = {}

    def close(self) -> None:
        self._stack.close()
        self._readers.clear()
        self._keys.clear()

    def _reader_for_shard(self, shard_name: str):
        reader = self._readers.get(shard_name)
        if reader is None:
            # Keep cross-shard readers open while one dequantization pass runs.
            reader = self._stack.enter_context(
                safe_open(self.model_path / shard_name, framework="pt", device=self.device)
            )
            self._readers[shard_name] = reader
            self._keys[shard_name] = set(reader.keys())
        return reader

    def has_tensor(
        self,
        key: str,
        *,
        local_reader=None,
        local_keys: Optional[set[str]] = None,
    ) -> bool:
        if local_reader is not None and local_keys is not None and key in local_keys:
            return True
        shard_name = self.weight_map.get(key)
        if shard_name is None:
            return False
        reader = self._reader_for_shard(shard_name)
        return key in self._keys[shard_name] and reader is not None

    def get_tensor(
        self,
        key: str,
        *,
        local_reader=None,
        local_keys: Optional[set[str]] = None,
    ) -> torch.Tensor:
        if local_reader is not None and local_keys is not None and key in local_keys:
            return local_reader.get_tensor(key)
        shard_name = self.weight_map.get(key)
        if shard_name is None:
            raise KeyError(key)
        reader = self._reader_for_shard(shard_name)
        if key not in self._keys[shard_name]:
            raise KeyError(key)
        return reader.get_tensor(key)


def _get_compressed_tensors_dependencies() -> dict:
    try:
        from compressed_tensors.compressors.base import BaseCompressor
        from compressed_tensors.compressors.model_compressors.model_compressor import (
            map_module_to_scheme,
        )
        from compressed_tensors.quantization import QuantizationConfig
        from compressed_tensors.quantization.lifecycle.apply import apply_quantization_config
    except ImportError as exc:  # pragma: no cover - exercised when dependency missing
        raise RuntimeError(
            "Support for compressed-tensors quantized models requires the "
            "'compressed-tensors' package. Install it with 'pip install compressed-tensors'."
        ) from exc

    from ..weight_loader import init_empty_weights

    return {
        "QuantizationConfig": QuantizationConfig,
        "apply_quantization_config": apply_quantization_config,
        "BaseCompressor": BaseCompressor,
        "map_module_to_scheme": map_module_to_scheme,
        "init_empty_weights": init_empty_weights,
    }


def _get_bitsandbytes_dependencies():
    try:
        import bitsandbytes as bnb
    except ImportError as exc:  # pragma: no cover - exercised when dependency missing
        raise RuntimeError(
            "Support for bitsandbytes quantized checkpoints requires the "
            "'bitsandbytes' package. Install it with 'pip install bitsandbytes>=0.49.3'."
        ) from exc

    return bnb


def _discover_compressed_tensors_module_schemes(
    model_path: Path,
    quant_config,
    *,
    deps: dict,
    trust_remote_code: bool = False,
) -> Dict[str, "QuantizationScheme"]:
    init_empty_weights = deps["init_empty_weights"]
    apply_quantization_config = deps["apply_quantization_config"]
    map_module_to_scheme = deps["map_module_to_scheme"]
    from ..models.local import local_model_loader, local_model_loader_for_config
    from .loading import load_model_config, resolve_trust_remote_code

    # A compressed-tensors checkpoint needs a package-owned model port to build
    # the module inventory. Reject unsupported model types before attempting a
    # framework config fallback.
    config_payload = load_json(Path(model_path) / "config.json")
    local_loader = None
    if config_payload.get("model_type") or config_payload.get("architectures"):
        local_loader = local_model_loader_for_config(config_payload)
        if local_loader is None:
            model_type = config_payload.get("model_type")
            label = f"model type `{model_type}`" if model_type else f"checkpoint `{model_path}`"
            raise RuntimeError(
                f"{label} has no package-owned model port (LocalModelLoader); "
                "compressed-tensors dequantization does not fall back to Hugging Face "
                "Transformers."
            )

    try:
        trust_remote_code = resolve_trust_remote_code(model_path, trust_remote_code=trust_remote_code)
        config = load_model_config(
            model_path, trust_remote_code=trust_remote_code
        )
    except ImportError as exc:
        raise RuntimeError(
            f"Compressed-tensors checkpoint `{model_path}` has no package-owned model port "
            "(LocalModelLoader); loading its configuration would require a Hugging Face "
            "Transformers fallback, which is not supported."
        ) from exc

    if local_loader is None:
        local_loader = local_model_loader(getattr(config, "model_type", None))
    if local_loader is None:
        model_type = getattr(config, "model_type", None)
        raise RuntimeError(
            f"Model type `{model_type}` has no package-owned model port (LocalModelLoader); "
            "compressed-tensors dequantization does not fall back to Hugging Face "
            "Transformers."
        )

    # ``from_config`` mutates process-global torch state (default dtype,
    # init hooks); serialize it against loads/saves with the shared lock. Its
    # own ``local_torch_dtype`` window takes the global-state writer (#5304).
    from ..models.loader import model_load_lock

    loader_candidates = (local_loader,)

    loader_errors: list[tuple[str, Exception]] = []
    model = None
    for loader in loader_candidates:
        if loader is None:
            continue

        with init_empty_weights(include_buffers=True):
            try:
                with model_load_lock():
                    model = loader.build(
                        config,
                        trust_remote_code=trust_remote_code,
                        dtype=torch.float32,
                    )
            except Exception as exc:  # pragma: no cover - depends on available loaders
                loader_errors.append((getattr(loader, "__name__", type(loader).__name__), exc))
                continue
            else:
                break

    if model is None:
        if loader_errors:
            names = ", ".join(name for name, _ in loader_errors)
            last_error = loader_errors[-1][1]
            raise RuntimeError(
                f"Failed to instantiate model from '{model_path}' while inspecting "
                f"compressed-tensors modules. Loaders attempted: {names}."
            ) from last_error
        raise RuntimeError(
            f"Failed to instantiate model from '{model_path}' while inspecting "
            "compressed-tensors modules."
        )

    try:
        apply_quantization_config(model, quant_config, run_compressed=False)
        module_to_scheme = map_module_to_scheme(model)
    finally:
        del model

    return dict(module_to_scheme)


def _prepare_compressed_tensors_context(
    model_path: Path, quant_cfg: dict, *, trust_remote_code: bool = False
) -> tuple["QuantizationConfig", Dict[str, "QuantizationScheme"], "BaseCompressor"]: # noqa
    deps = _get_compressed_tensors_dependencies()

    QuantizationConfig = deps["QuantizationConfig"]
    quant_config = QuantizationConfig.model_validate(quant_cfg)
    quant_format = (quant_config.format or "").lower()
    if quant_format != "pack-quantized":
        raise ValueError(
            f"Unsupported compressed-tensors format '{quant_config.format}'. "
            "Only 'pack-quantized' is currently supported."
        )

    module_to_scheme = _discover_compressed_tensors_module_schemes(
        model_path,
        quant_config,
        deps=deps,
        trust_remote_code=trust_remote_code,
    )

    BaseCompressor = deps["BaseCompressor"]
    compressor = BaseCompressor.load_from_registry(quant_format, config=quant_config)
    return quant_config, module_to_scheme, compressor


def resolve_block_size(config: dict) -> Optional[Tuple[int, int]]:
    quant_cfg = config.get("quantization_config", {}) or {}
    block_size = quant_cfg.get("weight_block_size")
    if isinstance(block_size, (list, tuple)) and len(block_size) == 2:
        return int(block_size[0]), int(block_size[1])
    return None


def resolve_ignored_layers(config: dict) -> frozenset[str]:
    # Quantization configs name modules without tensor suffixes.
    quant_cfg = config.get("quantization_config", {}) or {}
    ignored_layers = quant_cfg.get("ignored_layers") or ()
    if not isinstance(ignored_layers, (list, tuple, set, frozenset)):
        return frozenset()
    return frozenset(layer for layer in ignored_layers if isinstance(layer, str) and layer)


def _tensor_key_matches_ignored_layer(key: str, ignored_layers: Iterable[str]) -> bool:
    return any(key == layer or key.startswith(f"{layer}.") for layer in ignored_layers)


def _is_quant_auxiliary_tensor_key(key: str) -> bool:
    # Auxiliary quantization tensors are not useful once the paired weight is kept or dequantized.
    return key.endswith(
        (
            "_scale_inv",
            ".scale",
            ".weight_scale",
            ".weight_scale_2",
            ".weight_absmax",
            ".weight_quant_map",
            ".weight_nested_absmax",
            ".weight_nested_quant_map",
            ".weight_quant_state",
            ".weight_scb",
            ".qweight",
            ".qzeros",
            ".scales",
            ".g_idx",
            ".sinq_scale",
            ".sinq_zero",
            ".weight_packed",
            ".weight_zero_point",
            ".weight_g_idx",
            ".weight_shape",
        )
    )


def _handle_ignored_tensor(
    key: str,
    tensor: torch.Tensor,
    target_dtype: torch.dtype,
    ignored_layers: Iterable[str],
) -> Optional[torch.Tensor]:
    if not _tensor_key_matches_ignored_layer(key, ignored_layers):
        return None
    if _is_quant_auxiliary_tensor_key(key):
        LOG.debug("Dropping auxiliary quantization tensor '%s' for ignored layer", key)
        return None
    # Ignored layers are already stored as dense tensors in mixed-precision checkpoints.
    return finalize_for_save(tensor, target_dtype)


def _expected_block_grid_shape(
    weight_shape: Tuple[int, int],
    block_shape: Tuple[int, int],
) -> Tuple[int, int]:
    rows, cols = weight_shape
    block_rows, block_cols = block_shape
    return (
        (rows + block_rows - 1) // block_rows,
        (cols + block_cols - 1) // block_cols,
    )


def _block_scale_grid_covers_weight(
    scale_shape: Optional[Tuple[int, ...]],
    weight_shape: Tuple[int, int],
    block_shape: Tuple[int, int],
) -> bool:
    # Accept scale grids padded beyond the real tensor shape.
    if scale_shape is None or len(scale_shape) != 2:
        return False
    rows, cols = weight_shape
    block_rows, block_cols = block_shape
    blocks_r, blocks_c = scale_shape
    return blocks_r * block_rows >= rows and blocks_c * block_cols >= cols


def _expand_padded_block_scale(
    scale_tensor: Optional[torch.Tensor],
    *,
    weight_shape: Tuple[int, int],
    block_shape: Optional[Tuple[int, int]],
) -> Optional[torch.Tensor]:
    """Expand block-grid FP8 scales to dense elementwise scales when edge blocks are padded."""

    if not isinstance(scale_tensor, torch.Tensor):
        return None
    if scale_tensor.ndim != 2 or len(weight_shape) != 2 or block_shape is None:
        return scale_tensor

    rows, cols = weight_shape
    blocks_r, blocks_c = scale_tensor.shape
    if (blocks_r, blocks_c) == (rows, cols):
        return scale_tensor

    block_rows, block_cols = block_shape
    expected_grid = _expected_block_grid_shape(weight_shape, block_shape)
    if (blocks_r, blocks_c) != expected_grid and not _block_scale_grid_covers_weight(
        (blocks_r, blocks_c),
        weight_shape,
        block_shape,
    ):
        return scale_tensor

    # Expand block scales to elementwise scales, then crop padded edge blocks.
    expanded = scale_tensor.repeat_interleave(block_rows, dim=0)
    expanded = expanded.repeat_interleave(block_cols, dim=1)
    return expanded[:rows, :cols].contiguous()


def infer_block_shape(weight_shape: Tuple[int, int], scale_tensor: torch.Tensor) -> Tuple[int, int]:
    rows, cols = weight_shape
    shape = tuple(scale_tensor.shape)

    if scale_tensor.ndim == 0:
        LOG.debug(
            "Inferred block size (%d, %d) from scalar scale tensor for weight shape %s",
            rows,
            cols,
            weight_shape,
        )
        return rows, cols

    if shape == weight_shape:
        LOG.debug(
            "Inferred element-wise scaling (block size 1x1) for weight shape %s",
            weight_shape,
        )
        return 1, 1

    if scale_tensor.ndim == 2:
        block_rows = shape[0]
        block_cols = shape[1]
        if block_rows == 0 or block_cols == 0:
            raise ValueError("scale tensor has zero-sized dimension")
        if rows % block_rows != 0 or cols % block_cols != 0:
            raise ValueError("scale tensor shape incompatible with weight dimensions")
        inferred = (rows // block_rows, cols // block_cols)
        LOG.debug(
            "Inferred block size %s from 2D scale tensor shape %s and weight shape %s",
            inferred,
            shape,
            weight_shape,
        )
        return inferred

    if scale_tensor.ndim == 1:
        count = shape[0]
        if count == 0:
            raise ValueError("scale tensor is empty")

        candidates: list[Tuple[int, int]] = []
        for row_blocks in range(1, count + 1):
            if count % row_blocks != 0:
                continue
            if rows % row_blocks != 0:
                continue
            col_blocks = count // row_blocks
            if cols % col_blocks != 0:
                continue
            block_rows = rows // row_blocks
            block_cols = cols // col_blocks
            candidates.append((block_rows, block_cols))

        if candidates:
            candidates.sort(
                key=lambda bc: (
                    abs(bc[0] - bc[1]),
                    -min(bc),
                    -max(bc),
                    bc[0],
                )
            )
            inferred = candidates[0]
            LOG.debug(
                "Inferred block size %s from 1D scale tensor (count=%d) and weight shape %s",
                inferred,
                count,
                weight_shape,
            )
            return inferred

        if rows % count == 0:
            inferred = (rows // count, cols)
            LOG.debug(
                "Inferred row-only scaling block size %s from 1D scale tensor (count=%d)",
                inferred,
                count,
            )
            return inferred
        if cols % count == 0:
            inferred = (rows, cols // count)
            LOG.debug(
                "Inferred column-only scaling block size %s from 1D scale tensor (count=%d)",
                inferred,
                count,
            )
            return inferred

        raise ValueError("unable to infer block size from 1D scale tensor")

    raise ValueError("unsupported scale tensor rank for block size inference")


def detect_format(model_path: Path, config: dict) -> str:
    from .mimo import is_mimo_mixed_source

    quant_cfg = config.get("quantization_config", {}) or {}
    method = (quant_cfg.get("method") or quant_cfg.get("quant_method") or "").lower()
    format_name = (quant_cfg.get("format") or "").lower()
    variant_name = (quant_cfg.get("variant") or "").lower()
    quant_algo = str(quant_cfg.get("quant_algo") or quant_cfg.get("algorithm") or "").lower()

    files, index = list_safetensor_files(model_path)
    if not files:
        raise FileNotFoundError("No .safetensors files found in model directory")
    if is_mimo_mixed_source(config):
        return "fp8"
    if (
        config.get("model_type") == "mimo_v2"
        and config.get("mimo_mtp_source_quantization_config")
        and method in {"gptq", "gptqmodel", "qesc"}
    ):
        # Preserved FP8 predictors do not describe the base model's encoding.
        return "gptq"

    if method in (FORMAT.SINQ.value, SINQ_EXPORT_QUANT_METHOD) or format_name == FORMAT.SINQ.value:
        if index is not None:
            keys = index.get("weight_map", {})
        else:
            with safe_open(model_path / files[0], framework="pt", device="cpu") as reader:
                keys = reader.keys()
        if not any(key.endswith(".qweight") for key in keys):
            raise ValueError("SINQ dense export requires a GPT-QModel SINQ checkpoint with qweight tensors.")
        return FORMAT.SINQ.value

    if method == FORMAT.VPTQ.value or format_name == FORMAT.VPTQ.value:
        return FORMAT.VPTQ.value

    if method == FORMAT.QQQ.value or format_name == FORMAT.QQQ.value:
        # QQQ stores its own 4-bit nibble layout; `B`, `s_group` and
        # `s_channel` carry everything the kernel decodes.
        return FORMAT.QQQ.value

    if method == METHOD.MACAQ.value:
        # MACaQ stores MXFP4 weights in a rotated activation frame. The
        # effective dense weight includes the same block-Hadamard and
        # per-channel pre-scale the runtime applies to activations.
        return METHOD.MACAQ.value

    if method == FORMAT.NF12.value or format_name == FORMAT.NF12.value:
        # NF12 is a lossless 12-bit encoding of BF16 weights; the packed
        # matrix and escape table are a complete dense decoder.
        return FORMAT.NF12.value

    if method == FORMAT.PARO.value or format_name == FORMAT.PARO.value:
        # Paro extends the AWQ packed layout with rotation buffers; its dense
        # weight needs the same input rotation the runtime applies.
        return FORMAT.PARO.value

    if method in _UNDECODABLE_METHODS:
        # Refuse a known unsupported method before considering shared formats
        # or guessing the layout from its tensor names (#4786).
        return method

    if method == METHOD.NVFP4.value:
        # GPT-QModel stores E4M3 code bytes. The unsigned scale dtype alone
        # would send its checkpoint to the MXFP4 E8M0 decoder.
        return method

    # MXFP4 and MXFP8 use the same value dtypes as NVFP4 and plain FP8.
    # Inspect declared scale semantics before guessing from a weight dtype.
    declared = " ".join((method, format_name, variant_name, quant_algo))
    groups = quant_cfg.get("config_groups")
    if isinstance(groups, dict):
        declared += " " + " ".join(
            str(group.get("format", "")) for group in groups.values() if isinstance(group, dict)
        ).lower()
    quark_formats = quark_floatx_formats(quant_cfg)
    declared += " " + " ".join(quark_formats)
    if "mxfp4" in declared and "mxfp8" in declared:
        return "mixed-mx"
    if "mxfp4" in declared:
        return "mxfp4"
    if "mxfp8" in declared:
        return "mxfp8"
    if "nvfp8" in declared:
        return "nvfp8"
    if quark_formats == {"fp8"}:
        return "fp8"

    # legacy/local checkpoints that do not persist a useful quantization_config.
    with safe_open(model_path / files[0], framework="pt", device="cpu") as reader:
        keys = list(reader.keys())
        mx_formats = set()
        for key in keys:
            if not key.endswith(".weight") or key + "_scale" not in keys:
                continue
            scale = reader.get_tensor(key + "_scale")
            if scale.dtype not in {torch.uint8, getattr(torch, "float8_e8m0fnu", None)}:
                continue
            weight_dtype = reader.get_tensor(key).dtype
            if weight_dtype in _MXFP8_DTYPES:
                mx_formats.add("mxfp8")
            elif weight_dtype in {torch.uint8, torch.int8, *available_float4_packed_dtypes()}:
                mx_formats.add("mxfp4")
        if mx_formats:
            return "mixed-mx" if len(mx_formats) > 1 else mx_formats.pop()
        # The index can place scales before their weights in a separate shard.
        weight_map = index.get("weight_map", {}) if isinstance(index, dict) else {}
        for scale_key in keys:
            if not scale_key.endswith(".weight_scale"):
                continue
            weight_key = scale_key[:-len("_scale")]
            weight_file = weight_map.get(weight_key)
            if not weight_file or weight_file == files[0]:
                continue
            with safe_open(model_path / weight_file, framework="pt", device="cpu") as weight_reader:
                if weight_key not in weight_reader.keys():
                    continue
                weight_dtype = weight_reader.get_tensor(weight_key).dtype
            scale_dtype = reader.get_tensor(scale_key).dtype
            if scale_dtype in {torch.uint8, getattr(torch, "float8_e8m0fnu", None)}:
                if weight_dtype in _MXFP8_DTYPES:
                    return "mxfp8"
                if weight_dtype in {torch.uint8, torch.int8, *available_float4_packed_dtypes()}:
                    return "mxfp4"
            if weight_dtype in _MXFP8_DTYPES:
                return "fp8"
            if weight_dtype in _NVFP4_STORAGE_DTYPES:
                return "nvfp4"
        # Prefer dtype-based detection
        for key in keys:
            if key.endswith(".weight"):
                tensor = reader.get_tensor(key)
                if tensor.dtype in _FLOAT8_DTYPES:
                    LOG.debug("Detected FP8 weights via dtype on tensor '%s'", key)
                    return "fp8"
                if tensor.dtype in _NVFP4_STORAGE_DTYPES and (key + "_scale") in keys:
                    LOG.debug("Detected NVFP4 weights via dtype on tensor '%s'", key)
                    return "nvfp4"
        if any(k.endswith(".weight_packed") for k in keys):
            LOG.debug(
                "Detected compressed-tensors pack-quantized format via '.weight_packed' "
                "metadata in shard '%s'",
                files[0],
            )
            return "compressed-pack"
        if any(k.endswith(".weight_scale") for k in keys):
            LOG.debug("Detected NVFP4 format via '.weight_scale' metadata in shard '%s'", files[0])
            return "nvfp4"
        if any(k.endswith(".weight_scale_inv") for k in keys):
            LOG.debug("Detected FP8 format via '.weight_scale_inv' metadata in shard '%s'", files[0])
            return "fp8"
        if any(k == "weight_quant_state" or k.endswith(".weight_quant_state") for k in keys) or any(
            k == "weight_scb" or k.endswith(".weight_scb") for k in keys
        ):
            LOG.debug("Detected bitsandbytes format via explicit state tensors in shard '%s'", files[0])
            return "bitsandbytes"
        if any(k.endswith(".trellis") for k in keys):
            LOG.debug("Detected EXL3 format via '.trellis' metadata in shard '%s'", files[0])
            return "exl3"
        if any(k.endswith(".qweight") for k in keys):
            has_g = any(k.endswith(".g_idx") for k in keys)
            LOG.debug(
                "Detected %s format via qweight tensors in shard '%s'",
                "gptq" if has_g else "awq",
                files[0],
            )
            return "gptq" if has_g else "awq"

    if format_name == "nvfp4" or (
        method == "modelopt"
        and (
            format_name in {"nvfp4", "fp4"}
            or variant_name == "nvfp4"
            or quant_algo == "nvfp4"
        )
    ):
        LOG.debug(
            "Detected NVFP4 format via config method=%s format=%s variant=%s quant_algo=%s",
            method,
            format_name,
            variant_name,
            quant_algo,
        )
        return "nvfp4"
    if format_name in _FLOAT8_FORMAT_NAMES:
        LOG.debug("Detected FP8 format via config format=%s", format_name)
        return "fp8"
    if format_name in {"fp4", "nf4", "int8"}:
        LOG.debug("Detected bitsandbytes format via config format=%s", format_name)
        return "bitsandbytes"
    if method == "fp8":
        LOG.debug("Detected FP8 format via method=%s", method)
        return "fp8"
    if method == "bitsandbytes":
        LOG.debug("Detected bitsandbytes format via method=%s", method)
        return "bitsandbytes"
    if method in ("gptq", "gptqmodel", "qesc"):
        LOG.debug("Detected GPTQ format via method=%s", method)
        return "gptq"
    if method == "awq":
        LOG.debug("Detected AWQ format via method=%s", method)
        return "awq"
    if method == "exl3":
        LOG.debug("Detected EXL3 format via method=%s", method)
        return "exl3"
    if method == "compressed-tensors":
        fmt_name = (quant_cfg.get("format") or "").lower()
        if fmt_name == "pack-quantized":
            LOG.debug(
                "Detected compressed-tensors format via method=%s and format=%s",
                method,
                fmt_name,
            )
            return "compressed-pack"

    raise ValueError("Unable to detect quantization format for model")


def unpack_cols(packed: torch.Tensor, bits: int, *, planar: bool = False) -> torch.Tensor:
    if bits == 3 and not planar:
        return _unpack_cols_3bit(packed)
    if bits in PLANAR_BITS or (planar and bits == 3):
        return planar_unpack_cols(packed, bits)

    pack_bits = packed.element_size() * 8
    pack_factor = pack_bits // bits
    mask = (1 << bits) - 1
    rows, cols = packed.shape
    # Decode every packed field at once. The result must live on the input's
    # device: callers (e.g. `_shift_gptq_qzeros` on a CUDA-resident qzeros)
    # index the unpacked zeros with device-resident `g_idx`, and a host result
    # raises "indices should be either on cpu or on the same device".
    # An arithmetic right shift of the sign-extended word keeps the low
    # ``bits`` bits of every field identical to the unsigned decode, so 32-bit
    # lanes are enough for every packed width this path accepts.
    compute_dtype = torch.int32 if pack_bits <= 32 else torch.int64
    shifts = torch.arange(pack_factor, device=packed.device, dtype=compute_dtype) * bits
    fields = (packed.to(compute_dtype).unsqueeze(-1) >> shifts)
    fields.bitwise_and_(mask)  # The shift owns fresh storage, even for strided inputs.
    return fields.to(torch.int32).reshape(rows, cols * pack_factor)


def pack_cols(values: torch.Tensor, bits: int, *, pack_dtype: torch.dtype, planar: bool = False) -> torch.Tensor:
    if bits == 3 and not planar:
        return _pack_cols_3bit(values, pack_dtype=pack_dtype)
    if bits in PLANAR_BITS or (planar and bits == 3):
        return planar_pack_cols(values, bits, pack_dtype=pack_dtype)

    pack_bits = torch.empty((), dtype=pack_dtype).element_size() * 8
    pack_factor = pack_bits // bits
    if pack_factor <= 0:
        raise ValueError(f"Unsupported pack width {pack_bits} for {bits}-bit values")

    rows, cols = values.shape
    if cols % pack_factor != 0:
        raise ValueError(
            f"Column count {cols} is not divisible by the {bits}-bit pack factor {pack_factor}"
        )

    mask = (1 << bits) - 1
    compute_dtype = torch.int32 if pack_bits <= 32 else torch.int64
    values_uint = values.to(compute_dtype) & mask
    # Fields never overlap, so OR-ing the shifted fields equals adding them.
    # OR keeps the exact bit pattern even when a 2-bit field lands in the sign
    # bit.  Grouping the columns keeps the whole operation on-device.
    shifts = torch.arange(pack_factor, device=values.device, dtype=compute_dtype) * bits
    # The mask created private storage even when the dtype conversion was a view.
    words = values_uint.reshape(rows, cols // pack_factor, pack_factor)
    words.bitwise_left_shift_(shifts)
    return reduce(operator.or_, words.unbind(-1)).to(pack_dtype)


def unpack_rows(packed: torch.Tensor, bits: int, *, planar: bool = False) -> torch.Tensor:
    if bits == 3 and not planar:
        return _unpack_rows_3bit(packed)
    if bits in PLANAR_BITS or (planar and bits == 3):
        return planar_unpack_rows(packed, bits)

    pack_bits = packed.element_size() * 8
    pack_factor = pack_bits // bits
    mask = (1 << bits) - 1
    rows, cols = packed.shape
    # Row-packed variant: field `i` of packed row `r` becomes row `r * pf + i`.
    compute_dtype = torch.int32 if pack_bits <= 32 else torch.int64
    shifts = torch.arange(pack_factor, device=packed.device, dtype=compute_dtype) * bits
    fields = (packed.to(compute_dtype).unsqueeze(1) >> shifts.reshape(pack_factor, 1))
    fields.bitwise_and_(mask)  # The shift owns fresh storage, even for strided inputs.
    return fields.to(torch.int32).reshape(rows * pack_factor, cols)


def _require_int32_words_for_3bit(tensor: torch.Tensor) -> None:
    pack_bits = tensor.element_size() * 8
    if pack_bits != 32:
        raise NotImplementedError(
            f"3-bit GPTQ safetensor dequantization expects 32-bit packed words, got {pack_bits}-bit words."
        )


def _three_bit_words(packed: torch.Tensor) -> torch.Tensor:
    # Every extraction masks away sign extension. Read signed INT32 directly
    # and preserve the existing numeric conversion for other storage types.
    return packed if packed.dtype == torch.int32 else packed.to(torch.int64)


def _unpack_cols_3bit(packed: torch.Tensor) -> torch.Tensor:
    _require_int32_words_for_3bit(packed)

    rows, cols = packed.shape
    if cols % 3 != 0:
        raise ValueError(f"3-bit GPTQ qzeros expects columns divisible by 3, got shape {tuple(packed.shape)}")

    blocks = cols // 3
    words = _three_bit_words(packed).reshape(rows, blocks, 3)
    word0 = words[:, :, 0]
    word1 = words[:, :, 1]
    word2 = words[:, :, 2]

    result = torch.empty((rows, blocks * 32), dtype=torch.int32, device=packed.device)
    unpacked = result.view(rows, blocks, 32)

    for idx in range(10):
        unpacked[:, :, idx] = ((word0 >> (3 * idx)) & 0x7).to(torch.int32)

    unpacked[:, :, 10] = (
        ((word0 >> 30) & 0x3) | (((word1 >> 0) << 2) & 0x4)
    ).to(torch.int32)

    for idx in range(10):
        unpacked[:, :, 11 + idx] = ((word1 >> (1 + 3 * idx)) & 0x7).to(torch.int32)

    unpacked[:, :, 21] = (
        ((word1 >> 31) & 0x1) | (((word2 >> 0) << 1) & 0x6)
    ).to(torch.int32)

    for idx in range(10):
        unpacked[:, :, 22 + idx] = ((word2 >> (2 + 3 * idx)) & 0x7).to(torch.int32)

    return result


def _pack_cols_3bit(values: torch.Tensor, *, pack_dtype: torch.dtype) -> torch.Tensor:
    pack_bits = torch.empty((), dtype=pack_dtype).element_size() * 8
    if pack_bits != 32:
        raise NotImplementedError(
            f"3-bit GPTQ safetensor dequantization expects 32-bit packed words, got {pack_bits}-bit words."
        )

    rows, cols = values.shape
    if cols % 32 != 0:
        raise ValueError(f"3-bit GPTQ qzeros expects columns divisible by 32, got shape {tuple(values.shape)}")

    blocks = cols // 32
    # INT32 shifts discard the high bits of split lanes 10 and 21.
    # Their remaining bits are read from the original fields below.
    dtype = torch.int32 if values.dtype == pack_dtype == torch.int32 else torch.int64
    fields = (values.to(dtype) & 0x7).reshape(rows, blocks, 32)

    word0 = torch.zeros((rows, blocks), dtype=dtype, device=values.device)
    for idx in range(10):
        word0 |= fields[:, :, idx] << (3 * idx)
    word0 |= fields[:, :, 10] << 30

    word1 = (fields[:, :, 10] >> 2) & 0x1
    for idx in range(10):
        word1 |= fields[:, :, 11 + idx] << (1 + 3 * idx)
    word1 |= fields[:, :, 21] << 31

    word2 = (fields[:, :, 21] >> 1) & 0x3
    for idx in range(10):
        word2 |= fields[:, :, 22 + idx] << (2 + 3 * idx)

    packed = torch.stack((word0, word1, word2), dim=2).reshape(rows, blocks * 3)
    if dtype == torch.int32:
        return packed
    return (packed & 0xFFFFFFFF).to(pack_dtype)


def _unpack_rows_3bit(packed: torch.Tensor) -> torch.Tensor:
    _require_int32_words_for_3bit(packed)

    rows, cols = packed.shape
    if rows % 3 != 0:
        raise ValueError(f"3-bit GPTQ qweight expects rows divisible by 3, got shape {tuple(packed.shape)}")

    blocks = rows // 3
    words = _three_bit_words(packed).reshape(blocks, 3, cols)
    word0 = words[:, 0, :]
    word1 = words[:, 1, :]
    word2 = words[:, 2, :]

    result = torch.empty((blocks * 32, cols), dtype=torch.int32, device=packed.device)
    unpacked = result.view(blocks, 32, cols)

    for idx in range(10):
        unpacked[:, idx, :] = ((word0 >> (3 * idx)) & 0x7).to(torch.int32)

    unpacked[:, 10, :] = (
        ((word0 >> 30) & 0x3) | (((word1 >> 0) << 2) & 0x4)
    ).to(torch.int32)

    for idx in range(10):
        unpacked[:, 11 + idx, :] = ((word1 >> (1 + 3 * idx)) & 0x7).to(torch.int32)

    unpacked[:, 21, :] = (
        ((word1 >> 31) & 0x1) | (((word2 >> 0) << 1) & 0x6)
    ).to(torch.int32)

    for idx in range(10):
        unpacked[:, 22 + idx, :] = ((word2 >> (2 + 3 * idx)) & 0x7).to(torch.int32)

    return result


def _uses_gptq_v1_qzeros(config: dict) -> bool:
    """Return whether ``qzeros`` uses the GPTQ v1 (per-field -1 offset) encoding.

    The checkpoint layout may be declared as ``checkpoint_format`` or as the
    ``format`` metadata alias (both spellings exist in the wild, and either can
    live in ``quantize_config.json`` or ``quant_config.json``). Resolve both the
    way the loader does; only the v1 layouts need the zero correction (#5413).
    """

    raw_format = config.get("checkpoint_format")
    if raw_format is None:
        raw_format = config.get("format")
    if raw_format is None:
        # Legacy checkpoints predate the field and are v1.
        return True
    if isinstance(raw_format, FORMAT):
        resolved = raw_format
    else:
        try:
            resolved = FORMAT(str(raw_format).strip().lower())
        except ValueError:
            # Unknown spelling: keep the previous v1 default instead of
            # silently switching the zero semantics.
            return True
    return resolved not in {FORMAT.GPTQ_V2, FORMAT.GPTQ_P}


def _shift_gptq_qzeros(qzeros: torch.Tensor, bits: int, *, delta: int, planar: bool = False) -> torch.Tensor:
    # GPTQ v1 stores qzeros with a per-field -1 offset. For 3-bit checkpoints,
    # some logical values straddle adjacent packed words, so a packed-word add/sub
    # is not equivalent to shifting each decoded zero-point. Decode the fields,
    # shift them in logical space, then repack into the original storage dtype.
    zeros = unpack_cols(qzeros, bits, planar=planar)
    # All unpackers return private INT32 fields. Reuse them through wraparound.
    zeros.add_(delta).bitwise_and_((1 << bits) - 1)
    return pack_cols(zeros, bits, pack_dtype=qzeros.dtype, planar=planar)


def _correct_gptq_v1_qzeros(qzeros: torch.Tensor, bits: int, *, planar: bool = False) -> torch.Tensor:
    return _shift_gptq_qzeros(qzeros, bits, delta=1, planar=planar)


def _revert_gptq_v1_qzeros_correction(qzeros: torch.Tensor, bits: int, *, planar: bool = False) -> torch.Tensor:
    return _shift_gptq_qzeros(qzeros, bits, delta=-1, planar=planar)


# Pre-7.0 GPT-QModel serialized INT3 v1 qzeros by subtracting these per-word
# constants from the logical (v2) words. Word 0 and word 2 are swapped relative
# to the canonical 10-1-10-1-10 layout, so the on-disk words are not canonical
# v1 and a canonical v1->v2 conversion decodes the wrong zero points (#6375).
LEGACY_INT3_QZERO_WORD_OFFSETS = (0x24924924, 0x92492492, 0x49249249)


def _correct_legacy_int3_qzeros(qzeros: torch.Tensor) -> torch.Tensor:
    """Convert pre-7.0 GPT-QModel INT3 v1 ``qzeros`` to the canonical v1 layout.

    The old writer subtracted :data:`LEGACY_INT3_QZERO_WORD_OFFSETS` from the
    logical zero points before serialization. Adding them back recovers the
    logical words; subtracting one per field then yields the canonical v1
    encoding that :func:`_correct_gptq_v1_qzeros` expects.
    """

    _require_int32_words_for_3bit(qzeros)
    rows, cols = qzeros.shape
    if cols % 3 != 0:
        raise ValueError(
            f"3-bit GPTQ qzeros expects columns divisible by 3, got shape {tuple(qzeros.shape)}"
        )
    words = qzeros.to(torch.int64).reshape(rows, cols // 3, 3)
    offsets = torch.tensor(
        LEGACY_INT3_QZERO_WORD_OFFSETS, dtype=torch.int64, device=qzeros.device
    )
    logical = ((words + offsets) & 0xFFFFFFFF).reshape(rows, cols).to(qzeros.dtype)
    return _revert_gptq_v1_qzeros_correction(logical, 3)


def _convert_mimo_shard(
    reader,
    config: dict,
    target_dtype: torch.dtype,
    tensor_lookup: Optional[_ShardTensorLookup],
) -> Dict[str, torch.Tensor]:
    from .mimo import decode_mimo_weight, is_mimo_encoded_weight

    keys = set(reader.keys())

    def lookup(key: str) -> Optional[torch.Tensor]:
        if key in keys:
            return reader.get_tensor(key)
        if tensor_lookup is not None and tensor_lookup.has_tensor(key):
            return tensor_lookup.get_tensor(key)
        return None

    tensors = {}
    for key in reader.keys():
        tensor = reader.get_tensor(key)
        if key.startswith("model.mtp.") or not key.startswith(("model.", "lm_head.")):
            # Auxiliary vision/audio and MTP payloads retain their source encoding.
            tensors[key] = tensor.cpu().contiguous()
            continue
        if key.endswith((".weight_scale", ".weight_scale_inv")):
            weight_key = key.split(".weight_scale")[0] + ".weight"
            weight = lookup(weight_key)
            if weight is None:
                raise ValueError(f"Orphan MiMo scale tensor: {key}")
            if is_mimo_encoded_weight(config, weight_key, weight):
                continue
        decoded = decode_mimo_weight(
            config, key, tensor, lookup, target_dtype=target_dtype
        )
        tensors[key] = finalize_for_save(
            tensor if decoded is None else decoded, target_dtype
        )
    return tensors


def convert_fp8_shard(
    reader,
    target_dtype: torch.dtype,
    *,
    block_shape: Optional[Tuple[int, int]],
    model_type: Optional[str] = None,
    scale_semantics: str = "multiplier",
    tensor_lookup: Optional[_ShardTensorLookup] = None,
    ignored_layers: Iterable[str] = (),
    source_config: Optional[dict] = None,
    transpose_weight: Callable[[str], bool] | None = None,
) -> Dict[str, torch.Tensor]:
    from .mimo import is_mimo_mixed_source

    if is_mimo_mixed_source(source_config):
        return _convert_mimo_shard(reader, source_config, target_dtype, tensor_lookup)
    tensors: Dict[str, torch.Tensor] = {}
    reader_keys = set(reader.keys())
    for key in reader.keys():
        tensor = reader.get_tensor(key)
        ignored_tensor = _handle_ignored_tensor(key, tensor, target_dtype, ignored_layers)
        if ignored_tensor is not None:
            tensors[key] = ignored_tensor
            continue
        if _tensor_key_matches_ignored_layer(key, ignored_layers):
            continue

        if (
            _is_deepseek_v4_routed_expert_weight_key(key, model_type=model_type)
            and tensor.dtype == torch.int8
        ):
            scale_key = key[:-len(".weight")] + ".scale"
            if tensor_lookup is None or not tensor_lookup.has_tensor(
                scale_key, local_reader=reader, local_keys=reader_keys
            ):
                raise KeyError(f"Missing DeepSeek-V4 FP4 expert scale tensor for {key}")
            scale = tensor_lookup.get_tensor(
                scale_key, local_reader=reader, local_keys=reader_keys
            )
            LOG.debug(
                "Using scale tensor '%s' for DeepSeek-V4 FP4 expert weight '%s'",
                scale_key,
                key,
            )
            deq = dequantize_deepseek_v4_fp4_expert(
                tensor,
                scale,
                target_dtype=target_dtype,
            )
            tensors[key] = finalize_for_save(deq, target_dtype)
        elif key.endswith(".weight") and tensor.dtype in _FLOAT8_DTYPES:
            scale_key = key + "_scale_inv"
            scale_tensor = None
            scale_inv = None
            if tensor_lookup is not None and tensor_lookup.has_tensor(
                scale_key, local_reader=reader, local_keys=reader_keys
            ):
                # GPTQModel-native FP8 checkpoints persist inverse scales under
                # the historical `weight_scale_inv` suffix.
                scale_inv = tensor_lookup.get_tensor(
                    scale_key, local_reader=reader, local_keys=reader_keys
                )
                LOG.debug("Using scale_inv tensor '%s' for FP8 weight '%s'", scale_key, key)
            else:
                # Native FP8 checkpoints use either weight_scale or .scale.
                for candidate in (key + "_scale", key[:-len(".weight")] + ".scale"):
                    if tensor_lookup is not None and tensor_lookup.has_tensor(
                        candidate, local_reader=reader, local_keys=reader_keys
                    ):
                        scale_key = candidate
                        scale_tensor = tensor_lookup.get_tensor(
                            candidate, local_reader=reader, local_keys=reader_keys
                        )
                        break
                    if candidate in reader_keys:
                        scale_key = candidate
                        scale_tensor = reader.get_tensor(candidate)
                        break
                if scale_tensor is None:
                    raise KeyError(f"Missing FP8 scale tensor for {key}")
                LOG.debug("Using scale tensor '%s' for FP8 weight '%s'", scale_key, key)

            if isinstance(scale_tensor, torch.Tensor):
                if scale_tensor.dtype in {torch.uint8, getattr(torch, "float8_e8m0fnu", None)}:
                    # An FP8 value tensor can also be stored with MX E8M0
                    # scales, including checkpoints branded "NVFP8".
                    if (
                        tensor.ndim != 2
                        or tensor.shape[1] % 32
                        or scale_tensor.ndim != 2
                        or scale_tensor.shape[0] < tensor.shape[0]
                        or scale_tensor.shape[1] < tensor.shape[1] // 32
                    ):
                        raise ValueError(f"Unsupported byte-scale layout for FP8 weight {key}")
                    scale_tensor = decode_e8m0_scale(
                        scale_tensor[:tensor.shape[0], :tensor.shape[1] // 32]
                    )
                scale_2_key = key + "_scale_2"
                if tensor_lookup is not None and tensor_lookup.has_tensor(
                    scale_2_key, local_reader=reader, local_keys=reader_keys
                ):
                    scale_tensor = scale_tensor.to(torch.float32) * tensor_lookup.get_tensor(
                        scale_2_key, local_reader=reader, local_keys=reader_keys
                    ).to(torch.float32)
                elif scale_2_key in reader_keys:
                    scale_tensor = scale_tensor.to(torch.float32) * reader.get_tensor(scale_2_key).to(torch.float32)

            rows, cols = tensor.shape
            effective_block = block_shape
            if effective_block is None:
                try:
                    # Infer the block layout from whichever FP8 scale variant
                    # the checkpoint actually stores.
                    block_source = scale_inv if scale_inv is not None else scale_tensor
                    effective_block = infer_block_shape((rows, cols), block_source)
                    LOG.debug("Inferred block size %s for weight '%s'", effective_block, key)
                except ValueError as exc:
                    LOG.debug(
                        "Falling back to full-tensor block size for weight '%s' (%s)",
                        key,
                        exc,
                    )
                    effective_block = (rows, cols)
            else:
                LOG.debug("Using configured block size %s for weight '%s'", effective_block, key)

            block_rows, block_cols = effective_block
            if block_rows <= 0 or block_cols <= 0:
                raise ValueError(f"Inferred invalid block size {effective_block} for {key}")
            partial_block_grid = _expected_block_grid_shape((rows, cols), effective_block)
            block_source = scale_inv if scale_inv is not None else scale_tensor
            block_source_shape = tuple(block_source.shape) if isinstance(block_source, torch.Tensor) else None
            allows_partial_edge_blocks = block_source_shape == partial_block_grid or _block_scale_grid_covers_weight(
                block_source_shape,
                (rows, cols),
                effective_block,
            )
            if (rows % block_rows != 0 or cols % block_cols != 0) and not allows_partial_edge_blocks:
                raise ValueError(
                    f"Tensor {key} shape {tensor.shape} incompatible with block size {effective_block}"
                )
            if allows_partial_edge_blocks and (rows % block_rows != 0 or cols % block_cols != 0):
                # Accept checkpoints that pad only the scale grid, not the weight.
                LOG.debug(
                    "Allowing partial edge blocks for weight '%s': shape=%s block=%s scale_grid=%s",
                    key,
                    tuple(tensor.shape),
                    effective_block,
                    block_source_shape,
                )

            if scale_semantics == "inverse" and scale_inv is not None:
                tiled_source = scale_inv
            elif scale_tensor is not None:
                tiled_source = scale_tensor
            else:
                tiled_source = scale_inv
            tileable = tensor.ndim == 2 and (
                tiled_source is None
                or _scale_grid_tileable(tiled_source, rows, cols, effective_block)
            )
            if tileable:
                tensors[key] = _dequantize_fp8_tiled(
                    tensor,
                    target_dtype,
                    scale_tensor=scale_tensor,
                    scale_inv=scale_inv,
                    block_shape=effective_block,
                    scale_semantics=scale_semantics,
                    name=key,
                    transpose_weight=transpose_weight,
                )
            else:
                scale_arg = scale_tensor
                scale_inv_arg = scale_inv
                scale_arg = _expand_padded_block_scale(
                    scale_arg,
                    weight_shape=(rows, cols),
                    block_shape=effective_block,
                )
                scale_inv_arg = _expand_padded_block_scale(
                    scale_inv_arg,
                    weight_shape=(rows, cols),
                    block_shape=effective_block,
                )
                if scale_semantics == "inverse" and scale_inv is not None:
                    scale_arg = torch.reciprocal(scale_inv.to(torch.float32))
                    scale_inv_arg = None
                    scale_arg = _expand_padded_block_scale(
                        scale_arg,
                        weight_shape=(rows, cols),
                        block_shape=effective_block,
                    )
                deq = dequantize_fp8(
                    tensor,
                    scale=scale_arg,
                    scale_inv=scale_inv_arg,
                    axis=None,
                    target_dtype=target_dtype,
                    scale_semantics=scale_semantics,
                )
                tensors[key] = _finalize_decoded_weight(
                    key, deq, target_dtype, transpose_weight
                )
        elif key.endswith("_scale_inv"):
            LOG.debug("Dropping auxiliary FP8 tensor '%s' after dequantization", key)
            continue
        elif key.endswith((".weight_scale", ".weight_scale_2")):
            weight_key = key.split(".weight_scale", 1)[0] + ".weight"
            if tensor_lookup is not None and tensor_lookup.has_tensor(
                weight_key, local_reader=reader, local_keys=reader_keys
            ):
                weight_tensor = tensor_lookup.get_tensor(
                    weight_key, local_reader=reader, local_keys=reader_keys
                )
                if weight_tensor.dtype in _FLOAT8_DTYPES:
                    continue
            elif weight_key in reader_keys and reader.get_tensor(weight_key).dtype in _FLOAT8_DTYPES:
                continue
            tensors[key] = finalize_for_save(tensor, target_dtype)
        elif key.endswith(".scale"):
            weight_key = key[:-len(".scale")] + ".weight"
            if tensor_lookup is not None and tensor_lookup.has_tensor(
                weight_key, local_reader=reader, local_keys=reader_keys
            ):
                weight_tensor = tensor_lookup.get_tensor(
                    weight_key, local_reader=reader, local_keys=reader_keys
                )
                if weight_tensor.dtype in _FLOAT8_DTYPES or (
                    weight_tensor.dtype == torch.int8
                    and _is_deepseek_v4_routed_expert_weight_key(
                        weight_key,
                        model_type=model_type,
                    )
                ):
                    # Mirror the `_scale_inv` handling so exported BF16 checkpoints
                    # keep only dense weights, not FP8/FP4 reconstruction metadata.
                    LOG.debug(
                        "Dropping auxiliary quantization tensor '%s' after dequantization",
                        key,
                    )
                    continue
            elif weight_key in reader_keys:
                weight_tensor = reader.get_tensor(weight_key)
                should_drop_scale = weight_tensor.dtype in _FLOAT8_DTYPES or (
                    weight_tensor.dtype == torch.int8
                    and _is_deepseek_v4_routed_expert_weight_key(
                        weight_key,
                        model_type=model_type,
                    )
                )
                if not should_drop_scale:
                    tensors[key] = finalize_for_save(tensor, target_dtype)
                    continue
                # Mirror the `_scale_inv` handling so exported BF16 checkpoints
                # keep only dense weights, not FP8/FP4 reconstruction metadata.
                LOG.debug(
                    "Dropping auxiliary quantization tensor '%s' after dequantization",
                    key,
                )
                continue
            tensors[key] = finalize_for_save(tensor, target_dtype)
        else:
            tensors[key] = finalize_for_save(tensor, target_dtype)
    return tensors


def convert_nvfp4_shard(
    reader,
    target_dtype: torch.dtype,
    *,
    tensor_lookup: Optional[_ShardTensorLookup] = None,
    ignored_layers: Iterable[str] = (),
    raw_e4m3_scales: bool = False,
    transpose_weight: Callable[[str], bool] | None = None,
) -> Dict[str, torch.Tensor]:
    tensors: Dict[str, torch.Tensor] = {}
    reader_keys = set(reader.keys())
    for key in reader.keys():
        tensor = reader.get_tensor(key)
        ignored_tensor = _handle_ignored_tensor(key, tensor, target_dtype, ignored_layers)
        if ignored_tensor is not None:
            tensors[key] = ignored_tensor
            continue
        if _tensor_key_matches_ignored_layer(key, ignored_layers):
            continue

        if key.endswith(".weight") and tensor.dtype in _NVFP4_STORAGE_DTYPES:
            scale_key = key + "_scale"
            # ModelOpt checkpoints may shard weight and scale tensors separately.
            if tensor_lookup is None:
                has_scale = scale_key in reader_keys
            else:
                has_scale = tensor_lookup.has_tensor(
                    scale_key,
                    local_reader=reader,
                    local_keys=reader_keys,
                )
            if not has_scale:
                raise KeyError(f"Missing scale tensor for {key}")
            if tensor_lookup is None:
                scale = reader.get_tensor(scale_key)
            else:
                scale = tensor_lookup.get_tensor(
                    scale_key,
                    local_reader=reader,
                    local_keys=reader_keys,
                )
            code_bytes = raw_e4m3_scales and scale.dtype == torch.uint8
            bounded_e4m3 = code_bytes or scale.dtype == getattr(torch, "float8_e4m3fn", None)
            if code_bytes:
                scale = decode_e4m3_codes(scale)
            elif bounded_e4m3:
                # FP32 represents every E4M3 value exactly and supports finite checks on CPU and CUDA.
                scale = scale.float()
            if not bool(torch.isfinite(scale).all()):
                raise ValueError(f"Non-finite NVFP4 block scale for {key}")

            scale_2_key = key + "_scale_2"
            # ModelOpt stores an optional global scale in weight_scale_2.
            scale_2 = None
            if tensor_lookup is not None and tensor_lookup.has_tensor(
                scale_2_key,
                local_reader=reader,
                local_keys=reader_keys,
            ):
                scale_2 = tensor_lookup.get_tensor(
                    scale_2_key,
                    local_reader=reader,
                    local_keys=reader_keys,
                )
            elif scale_2_key in reader_keys:
                scale_2 = reader.get_tensor(scale_2_key)
            if scale_2 is not None and not bool(torch.isfinite(scale_2).all()):
                raise ValueError(f"Non-finite NVFP4 global scale for {key}")

            decode_dtype = target_dtype
            if scale_2 is not None:
                if target_dtype != torch.float64:
                    block_scale = scale.float()
                    global_scale = scale_2.float()
                    combined = block_scale * global_scale
                    fp32 = torch.finfo(torch.float32)
                    if bounded_e4m3:
                        # The smallest nonzero E4M3 value is 2**-9. Check
                        # only the global multiplier for native E4M3 storage.
                        magnitude = global_scale.abs()
                        unsafe = (magnitude > fp32.max / E4M3_MAX) | (
                            (magnitude < fp32.tiny * 2**9) & (scale_2 != 0)
                        )
                    else:
                        unsafe = combined.isinf() | (
                            (combined.abs() < fp32.tiny) & (scale != 0) & (scale_2 != 0)
                        )
                    if bool(unsafe.any()):
                        decode_dtype = torch.float64
                # Keep the scale product and E2M1 multiplication wide when a
                # premature FP32 cast could erase a finite final weight.
                scale = scale.double() * scale_2.double() if decode_dtype == torch.float64 else combined
            if not bool(torch.isfinite(scale).all()):
                raise ValueError(f"Non-finite NVFP4 effective scale for {key}")

            LOG.debug("Using scale tensor '%s' for NVFP4 weight '%s'", scale_key, key)
            rows = tensor.shape[0]
            logical_cols = tensor.shape[-1] * 2
            tileable = (
                tensor.ndim == 2
                and scale.ndim == 2
                and scale.shape[0] == rows
                and scale.shape[1] * 16 == logical_cols
            )
            if tileable:
                tensors[key] = _tiled_decoded_weight(
                    key,
                    rows,
                    logical_cols,
                    target_dtype,
                    lambda start, stop: dequantize_f4_e2m1(
                        tensor[start:stop],
                        scale=scale[start:stop],
                        axis=None,
                        target_dtype=decode_dtype,
                    ),
                    device=tensor.device,
                    transpose=_published_transpose(key, transpose_weight),
                )
            else:
                deq = dequantize_f4_e2m1(
                    tensor,
                    scale=scale,
                    axis=None,
                    target_dtype=decode_dtype,
                )
                tensors[key] = _finalize_decoded_weight(
                    key, deq, target_dtype, transpose_weight
                )
        elif key.endswith((".weight_scale", ".weight_scale_2")):
            LOG.debug("Dropping auxiliary NVFP4 tensor '%s' after dequantization", key)
            continue
        else:
            tensors[key] = finalize_for_save(tensor, target_dtype)
    return tensors


def convert_mx_shard(
    reader,
    target_dtype: torch.dtype,
    *,
    tensor_lookup: Optional[_ShardTensorLookup] = None,
    ignored_layers: Iterable[str] = (),
    transpose_weight: Callable[[str], bool] | None = None,
) -> Dict[str, torch.Tensor]:
    """Decode OCP MXFP4/MXFP8 weight tensors with E8M0 block-32 scales.

    Dispatch is per weight tensor, so a checkpoint can contain both widths.
    This is a dense export path; native matrix execution is a separate kernel
    selection concern.
    """

    tensors: Dict[str, torch.Tensor] = {}
    reader_keys = set(reader.keys())

    def lookup(key: str) -> Optional[torch.Tensor]:
        if tensor_lookup is not None and tensor_lookup.has_tensor(
            key, local_reader=reader, local_keys=reader_keys
        ):
            return tensor_lookup.get_tensor(key, local_reader=reader, local_keys=reader_keys)
        return reader.get_tensor(key) if key in reader_keys else None

    for key in reader.keys():
        tensor = reader.get_tensor(key)
        ignored_tensor = _handle_ignored_tensor(key, tensor, target_dtype, ignored_layers)
        if ignored_tensor is not None:
            tensors[key] = ignored_tensor
            continue
        if _tensor_key_matches_ignored_layer(key, ignored_layers):
            continue

        if key.endswith(".weight") and tensor.dtype in (*_MXFP8_DTYPES, torch.uint8, torch.int8, *available_float4_packed_dtypes()):
            is_fp8 = tensor.dtype in _MXFP8_DTYPES
            scale = lookup(key + "_scale")
            scale_inv = lookup(key + "_scale_inv") if is_fp8 and scale is None else None
            if scale is None and scale_inv is None:
                scale = lookup(key[:-len(".weight")] + ".scale")
            if scale is None and scale_inv is None:
                raise KeyError(f"Missing weight scale for {key}")
            if tensor.ndim < 2:
                raise ValueError(f"Quantized weight must have at least two dimensions for {key}")
            logical_cols = tensor.shape[-1] if is_fp8 else tensor.shape[-1] * 2
            is_e8m0 = scale is not None and scale.dtype in {
                torch.uint8, getattr(torch, "float8_e8m0fnu", None)
            }
            if is_e8m0:
                if logical_cols % 32 or scale.ndim != tensor.ndim or any(
                    actual < needed for actual, needed in zip(scale.shape[:-1], tensor.shape[:-1])
                ):
                    raise ValueError(f"MX weight and E8M0 scale layout mismatch for {key}")
                expected_cols = logical_cols // 32
                if scale.shape[-1] < expected_cols:
                    raise ValueError(f"MX scale shape {tuple(scale.shape)} needs {expected_cols} columns for {key}")
                block_slices = tuple(slice(0, dim) for dim in tensor.shape[:-1]) + (slice(0, expected_cols),)
                scale = decode_e8m0_scale(scale[block_slices].reshape(-1, expected_cols))
            elif not is_fp8:
                # A mixed checkpoint may pair MXFP8 with NVFP4 layers.
                scale = scale.to(torch.float32)

            scale_2 = lookup(key + "_scale_2")
            if isinstance(scale_2, torch.Tensor) and isinstance(scale, torch.Tensor):
                if is_e8m0 and scale_2.ndim == tensor.ndim:
                    scale_2_slices = tuple(
                        slice(0, needed) if actual > needed else slice(None)
                        for actual, needed in zip(scale_2.shape[:-1], tensor.shape[:-1])
                    ) + (slice(0, expected_cols) if scale_2.shape[-1] > expected_cols else slice(None),)
                    scale_2 = scale_2[scale_2_slices]
                    if scale_2.ndim > 2:
                        scale_2 = scale_2.reshape(-1, scale_2.shape[-1])
                scale = scale.to(torch.float32) * scale_2.to(torch.float32)

            flat_weight = tensor.reshape(-1, tensor.shape[-1])
            if isinstance(scale, torch.Tensor) and scale.ndim == tensor.ndim and tensor.ndim > 2:
                scale = scale.reshape(-1, scale.shape[-1])
            if isinstance(scale_inv, torch.Tensor) and scale_inv.ndim == tensor.ndim and tensor.ndim > 2:
                scale_inv = scale_inv.reshape(-1, scale_inv.shape[-1])
            rows = flat_weight.shape[0]
            out_shape = (*tensor.shape[:-1], logical_cols)
            transpose = _published_transpose(key, transpose_weight)
            scale_tileable = scale is None or (
                isinstance(scale, torch.Tensor)
                and scale.ndim == 2
                and scale.shape[0] == rows
            )
            scale_inv_tileable = scale_inv is None or (
                isinstance(scale_inv, torch.Tensor)
                and scale_inv.ndim == 2
                and scale_inv.shape[0] == rows
            )
            tileable = (
                flat_weight.ndim == 2
                and scale_tileable
                and scale_inv_tileable
                and (is_fp8 or isinstance(scale, torch.Tensor))
                and (not transpose or tensor.ndim == 2)
            )
            if tileable:
                def decode_rows(start: int, stop: int) -> torch.Tensor:
                    if is_fp8:
                        return dequantize_fp8(
                            flat_weight[start:stop],
                            scale=scale[start:stop] if isinstance(scale, torch.Tensor) else scale,
                            scale_inv=(
                                scale_inv[start:stop]
                                if isinstance(scale_inv, torch.Tensor)
                                else scale_inv
                            ),
                            axis=None,
                            target_dtype=torch.float32,
                        )
                    packed = flat_weight[start:stop]
                    if tensor.dtype != torch.uint8:
                        packed = packed.view(torch.uint8)
                    return dequantize_f4_e2m1(
                        packed,
                        scale=scale[start:stop],
                        axis=None,
                        target_dtype=torch.float32,
                    )

                tensors[key] = _tiled_decoded_weight(
                    key,
                    rows,
                    logical_cols,
                    target_dtype,
                    decode_rows,
                    device=tensor.device,
                    transpose=transpose,
                    output_shape=None if transpose else out_shape,
                )
            else:
                if is_fp8:
                    dense = dequantize_fp8(
                        flat_weight, scale=scale, scale_inv=scale_inv,
                        axis=None, target_dtype=torch.float32,
                    )
                else:
                    packed = flat_weight.view(torch.uint8) if tensor.dtype != torch.uint8 else flat_weight
                    dense = dequantize_f4_e2m1(
                        packed, scale=scale, axis=None, target_dtype=torch.float32
                    )
                tensors[key] = _finalize_decoded_weight(
                    key, dense.reshape(*tensor.shape[:-1], logical_cols), target_dtype, transpose_weight
                )
        elif key.endswith((".weight_scale", ".weight_scale_inv", ".weight_scale_2", ".scale")):
            if key.endswith(".scale"):
                weight_key = key[:-len(".scale")] + ".weight"
            else:
                weight_key = key.split(".weight_scale", 1)[0] + ".weight"
            weight = lookup(weight_key)
            if isinstance(weight, torch.Tensor) and weight.dtype in (
                *_MXFP8_DTYPES, torch.uint8, torch.int8, *available_float4_packed_dtypes()
            ):
                continue
            tensors[key] = finalize_for_save(tensor, target_dtype)
        else:
            tensors[key] = finalize_for_save(tensor, target_dtype)
    return tensors


def convert_bitsandbytes_shard(
    reader,
    target_dtype: torch.dtype,
    *,
    quant_cfg: dict,
    ignored_layers: Iterable[str] = (),
    transpose_weight: Callable[[str], bool] | None = None,
) -> Dict[str, torch.Tensor]:
    tensors: Dict[str, torch.Tensor] = {}
    keys = list(reader.keys())
    key_set = set(keys)
    bnb_quant_type = str(
        quant_cfg.get("format")
        or quant_cfg.get("bnb_quant_type")
        or "fp4"
    ).strip().lower()
    if bnb_quant_type == "bitsandbytes":
        bnb_quant_type = "fp4"

    skipped_suffixes = (
        ".weight_absmax",
        ".weight_quant_map",
        ".weight_nested_absmax",
        ".weight_nested_quant_map",
        ".weight_quant_state",
        ".weight_scb",
    )

    for key in keys:
        tensor = reader.get_tensor(key)
        ignored_tensor = _handle_ignored_tensor(key, tensor, target_dtype, ignored_layers)
        if ignored_tensor is not None:
            tensors[key] = ignored_tensor
            continue
        if _tensor_key_matches_ignored_layer(key, ignored_layers):
            continue

        if key.endswith(".weight") and (key[:-len(".weight")] + ".weight_quant_state") in key_set:
            # The optional dependency is imported only by an actual packed
            # decode. Ignored-only fixtures (e.g. the ignored-layer regression)
            # must keep running in the base test environment (#5417).
            bnb = _get_bitsandbytes_dependencies()
            prefix = key[:-len(".weight")]
            payload = {
                "absmax": reader.get_tensor(prefix + ".weight_absmax"),
                "quant_map": reader.get_tensor(prefix + ".weight_quant_map"),
                f"quant_state.bitsandbytes__{bnb_quant_type}": reader.get_tensor(prefix + ".weight_quant_state"),
            }
            if prefix + ".weight_nested_absmax" in key_set:
                payload["nested_absmax"] = reader.get_tensor(prefix + ".weight_nested_absmax")
            if prefix + ".weight_nested_quant_map" in key_set:
                payload["nested_quant_map"] = reader.get_tensor(prefix + ".weight_nested_quant_map")

            quant_state = bnb.functional.QuantState.from_dict(payload, device=tensor.device)
            deq = bnb.functional.dequantize_4bit(tensor, quant_state=quant_state)
            tensors[key] = _finalize_decoded_weight(key, deq, target_dtype, transpose_weight)
            LOG.debug("Dequantized bitsandbytes 4-bit module '%s' to dtype %s", prefix, target_dtype)
            continue

        if key.endswith(".weight") and (key[:-len(".weight")] + ".weight_scb") in key_set:
            bnb = _get_bitsandbytes_dependencies()
            prefix = key[:-len(".weight")]
            deq = bnb.functional.int8_vectorwise_dequant(
                tensor,
                reader.get_tensor(prefix + ".weight_scb"),
            )
            tensors[key] = _finalize_decoded_weight(key, deq, target_dtype, transpose_weight)
            LOG.debug("Dequantized bitsandbytes 8-bit module '%s' to dtype %s", prefix, target_dtype)
            continue

        if key.endswith(skipped_suffixes):
            LOG.debug("Dropping auxiliary bitsandbytes tensor '%s' after dequantization", key)
            continue

        tensors[key] = finalize_for_save(tensor, target_dtype)

    return tensors


_AWQ_GEMV_FORMATS = frozenset({"gemv"})
_AWQ_GEMV_FAST_FORMATS = frozenset({"gemv_fast", "gemv-fast", "llm-awq", "llm_awq"})


def _awq_layout(config: Optional[dict]) -> str:
    """Return the packed AWQ layout declared by a saved quantization config.

    ``AWQConfig`` writes ``format`` and mirrors it into ``version`` for older
    readers; checkpoints without either field use the classic GEMM layout.
    """

    config = config or {}
    declared = str(config.get("format") or config.get("version") or "").strip().lower()
    if declared in _AWQ_GEMV_FORMATS:
        return "gemv"
    if declared in _AWQ_GEMV_FAST_FORMATS:
        return "gemv_fast"
    return "gemm"


def _awq_module_int(config: Optional[dict], prefix: str, key: str, default: int) -> int:
    """Resolve a per-module AWQ setting, honoring ``dynamic`` overrides."""

    dynamic = (config or {}).get("dynamic")
    value = dynamic_get(dynamic, prefix, key, default) if dynamic else default
    # An excluded module (`bits: false`) or a rule that only sets another key is
    # not a width; fall back to the checkpoint default instead of coercing to 0.
    if value is False or value is None:
        return int(default)
    return int(value)


def _gptq_module_int(config: Optional[dict], prefix: str, key: str, default: int) -> int:
    """Resolve a per-module GPTQ setting, honoring ``dynamic`` overrides."""

    dynamic = (config or {}).get("dynamic")
    value = dynamic_get(dynamic, prefix, key, default) if dynamic else default
    # An excluded module (`bits: false`) or a rule that only sets another key is
    # not a width; fall back to the checkpoint default instead of coercing to 0.
    if value is False or value is None:
        return int(default)
    return int(value)


def _awq_group_index(in_features: int, group_size: int, *, device=None) -> torch.Tensor:
    if group_size is None or int(group_size) <= 0:
        group_size = in_features
    return torch.arange(in_features, device=device, dtype=torch.long) // int(group_size)


def _awq_gemv_fast_k_order(*, device=None) -> torch.Tensor:
    """Return ``pack_intweight``'s 32-value input-axis order.

    ``pack_intweight`` first transposes a ``(4, 4, 2)`` view of every 32-value
    block, then applies the four-bit ``[0, 2, 4, 6, 1, 3, 5, 7]`` reorder.
    ``order[p]`` is the natural column that ends up at packed position ``p``
    inside one 32-value block.
    """

    index = torch.arange(32, device=device, dtype=torch.long)
    forward = index.reshape(4, 4, 2).permute(1, 0, 2).reshape(32)
    forward = forward.reshape(4, 4, 2).permute(0, 2, 1).reshape(32)
    return forward


_AWQ_AFFINE_TILE_BYTES = 8 * 1024 * 1024
_AWQ_GEMV_FAST_DECODE_TILE_BYTES = 8 * 1024 * 1024
_AWQ_GEMV_DECODE_TILE_BYTES = 8 * 1024 * 1024


def _decode_awq_gemm_weight(
    name: str,
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
    bits: int,
    target_dtype: torch.dtype,
    transpose_weight: Callable[[str], bool] | None,
) -> torch.Tensor:
    """Reconstruct a GEMM-layout AWQ weight in bounded output tiles."""

    device = qweight.device
    logical_out_features = scales.shape[-1]
    in_features = qweight.shape[0]
    num_groups = scales.shape[0]
    transpose_published = transpose_weight is not None and bool(transpose_weight(name))
    if in_features == 0 or logical_out_features == 0:
        shape = (
            (in_features, logical_out_features)
            if transpose_published
            else (logical_out_features, in_features)
        )
        return finalize_for_save(torch.empty(shape, dtype=target_dtype, device=device), target_dtype)
    if num_groups == 0:
        raise ValueError("AWQ GEMM checkpoint requires at least one scale group")

    group_size = in_features // num_groups
    shifts = _derive_awq_shifts(device, bits) if bits == 4 else None
    # Zero points stay group-sized: they are broadcast over the input rows.
    zeros = _unpack_columnwise(
        qzeros, bits, count=logical_out_features, dtype=torch.int32, shifts=shifts
    ).to(torch.float32)
    scales_f = scales.to(torch.float32)
    pack_factor = 32 // bits if bits in (2, 4, 8) else None

    if pack_factor is None:
        # Continuous bit streams do not align output columns to packed words.
        # Fall back to row tiles and publish the transposed orientation
        # directly into the output slice.
        row_groups = torch.arange(
            in_features, device=device, dtype=torch.long
        ) // group_size
        row_tile = _dense_export_row_tile(in_features, logical_out_features)
        if transpose_published:
            out = torch.empty(
                (in_features, logical_out_features), dtype=target_dtype, device=device
            )
        else:
            out = torch.empty(
                (logical_out_features, in_features), dtype=target_dtype, device=device
            )
        for start in range(0, in_features, row_tile):
            stop = min(start + row_tile, in_features)
            codes = _unpack_columnwise(
                qweight[start:stop],
                bits,
                count=logical_out_features,
                dtype=torch.int32,
                shifts=shifts,
            ).to(torch.float32)
            groups = row_groups[start:stop]
            zeros_rows = zeros[groups]
            scales_rows = scales_f[groups]
            codes.sub_(zeros_rows).mul_(scales_rows)
            if transpose_published:
                out[start:stop].copy_(codes)
            else:
                out[:, start:stop].copy_(codes.t())
            del codes, zeros_rows, scales_rows
        return finalize_for_save(out, target_dtype)

    # Common 2/4/8-bit layouts: tile output columns on packed-word
    # boundaries.  Each tile writes contiguous published rows, so the
    # arithmetic and transpose never require a full-plane intermediate.
    budget_cols = max(
        1, _DENSE_EXPORT_TILE_BYTES // max(1, in_features * 4)
    )
    tile_cols = max(pack_factor, (budget_cols // pack_factor) * pack_factor)
    if transpose_published:
        row_tile = _dense_export_row_tile(in_features, logical_out_features)
        out = torch.empty(
            (in_features, logical_out_features), dtype=target_dtype, device=device
        )
        row_groups = torch.arange(
            in_features, device=device, dtype=torch.long
        ) // group_size
        for start in range(0, in_features, row_tile):
            stop = min(start + row_tile, in_features)
            codes = _unpack_columnwise(
                qweight[start:stop],
                bits,
                count=logical_out_features,
                dtype=torch.int32,
                shifts=shifts,
            ).to(torch.float32)
            groups = row_groups[start:stop]
            zeros_rows = zeros[groups]
            scales_rows = scales_f[groups]
            codes.sub_(zeros_rows).mul_(scales_rows)
            out[start:stop].copy_(codes)
            del codes, zeros_rows, scales_rows
        return finalize_for_save(out, target_dtype)

    row_groups = torch.arange(
        in_features, device=device, dtype=torch.long
    ) // group_size
    out = torch.empty(
        (logical_out_features, in_features), dtype=target_dtype, device=device
    )
    for col_start in range(0, logical_out_features, tile_cols):
        col_stop = min(col_start + tile_cols, logical_out_features)
        word_start = col_start // pack_factor
        word_stop = (col_stop + pack_factor - 1) // pack_factor
        tile_cols_actual = col_stop - col_start
        codes = _unpack_columnwise(
            qweight[:, word_start:word_stop],
            bits,
            count=tile_cols_actual,
            dtype=torch.int32,
            shifts=shifts,
        ).to(torch.float32)
        zeros_rows = zeros[:, col_start:col_stop][row_groups]
        scales_rows = scales_f[:, col_start:col_stop][row_groups]
        codes.sub_(zeros_rows).mul_(scales_rows)
        out[col_start:col_stop].copy_(codes.t())
        del codes, zeros_rows, scales_rows
    return finalize_for_save(out, target_dtype)


def _decode_awq_gemv_weight(
    name: str,
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
    bits: int,
    group_size: int,
    target_dtype: torch.dtype,
    transpose_weight: Callable[[str], bool] | None,
) -> torch.Tensor:
    """Reconstruct a GEMV-layout AWQ weight (``[out, in/8]``, natural order)."""

    if bits != 4:
        raise NotImplementedError(
            f"AWQ GEMV checkpoints store 4-bit codes; got bits={bits}. "
            "Use a GEMM or LLM-AWQ export for other widths."
        )
    device = qweight.device
    out_features = qweight.shape[0]
    in_features = qweight.shape[1] * 8
    if in_features == 0 or out_features == 0:
        shape = (
            (in_features, out_features)
            if transpose_weight is not None and bool(transpose_weight(name))
            else (out_features, in_features)
        )
        return finalize_for_save(torch.empty(shape, dtype=target_dtype, device=device), target_dtype)

    groups = _awq_group_index(in_features, group_size, device=device)
    transpose_published = transpose_weight is not None and bool(transpose_weight(name))
    if transpose_published:
        out = torch.empty(
            (in_features, out_features), dtype=target_dtype, device=device
        )
    else:
        out = torch.empty(
            (out_features, in_features), dtype=target_dtype, device=device
        )
    # GEMV_FAST bounds its nibble/code planes to 8 MiB; the GEMV layout expands
    # four FP32 planes per tile, so keep the per-plane budget to 2 MiB.
    row_tile = max(
        1, _AWQ_GEMV_DECODE_TILE_BYTES // max(1, in_features * 4)
    )
    for start in range(0, out_features, row_tile):
        stop = min(start + row_tile, out_features)
        codes = _unpack_columnwise(
            qweight[start:stop], bits, count=in_features, dtype=torch.int32
        ).to(torch.float32)
        zeros = _unpack_columnwise(
            qzeros[start:stop], bits, dtype=torch.int32
        ).to(torch.float32)
        scale_table = scales[start:stop].to(torch.float32)
        zeros_rows = zeros[:, groups]
        scales_rows = scale_table[:, groups]
        codes.sub_(zeros_rows).mul_(scales_rows)
        if transpose_published:
            out[:, start:stop].copy_(codes.t())
        else:
            out[start:stop].copy_(codes)
        del codes, zeros, zeros_rows, scales_rows, scale_table
    return finalize_for_save(out, target_dtype)


def _dequantize_awq_gemv_fast(
    qweight,
    zeros,
    scales,
    bits: int,
    group_size: int,
    *,
    src: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reconstruct a GEMV_FAST / LLM_AWQ weight (``[out/4, in]`` INT16 codes).

    ``pack_intweight`` interleaves four output rows per INT16 word and stores
    FP16 scale plus the scaled zero-point offset as ``[padded_groups, out]``.
    """

    if bits != 4:
        raise NotImplementedError(
            f"AWQ GEMV_FAST checkpoints store 4-bit codes; got bits={bits}. "
            "Use a GEMM export for other widths."
        )
    in_features = qweight.shape[1]
    if in_features % 64:
        raise ValueError(
            f"AWQ GEMV_FAST requires in_features divisible by 64, got {in_features}"
        )
    row_blocks = qweight.shape[0]
    out_features = row_blocks * 4
    device = qweight.device
    blocks = in_features // 64
    # Each packed INT16 word holds four output rows; ``pack_intweight`` then
    # reshapes the (64 columns x 4 lanes) tile as if transposed, which mixes
    # the lane index with the low column bits.  ``src[p]`` is the packed
    # (word, lane) position that decodes to natural column ``p`` inside one
    # 64-value block: the inverse of ``_awq_gemv_fast_k_order``.
    if src is None:
        positions = torch.arange(64, device=device, dtype=torch.long)
        src = (
            (positions % 8) * 4
            + (positions % 32) // 8
            + 32 * (positions // 32)
        )
    # Decode output-row tiles into the FP32 weight.  Viewing the packed INT16
    # words as bytes exposes all four nibbles without a full INT32 copy or a
    # stack of four shifted INT32 planes; the nibble and code planes are bounded
    # by ``_AWQ_GEMV_FAST_DECODE_TILE_BYTES`` and released per tile.  The old
    # path materialized full INT32 packed, nibble, and code planes (215 MiB of
    # transient scratch for an 11008 x 4096 layer) beside the weight.
    weight = torch.empty(
        (out_features, in_features), dtype=torch.float32, device=device
    )
    row_tile = max(
        1, _AWQ_GEMV_FAST_DECODE_TILE_BYTES // max(1, in_features * 4)
    )
    weight_blocks = weight.view(row_blocks, 4, in_features)
    for start in range(0, row_blocks, row_tile):
        stop = min(start + row_tile, row_blocks)
        tile = qweight[start:stop]
        if tile.dtype != torch.int16:
            tile = tile.to(torch.int16)
        words = tile.reshape(stop - start, blocks, 64)
        # A strided packed buffer (for example, one loaded with
        # ``assign=True``) can leave a non-unit last stride after reshape,
        # which the byte view below rejects.  Copy only the bounded tile.
        if words.stride(-1) != 1:
            words = words.contiguous()
        packed_bytes = words.view(torch.uint8)
        nibbles = torch.empty(
            (stop - start, blocks, 128, 2),
            dtype=torch.uint8,
            device=device,
        )
        nibbles[..., 0] = packed_bytes & 0x0F
        nibbles[..., 1] = packed_bytes >> 4
        del packed_bytes, words, tile
        nibbles = nibbles.reshape(stop - start, blocks, 64, 4)
        for row_lane in range(4):
            codes = (
                nibbles[:, :, row_lane * 16 : (row_lane + 1) * 16, :]
                .reshape(stop - start, blocks, 64)
                .index_select(-1, src)
                .reshape(stop - start, in_features)
            )
            weight_blocks[start:stop, row_lane].copy_(codes)
        del codes, nibbles

    if group_size is None or int(group_size) <= 0:
        group_size = in_features
    group_size = int(group_size)
    if in_features % group_size == 0:
        num_groups = in_features // group_size
        scale = scales[:num_groups].to(torch.float32).t().unsqueeze(-1)
        offset = zeros[:num_groups].to(torch.float32).t().unsqueeze(-1)
        weight.view(out_features, num_groups, group_size).mul_(scale).add_(offset)
        return weight
    # Apply the ``[groups, out]`` scale/offset in the codes' own ``[out, in]``
    # layout.  The uneven-group gather is chunked so its two FP32 planes stay
    # bounded as well; values are bitwise identical to the old ``codes * s + o``.
    groups = _awq_group_index(in_features, group_size, device=device)
    scale_table = scales.to(torch.float32).t()
    offset_table = zeros.to(torch.float32).t()
    tile_rows = max(1, _AWQ_AFFINE_TILE_BYTES // max(1, in_features * 4))
    for start in range(0, out_features, tile_rows):
        stop = min(start + tile_rows, out_features)
        weight[start:stop].mul_(scale_table[start:stop, groups]).add_(
            offset_table[start:stop, groups]
        )
    return weight


def _complete_module_buffers(
    prefix: str,
    buffers: Dict[str, torch.Tensor],
    required: Iterable[str],
    tensor_lookup: Optional["_ShardTensorLookup"],
) -> Dict[str, torch.Tensor]:
    """Fill a module's packed buffers from the checkpoint index.

    GPT-QModel's writer can split one module's ``qweight``/``qzeros``/``scales``/
    ``g_idx`` across indexed files. The converter sees one file at a time, so a
    buffer that is missing locally is read from the shard the index names
    instead of being reported as an incomplete module (#5398).
    """

    if tensor_lookup is None:
        return dict(buffers)
    complete = dict(buffers)
    for name in required:
        if name in complete:
            continue
        key = f"{prefix}.{name}"
        if tensor_lookup.has_tensor(key):
            complete[name] = tensor_lookup.get_tensor(key)
    return complete


def convert_awq_file(
    path: Path,
    target_dtype: torch.dtype,
    device: str,
    *,
    config: Optional[dict] = None,
    ignored_layers: Iterable[str] = (),
    tensor_lookup: Optional["_ShardTensorLookup"] = None,
    transpose_weight: Callable[[str], bool] | None = None,
) -> Dict[str, torch.Tensor]:
    tensors: Dict[str, torch.Tensor] = {}
    module_buffers: Dict[str, Dict[str, torch.Tensor]] = defaultdict(dict)
    layout = _awq_layout(config)
    with safe_open(path, framework="pt", device=device) as reader:
        for key in reader.keys():
            tensor = reader.get_tensor(key)
            ignored_tensor = _handle_ignored_tensor(key, tensor, target_dtype, ignored_layers)
            if ignored_tensor is not None:
                tensors[key] = ignored_tensor
                continue
            if _tensor_key_matches_ignored_layer(key, ignored_layers):
                continue

            if key.endswith(".qweight"):
                prefix = key[:-len(".qweight")]
                module_buffers[prefix]["qweight"] = tensor
                LOG.debug("Collected AWQ qweight tensor '%s'", key)
            elif key.endswith(".qzeros"):
                prefix = key[:-len(".qzeros")]
                module_buffers[prefix]["qzeros"] = tensor
                LOG.debug("Collected AWQ qzeros tensor '%s'", key)
            elif key.endswith(".scaled_zeros"):
                # LLM-AWQ stores the FP16 scaled offset under this name.
                prefix = key[:-len(".scaled_zeros")]
                module_buffers[prefix]["scaled_zeros"] = tensor
                LOG.debug("Collected AWQ scaled-zero tensor '%s'", key)
            elif key.endswith(".scales"):
                prefix = key[:-len(".scales")]
                module_buffers[prefix]["scales"] = tensor
                LOG.debug("Collected AWQ scale tensor '%s'", key)
            else:
                tensors[key] = finalize_for_save(tensor, target_dtype)

    default_bits = int((config or {}).get("bits", 4))
    default_group_size = int((config or {}).get("group_size", -1))
    for prefix, buf in module_buffers.items():
        # The shard that carries the packed payload emits the one dense weight;
        # a shard holding only a companion buffer must not duplicate it.
        owns_module = "qweight" in buf
        buf = _complete_module_buffers(
            prefix, buf, ("qweight", "qzeros", "scaled_zeros", "scales"), tensor_lookup
        )
        zeros_key = "qzeros"
        if layout == "gemv_fast" and "scaled_zeros" in buf:
            zeros_key = "scaled_zeros"
        missing = {k for k in ("qweight", "scales", zeros_key) if k not in buf}
        if missing:
            raise KeyError(f"Incomplete AWQ buffers for module {prefix}: missing {missing}")
        if not owns_module:
            LOG.debug("AWQ module '%s' is emitted by the shard that owns its qweight", prefix)
            continue

        qweight = buf["qweight"]
        scales = buf["scales"]
        bits = _awq_module_int(config, prefix, "bits", default_bits)
        group_size = _awq_module_int(config, prefix, "group_size", default_group_size)
        name = f"{prefix}.weight"

        if layout == "gemv":
            weight = _decode_awq_gemv_weight(
                name,
                qweight,
                buf["qzeros"],
                scales,
                bits,
                group_size,
                target_dtype,
                transpose_weight,
            )
        elif layout == "gemv_fast":
            weight = _finalize_decoded_weight(
                name,
                _dequantize_awq_gemv_fast(
                    qweight, buf[zeros_key], scales, bits, group_size
                ),
                target_dtype,
                transpose_weight,
            )
        else:
            weight = _decode_awq_gemm_weight(
                name,
                qweight,
                buf["qzeros"],
                scales,
                bits,
                target_dtype,
                transpose_weight,
            )

        tensors[name] = weight
        LOG.debug(
            "Dequantized AWQ module '%s' (%s layout, bits=%s) to dtype %s",
            prefix,
            layout,
            bits,
            target_dtype,
        )
        if prefix + ".bias" in tensors:
            tensors[prefix + ".bias"] = finalize_for_save(tensors[prefix + ".bias"], target_dtype)

    return tensors


def read_vptq_weight_shapes(model_path: Path) -> dict[str, tuple[int, int, bool]]:
    """Read the logical shape and dense checkpoint orientation for each layer.

    VPTQ packs indices up to ``ceil(out_features / vector_len)`` and pads the
    final vector, so the exact output width is not recoverable from the
    checkpoint tensors. New saves carry this sidecar; a checkpoint written
    before it existed cannot be exported safely.
    """

    path = Path(model_path) / VPTQ_WEIGHT_SHAPES_FILE
    if not path.exists():
        raise ValueError(
            f"VPTQ dense export requires `{VPTQ_WEIGHT_SHAPES_FILE}` next to the "
            "checkpoint (the packed indices only describe a padded output width). "
            "Re-save the model with this version to record the module shapes."
        )
    entries = load_json(path)
    if not isinstance(entries, dict):
        raise ValueError(f"Invalid VPTQ module shapes in `{VPTQ_WEIGHT_SHAPES_FILE}`.")
    shapes = {}
    for name, entry in entries.items():
        if isinstance(entry, dict):
            shape, transpose = entry.get("shape"), entry.get("transpose", False)
        else:
            shape, transpose = entry, False
        if (
            not isinstance(shape, list)
            or len(shape) != 2
            or any(type(dimension) is not int or dimension <= 0 for dimension in shape)
            or not isinstance(transpose, bool)
        ):
            raise ValueError(f"Invalid VPTQ shape for `{name}` in `{VPTQ_WEIGHT_SHAPES_FILE}`.")
        shapes[name] = (shape[0], shape[1], transpose)
    return shapes


def convert_vptq_file(
    path: Path,
    target_dtype: torch.dtype,
    config: dict,
    device: str,
    *,
    shapes: dict[str, tuple[int, int, bool]],
    ignored_layers: Iterable[str] = (),
    tensor_lookup: Optional["_ShardTensorLookup"] = None,
) -> Dict[str, torch.Tensor]:
    """Decode the layers whose packed indices are stored in this shard."""

    from ..nn_modules.qlinear.vptq_torch import VPTQLinear

    fields = VPTQLinear.CHECKPOINT_REQUIRED_BUFFERS
    tensors: Dict[str, torch.Tensor] = {}
    module_buffers: Dict[str, Dict[str, torch.Tensor]] = defaultdict(dict)
    with safe_open(path, framework="pt", device=device) as reader:
        keys = tuple(reader.keys())
        local_keys = set(keys)
        for key in keys:
            tensor = reader.get_tensor(key)
            ignored_tensor = _handle_ignored_tensor(key, tensor, target_dtype, ignored_layers)
            if ignored_tensor is not None:
                tensors[key] = ignored_tensor
                continue
            if _tensor_key_matches_ignored_layer(key, ignored_layers):
                continue

            for field in fields:
                suffix = "." + field
                if not key.endswith(suffix):
                    continue
                prefix = key[:-len(suffix)]
                if prefix in shapes:
                    module_buffers[prefix][field] = tensor
                    break
                if field == "indices":
                    codebook = f"{prefix}.centroids.weight"
                    if codebook in local_keys or (
                        tensor_lookup is not None and tensor_lookup.has_tensor(codebook)
                    ):
                        raise KeyError(
                            f"VPTQ dense export: `{VPTQ_WEIGHT_SHAPES_FILE}` "
                            f"has no entry for `{prefix}`."
                        )
            else:
                # Bias and any state owned by dense modules stay in the source shard.
                tensors[key] = finalize_for_save(tensor, target_dtype)

    for prefix, buf in module_buffers.items():
        if "indices" not in buf:
            if tensor_lookup is None or not tensor_lookup.has_tensor(f"{prefix}.indices"):
                raise KeyError(f"Incomplete VPTQ buffers for module {prefix}: missing indices")
            continue
        buf = _complete_module_buffers(prefix, buf, fields, tensor_lookup)
        if "centroids.weight" not in buf:
            raise KeyError(f"Incomplete VPTQ buffers for module {prefix}: missing centroids.weight")
        out_features, in_features, transpose = shapes[prefix]

        with torch.device(buf["indices"].device):
            module = VPTQLinear(
                bits=int(config.get("bits", 4)),
                in_features=in_features,
                out_features=out_features,
                bias=False,
                register_buffers=True,
                name=prefix,
                vector_lens=config.get("vector_lens", [8, 8]),
                num_centroids=config.get("num_centroids", [4096, 4096]),
                num_res_centroids=config.get("num_res_centroids", [-1, -1]),
                npercent=float(config.get("npercent", 0.0) or 0.0),
                group_size=int(config.get("group_size", -1)),
                group_num=int(config.get("group_num", -1)),
                enable_norm=bool(config.get("enable_norm", False)),
                norm_dim=int(config.get("norm_dim", 0)),
                enable_perm=bool(config.get("enable_perm", False)),
                dtype=buf["centroids.weight"].dtype,
            )
        # State-dict loading checks exact shapes. copy_ accepts broadcastable
        # tensors, which can hide a truncated index or codebook buffer.
        module.load_state_dict(buf)
        module._validate_loaded_state()
        vector_len = max(1, int(module.vector_len))
        budget_rows = max(
            1, _DENSE_EXPORT_TILE_BYTES // max(1, in_features * 4)
        )
        chunk_vectors = max(1, budget_rows // vector_len)
        row_tile = min(out_features, max(vector_len, chunk_vectors * vector_len))

        def decode_rows(start: int, stop: int) -> torch.Tensor:
            index_start = start // vector_len
            index_end = (stop + vector_len - 1) // vector_len
            return module.dequantize(
                dtype=torch.float32,
                index_start=index_start,
                index_end=index_end,
            )

        tensors[f"{prefix}.weight"] = _tiled_decoded_weight(
            f"{prefix}.weight",
            out_features,
            in_features,
            target_dtype,
            decode_rows,
            device=module.centroids.weight.device,
            transpose=transpose,
            row_tile=row_tile,
        )

    return tensors


def convert_qqq_file(
    path: Path,
    target_dtype: torch.dtype,
    config: dict,
    device: str,
    *,
    ignored_layers: Iterable[str] = (),
    tensor_lookup: Optional["_ShardTensorLookup"] = None,
    transpose_weight: Callable[[str], bool] | None = None,
) -> Dict[str, torch.Tensor]:
    """Decode a QQQ shard to dense ``[out, in]`` weights.

    QQQ's checkpoint is the kernel's own layout: ``B`` holds permuted 4-bit
    nibbles, ``s_group`` the FP16 group scales and ``s_channel`` the FP32
    channel scales. The packed kernel owns the only complete decoder, so build
    one from the stored tensors and reuse ``_dequantize_weight_for_torch``
    rather than duplicating the permutation here.
    """

    from ..nn_modules.qlinear.qqq import QQQTorchLinear

    tensors: Dict[str, torch.Tensor] = {}
    module_buffers: Dict[str, Dict[str, torch.Tensor]] = defaultdict(dict)
    with safe_open(path, framework="pt", device=device) as reader:
        for key in reader.keys():
            tensor = reader.get_tensor(key)
            ignored_tensor = _handle_ignored_tensor(key, tensor, target_dtype, ignored_layers)
            if ignored_tensor is not None:
                tensors[key] = ignored_tensor
                continue
            if _tensor_key_matches_ignored_layer(key, ignored_layers):
                continue
            if key.endswith(".B"):
                module_buffers[key[:-len(".B")]]["B"] = tensor
            elif key.endswith(".s_group"):
                module_buffers[key[:-len(".s_group")]]["s_group"] = tensor
            elif key.endswith(".s_channel"):
                module_buffers[key[:-len(".s_channel")]]["s_channel"] = tensor
            elif key.endswith(".bias"):
                # A bias is already dense state; keep it unless the owning
                # quantized module needs it for the decoder handoff below.
                tensors[key] = finalize_for_save(tensor, target_dtype)
            else:
                tensors[key] = finalize_for_save(tensor, target_dtype)

    default_bits = int((config or {}).get("bits", 4))
    default_group_size = int((config or {}).get("group_size", -1))
    for prefix, buf in module_buffers.items():
        owns_module = "B" in buf
        buf = _complete_module_buffers(prefix, buf, ("B", "s_group", "s_channel", "bias"), tensor_lookup)
        if not owns_module:
            continue
        if "B" not in buf or "s_channel" not in buf:
            missing = {name for name in ("B", "s_channel") if name not in buf}
            raise KeyError(f"Incomplete QQQ buffers for module {prefix}: missing {missing}")

        packed = buf["B"]
        in_features = int(packed.shape[0]) * 16
        out_features = int(packed.shape[1]) // 2
        bits = _awq_module_int(config, prefix, "bits", default_bits)
        group_size = _awq_module_int(config, prefix, "group_size", default_group_size)
        effective_group_size = in_features if group_size == -1 else group_size
        groups = in_features // effective_group_size
        s_group = buf.get("s_group")
        if effective_group_size != in_features:
            if s_group is None or int(s_group.numel()) == 0:
                raise KeyError(f"Incomplete QQQ group scales for module {prefix}: missing s_group")
            if int(s_group.shape[0]) != groups:
                raise ValueError(
                    f"QQQ module {prefix} has {int(s_group.shape[0])} groups but "
                    f"in_features={in_features} and group_size={group_size} need {groups}."
                )

        module = QQQTorchLinear(
            bits=bits,
            group_size=group_size,
            desc_act=False,
            sym=True,
            in_features=in_features,
            out_features=out_features,
            bias="bias" in buf,
            register_buffers=True,
        )
        module.B.copy_(packed)
        module.s_channel.copy_(buf["s_channel"])
        if effective_group_size != in_features:
            module.s_group.copy_(s_group)
        name = f"{prefix}.weight"
        tensors[name] = _decode_qqq_weight(
            name, module, target_dtype, transpose_weight
        )
        if "bias" in buf:
            tensors[prefix + ".bias"] = finalize_for_save(buf["bias"].to(target_dtype), target_dtype)

    return tensors


# The dense decoder reconstructs the effective weight from a basis.  Feeding a
# full FP32 identity to a projection with a wide input allocates
# ``in_features ** 2 * 4`` bytes (3 GiB for a 28672-wide down projection), so
# the basis is streamed in row chunks.  This bounds both the identity and the
# decoded tile without changing the per-row result.
_PARO_DENSE_IDENTITY_BYTES = 4 * 1024 * 1024


def _paro_dense_identity_rows(in_features: int) -> int:
    """Rows of the FP32 basis to materialize per chunk for a Paro export."""

    row_bytes = max(1, int(in_features) * 4)
    return max(1, min(int(in_features), _PARO_DENSE_IDENTITY_BYTES // row_bytes))


@torch.no_grad()
def convert_macaq_file(
    path: Path,
    target_dtype: torch.dtype,
    config: MacaqConfig,
    device: str,
    *,
    ignored_layers: Iterable[str] = (),
    tensor_lookup: Optional["_ShardTensorLookup"] = None,
    transpose_weight: Callable[[str], bool] | None = None,
) -> Dict[str, torch.Tensor]:
    """Restore each packed projection to its original activation frame."""

    from ..nn_modules.qlinear._checkpoint_layout import macaq_tensor_rules
    from ..quantization.macaq import dequantize_mxfp4, restore_weight_frame

    fields = ("W_packed", "W_scales", "BH", "pre_scale")
    tensors: Dict[str, torch.Tensor] = {}
    modules: Dict[str, Dict[str, torch.Tensor]] = defaultdict(dict)
    with safe_open(path, framework="pt", device=device) as reader:
        for key in reader.keys():
            tensor = reader.get_tensor(key)
            ignored_tensor = _handle_ignored_tensor(key, tensor, target_dtype, ignored_layers)
            if ignored_tensor is not None:
                tensors[key] = ignored_tensor
                continue
            if _tensor_key_matches_ignored_layer(key, ignored_layers):
                continue
            prefix, _, field = key.rpartition(".")
            if prefix and field in fields:
                modules[prefix][field] = tensor
            else:
                tensors[key] = finalize_for_save(tensor, target_dtype)

    for prefix, buffers in modules.items():
        # The shard with W_packed owns the exported weight. The bias is a
        # dense tensor and stays in its own physical shard.
        if "W_packed" not in buffers:
            continue
        packed = buffers["W_packed"]
        if packed.ndim != 2 or not packed.numel():
            raise ValueError(f"MACaQ module {prefix}: invalid W_packed shape {tuple(packed.shape)}.")
        out_features, packed_columns = packed.shape
        in_features = packed_columns * 2
        resolved = config.resolve_module_config(prefix)
        rotation = resolved.get("rotation", config.rotation)
        pre_mode = resolved.get("pre_mode", config.pre_mode)
        had_block = resolved.get("had_block", config.had_block)
        if in_features % config.block_size or (rotation == "hadamard" and in_features % had_block):
            raise ValueError(f"MACaQ module {prefix}: invalid input width {in_features}.")
        buffers = _complete_module_buffers(prefix, buffers, fields, tensor_lookup)
        compute_dtype = next(
            (buffers[name].dtype for name in ("BH", "pre_scale") if name in buffers),
            torch.bfloat16,
        )
        if compute_dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError(f"MACaQ module {prefix}: invalid transform dtype {compute_dtype}.")
        rules = macaq_tensor_rules({
            "in_features": in_features,
            "out_features": out_features,
            "compute_dtype": compute_dtype,
            "options": {
                "block_size": config.block_size,
                "had_block": had_block,
                "rotation": rotation,
                "pre_mode": pre_mode,
            },
        })
        missing = rules.keys() - buffers.keys()
        if missing:
            raise KeyError(f"Incomplete MACaQ buffers for module {prefix}: missing {sorted(missing)}")
        unexpected = buffers.keys() - rules.keys()
        if unexpected:
            raise ValueError(f"Unexpected MACaQ buffers for module {prefix}: {sorted(unexpected)}")
        for name, rule in rules.items():
            tensor = buffers[name]
            if not rule.accepts(tuple(tensor.shape), tensor.dtype):
                raise ValueError(
                    f"MACaQ module {prefix}: invalid {name} tensor {tuple(tensor.shape)} {tensor.dtype}."
                )
        scales = buffers["W_scales"]
        if bool((scales == 255).any()):
            raise ValueError(f"MACaQ module {prefix}: reserved E8M0 NaN code in W_scales.")
        bh = buffers.get("BH")
        pre_scale = buffers.get("pre_scale")
        for name, buffer in (("BH", bh), ("pre_scale", pre_scale)):
            if buffer is not None and not bool(torch.isfinite(buffer).all()):
                raise ValueError(f"MACaQ module {prefix}: non-finite {name}.")

        # Tile the wide decode and fold before rounding. Even a finite
        # exported coefficient can overflow FP32 in the rotated frame.
        # The dense destination lives on the CPU for the safetensors writer.
        tile_rows = max(1, (1024 * 1024) // in_features)
        weight = torch.empty(out_features, in_features, dtype=target_dtype, device="cpu")
        for row in range(0, out_features, tile_rows):
            row_slice = slice(row, row + tile_rows)
            decoded = dequantize_mxfp4(
                packed[row_slice], scales[row_slice], in_features, dtype=torch.float64,
            )
            restored = restore_weight_frame(decoded, bh, pre_scale, dtype=torch.float64)
            weight[row_slice].copy_(restored)
        name = f"{prefix}.weight"
        tensors[name] = _finalize_decoded_weight(name, weight, target_dtype, transpose_weight)

    return tensors


def convert_paro_file(
    path: Path,
    target_dtype: torch.dtype,
    config: dict,
    device: str,
    *,
    ignored_layers: Iterable[str] = (),
    tensor_lookup: Optional["_ShardTensorLookup"] = None,
    transpose_weight: Callable[[str], bool] | None = None,
) -> Dict[str, torch.Tensor]:
    """Decode a Paro shard to dense ``[out, in]`` weights.

    Paro stores an AWQ grid plus the Givens rotation (``pairs``/``theta``) and
    per-channel scales. Reconstruct the effective dense weight by feeding a
    row-chunked identity basis through a ``ParoLinear`` built from those exact
    buffers: the layer applies the same input rotation the runtime uses.  The
    layer is built without its bias, so a large bias can never round away a
    small weight coefficient; the checkpoint bias is copied through unchanged.
    """

    from ..nn_modules.qlinear.paro import ParoLinear

    # ``bias`` is dense state, not a packed Paro buffer.  Treating it as an
    # ordinary tensor makes the shard that physically holds it the single
    # emitter, so an indexed checkpoint cannot duplicate the bias (and count
    # its bytes twice) when the qweight lives in another shard.
    fields = ("qweight", "qzeros", "scales", "pairs", "theta", "channel_scales")
    tensors: Dict[str, torch.Tensor] = {}
    module_buffers: Dict[str, Dict[str, torch.Tensor]] = defaultdict(dict)
    with safe_open(path, framework="pt", device=device) as reader:
        for key in reader.keys():
            tensor = reader.get_tensor(key)
            ignored_tensor = _handle_ignored_tensor(key, tensor, target_dtype, ignored_layers)
            if ignored_tensor is not None:
                tensors[key] = ignored_tensor
                continue
            if _tensor_key_matches_ignored_layer(key, ignored_layers):
                continue
            if key.endswith(".qzeros_format"):
                # A Paro checkpoint-only marker; a dense projection has no such
                # buffer and copying it would leave an unexpected state key.
                continue
            matched = False
            for field in fields:
                suffix = "." + field
                if key.endswith(suffix):
                    prefix = key[:-len(suffix)]
                    module_buffers[prefix][field] = tensor
                    matched = True
                    break
            if not matched:
                tensors[key] = finalize_for_save(tensor, target_dtype)

    defaults = config or {}
    default_bits = int(defaults.get("bits", 4))
    default_group_size = int(defaults.get("group_size", -1))
    default_krot = int(defaults.get("krot", 8))
    sym = bool(defaults.get("sym", True))

    for prefix, buf in module_buffers.items():
        owns_module = "qweight" in buf
        buf = _complete_module_buffers(prefix, buf, fields, tensor_lookup)
        if not owns_module:
            continue
        required = {"qweight", "qzeros", "scales", "pairs", "theta", "channel_scales"}
        missing = required.difference(buf)
        if missing:
            raise KeyError(f"Incomplete Paro buffers for module {prefix}: missing {missing}")

        # ``group_size`` and ``krot`` (and the width) are per-module settings
        # in the quantization config; resolving them before the module is
        # allocated keeps a checkpoint with dynamic overrides decodable.
        bits = _awq_module_int(config, prefix, "bits", default_bits)
        group_size = _awq_module_int(config, prefix, "group_size", default_group_size)
        krot = _awq_module_int(config, prefix, "krot", default_krot)
        qweight = buf["qweight"]
        in_features = int(qweight.shape[0])
        out_features = int(buf["scales"].shape[1])
        module = ParoLinear(
            bits=bits,
            group_size=group_size,
            sym=sym,
            desc_act=False,
            in_features=in_features,
            out_features=out_features,
            bias=False,
            register_buffers=True,
            krot=krot,
        )
        module.qweight.copy_(qweight)
        module.qzeros.copy_(buf["qzeros"])
        module.scales.copy_(buf["scales"])
        module.pairs.copy_(buf["pairs"])
        module.theta.copy_(buf["theta"])
        module.channel_scales.copy_(buf["channel_scales"])

        module.eval()
        name = f"{prefix}.weight"
        device = module.qweight.device
        chunk_rows = min(
            _paro_dense_identity_rows(in_features),
            _dense_export_row_tile(in_features, out_features),
        )
        chunk_rows = max(1, chunk_rows)

        def decode_rows(start: int, stop: int) -> torch.Tensor:
            rows = stop - start
            # ``torch.eye(rows, in_features)`` always puts the ones in the
            # first columns; later chunks must select their own input
            # columns or every chunk would decode the same basis rows.
            basis = torch.zeros(
                rows, in_features, dtype=torch.float32, device=device
            )
            basis[
                torch.arange(rows, device=device),
                torch.arange(start, start + rows, device=device),
            ] = 1.0
            return module(basis)

        transpose = not _published_transpose(name, transpose_weight)
        with torch.inference_mode():
            tensors[name] = _tiled_decoded_weight(
                name,
                in_features,
                out_features,
                target_dtype,
                decode_rows,
                device=device,
                transpose=transpose,
                row_tile=chunk_rows,
            )

    return tensors


def convert_nf12_file(
    path: Path,
    target_dtype: torch.dtype,
    config: dict,
    device: str,
    *,
    ignored_layers: Iterable[str] = (),
    tensor_lookup: Optional["_ShardTensorLookup"] = None,
    transpose_weight: Callable[[str], bool] | None = None,
) -> Dict[str, torch.Tensor]:
    """Decode an NF12 shard with the codec's exact dense decoder."""

    from ..nn_modules.qlinear.nf12 import NF12Linear

    fields = ("nf12_packed", "nf12_escapes", "nf12_exp_base", "bias")
    tensors: Dict[str, torch.Tensor] = {}
    module_buffers: Dict[str, Dict[str, torch.Tensor]] = defaultdict(dict)
    with safe_open(path, framework="pt", device=device) as reader:
        for key in reader.keys():
            tensor = reader.get_tensor(key)
            ignored_tensor = _handle_ignored_tensor(key, tensor, target_dtype, ignored_layers)
            if ignored_tensor is not None:
                tensors[key] = ignored_tensor
                continue
            if _tensor_key_matches_ignored_layer(key, ignored_layers):
                continue
            matched = False
            for field in fields:
                suffix = "." + field
                if key.endswith(suffix):
                    prefix = key[:-len(suffix)]
                    module_buffers[prefix][field] = tensor
                    if field == "bias":
                        tensors[key] = finalize_for_save(tensor, target_dtype)
                    matched = True
                    break
            if not matched:
                tensors[key] = finalize_for_save(tensor, target_dtype)

    for prefix, buf in module_buffers.items():
        owns_module = "nf12_packed" in buf
        buf = _complete_module_buffers(prefix, buf, fields, tensor_lookup)
        if not owns_module:
            continue
        required = {"nf12_packed", "nf12_escapes", "nf12_exp_base"}
        missing = required.difference(buf)
        if missing:
            raise KeyError(f"Incomplete NF12 buffers for module {prefix}: missing {missing}")
        packed = buf["nf12_packed"]
        out_features = int(packed.shape[0])
        in_features = int(packed.shape[1]) * 2 // 3
        module = NF12Linear(
            bits=12,
            in_features=in_features,
            out_features=out_features,
            bias="bias" in buf,
            register_buffers=True,
            exp_base=config.get("exp_base"),
            dtype=buf["bias"].dtype if "bias" in buf else torch.bfloat16,
        )
        module.nf12_packed.copy_(packed)
        # The escape table row count is data-dependent; the freshly allocated
        # buffer is empty, so replace it instead of copying into shape 0.
        module.nf12_escapes = buf["nf12_escapes"].contiguous().clone()
        module.nf12_exp_base.copy_(buf["nf12_exp_base"])
        if "bias" in buf:
            module.bias.copy_(buf["bias"].to(module.bias.dtype))
        name = f"{prefix}.weight"
        packed_device = module.nf12_packed.device
        escapes = module.nf12_escapes
        base = module._exp_base()
        row_tile = _dense_export_row_tile(out_features, in_features)
        row_tile = max(16, (row_tile // 16) * 16)
        row_tile = min(out_features, row_tile)

        def decode_rows(start: int, stop: int) -> torch.Tensor:
            return module._decode_weight_rows(
                module.nf12_packed, escapes, base, start, stop, torch.float32
            )

        tensors[name] = _tiled_decoded_weight(
            name,
            out_features,
            in_features,
            target_dtype,
            decode_rows,
            device=packed_device,
            transpose=_published_transpose(name, transpose_weight),
            row_tile=row_tile,
        )
        if "bias" in buf:
            tensors[prefix + ".bias"] = finalize_for_save(
                buf["bias"].to(target_dtype), target_dtype
            )

    return tensors



# Keep transient GPTQ decode storage proportional to one bounded tile rather
# than to a full module. Spans stay aligned to the 32-row/column block boundary
# shared by the 3-bit and planar packed layouts.
_GPTQ_DEQUANT_CHUNK_ELEMENTS = 512 * 1024
_GPTQ_DEQUANT_CHUNK_ALIGNMENT = 32


def _gptq_chunk_span(axis_length: int, other_length: int) -> int:
    axis_length = max(1, int(axis_length))
    other_length = max(1, int(other_length))
    target = max(
        _GPTQ_DEQUANT_CHUNK_ALIGNMENT,
        _GPTQ_DEQUANT_CHUNK_ELEMENTS // other_length,
    )
    aligned = max(
        _GPTQ_DEQUANT_CHUNK_ALIGNMENT,
        (target // _GPTQ_DEQUANT_CHUNK_ALIGNMENT) * _GPTQ_DEQUANT_CHUNK_ALIGNMENT,
    )
    return min(axis_length, aligned)


def _gptq_block_shape(
    packed: torch.Tensor, bits: int, logical_size: int, field: str, axis: int
) -> tuple[int, int]:
    # Legacy INT3 and planar formats both encode 32 values in bits words.
    if bits == 3 or bits in PLANAR_BITS:
        values, words = 32, bits
    else:
        pack_bits = packed.element_size() * 8
        if pack_bits % bits:
            raise ValueError(f"Unsupported packed width {pack_bits} for {bits}-bit GPTQ {field}")
        values, words = pack_bits // bits, 1

    size = packed.shape[axis]
    if size % words:
        dimension = "rows" if axis == 0 else "columns"
        raise ValueError(f"{bits}-bit GPTQ {field} expects {dimension} divisible by {words}")
    # Only the last block can contain padding. Check before slicing any tiles.
    expected = (logical_size + values - 1) // values * words
    if size != expected:
        raise ValueError(f"GPTQ {field} has {size} packed words along axis {axis}, expected {expected}")
    return values, words


def _gptq_block_slice(start: int, stop: int, block: tuple[int, int]) -> tuple[slice, slice]:
    values, words = block
    first, offset = divmod(start, values)
    last = (stop + values - 1) // values
    return slice(first * words, last * words), slice(offset, offset + stop - start)


def _decode_gptq_module(
    prefix: str,
    buf: Dict[str, torch.Tensor],
    *,
    bits: int,
    planar: bool,
    target_dtype: torch.dtype,
    decode_dtype: torch.dtype,
    codebook: str,
    sinq: bool,
    is_embedding: bool,
    transpose_weight: Callable[[str], bool] | None,
    fold_online_rotation: Callable[[str, torch.Tensor], torch.Tensor] | None,
    config: dict,
) -> torch.Tensor:
    qweight = buf["qweight"]
    qzeros = buf["qzeros"]
    scales = buf["scales"]
    g_idx = buf["g_idx"].to(torch.long)
    correct_zeros = not sinq and not planar and _uses_gptq_v1_qzeros(config)

    total_rows = g_idx.numel()
    num_groups, out_features = scales.shape
    row_block = _gptq_block_shape(qweight, bits, total_rows, "qweight", 0)
    col_block = _gptq_block_shape(qzeros, bits, out_features, "qzeros", 1)
    if qweight.shape[1] != out_features:
        raise ValueError(f"GPTQ qweight for '{prefix}' does not match the {out_features} output columns")
    name = f"{prefix}.weight"
    in_out_layout = is_embedding or (
        transpose_weight is not None and bool(transpose_weight(name))
    )
    output_shape = (
        (total_rows, out_features)
        if in_out_layout
        else (out_features, total_rows)
    )
    output = torch.empty(output_shape, dtype=target_dtype, device="cpu")
    output_in_out = output if in_out_layout else output.t()

    sinq_scale = buf.get("sinq_scale") if sinq else None
    sinq_tile_rows = None
    if sinq_scale is not None:
        from ..nn_modules.qlinear.sinq import validate_sinq_scale

        if sinq_scale.ndim == 2:
            default_group_size = int(config.get("group_size", -1))
            sinq_tile_rows = _gptq_module_int(
                config, prefix, "group_size", default_group_size
            )
            if sinq_tile_rows <= 0:
                sinq_tile_rows = total_rows
        validate_sinq_scale(
            sinq_scale,
            total_rows,
            f"{prefix}.sinq_scale",
            out_features=out_features,
            tile_rows=sinq_tile_rows,
        )

    levels = None
    if codebook != "uniform":
        from ..quantization.sinq import codebook_tensor

        levels = codebook_tensor(codebook, device=qweight.device).to(decode_dtype)

    # A rotation mixes input rows, so each rotation tile needs the full input
    # axis. Otherwise, pick row tiles independently of the group metadata.
    col_span = _gptq_chunk_span(
        out_features, total_rows if fold_online_rotation is not None else num_groups
    )
    for col_start in range(0, out_features, col_span):
        col_stop = min(col_start + col_span, out_features)
        packed_cols = qweight[:, col_start:col_stop]
        scale_cols = scales[:, col_start:col_stop].to(decode_dtype)
        if levels is None:
            packed, logical = _gptq_block_slice(col_start, col_stop, col_block)
            zeros = unpack_cols(qzeros[:, packed], bits, planar=planar)[:, logical]
            if correct_zeros:
                # GPTQ v1 stores each logical zero point minus one, including
                # the fields that straddle two words in the legacy 3-bit format.
                zeros = (zeros + 1) & ((1 << bits) - 1)
            zero_cols = zeros.to(decode_dtype)
            del zeros
        else:
            zero_cols = buf["sinq_zero"][:, col_start:col_stop].to(decode_dtype)

        row_span = (
            max(total_rows, 1)
            if fold_online_rotation is not None
            else _gptq_chunk_span(total_rows, col_stop - col_start)
        )
        for row_start in range(0, total_rows, row_span):
            row_stop = min(row_start + row_span, total_rows)
            packed, logical = _gptq_block_slice(row_start, row_stop, row_block)
            codes = unpack_rows(packed_cols[packed], bits, planar=planar)[logical]
            groups = g_idx[row_start:row_stop]
            if levels is not None:
                codes = codes.to(torch.int64).clamp_(0, levels.numel() - 1)
                codes = levels[codes]
            else:
                codes = codes.to(decode_dtype)
            weight = (codes - zero_cols[groups]) * scale_cols[groups]
            if sinq_scale is not None:
                if sinq_tile_rows is None:
                    weight.mul_(sinq_scale[row_start:row_stop].to(decode_dtype).unsqueeze(1))
                else:
                    first_tile = col_start // sinq_tile_rows
                    last_tile = (col_stop - 1) // sinq_tile_rows
                    for tile in range(first_tile, last_tile + 1):
                        start = max(col_start, tile * sinq_tile_rows) - col_start
                        stop = min(col_stop, (tile + 1) * sinq_tile_rows) - col_start
                        scale = sinq_scale[tile, row_start:row_stop].to(decode_dtype)
                        weight[:, start:stop].mul_(scale.unsqueeze(1))
            if fold_online_rotation is not None:
                weight = fold_online_rotation(prefix, weight)
            output_in_out[row_start:row_stop, col_start:col_stop].copy_(weight.to(target_dtype))
            del weight, codes
        del scale_cols, zero_cols
    return output


def convert_gptq_file(
    path: Path,
    target_dtype: torch.dtype,
    config: dict,
    device: str,
    *,
    ignored_layers: Iterable[str] = (),
    preserved_prefixes: tuple[str, ...] = (),
    tensor_lookup: Optional["_ShardTensorLookup"] = None,
    sinq: bool = False,
    transpose_weight: Callable[[str], bool] | None = None,
    embedding_prefix: Callable[[str], bool] | None = None,
    embedding_key_for_load: Callable[[str], str] | None = None,
    fold_online_rotation: Callable[[str, torch.Tensor], torch.Tensor] | None = None,
) -> Dict[str, torch.Tensor]:
    def _sinq_codebook_name() -> str:
        from ..quantization.sinq import normalize_sinq_codebook

        value = config.get("codebook")
        if value is None:
            meta = config.get("meta")
            if isinstance(meta, dict):
                weight_only = meta.get("weight_only")
                if isinstance(weight_only, dict):
                    value = weight_only.get("codebook")
        return normalize_sinq_codebook(value or "uniform")

    codebook = _sinq_codebook_name() if sinq else "uniform"
    # Preserve FP64 through both the affine decode and subsequent scale
    # or rotation folding before the final output cast.
    decode_wide = target_dtype == torch.float64 and (sinq or fold_online_rotation is not None)
    decode_dtype = torch.float64 if decode_wide else torch.float32
    required = ("qweight", "qzeros", "scales", "g_idx")
    if sinq:
        required += ("sinq_scale",)
    if codebook != "uniform":
        required += ("sinq_zero",)
    tensors: Dict[str, torch.Tensor] = {}
    module_fields: Dict[str, set[str]] = defaultdict(set)
    ignored_layers = tuple(ignored_layers)
    with safe_open(path, framework="pt", device=device) as reader:
        for key in reader.keys():
            if key.startswith(preserved_prefixes):
                tensors[key] = reader.get_tensor(key).cpu().contiguous()
                continue
            if _tensor_key_matches_ignored_layer(key, ignored_layers):
                if _is_quant_auxiliary_tensor_key(key):
                    LOG.debug("Dropping auxiliary quantization tensor '%s' for ignored layer", key)
                else:
                    tensors[key] = finalize_for_save(reader.get_tensor(key), target_dtype)
                continue

            prefix, separator, field = key.rpartition(".")
            if separator and field in required:
                module_fields[prefix].add(field)
            elif not (sinq and field == "qzeros_format"):
                tensors[key] = finalize_for_save(reader.get_tensor(key), target_dtype)

        for prefix, local_fields in module_fields.items():
            missing = set(required).difference(local_fields)
            if tensor_lookup is not None:
                missing = {field for field in missing if not tensor_lookup.has_tensor(f"{prefix}.{field}")}
            if missing:
                raise KeyError(f"Incomplete GPTQ buffers for module {prefix}: missing {missing}")
            # Companion-only shards validate the index without loading packed tensors.
            if "qweight" not in local_fields:
                LOG.debug("GPTQ module '%s' is emitted by the shard that owns its qweight", prefix)
                continue

            buf = {}
            for field in required:
                key = f"{prefix}.{field}"
                if field in local_fields:
                    buf[field] = reader.get_tensor(key)
                else:
                    buf[field] = tensor_lookup.get_tensor(key)
            name = f"{prefix}.weight"
            is_embedding = embedding_prefix is not None and embedding_prefix(prefix)
            default_bits = quant_bits_width(config.get("bits", 4))
            bits_prefix = prefix
            dynamic = config.get("dynamic")
            if is_embedding and dynamic:
                from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_leaf

                runtime_key = embedding_key_for_load(name) if embedding_key_for_load is not None else name
                canonical_prefix = canonicalize_checkpoint_leaf(runtime_key).removesuffix(".weight")
                # Both names identify one table. A later catch-all matching the
                # published name must not override an earlier runtime rule.
                matches = {
                    dynamic_matching_pattern(dynamic, alias): alias
                    for alias in (prefix, canonical_prefix)
                }
                bits_prefix = next((matches[rule] for rule in dynamic if rule in matches), prefix)
            bits = _gptq_module_int(config, bits_prefix, "bits", default_bits)
            format_value = str(
                config.get("checkpoint_format") or config.get("format") or ""
            ).strip().lower()
            # 5/6/7-bit only exists planar with v2 zero semantics, so the format
            # label is not trusted for those widths (it may be missing entirely).
            planar = format_value == "gptq_p" or bits in PLANAR_BITS
            tensors[name] = _decode_gptq_module(
                prefix,
                buf,
                bits=bits,
                planar=planar,
                target_dtype=target_dtype,
                decode_dtype=decode_dtype,
                codebook=codebook,
                sinq=sinq,
                is_embedding=is_embedding,
                transpose_weight=transpose_weight,
                fold_online_rotation=fold_online_rotation,
                config=config,
            )
            del buf
            LOG.debug(
                "Dequantized GPTQ module '%s' with %d-bit groups to dtype %s",
                prefix,
                bits,
                target_dtype,
            )
            if prefix + ".bias" in tensors:
                tensors[prefix + ".bias"] = finalize_for_save(tensors[prefix + ".bias"], target_dtype)

    return tensors


def convert_compressed_pack_file(
    path: Path,
    target_dtype: torch.dtype,
    *,
    device: str,
    module_to_scheme: Dict[str, "QuantizationScheme"],
    compressor: "BaseCompressor",
    ignored_layers: Iterable[str] = (),
    transpose_weight: Callable[[str], bool] | None = None,
) -> Dict[str, torch.Tensor]:
    tensors: Dict[str, torch.Tensor] = {}
    module_buffers: Dict[str, Dict[str, torch.Tensor]] = defaultdict(dict)

    with safe_open(path, framework="pt", device=device) as reader:
        for key in reader.keys():
            tensor = reader.get_tensor(key)
            ignored_tensor = _handle_ignored_tensor(key, tensor, target_dtype, ignored_layers)
            if ignored_tensor is not None:
                tensors[key] = ignored_tensor
                continue
            if _tensor_key_matches_ignored_layer(key, ignored_layers):
                continue

            if key.endswith(".weight_packed"):
                prefix = key[: -len(".weight_packed")]
                module_buffers[prefix]["weight_packed"] = tensor
                LOG.debug("Collected compressed weight tensor '%s'", key)
            elif key.endswith(".weight_scale"):
                prefix = key[: -len(".weight_scale")]
                module_buffers[prefix]["weight_scale"] = tensor
                LOG.debug("Collected compressed scale tensor '%s'", key)
            elif key.endswith(".weight_zero_point"):
                prefix = key[: -len(".weight_zero_point")]
                module_buffers[prefix]["weight_zero_point"] = tensor
                LOG.debug("Collected compressed zero-point tensor '%s'", key)
            elif key.endswith(".weight_g_idx"):
                prefix = key[: -len(".weight_g_idx")]
                module_buffers[prefix]["weight_g_idx"] = tensor
                LOG.debug("Collected compressed group-index tensor '%s'", key)
            elif key.endswith(".weight_shape"):
                prefix = key[: -len(".weight_shape")]
                module_buffers[prefix]["weight_shape"] = tensor
                LOG.debug("Collected compressed shape tensor '%s'", key)
            else:
                tensors[key] = finalize_for_save(tensor, target_dtype)

    for prefix, buf in module_buffers.items():
        scheme = module_to_scheme.get(prefix)
        if scheme is None:
            scheme = module_to_scheme.get(canonicalize_attn_key(prefix))
        if scheme is None:
            raise KeyError(
                f"No quantization scheme registered for compressed module '{prefix}'."
            )

        if scheme.weights is None:
            raise ValueError(
                f"Module '{prefix}' does not define weight quantization parameters."
            )

        required_fields = {"weight_packed", "weight_scale", "weight_shape"}
        missing = required_fields.difference(buf)
        if missing:
            raise KeyError(
                f"Compressed tensors for module '{prefix}' in shard '{path.name}' "
                f"are missing required fields: {sorted(missing)}"
            )

        weight = compressor.decompress_weight(
            compressed_data=buf,
            quantization_args=scheme.weights,
        )
        name = f"{prefix}.weight"
        tensors[name] = _finalize_decoded_weight(name, weight, target_dtype, transpose_weight)

    return tensors


def copy_aux_files(
    model_path: Path,
    output_path: Path,
    skip: Iterable[str],
    *,
    dirs_exist_ok: bool = False,
) -> None:
    """Copy the checkpoint's non-weight files into the dense export.

    ``skip`` holds checkpoint-relative paths (the shard names the export has
    just rewritten), including the nested ones a per-layer layout uses. The walk
    has to compare those full relative paths: matching only the top-level entry
    name let a source layer shard be copied over the dense file written for the
    same path (#5412).
    """

    skipped_dirs = {".cache", ".git", "__pycache__"}
    skip_paths = {Path(str(name).replace("\\", "/")).as_posix() for name in skip}
    for item in sorted(model_path.rglob("*")):
        if item.is_dir():
            continue
        relative = item.relative_to(model_path).as_posix()
        # Local snapshots can carry hub/VCS caches that are not model files and
        # may be read-only; they are never part of the exported checkpoint.
        if any(part in skipped_dirs for part in relative.split("/")[:-1]):
            continue
        if relative in skip_paths:
            continue
        target = output_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and not dirs_exist_ok:
            raise FileExistsError(
                f"Auxiliary output path already exists: {target}. "
                "Pass resume=True to merge into an existing export."
            )
        shutil.copy2(item, target)


_DENSE_TARGET_DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


def resolve_dense_target_dtype(config: dict) -> torch.dtype:
    """Return the dense dtype a dequantized checkpoint keeps by default.

    The source checkpoint's own floating dtype (``dtype``, legacy
    ``torch_dtype``, or the nested ``text_config`` of a multimodal config) is
    the dtype its non-quantized tensors and quantization scales were produced
    for, so a dense export keeps it. Checkpoints that declare no float16,
    bfloat16 or float32 dtype fall back to bfloat16.
    """

    for source in (config, config.get("text_config")):
        if not isinstance(source, dict):
            continue
        for key in ("dtype", "torch_dtype"):
            value = source.get(key)
            if isinstance(value, str):
                dtype = _DENSE_TARGET_DTYPES.get(value.strip().removeprefix("torch."))
                if dtype is not None:
                    return dtype
    return torch.bfloat16


def _reject_overlapping_directories(model_path: Path, output_path: Path) -> None:
    """Refuse an export whose output tree overlaps the source checkpoint.

    ``resume=True`` trusts files already present in the output directory as
    completed dense shards. When the output resolves to the source checkpoint,
    those "completed" files are the quantized source, so the export reports
    success while rewriting the source ``config.json`` and index as dense
    metadata and leaving the packed weight bytes in place (#5424). Equivalent
    spellings (``.``/``..``, symlinks) must be rejected too, and an output
    directory nested in the source would be copied into itself by
    ``copy_aux_files()``.
    """

    source = model_path.expanduser().resolve()
    target = output_path.expanduser().resolve()
    if target == source:
        raise ValueError(
            f"Input and output directories resolve to the same path ({source}). "
            "Dequantization must write to a separate directory."
        )
    if source in target.parents:
        raise ValueError(
            f"Output directory {target} is inside the source checkpoint {source}. "
            "Dequantization must write to a separate directory."
        )
    if target in source.parents:
        raise ValueError(
            f"Source checkpoint {source} is inside the output directory {target}. "
            "Dequantization must write to a separate directory."
        )


def _resolve_dense_export_key_fn(config: Dict[str, Any]) -> Callable[[str], str]:
    """Map canonical runtime checkpoint names to published HF spellings for dense export."""
    from gptqmodel_torch.attention_keys import default_checkpoint_attn_key
    from gptqmodel_torch.checkpoint_keys import default_checkpoint_leaf, moe_router_checkpoint_candidates
    from gptqmodel_torch.llama import decoder_class

    hook: Optional[Callable[[str], str]] = None
    qmodel_cls = None
    if isinstance(config, dict) and config.get("model_type"):
        try:
            from ..models.auto import MODEL_MAP_CASEFOLD

            qmodel_cls = MODEL_MAP_CASEFOLD.get(str(config["model_type"]).lower())
        except Exception:
            qmodel_cls = None
        if qmodel_cls is not None:
            raw_export_hook = inspect.getattr_static(qmodel_cls, "dense_export_key", None)
            if isinstance(raw_export_hook, (classmethod, staticmethod)):
                hook = getattr(qmodel_cls, "dense_export_key")
        if hook is None:
            try:
                cls = decoder_class(config)
            except (ValueError, ImportError, KeyError, TypeError):
                cls = None
            if cls is not None:
                raw_hook = inspect.getattr_static(cls, "checkpoint_export_key", None)
                if isinstance(raw_hook, staticmethod):
                    hook = raw_hook.__func__
        if hook is None and qmodel_cls is not None:
            raw_save_hook = inspect.getattr_static(qmodel_cls, "checkpoint_key_for_save", None)
            if isinstance(raw_save_hook, (classmethod, staticmethod)):
                hook = getattr(qmodel_cls, "checkpoint_key_for_save")

    def _default_key(name: str) -> str:
        return default_checkpoint_leaf(default_checkpoint_attn_key(name))

    if hook is None:
        base: Callable[[str], str] = _default_key
    else:
        # Hooks like Qwen2.5-Omni already apply default leaf/attention rewrites on
        # their text tower while preserving vision-specific leaves (e.g. `attn.qkv`).
        probe = "model.layers.0.self_attn.q.weight"
        hook_handles_defaults = hook(probe) != probe

        def _family_key(name: str) -> str:
            mapped = hook(name)
            if mapped != name:
                # Guard prefix-only hooks (e.g. `"vlm." + key`) against double-prefixing
                # keys that already carry the exported prefix.
                if hook(mapped) != mapped and mapped.endswith(name):
                    prefix = mapped[: len(mapped) - len(name)]
                    if prefix and name.startswith(prefix):
                        mapped = name
                if mapped != name:
                    return mapped
            if hook_handles_defaults:
                return mapped
            return _default_key(mapped)

        base = _family_key

    published_router = (
        getattr(qmodel_cls, "published_moe_router_name", "gate")
        if qmodel_cls is not None
        else "gate"
    )

    def _export_key(name: str) -> str:
        exported = base(name)
        # Most MoE families publish routers under ``gate`` (``mlp.router.weight``
        # -> ``mlp.gate.weight``). Families whose published HF schema keeps native
        # ``router`` (e.g. GPT-OSS, GraniteMoE, Llama4, PhiMoE) declare
        # ``published_moe_router_name = "router"`` and keep ``router`` verbatim.
        if published_router != "router":
            candidates = moe_router_checkpoint_candidates(exported)
            if candidates:
                return candidates[0]
        return exported

    return _export_key


def _resolve_dense_export_rotation(
    config: Dict[str, Any],
    quant_cfg: Dict[str, Any],
) -> Callable[[str, torch.Tensor], torch.Tensor] | None:
    """Return a decoder hook that folds model-wide rotation into dense weights.

    A rotated GPTQ checkpoint stores weights after the fixed Hadamard transform,
    while inference re-applies the same transform to the activations of each
    ``down`` projection. Dense export must fold that transform into those
    projections' weights so the exported model computes the same function.
    """
    rotation = quant_cfg.get("rotation")
    if rotation is None:
        return None
    rotation = str(rotation).strip().lower()
    if not rotation or rotation == "none":
        return None
    if rotation not in {"hadamard", "random"}:
        raise ValueError(
            f"Dense export cannot fold unsupported model-wide rotation `{rotation}`."
        )

    model_type = config.get("model_type") if isinstance(config, dict) else None
    qmodel_cls = None
    if model_type:
        try:
            from ..models.auto import MODEL_MAP_CASEFOLD

            qmodel_cls = MODEL_MAP_CASEFOLD.get(str(model_type).lower())
        except Exception:
            qmodel_cls = None
    module_tree = getattr(qmodel_cls, "module_tree", None) if qmodel_cls is not None else None
    if qmodel_cls is None or not module_tree:
        raise ValueError(
            f"Dense export cannot fold model-wide rotation for model type "
            f"`{model_type!r}`: the model definition is unavailable."
        )

    from ..models.module_plan import ModulePlan

    plan = ModulePlan.from_tree(module_tree)
    if not any("down" in spec.roles for spec in plan.specs):
        raise ValueError(
            f"Dense export cannot fold model-wide rotation for model type "
            f"`{model_type!r}`: its module tree has no down projection."
        )
    layer_prefixes = tuple(qmodel_cls.extract_layers_node())
    if not layer_prefixes:
        raise ValueError(
            f"Dense export cannot fold model-wide rotation for model type "
            f"`{model_type!r}`: no decoder layer path is declared."
        )

    from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key

    from ..quantization.rotation.hadamard_utils import (
        fold_online_hadamard_weight,
        get_hadK,
    )

    def _is_down_projection(prefix: str) -> bool:
        canonical = canonicalize_checkpoint_key(f"{prefix}.weight")
        if not canonical.endswith(".weight"):
            return False
        canonical = canonical[: -len(".weight")]
        for layer_prefix in layer_prefixes:
            if not canonical.startswith(f"{layer_prefix}."):
                continue
            relative = canonical[len(layer_prefix) + 1 :]
            head, separator, remainder = relative.partition(".")
            if separator and head.isdigit():
                relative = remainder
            return "down" in plan.roles(relative)
        return False

    def _fold(prefix: str, weight: torch.Tensor) -> torch.Tensor:
        if not _is_down_projection(prefix):
            return weight
        in_features = int(weight.shape[0])
        try:
            had_K, K = get_hadK(in_features)
        except AssertionError as exc:
            raise ValueError(
                f"Dense export cannot fold rotation for `{prefix}` with "
                f"in_features={in_features}: no exact Hadamard transform."
            ) from exc
        return fold_online_hadamard_weight(
            weight,
            online_full_had=True,
            online_partial_had=False,
            had_K=had_K,
            K=K,
        )

    return _fold


def _resolve_dense_export_transpose_fn(config: Dict[str, Any]) -> Callable[[str], bool] | None:
    """Return a predicate for published keys stored as Conv1D ``[in, out]`` matrices."""
    if not (isinstance(config, dict) and config.get("model_type")):
        return None
    try:
        from ..models.auto import MODEL_MAP_CASEFOLD

        qmodel_cls = MODEL_MAP_CASEFOLD.get(str(config["model_type"]).lower())
    except Exception:
        qmodel_cls = None
    if qmodel_cls is None:
        return None
    raw_hook = inspect.getattr_static(qmodel_cls, "dense_export_transpose", None)
    if not isinstance(raw_hook, (classmethod, staticmethod)):
        return None
    hook = getattr(qmodel_cls, "dense_export_transpose")
    return lambda name: bool(hook(name))


_EMBEDDING_MODULE_LEAVES = (
    "embed_tokens",
    "wte",
    "word_embeddings",
    "word_embedding",
    "tok_embeddings",
    "embed_in",
    "token_embedding",
    "token_embeddings",
    "tok_embedding",
    "embedding",
    "embeddings",
    "embedding_tokens",
)


def _declared_gptq_embedding_prefixes(quant_cfg: dict) -> set[str] | None:
    meta = quant_cfg.get("meta")
    if not isinstance(meta, dict) or META_FIELD_EMBEDDING_MODULES not in meta:
        return None
    value = meta[META_FIELD_EMBEDDING_MODULES]
    if not isinstance(value, (list, tuple)) or not all(
        isinstance(item, str) and item.strip() for item in value
    ):
        raise ValueError(
            f"quantization_config.meta.{META_FIELD_EMBEDDING_MODULES} "
            "must be a list of non-empty module prefixes"
        )
    return {item.strip() for item in value}


def _gptq_embedding_model_definition(config: Dict[str, Any]):
    model_type = config.get("model_type")
    if not model_type:
        return None
    try:
        from ..models.auto import MODEL_MAP_CASEFOLD

        return MODEL_MAP_CASEFOLD.get(str(model_type).lower())
    except Exception:
        return None


def _resolve_legacy_dense_export_embedding_fn(
    qmodel_cls: type | None, export_key: Callable[[str], str],
) -> Callable[[str], bool]:
    """Match token tables from checkpoints written before embedding metadata."""

    layer_paths: list[str] = []
    if qmodel_cls is not None:
        extract = getattr(qmodel_cls, "extract_layers_node", None)
        if callable(extract):
            try:
                paths = extract()
            except Exception:
                paths = ()
            if isinstance(paths, str):
                paths = [paths]
            layer_paths = [str(path) for path in (paths or ()) if str(path)]

    ancestors = {""}
    for path in layer_paths:
        parts = path.split(".")
        for end in range(len(parts) - 1, -1, -1):
            ancestors.add(".".join(parts[:end]))

    # Some token tables live inside an embedding container or a sibling
    # encoder, rather than directly beside the decoder layer stack.
    relatives = {*_EMBEDDING_MODULE_LEAVES, "shared"}
    relatives.update(
        f"{container}.{leaf}"
        for container in ("embedding", "embeddings", "encoder", "local_encoder")
        for leaf in _EMBEDDING_MODULE_LEAVES
    )
    candidates = {
        f"{ancestor}.{relative}" if ancestor else relative
        for ancestor in ancestors
        for relative in relatives
    }
    published = {export_key(f"{prefix}.weight").removesuffix(".weight") for prefix in candidates}
    candidates.update(published)

    def _is_embedding(prefix: str) -> bool:
        if prefix in candidates:
            return True
        return not layer_paths and prefix.rsplit(".", 1)[-1] in _EMBEDDING_MODULE_LEAVES

    return _is_embedding


def _collect_source_file_keys(
    model_path: Path, files: Sequence[str], export_key_fn: Callable[[str], str]
) -> Dict[str, set[str]]:
    """Read safetensors headers once so dense export can plan fused tensors."""
    file_keys: Dict[str, set[str]] = {}
    for filename in files:
        with safe_open(model_path / filename, framework="pt", device="cpu") as reader:
            file_keys[filename] = {export_key_fn(name) for name in reader.keys()}
    return file_keys


def _resolve_dense_export_fusion_hook(
    config: Dict[str, Any],
) -> Callable[[Dict[str, Any], Iterable[str]], Sequence[DenseExportFusion]] | None:
    """Return the model's fusion planner when it opts in to dense export fusion."""
    if not (isinstance(config, dict) and config.get("model_type")):
        return None
    try:
        from ..models.auto import MODEL_MAP_CASEFOLD

        qmodel_cls = MODEL_MAP_CASEFOLD.get(str(config["model_type"]).lower())
    except Exception:
        qmodel_cls = None
    if qmodel_cls is None:
        return None
    raw_hook = inspect.getattr_static(qmodel_cls, "dense_export_fusions", None)
    if not isinstance(raw_hook, (classmethod, staticmethod)):
        return None
    return getattr(qmodel_cls, "dense_export_fusions")


def _resolve_dense_export_fusions(
    hook: Callable[[Dict[str, Any], Iterable[str]], Sequence[DenseExportFusion]],
    config: Dict[str, Any],
    source_keys: Iterable[str],
) -> tuple[DenseExportFusion, ...]:
    """Return validated fusion plans for the normalized source keys."""
    fusions = tuple(hook(config, source_keys))
    seen_targets = set()
    seen_members = set()
    for fusion in fusions:
        if fusion.target in seen_targets:
            raise ValueError(f"Duplicate dense export fusion target '{fusion.target}'")
        seen_targets.add(fusion.target)
        if not fusion.source_groups or any(not group for group in fusion.source_groups):
            raise ValueError(f"Dense export fusion '{fusion.target}' has an empty source group")
        for member in fusion.source_keys:
            if member in seen_members:
                raise ValueError(f"Tensor '{member}' is used by more than one dense export fusion")
            seen_members.add(member)
    return fusions


def _fusion_source_files(
    file_keys: Dict[str, set[str]],
    fusions: Sequence[DenseExportFusion],
) -> set[str]:
    """Return source shards whose fragments must be re-read on resume."""
    from gptqmodel_torch.checkpoint_keys import split_projection_source_key

    member_keys = {key for fusion in fusions for key in fusion.source_keys}
    if not member_keys:
        return set()
    result = set()
    for filename, keys in file_keys.items():
        for key in keys:
            split = split_projection_source_key(key)
            if split is None:
                continue
            module, projection, _ = split
            if f"{module}.{projection}.weight" in member_keys:
                result.add(filename)
                break
    return result


def _fuse_export_tensors(
    fusion: DenseExportFusion,
    tensors: Sequence[torch.Tensor],
    target_dtype: torch.dtype,
) -> torch.Tensor:
    """Concatenate and optionally stack source tensors in the target schema order."""
    if len(tensors) != len(fusion.source_keys):
        raise ValueError(
            f"Dense export fusion '{fusion.target}' expected {len(fusion.source_keys)} "
            f"source tensors, got {len(tensors)}"
        )
    normalized = [finalize_for_save(tensor, target_dtype) for tensor in tensors]
    cursor = 0
    fused_groups = []
    for source_group in fusion.source_groups:
        group = normalized[cursor : cursor + len(source_group)]
        cursor += len(source_group)
        first = group[0]
        for tensor in group[1:]:
            if tensor.dtype != first.dtype or tuple(tensor.shape) != tuple(first.shape):
                raise ValueError(
                    f"Dense export fusion '{fusion.target}' cannot concatenate tensors with "
                    f"different dtypes or shapes"
                )
        fused_groups.append(group[0] if len(group) == 1 else torch.cat(group, dim=fusion.concat_dim))

    if fusion.stack_dim is None:
        if len(fused_groups) != 1:
            raise ValueError(f"Dense export fusion '{fusion.target}' requires exactly one source group")
        result = fused_groups[0]
    else:
        first = fused_groups[0]
        for tensor in fused_groups[1:]:
            if tensor.dtype != first.dtype or tuple(tensor.shape) != tuple(first.shape):
                raise ValueError(
                    f"Dense export fusion '{fusion.target}' cannot stack tensors with "
                    f"different dtypes or shapes"
                )
        result = torch.stack(fused_groups, dim=fusion.stack_dim)
    return finalize_for_save(result, target_dtype)


class _DenseExportFusionCollector:
    """Collect split export tensors across shards and emit each fused target once."""

    def __init__(
        self,
        fusions: Sequence[DenseExportFusion],
        *,
        export_key_fn: Callable[[str], str],
        output_path: Path,
        target_dtype: torch.dtype,
    ) -> None:
        from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_leaf

        self._fusions = tuple(fusions)
        self._target_dtype = target_dtype
        self._export_key_fn = export_key_fn
        self._canonicalize = canonicalize_checkpoint_leaf
        self._member_to_group: Dict[str, int] = {}
        for index, fusion in enumerate(self._fusions):
            for member in fusion.source_keys:
                self._member_to_group[member] = index
        self._seen_members: set[str] = set()
        self._fragments: Dict[int, list[Path]] = {}
        self._temp_dir = Path(tempfile.mkdtemp(prefix=".gptqmodel-dense-export-fusion-", dir=output_path.parent))
        self._spool_index = 0

    def process_shard(self, tensors: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Remove fusion source tensors from this shard and return tensors to write."""
        current: Dict[int, Dict[str, torch.Tensor]] = {}
        regular: Dict[str, torch.Tensor] = {}
        regular_canonical = set()
        for name, tensor in tensors.items():
            canonical = self._canonicalize(self._export_key_fn(name))
            group_index = self._member_to_group.get(canonical)
            if group_index is None:
                if canonical in regular_canonical:
                    raise ValueError(
                        f"Conflicting exported tensor name '{canonical}' while fusing dense export"
                    )
                regular_canonical.add(canonical)
                regular[name] = tensor
                continue
            group_tensors = current.setdefault(group_index, {})
            if canonical in self._seen_members:
                raise ValueError(
                    f"Conflicting source tensors for dense export fusion member '{canonical}'"
                )
            self._seen_members.add(canonical)
            group_tensors[canonical] = tensor

        for group_index, group_tensors in current.items():
            fusion = self._fusions[group_index]
            members = fusion.source_keys
            if not self._seen_members.issuperset(members):
                spool_path = self._temp_dir / f"fragments-{self._spool_index:06d}.safetensors"
                self._spool_index += 1
                save_file(
                    {name: tensor.cpu().contiguous() for name, tensor in group_tensors.items()},
                    str(spool_path),
                )
                self._fragments.setdefault(group_index, []).append(spool_path)
                continue
            if fusion.target in regular_canonical:
                raise ValueError(f"Conflicting exported tensor name '{fusion.target}'")
            for spool_path in self._fragments.pop(group_index, ()):
                with safe_open(spool_path, framework="pt", device="cpu") as reader:
                    group_tensors.update((name, reader.get_tensor(name)) for name in reader.keys())
                spool_path.unlink()
            regular[fusion.target] = _fuse_export_tensors(
                fusion, [group_tensors[member] for member in members], self._target_dtype
            )
            group_tensors.clear()
            regular_canonical.add(fusion.target)

        return regular

    def finish(self) -> None:
        pending = []
        for fusion in self._fusions:
            missing = sorted(set(fusion.source_keys) - self._seen_members)
            if missing:
                pending.append(f"{fusion.target}: {missing}")
        if pending:
            raise ValueError("Incomplete dense export fusion: " + "; ".join(pending))

    def close(self) -> None:
        shutil.rmtree(self._temp_dir, ignore_errors=True)


def _remap_export_tensors(
    tensors: Dict[str, torch.Tensor],
    export_key_fn: Callable[[str], str],
) -> Dict[str, torch.Tensor]:
    remapped: Dict[str, torch.Tensor] = {}
    for name, tensor in tensors.items():
        exported = export_key_fn(str(name))
        if exported in remapped:
            raise ValueError(
                f"Conflicting exported tensor name '{exported}' from source key '{name}'"
            )
        remapped[exported] = tensor
    return remapped


def dequantize_model(
    src: Path | str,
    dst: Path | str,
    *,
    dtype: Optional[torch.dtype] = None,
    device: Optional[str] = None,
    resume: bool = False,
    trust_remote_code: bool = False,
) -> None:
    """Export a local checkpoint to a separate dense directory, inferring dtype when omitted."""
    src = Path(src)
    dst = Path(dst)
    _reject_overlapping_directories(src, dst)

    if dst.exists() and not resume:
        raise FileExistsError(f"Output path {dst} already exists")

    config = load_json(src / "config.json")
    quant_cfg = config.get("quantization_config", {}) or {}
    # Legacy GPTQModel checkpoints persist the quantization payload only in a
    # sidecar. The loader accepts `quantize_config.json` and its
    # `quant_config.json` alias, so read whichever exists (canonical first, like
    # `QuantizeConfig.load`). Fill in whichever fields config.json
    # lacks so the converter sees bits/format/dynamic instead of silently using
    # defaults (#5413).
    legacy_quant_cfg = {}
    for sidecar_name in QUANT_CONFIG_FILENAME_COMPAT:
        if sidecar_name == "config.json":
            continue
        legacy_quant_cfg = load_json(src / sidecar_name)
        if legacy_quant_cfg:
            break
    if legacy_quant_cfg:
        if not quant_cfg:
            quant_cfg = legacy_quant_cfg
        else:
            quant_cfg = {**legacy_quant_cfg, **quant_cfg}
        config["quantization_config"] = quant_cfg
    fmt = detect_format(src, config)
    # Only GPTQ exposes model-wide rotation. Other decoders own any local
    # transform, including MACaQ checkpoints that store it as `rotation`.
    rotation_fold = _resolve_dense_export_rotation(config, quant_cfg) if fmt == "gptq" else None
    vptq_shapes = read_vptq_weight_shapes(src) if fmt == FORMAT.VPTQ.value else None
    macaq_config = QuantizeConfig.from_quant_config(quant_cfg) if fmt == METHOD.MACAQ.value else None
    raw_e4m3_scales = (
        str(quant_cfg.get("method") or quant_cfg.get("quant_method") or "").lower()
        == METHOD.NVFP4.value
    )
    if fmt in _UNDECODABLE_METHODS:
        raise NotImplementedError(
            f"Dense dequantization does not support `{fmt}` checkpoints: they have no "
            "dense decoder, and decoding them with another layout's decoder writes "
            "wrong weights without reporting an error. Load the checkpoint with "
            "GPTQModel, or export a format that has a dense decoder (GPTQ, AWQ, "
            "FP8, NVFP4/MXFP4, MACaQ, BitsAndBytes, compressed-tensors)."
        )
    declared_embedding_prefixes = (
        _declared_gptq_embedding_prefixes(quant_cfg) if fmt == "gptq" else None
    )
    # Only mutate the filesystem once the checkpoint is known to be convertible.
    dst.mkdir(parents=True, exist_ok=resume)
    if dtype is None:
        dtype = resolve_dense_target_dtype(config)

    files, index = list_safetensor_files(src)
    if not files:
        raise RuntimeError("No safetensor files to convert")
    export_key_fn = _resolve_dense_export_key_fn(config)
    fusion_hook = _resolve_dense_export_fusion_hook(config)
    source_file_keys = {}
    export_fusions = ()
    if fusion_hook is not None:
        source_file_keys = _collect_source_file_keys(src, files, export_key_fn)
        export_fusions = _resolve_dense_export_fusions(
            fusion_hook, config, set().union(*source_file_keys.values())
        )

    device_str = normalize_device(device)
    if device_str is not None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available for GPU dequantization")
        torch.cuda.set_device(torch.device(device_str))
    open_device = device_str or "cpu"

    ignored_layers = resolve_ignored_layers(config)
    block_shape = resolve_block_size(config) if fmt in {"fp8", "nvfp8"} else None
    fp8_scale_semantics = str(
        quant_cfg.get("weight_scale_semantics") or "multiplier"
    ).strip().lower()

    if block_shape is not None:
        LOG.debug("Configured FP8 block size %s found in quantization_config", block_shape)
    else:
        LOG.debug("No explicit FP8 block size found; will infer from scale tensors if needed")

    compressed_module_to_scheme: Dict[str, "QuantizationScheme"] = {}
    compressed_compressor: Optional["BaseCompressor"] = None
    if fmt == "compressed-pack":
        if not quant_cfg:
            raise ValueError(
                "compressed-tensors model requires a populated 'quantization_config' entry."
            )
        _, compressed_module_to_scheme, compressed_compressor = _prepare_compressed_tensors_context(
            src, quant_cfg, trust_remote_code=trust_remote_code
        )
        LOG.debug(
            "Prepared compressed-tensors context with %d modules",
            len(compressed_module_to_scheme),
        )

    log = setup_logger()
    LOG.debug(
        "Starting dequantization for model '%s' (format=%s, dtype=%s, device=%s)",
        src,
        fmt,
        dtype,
        open_device,
    )
    pb = log.pb(range(len(files))).manual().set(show_left_steps=False).title(f"Dequantizing ({fmt})")
    pb.draw()

    weight_map: Dict[str, str] = {}
    total_size = 0
    tensor_lookup = (
        _ShardTensorLookup(
            model_path=src,
            device=open_device,
            weight_map=index.get("weight_map", {}) if isinstance(index, dict) else None,
        )
        if fmt in {
            "fp8", "nvfp8", "nvfp4", "mxfp4", "mxfp8", "mixed-mx", "gptq", "awq", "sinq", "qqq", "vptq", "paro", "nf12", "macaq"
        }
        else None
    )

    # Only decoded linear weights need to be laid out for the published module.
    # VPTQ already applies the layout declared in its shape sidecar.
    export_transpose_fn = _resolve_dense_export_transpose_fn(config)

    def transpose_published_weight(name: str) -> bool:
        return export_transpose_fn is not None and export_transpose_fn(export_key_fn(name))

    transpose_weight = transpose_published_weight if export_transpose_fn is not None else None
    embedding_prefix = None
    embedding_key_for_load = None
    if fmt == "gptq":
        qmodel_cls = _gptq_embedding_model_definition(config)
        if isinstance(inspect.getattr_static(qmodel_cls, "checkpoint_key_for_load", None), (classmethod, staticmethod)):
            embedding_key_for_load = qmodel_cls.checkpoint_key_for_load
        if declared_embedding_prefixes is None:
            embedding_prefix = _resolve_legacy_dense_export_embedding_fn(qmodel_cls, export_key_fn)
        else:
            embedding_prefix = declared_embedding_prefixes.__contains__

    # A resume continues only the export this directory already holds. The
    # manifest binds it to the source checkpoint, the shard layout, the
    # target dtype, the detected format and the effective decode configuration.
    resume_identity = _resume_identity(
        src,
        files,
        dtype,
        decode_config=config,
        format_name=fmt,
    )
    if fmt == "gptq":
        # Metadata-only edits can change the embedding role or its mixed-bit
        # decode. Retain the order of first-match dynamic rules in the hash.
        metadata = json.dumps([config.get("model_type"), quant_cfg]).encode("utf-8")
        resume_identity["source"]["gptq_metadata_sha256"] = hashlib.sha256(metadata).hexdigest()
    if rotation_fold is not None:
        # Exports written before rotation folding must not be resumed as dense.
        resume_identity["source"]["online_hadamard_fold"] = "v2" if dtype == torch.float64 else "v1"
    if fmt == "nvfp4":
        resume_identity["nvfp4_scale_product"] = "range_preserving"
    if raw_e4m3_scales:
        # Older exports could decode the same source shards as MXFP4.
        resume_identity["source"]["nvfp4_scale_encoding"] = "e4m3"
    if vptq_shapes is not None:
        # Shapes, layout options and inter-shard lookups affect the decoded
        # weights even if every safetensors file itself is unchanged.
        metadata = json.dumps([vptq_shapes, quant_cfg, index], sort_keys=True).encode("utf-8")
        resume_identity["source"]["vptq_metadata_sha256"] = hashlib.sha256(metadata).hexdigest()
    resume_shards = (
        _reusable_resume_shards(dst, resume_identity) if resume else set()
    )
    if export_fusions:
        # Fused targets depend on fragments from every contributing shard, so
        # rebuild those shards instead of reusing a partial output.
        resume_shards.difference_update(_fusion_source_files(source_file_keys, export_fusions))
    # A rebuild must not leave the previous layout's shards behind: the new
    # index names only the new files, but `from_pretrained` prefers a bare
    # `model.safetensors` over an index, so a stale single-file export would
    # win over the new sharded one (#5502).
    previous_resume_files = _previous_resume_files(dst) if resume else set()
    completed_shards: list = []
    fusion_collector: Optional[_DenseExportFusionCollector] = None

    try:
        if export_fusions:
            fusion_collector = _DenseExportFusionCollector(
                export_fusions,
                export_key_fn=export_key_fn,
                output_path=dst,
                target_dtype=dtype,
            )
        for idx, filename in enumerate(files):
            path = src / filename
            output_file = dst / filename
            # A per-layer layout keeps its shards in `model.layers.N/`
            # subdirectories, so the parent has to exist before the write.
            output_file.parent.mkdir(parents=True, exist_ok=True)
            if resume and filename in resume_shards and output_file.exists():
                # A shard the manifest does not list, or one that cannot be
                # read, is rebuilt instead of trusted (#5396).
                if not _is_readable_safetensors(output_file):
                    LOG.warning(
                        "Rebuilding unreadable output shard '%s'", filename
                    )
                else:
                    try:
                        with safe_open(
                            output_file, framework="pt", device="cpu"
                        ) as existing_reader:
                            existing = [
                                (str(name), existing_reader.get_tensor(name))
                                for name in existing_reader.keys()
                            ]
                    except (OSError, RuntimeError, ValueError) as exc:
                        LOG.warning(
                            "Rebuilding unreadable output shard '%s': %s",
                            filename,
                            exc,
                        )
                    else:
                        for name, tensor in existing:
                            weight_map[name] = filename
                            total_size += tensor.element_size() * tensor.numel()
                        completed_shards.append(filename)
                        LOG.debug("Reusing completed output shard '%s'", filename)
                        pb.subtitle(f"{filename} (existing)").next().draw()
                        continue
            LOG.debug("Processing shard '%s' for format %s on device %s", filename, fmt, open_device)
            if fmt in {"fp8", "nvfp8"}:
                with safe_open(path, framework="pt", device=open_device) as reader:
                    tensors = convert_fp8_shard(
                        reader,
                        dtype,
                        block_shape=block_shape,
                        model_type=config.get("model_type"),
                        scale_semantics=fp8_scale_semantics,
                        tensor_lookup=tensor_lookup,
                        ignored_layers=ignored_layers,
                        transpose_weight=transpose_weight,
                        source_config=config,
                    )
            elif fmt == "bitsandbytes":
                with safe_open(path, framework="pt", device=open_device) as reader:
                    tensors = convert_bitsandbytes_shard(
                        reader,
                        dtype,
                        quant_cfg=quant_cfg,
                        ignored_layers=ignored_layers,
                        transpose_weight=transpose_weight,
                    )
            elif fmt == "nvfp4":
                with safe_open(path, framework="pt", device=open_device) as reader:
                    tensors = convert_nvfp4_shard(
                        reader,
                        dtype,
                        tensor_lookup=tensor_lookup,
                        ignored_layers=ignored_layers,
                        transpose_weight=transpose_weight,
                        raw_e4m3_scales=raw_e4m3_scales,
                    )
            elif fmt in {"mxfp4", "mxfp8", "mixed-mx"}:
                with safe_open(path, framework="pt", device=open_device) as reader:
                    tensors = convert_mx_shard(
                        reader,
                        dtype,
                        tensor_lookup=tensor_lookup,
                        ignored_layers=ignored_layers,
                        transpose_weight=transpose_weight,
                    )
            elif fmt == "vptq":
                tensors = convert_vptq_file(
                    path,
                    dtype,
                    quant_cfg,
                    open_device,
                    ignored_layers=ignored_layers,
                    tensor_lookup=tensor_lookup,
                    shapes=vptq_shapes,
                )
            elif fmt == "qqq":
                tensors = convert_qqq_file(
                    path,
                    dtype,
                    quant_cfg,
                    open_device,
                    ignored_layers=ignored_layers,
                    transpose_weight=transpose_weight,
                    tensor_lookup=tensor_lookup,
                )
            elif fmt == METHOD.MACAQ.value:
                tensors = convert_macaq_file(
                    path,
                    dtype,
                    macaq_config,
                    open_device,
                    ignored_layers=ignored_layers,
                    transpose_weight=transpose_weight,
                    tensor_lookup=tensor_lookup,
                )
            elif fmt == "nf12":
                tensors = convert_nf12_file(
                    path,
                    dtype,
                    quant_cfg,
                    open_device,
                    ignored_layers=ignored_layers,
                    transpose_weight=transpose_weight,
                    tensor_lookup=tensor_lookup,
                )
            elif fmt == "paro":
                tensors = convert_paro_file(
                    path,
                    dtype,
                    quant_cfg,
                    open_device,
                    ignored_layers=ignored_layers,
                    transpose_weight=transpose_weight,
                    tensor_lookup=tensor_lookup,
                )
            elif fmt == "awq":
                tensors = convert_awq_file(
                    path,
                    dtype,
                    open_device,
                    config=quant_cfg,
                    ignored_layers=ignored_layers,
                    transpose_weight=transpose_weight,
                    tensor_lookup=tensor_lookup,
                )
            elif fmt in {"gptq", "sinq"}:
                tensors = convert_gptq_file(
                    path,
                    dtype,
                    quant_cfg,
                    open_device,
                    ignored_layers=ignored_layers,
                    transpose_weight=transpose_weight,
                    embedding_prefix=embedding_prefix,
                    embedding_key_for_load=embedding_key_for_load,
                    tensor_lookup=tensor_lookup,
                    sinq=fmt == "sinq",
                    fold_online_rotation=rotation_fold,
                    preserved_prefixes=("model.mtp.",) if (
                        config.get("model_type") == "mimo_v2"
                        and config.get("mimo_mtp_source_quantization_config")
                    ) else (),
                )
            elif fmt == "compressed-pack":
                if compressed_compressor is None:
                    raise RuntimeError("Compressed-tensors compressor was not initialized")
                tensors = convert_compressed_pack_file(
                    path,
                    dtype,
                    device=open_device,
                    module_to_scheme=compressed_module_to_scheme,
                    compressor=compressed_compressor,
                    ignored_layers=ignored_layers,
                    transpose_weight=transpose_weight,
                )
            else:
                raise ValueError(f"Unsupported format {fmt}")

            if fusion_collector is not None:
                tensors = fusion_collector.process_shard(tensors)
            if tensors:
                tensors = _remap_export_tensors(tensors, export_key_fn)
                # Retire the old identity and track the in-flight filename
                # before writing. A crash before the next progress update
                # must neither certify replacement bytes under old settings
                # nor orphan a new model.safetensors on layout rollback.
                _write_resume_manifest(
                    dst, resume_identity, completed_shards, previous_files=previous_resume_files | {filename}
                )
                save_file(tensors, str(output_file))
                weight_map.update({str(name): filename for name in tensors})
                total_size += sum(t.element_size() * t.numel() for t in tensors.values())
                completed_shards.append(filename)
                _write_resume_manifest(
                    dst, resume_identity, completed_shards, previous_files=previous_resume_files
                )
            else:
                # Auxiliary-only shards disappear once dense weights are emitted elsewhere.
                LOG.debug("Skipping empty output shard '%s' after dequantization", filename)
            pb.subtitle(filename).next().draw()
        if fusion_collector is not None:
            fusion_collector.finish()
    finally:
        if fusion_collector is not None:
            fusion_collector.close()
        if tensor_lookup is not None:
            tensor_lookup.close()
        pb.close()

    if index is not None:
        new_index = dict(index)
    else:
        new_index = {}
    metadata = dict(new_index.get("metadata", {}))
    metadata["total_size"] = total_size
    new_index["metadata"] = metadata
    new_index["weight_map"] = weight_map
    write_json(dst / "model.safetensors.index.json", new_index)

    # Publish the new layout first, then drop the files only the previous one
    # used. Deleting after the index exists means an interrupted rebuild keeps
    # the old files instead of losing them before the new export is complete.
    output_root = dst.resolve()
    for stale_name in sorted(previous_resume_files - set(completed_shards)):
        stale_path = output_root / stale_name
        if stale_path.resolve().is_relative_to(output_root) and stale_path.is_file():
            stale_path.unlink()
            LOG.info(
                "Removed stale export shard `%s` left by the previous layout", stale_name
            )

    # Clear pending cleanup only after the replacement layout is published
    # and stale shards are gone. This also records auxiliary-only exports.
    _write_resume_manifest(dst, resume_identity, completed_shards)

    new_config = dict(config)
    from .mimo import is_mimo_mixed_source

    if is_mimo_mixed_source(config):
        new_config["mimo_mtp_source_quantization_config"] = quant_cfg
    new_config.pop("quantization_config", None)
    new_config.pop("torch_dtype", None)
    new_config["dtype"] = str(dtype).split(".")[-1]
    write_json(dst / "config.json", new_config)

    skip_files = (
        set(files)
        | {"config.json", "model.safetensors.index.json"}
        | _DENSE_OUTPUT_EXCLUDED_FILES
    )
    copy_aux_files(src, dst, skip_files, dirs_exist_ok=resume)
