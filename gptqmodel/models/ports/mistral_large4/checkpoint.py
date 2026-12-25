# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint boundary translation for the Mistral Large 4 port."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Mapping

import torch

from gptqmodel.weight_loader import CheckpointSession, safe_open

from ..runtime.checkpoint import WeightRenaming


IGNORED_PREFIXES = ("mtp_dspark.",)
FP8_BLOCK_SIZE = 128
_FP8_DTYPE = torch.float8_e4m3fn


def is_ignored_checkpoint_key(name: str) -> bool:
    return name.startswith(IGNORED_PREFIXES)


def _is_fp8_dtype(dtype) -> bool:
    return dtype == _FP8_DTYPE


def _expected_scale_shape(shape: tuple[int, ...]) -> tuple[int, ...]:
    if len(shape) == 2:
        rows, cols = shape
        return (
            (rows + FP8_BLOCK_SIZE - 1) // FP8_BLOCK_SIZE,
            (cols + FP8_BLOCK_SIZE - 1) // FP8_BLOCK_SIZE,
        )
    if len(shape) == 3:
        experts, rows, cols = shape
        return (
            experts,
            (rows + FP8_BLOCK_SIZE - 1) // FP8_BLOCK_SIZE,
            (cols + FP8_BLOCK_SIZE - 1) // FP8_BLOCK_SIZE,
        )
    raise ValueError(f"FP8 weights must be rank 2 or 3, got shape {shape}")


def _scale_suffix(key: str) -> str | None:
    if key.endswith(".qscale_weight"):
        return "qscale_weight"
    if key.endswith(".weight_scale_inv"):
        return "weight_scale_inv"
    return None


def _owner_candidates_for_scale(key: str) -> tuple[str, ...]:
    if key.endswith(".qscale_weight"):
        base = key[: -len(".qscale_weight")]
    elif key.endswith(".weight_scale_inv"):
        base = key[: -len(".weight_scale_inv")]
    else:
        return ()
    return (base + ".weight", base)


def _scale_keys_for_weight(key: str) -> tuple[str, ...]:
    if key.endswith(".weight"):
        base = key[: -len(".weight")]
        return (base + ".qscale_weight", base + ".weight_scale_inv")
    return (key + ".qscale_weight", key + ".weight_scale_inv")


def _validate_fp8_entries(entries: Mapping[str, tuple[object, tuple[int, ...]]]) -> dict[str, str]:
    """Validate the FP8 inventory and return ``weight key -> scale key``."""

    scale_keys = {name for name in entries if _scale_suffix(name) is not None and not is_ignored_checkpoint_key(name)}
    fp8_weights = {
        name
        for name, (dtype, _shape) in entries.items()
        if not is_ignored_checkpoint_key(name) and _is_fp8_dtype(dtype)
    }
    mapping: dict[str, str] = {}
    for scale_key in sorted(scale_keys):
        dtype, shape = entries[scale_key]
        owner = None
        for candidate in _owner_candidates_for_scale(scale_key):
            if candidate in entries:
                owner = candidate
                break
        if owner is None:
            raise ValueError(f"FP8 scale {scale_key} has no matching weight payload")
        owner_dtype, owner_shape = entries[owner]
        if not _is_fp8_dtype(owner_dtype):
            raise ValueError(f"FP8 scale {scale_key} belongs to non-FP8 weight {owner}")
        if dtype != torch.float32:
            raise ValueError(f"FP8 scale {scale_key} must be FP32, got {dtype}")
        expected = _expected_scale_shape(owner_shape)
        if tuple(shape) != expected:
            raise ValueError(
                f"FP8 scale {scale_key} shape {tuple(shape)} does not match weight shape "
                f"{tuple(owner_shape)}; expected {expected}"
            )
        if owner in mapping and mapping[owner] != scale_key:
            raise ValueError(f"FP8 weight {owner} has multiple scales")
        mapping[owner] = scale_key
    for weight in sorted(fp8_weights):
        if weight not in mapping:
            raise ValueError(f"Missing FP8 scale for weight {weight}")
    for name, (dtype, shape) in entries.items():
        if is_ignored_checkpoint_key(name) or name in fp8_weights or name in scale_keys:
            continue
        if any(candidate in scale_keys for candidate in _scale_keys_for_weight(name)):
            raise ValueError(f"FP8 scale declared for non-FP8 weight {name} ({dtype}, {shape})")
    return mapping


def _inventory_from_session(session: CheckpointSession) -> dict[str, tuple[object, tuple[int, ...]]]:
    entries: dict[str, tuple[object, tuple[int, ...]]] = {}
    for name in session.weight_map:
        ref = session.ref(name)
        entries[name] = (ref.dtype, tuple(ref.shape))
    return entries


def _checkpoint_session(path: str, *, subfolder: str | None = None) -> CheckpointSession | None:
    target = os.fspath(path)
    if subfolder:
        target = os.path.join(target, subfolder)
    if os.path.isdir(target):
        preferred = os.path.join(target, "consolidated.safetensors.index.json")
        try:
            if os.path.isfile(preferred):
                return CheckpointSession(target, checkpoint_file=preferred)
            return CheckpointSession(target)
        except (OSError, ValueError):
            return None
    if os.path.isfile(target):
        if not target.endswith(".safetensors") and not target.endswith(".index.json"):
            return _checkpoint_session(os.path.dirname(target) or ".", subfolder=subfolder)
        try:
            return CheckpointSession(os.path.dirname(target) or ".", checkpoint_file=target)
        except (OSError, ValueError):
            return None
    return None


def _inventory(path: str, *, subfolder: str | None = None) -> dict[str, tuple[object, tuple[int, ...]]] | None:
    session = _checkpoint_session(path, subfolder=subfolder)
    if session is None:
        return None
    return _inventory_from_session(session)


def checkpoint_has_fp8(path: str, *, subfolder: str | None = None) -> bool:
    entries = _inventory(path, subfolder=subfolder)
    if not entries:
        return False
    return any(
        _is_fp8_dtype(dtype) or _scale_suffix(name) is not None
        for name, (dtype, _shape) in entries.items()
        if not is_ignored_checkpoint_key(name)
    )


def annotate_config_fp8(config, path: str, *, subfolder: str | None = None) -> None:
    entries = _inventory(path, subfolder=subfolder)
    if not entries:
        return
    mapping = _validate_fp8_entries(entries)
    if not mapping:
        return
    existing = getattr(config, "quantization_config", None)
    payload = dict(existing) if isinstance(existing, Mapping) else {}
    payload.update(_fp8_quantization_payload())
    config.quantization_config = payload


def _fp8_quantization_payload() -> dict[str, object]:
    return {
        "quant_method": "fp8",
        "format": "e4m3",
        "fmt": "e4m3",
        "weight_block_size": [FP8_BLOCK_SIZE, FP8_BLOCK_SIZE],
        "weight_scale_method": "block",
        "activation_scheme": "dynamic",
        "weight_scale_semantics": "multiplier",
    }


def fp8_quantization_config(
    path: str,
    *,
    subfolder: str | None = None,
) -> dict[str, object] | None:
    """Validated FP8 quantization metadata for a publisher inventory."""

    entries = _inventory(path, subfolder=subfolder)
    if not entries:
        return None
    mapping = _validate_fp8_entries(entries)
    if not mapping:
        return None
    return _fp8_quantization_payload()


def create_checkpoint_shadow(
    path: str | os.PathLike,
    *,
    subfolder: str | None = None,
    quantization_config: Mapping[str, object] | None = None,
) -> str | None:
    """Build a temporary link view of a local checkpoint directory.

    The shadow exposes the publisher ``consolidated.safetensors.index.json``
    under the runtime's conventional ``model.safetensors.index.json`` name and
    optionally merges normalized FP8 metadata into ``config.json`` without
    modifying the source checkpoint.
    """

    root = os.fspath(path)
    source = os.path.join(root, subfolder) if subfolder else root
    if not os.path.isdir(source):
        return None
    shadow = tempfile.mkdtemp(
        prefix="ml4-shadow-",
        dir=os.path.dirname(os.path.abspath(source)),
    )
    try:
        for entry in sorted(os.listdir(source)):
            if entry == "config.json":
                continue
            _link_shadow_entry(
                os.path.join(source, entry), os.path.join(shadow, entry)
            )
        config_path = os.path.join(source, "config.json")
        if os.path.isfile(config_path):
            with open(config_path, encoding="utf-8") as handle:
                payload = json.load(handle)
            if quantization_config:
                merged = dict(payload.get("quantization_config") or {})
                merged.update(quantization_config)
                payload["quantization_config"] = merged
            with open(os.path.join(shadow, "config.json"), "w", encoding="utf-8") as handle:
                json.dump(payload, handle)
        consolidated = os.path.join(shadow, "consolidated.safetensors.index.json")
        if os.path.isfile(consolidated):
            target_index = os.path.join(shadow, "model.safetensors.index.json")
            if os.path.lexists(target_index):
                os.remove(target_index)
            _link_shadow_entry(
                consolidated,
                target_index,
            )
        return shadow
    except Exception:
        shutil.rmtree(shadow, ignore_errors=True)
        raise


def _link_shadow_entry(source: str, target: str) -> None:
    if os.path.isdir(source) and not os.path.islink(source):
        os.makedirs(target, exist_ok=True)
        for entry in os.listdir(source):
            _link_shadow_entry(
                os.path.join(source, entry), os.path.join(target, entry)
            )
        return
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def checkpoint_config_has_fp8_block(source_dir: str) -> bool:
    config_path = os.path.join(source_dir, "config.json")
    if not os.path.isfile(config_path):
        return False
    try:
        with open(config_path, encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, ValueError):
        return False
    quant = payload.get("quantization_config")
    if not isinstance(quant, Mapping):
        return False
    method = quant.get("quant_method", quant.get("method", quant.get("quant_format")))
    if str(method or "").strip().lower() != "fp8":
        return False
    block = quant.get("weight_block_size")
    if list(block or ()) != [FP8_BLOCK_SIZE, FP8_BLOCK_SIZE]:
        return False
    scale_method = str(quant.get("weight_scale_method") or "block").strip().lower()
    if scale_method != "block":
        return False
    semantics = str(quant.get("weight_scale_semantics") or "multiplier").strip().lower()
    return semantics == "multiplier"


def checkpoint_config_needs_fp8_shadow(
    path: str | os.PathLike,
    *,
    subfolder: str | None = None,
) -> bool:
    root = os.fspath(path)
    source = os.path.join(root, subfolder) if subfolder else root
    if not os.path.isdir(source):
        return False
    if checkpoint_config_has_fp8_block(source):
        return False
    return fp8_quantization_config(root, subfolder=subfolder) is not None


def remove_checkpoint_shadow(path: str | None) -> None:
    if path:
        shutil.rmtree(path, ignore_errors=True)


def _decode_fp8_blocked(weight: torch.Tensor, scale: torch.Tensor, *, target_dtype, name: str) -> torch.Tensor:
    if not _is_fp8_dtype(weight.dtype):
        raise ValueError(f"{name}: expected E4M3 FP8 weight, got {weight.dtype}")
    if scale.dtype != torch.float32:
        raise ValueError(f"{name}: expected FP32 scale grid, got {scale.dtype}")
    if not torch.isfinite(scale).all() or bool((scale <= 0).any()):
        raise ValueError(f"{name}: FP8 scale grid must contain finite positive values")
    if weight.ndim == 2:
        rows, cols = weight.shape
        expected = _expected_scale_shape(tuple(weight.shape))
        if tuple(scale.shape) != expected:
            raise ValueError(
                f"{name}: scale shape {tuple(scale.shape)} does not match expected {expected}"
            )
        blocks_r = scale.shape[0]
        result = torch.empty((rows, cols), dtype=target_dtype, device=weight.device)
        for block_row in range(blocks_r):
            start = block_row * FP8_BLOCK_SIZE
            stop = min(rows, start + FP8_BLOCK_SIZE)
            column_scale = scale[block_row].to(device=weight.device).repeat_interleave(FP8_BLOCK_SIZE)[:cols]
            tile = weight[start:stop].float() * column_scale.unsqueeze(0)
            result[start:stop] = tile.to(target_dtype)
        return result
    if weight.ndim == 3:
        experts, rows, cols = weight.shape
        if scale.ndim != 3 or tuple(scale.shape) != _expected_scale_shape(tuple(weight.shape)):
            raise ValueError(
                f"{name}: fused FP8 scale shape {tuple(scale.shape)} does not match weight shape "
                f"{tuple(weight.shape)}"
            )
        result = torch.empty((experts, rows, cols), dtype=target_dtype, device=weight.device)
        for expert in range(experts):
            result[expert] = _decode_fp8_blocked(
                weight[expert],
                scale[expert],
                target_dtype=target_dtype,
                name=f"{name}[{expert}]",
            )
        return result
    raise ValueError(f"{name}: unsupported FP8 weight rank {weight.ndim}")


def _read_tensors_from_files(files: list[str]) -> dict[str, torch.Tensor]:
    state: dict[str, torch.Tensor] = {}
    for file in files:
        with safe_open(file, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                if is_ignored_checkpoint_key(key):
                    continue
                state[key] = handle.get_tensor(key)
    return state


def read_checkpoint_tensors(files: list[str]) -> dict[str, torch.Tensor]:
    """Read every non-ignored tensor from local safetensors shards."""

    return _read_tensors_from_files(files)


def resolve_consolidated_index(
    path: str | os.PathLike | None,
    *,
    subfolder: str | None = None,
) -> tuple[str | None, str | None]:
    """Return ``(index path, config directory)`` for a publisher checkpoint."""

    if path is None:
        return None, None
    target = os.fspath(path)
    if subfolder:
        target = os.path.join(target, subfolder)
    if os.path.isdir(target):
        candidate = os.path.join(target, "consolidated.safetensors.index.json")
        if os.path.isfile(candidate):
            return candidate, target
        return None, target
    if os.path.isfile(target) and os.path.basename(target) == "consolidated.safetensors.index.json":
        return target, os.path.dirname(target) or "."
    return None, target


def decode_checkpoint_state_dict(
    state_dict: Mapping[str, torch.Tensor],
    *,
    target_dtype: torch.dtype,
) -> dict[str, torch.Tensor]:
    """Decode FP8 storage and normalize released keys to the canonical dense layout."""

    entries = {
        name: (tensor.dtype, tuple(tensor.shape))
        for name, tensor in state_dict.items()
        if not is_ignored_checkpoint_key(name)
    }
    mapping = _validate_fp8_entries(entries)
    decoded: dict[str, torch.Tensor] = {}
    for name, tensor in state_dict.items():
        if is_ignored_checkpoint_key(name) or _scale_suffix(name) is not None:
            continue
        scale_key = mapping.get(name)
        if scale_key is not None:
            decoded[name] = _decode_fp8_blocked(
                tensor,
                state_dict[scale_key],
                target_dtype=target_dtype,
                name=name,
            )
        else:
            decoded[name] = tensor
    return from_external_state_dict(decoded, keep_mtp=False)


def checkpoint_index_has_fp8(files: list[str]) -> bool:
    from gptqmodel.weight_loader import CheckpointIndex

    index = CheckpointIndex(files)
    for name in index.keys():
        if is_ignored_checkpoint_key(str(name)):
            continue
        ref = index.refs[str(name)]
        if _is_fp8_dtype(ref.dtype) or _scale_suffix(str(name)) is not None:
            return True
    return False


def checkpoint_state_has_fp8(state_dict: Mapping[str, torch.Tensor]) -> bool:
    for name, tensor in state_dict.items():
        if is_ignored_checkpoint_key(str(name)):
            continue
        if _is_fp8_dtype(tensor.dtype) or _scale_suffix(str(name)) is not None:
            return True
    return False


def _text_suffix_load(name: str, *, defused_experts: bool) -> str:
    rules = (
        ("attention_norm.", "input_layernorm."),
        ("ffn_norm.", "post_attention_layernorm."),
        ("attention.wq.", "self_attn.q."),
        ("attention.wo.", "self_attn.out."),
        ("attention.wkv_a_with_mqa.", "self_attn.kv_a_proj_with_mqa."),
        ("attention.kv_a_norm.", "self_attn.kv_a_layernorm."),
        ("attention.wkv_b.", "self_attn.kv_b_proj."),
        ("attention.ssmax_scaling.s", "self_attn.softmax_scaling.scale"),
        ("attention.ssmax_scaling.b", "self_attn.softmax_scaling.bias"),
        ("attention.indexer.wq_b.", "self_attn.indexer.q."),
        ("attention.indexer.wk.", "self_attn.indexer.k."),
        ("attention.indexer.ssmax_scaling.s", "self_attn.indexer.softmax_scaling.scale"),
        ("attention.indexer.ssmax_scaling.b", "self_attn.indexer.softmax_scaling.bias"),
        ("attention.indexer.", "self_attn.indexer."),
        ("attention.", "self_attn."),
        ("feed_forward.w1.", "mlp.gate."),
        ("feed_forward.w3.", "mlp.up."),
        ("feed_forward.w2.", "mlp.down."),
        ("shared_experts.w1.", "mlp.shared_experts.gate."),
        ("shared_experts.w3.", "mlp.shared_experts.up."),
        ("shared_experts.w2.", "mlp.shared_experts.down."),
        ("gate.", "mlp.router."),
        ("experts.", "mlp.experts."),
    )
    result = name
    for source, target in rules:
        if source in result:
            result = result.replace(source, target, 1)
            break
    if defused_experts and ".mlp.experts." in result:
        head, _, tail = result.partition(".mlp.experts.")
        expert, dot, leaf = tail.partition(".")
        if dot and expert.isdigit():
            for source, target in (("w1.", "gate."), ("w3.", "up."), ("w2.", "down.")):
                if leaf.startswith(source):
                    leaf = target + leaf[len(source):]
                    break
            result = f"{head}.mlp.experts.{expert}.{leaf}"
    return result


def _vision_suffix_load(name: str) -> str:
    rules = (
        ("attention_norm.", "input_layernorm."),
        ("ffn_norm.", "post_attention_layernorm."),
        ("attention.wq.", "self_attn.q."),
        ("attention.wk.", "self_attn.k."),
        ("attention.wv.", "self_attn.v."),
        ("attention.wo.", "self_attn.out."),
        ("feed_forward.w1.", "mlp.gate."),
        ("feed_forward.w3.", "mlp.up."),
        ("feed_forward.w2.", "mlp.down."),
    )
    for source, target in rules:
        if source in name:
            return name.replace(source, target, 1)
    return name


def _external_to_runtime(name: str, *, defused_experts: bool) -> str:
    if is_ignored_checkpoint_key(name):
        return name
    if name.endswith(".qscale_weight"):
        name = name[: -len(".qscale_weight")] + ".weight_scale_inv"
    if name.startswith(("model.", "lm_head.")):
        return name
    result = name
    top_rules = (
        ("output.", "lm_head."),
        ("tok_embeddings.", "model.language_model.token_embedding."),
        ("norm.", "model.language_model.norm."),
        ("lerope.", "model.language_model.rotary_emb."),
        ("vision_encoder.patch_conv.", "model.vision_tower.patch_embedding."),
        ("vision_encoder.ln_pre.", "model.vision_tower.input_layernorm."),
        ("vision_encoder.transformer.layers.", "model.vision_tower.layers."),
        ("pre_mm_projector_norm.", "model.multi_modal_projector.norm."),
        ("patch_merger.", "model.multi_modal_projector.patch_merger."),
        ("vision_language_adapter.w_in.", "model.multi_modal_projector.linear_1."),
        ("vision_language_adapter.w_out.", "model.multi_modal_projector.linear_2."),
        ("layers.", "model.language_model.layers."),
    )
    for source, target in top_rules:
        if result.startswith(source):
            result = target + result[len(source):]
            break
    if result.startswith("model.vision_tower.layers."):
        prefix = "model.vision_tower.layers."
        result = prefix + _vision_suffix_load(result[len(prefix):])
    elif result.startswith("model.language_model.layers."):
        prefix = "model.language_model.layers."
        result = prefix + _text_suffix_load(result[len(prefix):], defused_experts=defused_experts)
    return result


def _text_suffix_save(name: str) -> str:
    result = name
    if ".mlp.experts." in result:
        head, _, tail = result.partition(".mlp.experts.")
        expert, dot, leaf = tail.partition(".")
        if dot and expert.isdigit():
            for source, target in (("gate.", "w1."), ("up.", "w3."), ("down.", "w2.")):
                if leaf.startswith(source):
                    leaf = target + leaf[len(source):]
                    break
            result = f"{head}.mlp.experts.{expert}.{leaf}"
    rules = (
        ("self_attn.softmax_scaling.scale", "attention.ssmax_scaling.s"),
        ("self_attn.softmax_scaling.bias", "attention.ssmax_scaling.b"),
        ("self_attn.q.", "attention.wq."),
        ("self_attn.out.", "attention.wo."),
        ("self_attn.kv_a_proj_with_mqa.", "attention.wkv_a_with_mqa."),
        ("self_attn.kv_a_layernorm.", "attention.kv_a_norm."),
        ("self_attn.kv_b_proj.", "attention.wkv_b."),
        ("self_attn.indexer.q.", "attention.indexer.wq_b."),
        ("self_attn.indexer.k.", "attention.indexer.wk."),
        ("self_attn.indexer.softmax_scaling.scale", "attention.indexer.ssmax_scaling.s"),
        ("self_attn.indexer.softmax_scaling.bias", "attention.indexer.ssmax_scaling.b"),
        ("self_attn.indexer.", "attention.indexer."),
        ("mlp.shared_experts.gate.", "shared_experts.w1."),
        ("mlp.shared_experts.up.", "shared_experts.w3."),
        ("mlp.shared_experts.down.", "shared_experts.w2."),
        ("mlp.router.", "gate."),
        ("mlp.experts.", "experts."),
        ("mlp.gate.", "feed_forward.w1."),
        ("mlp.up.", "feed_forward.w3."),
        ("mlp.down.", "feed_forward.w2."),
        ("input_layernorm.", "attention_norm."),
        ("post_attention_layernorm.", "ffn_norm."),
    )
    for source, target in rules:
        if source in result:
            result = result.replace(source, target, 1)
            break
    return result


def _vision_suffix_save(name: str) -> str:
    rules = (
        ("self_attn.q.", "attention.wq."),
        ("self_attn.k.", "attention.wk."),
        ("self_attn.v.", "attention.wv."),
        ("self_attn.out.", "attention.wo."),
        ("mlp.gate.", "feed_forward.w1."),
        ("mlp.up.", "feed_forward.w3."),
        ("mlp.down.", "feed_forward.w2."),
        ("input_layernorm.", "attention_norm."),
        ("post_attention_layernorm.", "ffn_norm."),
    )
    for source, target in rules:
        if source in name:
            return name.replace(source, target, 1)
    return name


def _runtime_to_external(name: str) -> str:
    result = name
    if result.endswith(".weight_scale_inv"):
        result = result[: -len(".weight_scale_inv")] + ".qscale_weight"
    if result.startswith("model.vision_tower.layers."):
        prefix = "model.vision_tower.layers."
        return "vision_encoder.transformer.layers." + _vision_suffix_save(result[len(prefix):])
    top_rules = (
        ("model.vision_tower.patch_embedding.", "vision_encoder.patch_conv."),
        ("model.vision_tower.input_layernorm.", "vision_encoder.ln_pre."),
        ("model.multi_modal_projector.norm.", "pre_mm_projector_norm."),
        ("model.multi_modal_projector.patch_merger.", "patch_merger."),
        ("model.multi_modal_projector.linear_1.", "vision_language_adapter.w_in."),
        ("model.multi_modal_projector.linear_2.", "vision_language_adapter.w_out."),
        ("model.language_model.token_embedding.", "tok_embeddings."),
        ("model.language_model.norm.", "norm."),
        ("model.language_model.rotary_emb.", "lerope."),
        ("lm_head.", "output."),
    )
    for source, target in top_rules:
        if result.startswith(source):
            return target + result[len(source):]
    prefix = "model.language_model.layers."
    if result.startswith(prefix):
        return "layers." + _text_suffix_save(result[len(prefix):])
    return result


def mistral_large4_checkpoint_key_for_load(name: str) -> str:
    """Map a released key to the canonical runtime path used by lazy shells."""
    return _external_to_runtime(name, defused_experts=True)


def mistral_large4_checkpoint_key_for_save(name: str) -> str:
    """Map a canonical/defused runtime path back to the released spelling."""
    return _runtime_to_external(name)


checkpoint_key_for_lazy_load = mistral_large4_checkpoint_key_for_load


class _ExternalToRuntimeRenaming(WeightRenaming):
    def __init__(self):
        super().__init__(source_patterns=r"^.*$", target_patterns=r"^.*$")

    def rename_source_key(self, source_key: str):
        renamed = _external_to_runtime(source_key, defused_experts=False)
        if renamed == source_key:
            return source_key, None
        self._was_used = True
        return renamed, r"^.*$"

    def reverse_transform(self):
        return _RuntimeToExternalRenaming()


class _RuntimeToExternalRenaming(WeightRenaming):
    def __init__(self):
        super().__init__(source_patterns=r"^.*$", target_patterns=r"^.*$")

    def rename_source_key(self, source_key: str):
        renamed = _runtime_to_external(source_key)
        if renamed == source_key:
            return source_key, None
        self._was_used = True
        return renamed, r"^.*$"

    def reverse_transform(self):
        return _ExternalToRuntimeRenaming()


def checkpoint_mapping() -> list[WeightRenaming]:
    """Ordered checkpoint renames for eager loading into the fused model."""
    return [_ExternalToRuntimeRenaming()]


def to_external_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    result = {}
    for name, tensor in state_dict.items():
        if is_ignored_checkpoint_key(name):
            continue
        if ".mlp.experts.gate_up_proj" in name:
            base = name.split(".mlp.experts.", 1)[0]
            external_base = base.removeprefix("model.language_model.")
            for expert in range(tensor.shape[0]):
                inner = tensor.shape[1] // 2
                result[f"{external_base}.experts.{expert}.w1.weight"] = tensor[expert, :inner].clone()
                result[f"{external_base}.experts.{expert}.w3.weight"] = tensor[expert, inner:].clone()
            continue
        if ".mlp.experts.down_proj" in name:
            base = name.split(".mlp.experts.", 1)[0]
            external_base = base.removeprefix("model.language_model.")
            for expert in range(tensor.shape[0]):
                result[f"{external_base}.experts.{expert}.w2.weight"] = tensor[expert].clone()
            continue
        result[_runtime_to_external(name)] = tensor
    return result


def from_external_state_dict(
    state_dict: dict[str, torch.Tensor],
    *,
    keep_mtp: bool = False,
) -> dict[str, torch.Tensor]:
    result = {}
    expert_parts: dict[str, dict[str, dict[int, torch.Tensor]]] = {}
    for name, tensor in state_dict.items():
        if is_ignored_checkpoint_key(name) and not keep_mtp:
            continue
        if is_ignored_checkpoint_key(name):
            result[name] = tensor
            continue
        runtime = _external_to_runtime(name, defused_experts=False)
        if ".mlp.experts." in runtime:
            prefix = runtime[: runtime.index(".mlp.experts.")]
            tail = runtime[runtime.index(".mlp.experts.") + len(".mlp.experts.") :]
            expert, _, leaf = tail.partition(".")
            if expert.isdigit() and leaf in ("w1.weight", "w3.weight", "w2.weight"):
                expert_parts.setdefault(prefix, {}).setdefault(leaf, {})[int(expert)] = tensor
                continue
        result[runtime] = tensor
    for prefix, parts in expert_parts.items():
        gates = parts.get("w1.weight")
        ups = parts.get("w3.weight")
        downs = parts.get("w2.weight")
        if not gates or not ups or not downs:
            raise ValueError(f"Missing expert projections for {prefix}")
        indices = sorted(gates)
        if indices != sorted(ups) or indices != sorted(downs):
            raise ValueError(f"Mismatched expert indices for {prefix}")
        result[f"{prefix}.mlp.experts.gate_up_proj"] = torch.stack(
            [torch.cat((gates[i], ups[i]), dim=0) for i in indices], dim=0
        )
        result[f"{prefix}.mlp.experts.down_proj"] = torch.stack(
            [downs[i] for i in indices], dim=0
        )
    return result


__all__ = [
    "IGNORED_PREFIXES",
    "annotate_config_fp8",
    "checkpoint_has_fp8",
    "checkpoint_config_has_fp8_block",
    "checkpoint_config_needs_fp8_shadow",
    "checkpoint_index_has_fp8",
    "checkpoint_mapping",
    "checkpoint_state_has_fp8",
    "checkpoint_key_for_lazy_load",
    "create_checkpoint_shadow",
    "decode_checkpoint_state_dict",
    "fp8_quantization_config",
    "from_external_state_dict",
    "is_ignored_checkpoint_key",
    "mistral_large4_checkpoint_key_for_load",
    "mistral_large4_checkpoint_key_for_save",
    "read_checkpoint_tensors",
    "remove_checkpoint_shadow",
    "resolve_consolidated_index",
    "to_external_state_dict",
]
