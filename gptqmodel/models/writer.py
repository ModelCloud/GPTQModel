# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from __future__ import annotations

import copy
import csv
import json
import os
import shutil
import stat
import tempfile
import uuid
from dataclasses import replace
from os.path import isfile, join
from typing import Any, Dict, List, Optional, Sequence, Union

import pcre
import torch

from gptqmodel.kernel_capabilities import KERNEL_FEATURE
from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_leaf

from .._quant_methods import (
    REFUSED_HF_QUANT_METHODS,
    SINQ_EXPORT_QUANT_METHOD,
    refused_hf_load_remedy,
)
from ..adapter.adapter import HF_ADAPTER_FILE_NAME, HF_ADAPTER_WEIGHT_KEY_PREFIX, Lora
from ..adapter.peft import LoraConfig
from ..nn_modules.qlinear import (
    BaseQuantLinear,
    GPTQQuantLinear,
    checkpoint_qzeros_layout,
)
from ..nn_modules.qlinear._fused_train_state import QZEROS_FORMAT_BUFFER
from ..quantization.config import (
    FORMAT,
    GGUF_EXPORT_QUANT_METHOD,
    META_FIELD_ACT_GROUP_AWARE,
    META_FIELD_ASTRO_ENABLED,
    META_FIELD_DAMP_AUTO_INCREMENT,
    META_FIELD_DAMP_PERCENT,
    META_FIELD_EMBEDDING_MODULES,
    META_FIELD_EXPORT_ID,
    META_FIELD_FOEM_ENABLED,
    META_FIELD_GPTAQ_ENABLED,
    META_FIELD_JOINTQ_ENABLED,
    META_FIELD_MAGR_ENABLED,
    META_FIELD_MSE,
    META_FIELD_OSAQ_ENABLED,
    META_FIELD_QRONOS_ENABLED,
    META_FIELD_QUANTIZER,
    META_FIELD_RESCOMP_ENABLED,
    META_FIELD_STATIC_GROUPS,
    META_FIELD_TRUE_SEQUENTIAL,
    META_FIELD_URI,
    META_QUANTIZER_GPTQMODEL,
    META_VALUE_URI,
    METHOD,
    MIN_VERSION_WITH_V2,
    GPTQConfig,
    MSEConfig,
    _uses_signed_grid,
    resolve_quant_format,
)
from ..reshard import ShardConfig, _detect_layer_prefixes
from ..utils.backend import BACKEND
from ..utils.checkpoint_paths import (
    CheckpointPathError,
    assert_auxiliary_copy_allowed,
    resolve_checkpoint_path,
    validate_relative_checkpoint_path,
)
from ..utils.checkpoint_state import checkpoint_serialization
from ..utils.exllamav3 import build_exllamav3_tensor_storage
from ..utils.host import to_cpu
from ..utils.loading import (
    get_config_dtype,
    is_package_native_config_type,
    load_model_config,
    resolve_trust_remote_code,
    sanitize_generation_config_file,
)
from ..utils.logger import setup_logger
from ..utils.model import (
    FUSED_PROJECTION_UNITS,
    MODALITY,
    OffloadTensorRef,
    TensorSource,
    _atomic_shard_path,
    _checkpoint_tensor_keys,
    _converted_safetensors_names,
    _existing_shard_matches,
    _physical_shard_identity,
    _validate_offload_sources_outside_save_dir,
    convert_loaded_qzeros_for_format_change,
    copy_py_files,
    find_modules,
    get_model_files_size,
    get_module,
    get_module_by_name,
    get_state_dict_for_save,
    load_weights,
    make_quant,
    resolve_resave_format_conversion,
    streaming_state_dict_to_shards,
)
from ..utils.model_dequant import (
    VPTQ_WEIGHT_SHAPES_FILE,
    _correct_gptq_v1_qzeros,
    _correct_legacy_int3_qzeros,
    _revert_gptq_v1_qzeros_correction,
)
from ..utils.remote_code import custom_object_save
from ..utils.safe import safetensors_save_file as save_file
from ..utils.tied_weights import (
    lm_head_is_tied,
    retie_tied_weights,
    word_embeddings_tied,
)
from ..utils.torch import torch_empty_cache
from ..version import __version__
from ..weight_loader import Placement, safe_open  # targeted mmaps, never a whole shard
from ..weight_loader.source import materialize_all_meta_from_source, materialize_submodule_from_source
from ._const import DEVICE
from .ports.native.auto import get_tokenizer_config
from .ports.runtime import (
    DecisionConfig,
    FeatureExtractionMixin,
    ImageProcessingMixin,
    TokenizersBackend,
    is_processor,
)


log = setup_logger()

PROCESS_LOG_NAME = "process"
PROCESS_LOG_LAYER = "layer"
PROCESS_LOG_MODULE = "module"
QUANT_LOG_LOSS = "loss"
QUANT_LOG_LOSS_KIND = "loss_kind"
QUANT_LOG_NSAMPLES = "samples"
QUANT_LOG_DAMP = "damp"
PROCESS_LOG_TIME = "time"
PROCESS_LOG_FWD_TIME = "fwd_time"
PROCESS_USED_MEMORY = "(v)ram"

EORA_DEFAULT_FILE = "eora.safetensors"


_QUANTIZED_TENSOR_SUFFIXES = (
    "qweight",
    "qzeros",
    "scales",
    "g_idx",
    "qscale",
    "qzero",
    "weight_scale_inv",
    "weight_scale",
    "weight_bias",
    "weight_scb",
    "suh",
    "svh",
    "s_group",
    "s_channel",
    "theta",
    "channel_scales",
    "BH",
    "pre_scale",
    "cdquant_codes",
    "cdquant_scales",
    "cdquant_offsets",
    "kronq_codes",
    "kronq_scale",
    "kronq_zero",
    "kronq_gid",
    "kronq_input_mul",
    "kronq_output_mul",
    "owq_qweight",
    "owq_scales",
    "owq_zeros",
    "owq_weak_weight",
    "owq_weak_indices",
    "mixllm_w4_codes",
    "mixllm_w4_scales",
    "mixllm_w4_zeros",
    "mixllm_w8_codes",
    "mixllm_w8_scales",
    "mixllm_w4_indices",
    "mixllm_w8_indices",
    "quik_qweight",
    "quik_scales",
    "quik_kept_weight",
    "quik_perm",
    "quik_inv_perm",
    "quik_rows_sum",
    "squeezellm_qweight",
    "squeezellm_codebook",
    "squeezellm_rows",
    "squeezellm_cols",
    "squeezellm_vals",
    "spqr_qweight",
    "spqr_group_codes",
    "spqr_ss",
    "spqr_zs",
    "spqr_sz",
    "spqr_zz",
    "spqr_rows",
    "spqr_cols",
    "spqr_vals",
    "slim_codes",
    "slim_bits",
    "slim_scales",
    "slim_zeros",
    "recast_codes",
    "recast_scales",
    "recast_zeros",
    "aq_codes",
    "aq_scales",
    "aq_zeros",
    "aq_inverse",
    "aq_shift",
    "aq_bias",
    "fq_codes",
    "fq_scales",
    "fq_left",
    "fq_right",
    "fq_diag",
    "fq_act_clip",
    "dq_codes",
    "dq_delta",
    "dq_zero",
    "dq_smooth_scale",
    "dq_perm",
    "dq_rotations",
    "rptq_codes",
    "rptq_scales",
    "rptq_zeros",
    "rptq_perm",
    "rptq_bounds",
    "rptq_act_scales",
    "rptq_act_zeros",
    "gptvq_indices",
    "gptvq_codebook",
    "gptvq_codebook_scale",
    "aaac_indices",
    "aaac_scales",
    "aaac_tables",
    "aaac_selection",
)


def _export_shell_key_converter(qmodel, model):
    """Return the checkpoint-to-runtime key converter for the export shell.

    The shell is built from config, so it carries the runtime (Transformers)
    module names while the checkpoint may use a legacy layout (for example the
    Transformers 4.x ``language_model.model.layers.*`` keys of a Gemma-3 VL
    checkpoint). The checkpoint loader matches tensor names verbatim, so the fill has to
    convert them the same way the native loader does (issue #4802).
    """

    from .loader import _checkpoint_key_converter

    return _checkpoint_key_converter(type(qmodel), model, to_runtime=True)


def _validate_export_shell_quantized_slots(model, checkpoint, key_converter=None):
    """Fail closed when the export shell has no slot for checkpoint quant tensors.

    The shell is rebuilt from config and filled from the checkpoint. A
    quantized checkpoint tensor without a destination module means the
    shell's module tree does not match the checkpoint (the fused-expert MoE
    case before #4589). The checkpoint loader would ignore it and ``save()`` would
    publish a checkpoint missing that payload, so raise instead of writing.

    ``key_converter`` maps checkpoint names to the shell's runtime names. It is
    required for legacy layouts: a Gemma-3 VL checkpoint stores
    ``language_model.model.layers.*`` while the shell exposes
    ``model.language_model.layers.*`` (issue #4802).
    """

    checkpoint_keys = _checkpoint_tensor_keys(checkpoint, verify_shards=True)
    if checkpoint_keys is None:
        return
    if callable(key_converter):
        checkpoint_keys = {name for key in checkpoint_keys for name in _converted_safetensors_names(key, key_converter)}

    shell_keys = set(model.state_dict().keys())
    dropped = sorted(
        key
        for key in checkpoint_keys
        if key.rsplit(".", 1)[-1] in _QUANTIZED_TENSOR_SUFFIXES
        and key not in shell_keys
    )
    if not dropped:
        return

    examples = ", ".join(dropped[:8])
    raise ValueError(
        "Refusing to re-save a quantized checkpoint whose export shell has no "
        f"module for {len(dropped)} quantized tensor(s): {examples}. "
        "The rebuilt module tree does not match the checkpoint (for fused-expert "
        "MoE this means the expert shell was not defused). Saving would silently "
        "drop those tensors and write an unusable checkpoint."
    )


def _convert_checkpoint_state_dict_keys(state_dict: Dict[str, Any], key_converter) -> Dict[str, Any]:
    converted_state_dict = {}
    for name, tensor in state_dict.items():
        converted_name = key_converter(name)
        if converted_name in converted_state_dict:
            raise ValueError(f"Checkpoint key conversion produced duplicate tensor name: {converted_name}")
        if isinstance(tensor, TensorSource):
            tensor.name = converted_name
        converted_state_dict[converted_name] = tensor
    return converted_state_dict

def _normalize_metadata(meta: Optional[Dict[str, Any]]) -> Dict[str, str]:
    """Stringify caller-supplied safetensors header metadata."""

    if meta is None:
        return {}
    if not isinstance(meta, dict):
        raise TypeError("meta must be a dictionary.")
    normalized: Dict[str, str] = {}
    for key, value in meta.items():
        try:
            new_key = str(key)
            new_value = str(value)
        except Exception as exc:
            raise TypeError(
                f"meta: both keys and values must be strings and conversion failed for ({key}, {value}): {exc}"
            )
        if new_key in normalized:
            log.warn(
                f"Duplicate metadata key '{new_key}' after conversion to string; overwriting previous value."
            )
        normalized[new_key] = new_value
    return normalized


# Source-only config fields are preserved, but a live value always wins. These
# keys are excluded because they are either stripped on purpose or are fully
# regenerated for the export.
_CONFIG_MERGE_SKIP_KEYS = frozenset(
    {
        "attn_implementation",
        "_attn_implementation",
        "_attn_implementation_internal",
        "resolved_attn",
        "attention_plan",
        "quantization_config",
        "quantize_config",
    }
)


def _merge_missing_config_fields(saved: Dict[str, Any], source: Dict[str, Any]) -> None:
    """Fill keys the saved config dropped, recursively, without overriding live values."""
    for key, value in source.items():
        if key in _CONFIG_MERGE_SKIP_KEYS:
            continue
        if key == "rope_scaling" and isinstance(saved.get("rope_parameters"), dict):
            continue
        if key not in saved:
            saved[key] = value
        elif isinstance(saved[key], dict) and isinstance(value, dict):
            _merge_missing_config_fields(saved[key], value)


_PER_EXPERT_MODULE_PATTERN = pcre.compile(r"(?:^|\.)experts\.\d+\.")

_FUSED_GATE_UP = "gate_up_proj"
_RELEASED_GATE_UP_LEAVES = FUSED_PROJECTION_UNITS[_FUSED_GATE_UP]
_CANONICAL_GATE_UP_LEAVES = tuple(
    canonicalize_checkpoint_leaf(f"mlp.{leaf}").rsplit(".", 1)[-1]
    for leaf in _RELEASED_GATE_UP_LEAVES
)


def _defuser_split_gate_up_class_names() -> frozenset:
    """Return Defuser's dense fused gate/up module classes.

    Defuser owns the list of model classes whose HF definition declares one
    fused ``gate_up_proj`` and which it rewrites into ``gate_proj``/``up_proj``.
    Reading that registry keeps this check tied to the conversion that produced
    the defused layout instead of a model list in the writer.
    """

    from gptqmodel_torch.defusing.modeling.model_patches import _STANDARD_SPLIT_GATE_UP_CLASSES

    return frozenset(path.rsplit(".", 1)[-1] for path in _STANDARD_SPLIT_GATE_UP_CLASSES)


def _defused_dense_gate_up_modules(
    model: Optional[torch.nn.Module],
) -> List[tuple[str, tuple[str, ...]]]:
    """Return defused dense MLP parents and their live split projection names."""

    if model is None:
        return []
    split_classes = _defuser_split_gate_up_class_names()
    parents = []
    for name, module in model.named_modules():
        if getattr(module, _FUSED_GATE_UP, None) is not None:
            continue
        if not (
            getattr(module, "_defuser_split_gate_up_runtime", False)
            or type(module).__name__ in split_classes
        ):
            continue
        for leaves in (_CANONICAL_GATE_UP_LEAVES, _RELEASED_GATE_UP_LEAVES):
            if all(leaf in module._modules and module._modules[leaf] is not None for leaf in leaves):
                parents.append((name, leaves))
                break
    return parents


def _has_per_expert_quantized_modules(model: Optional[torch.nn.Module]) -> bool:
    """Return whether ``model`` stores its experts as per-expert quantized linears."""

    if model is None:
        return False
    for name, module in model.named_modules():
        if getattr(module, "QUANT_TYPE", None) is None:
            continue
        if _PER_EXPERT_MODULE_PATTERN.search(name):
            return True
    return False


def hf_compat_warnings(
    quantization: Any,
    runtime_format: FORMAT,
    model: Optional[torch.nn.Module] = None,
) -> List[str]:
    """Return the ways this checkpoint is unsafe for a plain HF loader.

    GPT-QModel can serialize more than `transformers.AutoModelForCausalLM`
    consumes, and both gaps below are silent: HF random-initializes the missing
    `lm_head.weight` and builds uninitialized AWQ layers for excluded modules.
    Reporting them at save time is the only place the information still exists.
    """

    del runtime_format  # the caveats are format-independent
    warnings: List[str] = []
    if bool(getattr(quantization, "lm_head", False)):
        warnings.append(
            "`lm_head=True` stores the output head as quantized `lm_head.qweight` "
            "and drops `lm_head.weight`, so `AutoModelForCausalLM.from_pretrained` "
            "random-initializes the head and returns garbage logits. Load this "
            "checkpoint with `GPTQModel.load` or vLLM."
        )
    if (
        getattr(quantization, "method", None) == METHOD.AWQ
        and bool(getattr(quantization, "dynamic", None))
    ):
        warnings.append(
            "This AWQ checkpoint carries `dynamic` per-module overrides "
            "(`bits`/`group_size`). Transformers' AWQ loader builds every module "
            "from the global `bits` and `group_size`, so the overrides are "
            "ignored: on CPU the checkpoint loads with silently wrong logits and "
            "on CUDA the Marlin pack raises a qzeros shape error. Load this "
            "checkpoint with `GPTQModel.load` to honor the overrides."
        )
    if (
        getattr(quantization, "method", None) == METHOD.AWQ
        and getattr(quantization, "bits", None) == 8
    ):
        warnings.append(
            "8-bit AWQ is packed in GPT-QModel's natural lane order (lane i is "
            "output column i). vLLM `awq_marlin` and AutoAWQ undo a `[0, 2, 1, 3]` "
            "interleave, so they decode these weights and zero points in the "
            "wrong order and lose accuracy silently. Load 8-bit AWQ with "
            "`GPTQModel.load`, or export 4-bit AWQ for vLLM."
        )
    if getattr(quantization, "method", None) == METHOD.GGUF:
        warnings.append(
            "Packed GGUF checkpoints are not readable by `transformers`' "
            "`GgufHfQuantizer`, which owns `quant_method: \"gguf\"` and expects a "
            "`.gguf` file. This checkpoint publishes "
            f"`quant_method: \"{GGUF_EXPORT_QUANT_METHOD}\"` so it never "
            "collides with that name. Load it with `GPTQModel.load`."
        )
    if getattr(quantization, "method", None) == METHOD.SINQ:
        warnings.append(
            "SINQ checkpoints use GPT-QModel's native GPTQ-shaped layout plus a "
            f"`sinq_scale` tensor and publish `quant_method: \"{SINQ_EXPORT_QUANT_METHOD}\"`. "
            "Transformers 5.23's `SinqHfQuantizer` owns the plain `sinq` name "
            "and expects the official `W_q`/`meta` layout, so plain Transformers "
            "cannot read this checkpoint and random-initializes every linear "
            "layer. Load it with `GPTQModel.load`."
        )
    method = getattr(quantization, "method", None)
    method_name = getattr(method, "value", method)
    if method_name == METHOD.AQLM.value:
        warnings.append(
            "AQLM checkpoints are validated with `GPTQModel.load`. Transformers' "
            "`AqlmHfQuantizer` depends on the external `aqlm` package and is not a "
            "supported loader for GPT-QModel-native AQLM checkpoints."
        )
    if method_name in REFUSED_HF_QUANT_METHODS:
        warnings.append(
            f"`quant_method: \"{method_name}\"` is a GPT-QModel-only layout that "
            "`transformers` cannot read: `AutoModelForCausalLM.from_pretrained` "
            "only warns `Unknown quantization type` and then random-initializes "
            "every linear layer. GPT-QModel never patches `transformers`, so "
            "load this checkpoint with "
            f"{refused_hf_load_remedy(method_name)}."
        )
    if _has_per_expert_quantized_modules(model):
        warnings.append(
            "This checkpoint stores per-expert quantized weights "
            "(`experts.<n>.*.qweight`). Transformers 5 builds fused 3-D expert "
            "tensors and its built-in GPTQ/AWQ loaders only replace `nn.Linear`, "
            "so those loaders report every expert tensor "
            "as MISSING/UNEXPECTED and silently random-initializes the experts "
            "(garbage output, no error). Load this checkpoint with "
            "`GPTQModel.load`."
        )
    defused_gate_up = _defused_dense_gate_up_modules(model)
    if defused_gate_up:
        example, shard_suffixes = defused_gate_up[0]
        split_names = ", ".join(
            f"`{example}.{suffix}.*`" for suffix in shard_suffixes
        )
        warnings.append(
            f"This checkpoint stores {len(defused_gate_up)} defused dense MLP "
            f"projection(s) ({split_names}) instead of the single "
            f"`{example}.{_FUSED_GATE_UP}` module the Transformers model declares. "
            "`AutoModelForCausalLM.from_pretrained` reports the split tensors as "
            "UNEXPECTED and the fused projection as MISSING, so it "
            "random-initializes the projection and returns garbage (or fails on "
            "the uninitialized packed payload). Load this checkpoint with "
            "`GPTQModel.load`."
        )
    return warnings


def _quantization_config_for_model_config(
    quantization: Any,
    runtime_format: FORMAT,
) -> Dict[str, Any]:
    """Return the compact quantization descriptor embedded in config.json."""
    payload = quantization.to_dict()
    if runtime_format == FORMAT.EXL3:
        payload.pop("tensor_storage", None)
    return payload


def _record_gguf_block_fallbacks(owner: Any, quantization: Any) -> None:
    """Record every per-module block-size fallback in ``dynamic``.

    A GGUF K-quant/IQ row whose input width does not divide the type's block
    is packed with llama.cpp's block-32 fallback type. The saved config must
    state that type per module: a reload that only saw the requested type
    would re-create the padded row the fallback exists to avoid. Prepend
    anchored rules so each fallback wins for its own module, while the
    original rules still apply to other modules.
    """

    if getattr(quantization, "method", None) != METHOD.GGUF:
        return
    model = getattr(owner, "model", None)
    if not isinstance(model, torch.nn.Module):
        return

    from ..nn_modules.qlinear.gguf import (
        _GGUF_BITS_ALIAS_TO_TENSOR_QTYPE,
        _GGUF_TYPE_INFO,
        GGUFTorchLinear,
    )
    from ..quantization.config import (
        FORMAT_FIELD_CHECKPOINT,
        FORMAT_FIELD_CODE,
        _normalize_gguf_config,
        clone_weight_only_config_for_module,
    )

    overrides: Dict[str, Any] = {}
    for name, module in model.named_modules():
        if not isinstance(module, GGUFTorchLinear):
            continue
        resolved_cfg = quantization.resolve_module_config(name)
        resolved = clone_weight_only_config_for_module(
            quantization, name, resolved_cfg=resolved_cfg
        )
        if resolved is None:
            continue
        resolved_qtype = _GGUF_BITS_ALIAS_TO_TENSOR_QTYPE.get(
            resolved.runtime_bits.to_string()
        )
        actual_qtype = str(module.gguf_tensor_qtype)
        if resolved_qtype == actual_qtype:
            continue
        info = _GGUF_TYPE_INFO.get(actual_qtype)
        if info is None:
            continue
        # Record the same width-less `format` token the config serializer
        # writes for a dynamic rule, so the payload round-trips unchanged.
        width, public_format, _ = _normalize_gguf_config(
            int(info["bits"]), actual_qtype.lower()
        )
        override = dict(resolved_cfg.overrides)
        override.pop(FORMAT_FIELD_CHECKPOINT, None)
        override["bits"] = width
        override[FORMAT_FIELD_CODE] = public_format
        overrides[f"^{pcre.escape(name)}$"] = override
    if not overrides:
        return
    quantization.dynamic = {
        **overrides,
        **{
            pattern: rule
            for pattern, rule in (quantization.dynamic or {}).items()
            if pattern not in overrides
        },
    }


def _awq_dense_base_modules(owner: Any, model: torch.nn.Module) -> List[str]:
    """Return definition-declared base modules that AWQ left dense.

    A definition's ``get_base_modules()`` is its inventory of non-decoder
    modules: embeddings, norms and multimodal towers. AWQ only quantizes the
    decoder tree, but HF, vLLM and SGLang learn that a module stayed dense
    solely from ``modules_to_not_convert``. Publish the containers that still
    own a dense ``nn.Linear`` and contain no quantized layer (#6192).
    """

    get_base_modules = getattr(owner, "get_base_modules", None)
    if not callable(get_base_modules):
        return []
    try:
        base_modules = get_base_modules(model)
    except Exception as exc:
        log.debug("AWQ export: cannot resolve definition base modules: %s", exc)
        return []

    dense_modules: List[str] = []
    for name in base_modules:
        module = get_module(model, name)
        if not isinstance(module, torch.nn.Module):
            continue
        children = tuple(module.modules())
        if any(isinstance(child, BaseQuantLinear) for child in children):
            continue
        if any(isinstance(child, torch.nn.Linear) for child in children):
            dense_modules.append(name)
    return dense_modules


def _definition_dense_decoder_linears(
    owner: Any,
    model: torch.nn.Module,
) -> List[str]:
    """Return block-resident ``nn.Linear`` modules the definition keeps dense.

    A definition marks a non-quantized leaf with ``:!``. Optimum only
    understands an explicit inclusion list and otherwise builds a quantized
    layer for every ``nn.Linear`` inside ``block_name_to_quantize``, so a
    declared dense linear in a decoder block (LFM3's ``self_attn.g_proj``)
    needs the same explicit list as a dynamic ``-:`` exclusion.
    """

    extract_layers = getattr(owner, "extract_layers_node", None)
    module_plan = getattr(owner, "module_plan", None)
    if not callable(extract_layers) or not callable(module_plan):
        return []
    try:
        plan = module_plan()
    except RuntimeError:
        # Partial writer doubles and models built before plan compilation keep
        # the historical payload.
        return []

    prefixes = extract_layers()
    if isinstance(prefixes, str):
        prefixes = [prefixes]
    prefixes = [prefix for prefix in prefixes or () if isinstance(prefix, str) and prefix]
    if not prefixes:
        return []

    dense: List[str] = []
    for name in find_modules(model, layers=[torch.nn.Linear]):
        for prefix in prefixes:
            if not name.startswith(f"{prefix}."):
                continue
            relative = name[len(prefix) + 1:]
            layer_key, separator, remainder = relative.partition(".")
            if separator and layer_key.isdigit():
                relative = remainder
            spec = plan.find(relative)
            if spec is not None and not spec.quantize:
                dense.append(name)
            break
    return dense


def _gptq_explicit_quantized_modules(
    quantization: Any,
    model: torch.nn.Module,
    owner: Any = None,
) -> Optional[List[List[str]]]:
    """Return full module names Optimum must quantize for a GPTQ checkpoint.

    Optimum builds an uninitialized quantized layer for every module it decides
    to quantize and matches ``modules_in_block_to_quantize`` entries with
    ``name.endswith``. A GPTQ checkpoint whose exclusions come from dynamic
    ``-:`` rules or from definition ``:!`` leaves carries no exclusion list,
    so plain HF loads silently build Marlin layers for the excluded modules.
    Declaring the exact quantized set is the only lossless bridge. Optimum
    expects a list of groups and flattens it with ``sum(..., [])``, so the
    names are wrapped in one group. ``None`` keeps the historical payload for
    checkpoints without exclusions.
    """

    if getattr(quantization, "method", None) not in (
        METHOD.GPTQ,
        METHOD.ADMMQ,
        METHOD.QUANTEASE,
        METHOD.SIGNROUND,
        METHOD.VQROUND,
        METHOD.OSTQUANT,
        METHOD.OMNIQUANT,
        METHOD.QESC,
        METHOD.TSGO,
        METHOD.TESSERAQ,
    ):
        return None
    if (
        not quantization.has_dynamic_exclusions()
        and not _definition_dense_decoder_linears(owner, model)
    ):
        return None
    return [sorted(find_modules(model, layers=[BaseQuantLinear]))]


def _checkpoint_module_key(name: str, key_converter: Any) -> str:
    """Apply a checkpoint key converter to a module path.

    ``checkpoint_key_for_save`` hooks operate on parameter keys. Appending a
    synthetic leaf lets the same published-name mapping drive Optimum's
    ``modules_in_block_to_quantize`` module list.
    """

    if not callable(key_converter):
        return name
    suffix = ".weight"
    original = f"{name}{suffix}"
    converted = key_converter(original)
    if converted != original:
        return converted[: -len(suffix)] if converted.endswith(suffix) else converted
    return key_converter(name)


def _embedding_module_names_for_save(
    model: torch.nn.Module,
    key_converter: Any = None,
) -> List[str]:
    """Return checkpoint prefixes for modules that store embedding weights."""

    from ..nn_modules.qlinear.torch import TorchQuantEmbeddings

    names = set()
    for name, module in model.named_modules():
        if isinstance(module, TorchQuantEmbeddings):
            key = f"{name}.qweight"
            key = key_converter(key) if callable(key_converter) else key
            if key is not None:
                names.add(key.removesuffix(".qweight"))
    return sorted(names)


def _replacement_embedding_modules(owner, source_keys, rewritten_keys, removed_keys):
    runtime_keys = {f"{prefix}.qweight" for prefix in _embedding_module_names_for_save(owner.model)}
    published = {
        key for key in runtime_keys
        if key in rewritten_keys or (key in source_keys and key not in removed_keys)
    }
    missing = runtime_keys - published
    if missing:
        # Unchanged shards retain the publisher's original tensor names.
        from .loader import _checkpoint_key_converter

        to_runtime = _checkpoint_key_converter(type(owner), owner.model, to_runtime=True)
        published.update(
            key for key in source_keys
            if key.endswith(".qweight") and key not in removed_keys and to_runtime(key) in missing
        )
    return sorted(key.removesuffix(".qweight") for key in published)


def _gptq_block_name_to_quantize(
    owner: Any,
    model: torch.nn.Module,
    quantization: Any,
) -> Optional[str]:
    """Return the decoder-block path Optimum should quantize for this model.

    Optimum guesses the block container from a short hard-coded list when the
    checkpoint does not declare ``block_name_to_quantize``. GPT-QModel already
    knows the exact path from the definition's ``module_tree``; a plain HF
    load needs it for architectures outside that list, such as SmolVLM2's
    ``model.text_model.layers``.

    A definition may declare more than one layout variant. The HF field holds
    one path, so only a candidate that exists in the materialized model is
    returned, and only when exactly one does.
    """

    if getattr(quantization, "method", None) not in (
        METHOD.GPTQ,
        METHOD.ADMMQ,
        METHOD.QUANTEASE,
        METHOD.SIGNROUND,
        METHOD.VQROUND,
        METHOD.OSTQUANT,
        METHOD.OMNIQUANT,
        METHOD.QESC,
        METHOD.TSGO,
        METHOD.TESSERAQ,
    ):
        return None
    extract = getattr(owner, "extract_layers_node", None)
    if not callable(extract):
        return None
    paths = extract()
    if isinstance(paths, str):
        paths = [paths]

    candidates: List[str] = []
    for path in paths or []:
        if not isinstance(path, str) or not path or path in candidates:
            continue
        try:
            model.get_submodule(path)
        except AttributeError:
            continue
        candidates.append(path)
    return candidates[0] if len(candidates) == 1 else None


def _definition_remote_code_export(
        payload: Optional[Dict[str, Any]],
) -> tuple[bool, bool]:
    """Return whether a package definition owns ``payload`` and keeps remote metadata.

    ``local_model_loader_for_config`` is the loader's own definition-selection
    predicate: when it returns a loader, checkpoint ``auto_map`` and checkpoint
    Python cannot replace the package implementation. A text definition's
    export therefore carries no checkpoint Python. Multimodal/processor-bearing
    ports keep the released metadata so their config and processor stay
    self-describing outside GPT-QModel (issue #6134).
    """

    if not isinstance(payload, dict):
        return False, False

    from .auto import MODEL_MAP_CASEFOLD
    from .local import local_model_loader_for_config

    if local_model_loader_for_config(payload) is None:
        return False, False

    definition = MODEL_MAP_CASEFOLD.get(str(payload.get("model_type") or "").lower())
    if definition is None:
        return True, False

    modalities = getattr(definition, "modality", ()) or ()
    if not isinstance(modalities, (list, tuple)):
        modalities = (modalities,)
    self_describing = bool(
        getattr(definition, "require_load_processor", False)
    ) or any(
        modality != MODALITY.TEXT for modality in modalities
    )
    return True, self_describing


def _remote_code_export_preserved(
        payload: Optional[Dict[str, Any]],
        *,
        trust_remote_code: bool,
) -> bool:
    """Whether a saved checkpoint must carry its source ``auto_map`` and `.py` files.

    A package definition owns its config even when installed Transformers also
    registers the type, so checkpoint Python is never needed; only a
    multimodal/processor-bearing port keeps its released metadata. A type with
    no package definition keeps the historical trust-controlled behavior.
    """

    definition_owned, self_describing = _definition_remote_code_export(payload)
    if definition_owned:
        # A package definition owns the export even when installed
        # Transformers also registers the type: keeping the source `auto_map`
        # would shadow the package implementation with checkpoint Python.
        return self_describing
    return bool(trust_remote_code)


def _preserve_remote_code_config(
        saved_config: Dict[str, Any],
        source_config: Optional[Dict[str, Any]],
        model: torch.nn.Module,
        *,
        trust_remote_code: bool,
) -> bool:
    """Apply the remote-code export rule to a serialized config.

    A package-registered config type resolves through GPT-QModel's own config
    registry, so an inherited ``auto_map`` would point at checkpoint Python
    that the writer does not copy. A definition-owned text type is package
    native for the same reason. A package-owned multimodal/processor-bearing
    port may serve a type outside that registry; its export must keep the
    released ``auto_map`` and architecture name (the runtime class can be an
    internal subclass such as MiniCPMO26).

    Returns whether checkpoint Python must be copied for this export.
    """

    saved_model_type = saved_config.get("model_type")
    if saved_model_type is None and source_config is not None:
        saved_model_type = source_config.get("model_type")
    native_config_type = is_package_native_config_type(saved_model_type)
    preserve_remote_code = _remote_code_export_preserved(
        source_config if source_config is not None else saved_config,
        trust_remote_code=trust_remote_code,
    )

    if preserve_remote_code:
        if source_config is not None:
            source_auto_map = source_config.get("auto_map")
            if isinstance(source_auto_map, dict) and source_auto_map:
                saved_config["auto_map"] = source_auto_map
            source_architectures = source_config.get("architectures")
            if (
                not native_config_type
                and model.__class__.__module__.startswith("gptqmodel.models.ports.")
                and isinstance(source_architectures, list)
                and source_architectures
                and all(isinstance(name, str) for name in source_architectures)
            ):
                saved_config["architectures"] = source_architectures
    else:
        saved_config.pop("auto_map", None)

    return preserve_remote_code


def _save_model_configs_without_weights(
        model: torch.nn.Module,
        save_dir: str,
        source_model_dir: Optional[str] = None,
        trust_remote_code: bool = False,
        *,
        export_config=None,
) -> bool:
    """Serialize HF model metadata without invoking weight-file cleanup.

    ``PreTrainedModel.save_pretrained(state_dict={})`` is not a config-only
    operation: Transformers treats the empty dictionary as the complete weight
    set and removes pre-existing checkpoint shards. Quantized exports write
    their weights separately below, so use the same metadata preparation as
    Transformers and call the config serializers directly.
    """

    os.makedirs(save_dir, exist_ok=True)
    config = model.config if export_config is None else export_config

    dtype = getattr(model, "dtype", None)
    if dtype is not None:
        config.dtype = str(dtype).split(".")[-1]
    config.architectures = [model.__class__.__name__.removeprefix("FSDP")]

    is_remote_code = getattr(model, "is_remote_code", None)
    if callable(is_remote_code) and is_remote_code():
        custom_object_save(model, save_dir, config=config)

    # Read the source config before serializing: an in-place export overwrites
    # ``config.json`` and would otherwise lose the fields we are trying to keep.
    source_config = _read_source_config(source_model_dir)

    config.save(save_dir)

    # Some remote model configurations contain runtime-significant extension
    # fields that their registered Transformers config class does not declare.
    # Loading and reserializing such a config silently drops those fields (for
    # example DeepSeek V4's ``num_hash_layers``). Preserve source-only fields,
    # including ones nested in sub-configs such as ``text_config``, while
    # allowing the live serialized config—including the new
    # quantization_config—to override every field it knows about.
    saved_config = _read_json_object(os.path.join(save_dir, "config.json"))
    if source_config is not None:
        _merge_missing_config_fields(saved_config, source_config)

    preserve_remote_code = _preserve_remote_code_config(
        saved_config,
        source_config,
        model,
        trust_remote_code=trust_remote_code,
    )

    _write_config_json(save_dir, saved_config, sort_keys=True)

    if (
        preserve_remote_code
        and source_model_dir is not None
        and "auto_map" in saved_config
        and os.path.realpath(source_model_dir) != os.path.realpath(save_dir)
    ):
        copy_py_files(src=source_model_dir, dst=save_dir)

    _save_live_generation_config(model, save_dir, require_can_generate=True)

    return preserve_remote_code


def _read_json_object(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Model {os.path.basename(path)} must contain a JSON object.")
    return data


def _read_source_config(model_dir: Optional[str]) -> Optional[Dict[str, Any]]:
    """Return the source checkpoint's ``config.json``, or None when absent."""
    if model_dir is None:
        return None
    path = os.path.join(model_dir, "config.json")
    return _read_json_object(path) if os.path.isfile(path) else None


def _write_config_json(save_dir: str, config: Dict[str, Any], *, sort_keys: bool = False) -> None:
    # Each caller keeps its historical key order so saved bytes do not change.
    with open(os.path.join(save_dir, "config.json"), "w", encoding="utf-8") as handle:
        handle.write(json.dumps(config, indent=2, sort_keys=sort_keys) + "\n")


def _stamp_quantizer_meta(quantization, quantizer: Optional[str]) -> None:
    """Write the GPT-QModel tooling fingerprint and URI into the config meta."""
    quantizers = [f"{META_QUANTIZER_GPTQMODEL}:{__version__}"]
    if quantizer:
        if len(quantizer.split(":")) == 2:
            quantizers.append(quantizer.replace(" ", ""))
        else:
            log.warn(f"quantizer: '{quantizer}' format is invalid, expected: 'quantizer_name:version'")
    quantization.meta_set_versionable(key=META_FIELD_QUANTIZER, value=quantizers)
    quantization.meta_set(key=META_FIELD_URI, value=META_VALUE_URI)


def _solver_meta(config, *fields: str) -> Optional[Dict[str, Any]]:
    """Return the save-only ``meta`` payload for a GPTAQ/FOEM solver config."""
    if config is None:
        return None
    device = config.device if isinstance(config.device, str) else str(config.device)
    return {**{field: getattr(config, field) for field in fields}, "device": device}


def _mse_meta(mse) -> Optional[Any]:
    return mse.meta_value() if isinstance(mse, MSEConfig) else None


def _jointq_meta(config) -> Optional[Any]:
    return None if config is None else config.meta_payload()


def _magr_meta(config) -> Optional[Any]:
    return None if config is None else config.meta_payload()


def _astro_meta(config) -> Optional[Any]:
    return None if config is None else config.meta_payload()


def _osaq_meta(config) -> Optional[Any]:
    return None if config is None else config.meta_payload()


def _qronos_meta(config) -> Optional[Any]:
    return None if config is None else config.meta_payload()


# Save-only config fields, in their historical write order. `meta` is
# serialized in insertion order, so the table order is part of the checkpoint
# contract.
_SAVE_META_FIELDS = (
    (META_FIELD_DAMP_PERCENT, lambda cfg: getattr(cfg, "damp_percent", None)),
    (META_FIELD_DAMP_AUTO_INCREMENT, lambda cfg: getattr(cfg, "damp_auto_increment", None)),
    (META_FIELD_STATIC_GROUPS, lambda cfg: getattr(cfg, "static_groups", None)),
    (META_FIELD_TRUE_SEQUENTIAL, lambda cfg: cfg.true_sequential),
    (META_FIELD_MSE, lambda cfg: _mse_meta(getattr(cfg, "mse", None))),
    (META_FIELD_GPTAQ_ENABLED, lambda cfg: _solver_meta(getattr(cfg, "gptaq", None), "alpha")),
    (META_FIELD_FOEM_ENABLED, lambda cfg: _solver_meta(getattr(cfg, "foem", None), "alpha", "beta")),
    (META_FIELD_JOINTQ_ENABLED, lambda cfg: _jointq_meta(getattr(cfg, "jointq", None))),
    (META_FIELD_MAGR_ENABLED, lambda cfg: _magr_meta(getattr(cfg, "magr", None))),
    (META_FIELD_ASTRO_ENABLED, lambda cfg: _astro_meta(getattr(cfg, "astro", None))),
    (META_FIELD_OSAQ_ENABLED, lambda cfg: _osaq_meta(getattr(cfg, "osaq", None))),
    (META_FIELD_QRONOS_ENABLED, lambda cfg: _qronos_meta(getattr(cfg, "qronos", None))),
    (META_FIELD_ACT_GROUP_AWARE, lambda cfg: getattr(cfg, "act_group_aware", None)),
    (META_FIELD_RESCOMP_ENABLED, lambda cfg: _solver_meta(getattr(cfg, "rescomp", None), "alpha", "beta")),
)


def _stamp_save_meta(quantization) -> None:
    """Write the save-only config fields into ``meta`` in one ordered pass."""
    for key, getter in _SAVE_META_FIELDS:
        value = getter(quantization)
        if key == META_FIELD_OSAQ_ENABLED and value is None:
            if quantization.meta is not None:
                quantization.meta.pop(key, None)
            continue
        quantization.meta_set(key=key, value=value)


def _quant_runtime_format(quantization) -> tuple[Any, FORMAT]:
    method = getattr(quantization, "method", None)
    if method == METHOD.QESC:
        method = METHOD.GPTQ
    return method, resolve_quant_format(quantization.format, method)


def _save_tokenizer_and_processor(owner, save_dir: str) -> None:
    if owner.tokenizer:
        owner.tokenizer.save(save_dir)
    # Save the processor *after* the tokenizer. `processor.save_pretrained()` re-saves its
    # tokenizer and then writes the processor-level `chat_template.jinja`; saving in the
    # reverse order lets a text-only tokenizer template clobber the audio/vision-aware
    # processor template (e.g. Qwen2-Audio), breaking multimodal chat rendering on reload.
    processor = getattr(owner, "processor", None)
    if is_processor(processor) or isinstance(processor, (FeatureExtractionMixin, ImageProcessingMixin)):
        processor.save(save_dir)


def _save_live_generation_config(model, save_dir: str, *, require_can_generate: bool) -> None:
    """Serialize live generation parameters and decision labels/calibration.

    ``require_can_generate=True`` (config-only export) saves only when the model
    has a callable ``can_generate`` that returns True. Otherwise a missing
    ``can_generate`` does not block the save; only a False result does.
    """
    decision_config = getattr(model, "decision_config", None)
    if isinstance(decision_config, DecisionConfig):
        decision_config.save(save_dir)
    generation_config = getattr(model, "generation_config", None)
    if generation_config is None:
        return
    can_generate = getattr(model, "can_generate", None)
    if can_generate() if callable(can_generate) else not require_can_generate:
        _save_generation_config(generation_config, save_dir)


def _save_generation_config(generation_config, save_dir: str) -> None:
    """Save a generation config without rewriting its declared ``do_sample``.

    Transformers >= 5 refuses to save a config whose sampling-only fields
    contradict a non-sampling ``do_sample``. GPT-QModel preserves the
    checkpoint's declared value, so fall back to the same serializer without
    that strict check instead of flipping ``do_sample`` on.
    """
    try:
        generation_config.save(save_dir)
        return
    except ValueError as exc:
        if "Fix these issues to save the configuration." not in str(exc):
            raise
        strict_error = exc

    to_json_file = getattr(generation_config, "to_json_file", None)
    if not callable(to_json_file):
        # No fallback serializer: propagate the strict-serialization error
        # instead of a bare `raise` (which has no active exception here and
        # would surface as `RuntimeError: No active exception to reraise`).
        raise strict_error
    to_json_file(
        os.path.join(save_dir, "generation_config.json"),
        use_diff=True,
        keys_to_pop=["compile_config"],
    )


def _quantized_module_types(model: torch.nn.Module) -> tuple[type, ...]:
    """Return the module classes in `model` that own a packed quantization payload.

    CheckpointSource's save-time materialization resolves tensors by checkpoint name.
    A quantized module stores its packed codes in a buffer whose leaf name can
    match the source checkpoint tensor (`weight`), so aliasing it from the
    source would replace the packed payload with the original dense weight.
    The on-disk offload bundle written from `module.state_dict()` is
    authoritative for those modules, and `get_state_dict_for_save` restores
    them from there.
    """

    return tuple(
        sorted(
            {
                type(module)
                for module in model.modules()
                if getattr(module, "QUANT_TYPE", None) is not None
            },
            key=lambda cls: (cls.__module__, cls.__qualname__),
        )
    )


def _materialize_remaining_meta_params_from_source(
    model: torch.nn.Module,
    checkpoint_source,
    *,
    skip_module_types: tuple[type, ...] = (),
) -> int:
    """Best-effort fallback for meta params that survive normal checkpoint-source sync."""

    if (
            checkpoint_source is None
            or not hasattr(checkpoint_source, "resolve_tensor_source")
            or not hasattr(checkpoint_source, "weight_map")
            or not hasattr(checkpoint_source, "root")
    ):
        return 0

    restored = 0
    pending_by_shard: Dict[str, List[tuple[str, str, str, torch.nn.Parameter, Optional[int], Optional[int], Optional[int]]]] = {}

    for full_name, param in list(model.named_parameters()):
        if not (getattr(param, "is_meta", False) or param.device.type == "meta"):
            continue

        module_path, leaf = full_name.rsplit(".", 1)
        if skip_module_types and isinstance(model.get_submodule(module_path), skip_module_types):
            continue
        resolved_name, expert_index, split_index, split_dim = checkpoint_source.resolve_tensor_source(module_path, leaf)
        if resolved_name is None:
            continue
        shard = checkpoint_source.weight_map.get(resolved_name)
        if shard is None:
            continue
        pending_by_shard.setdefault(shard, []).append(
            (resolved_name, module_path, leaf, param, expert_index, split_index, split_dim)
        )

    for shard, entries in pending_by_shard.items():
        shard_path = os.path.join(checkpoint_source.root, shard)
        unique_names = {name for name, _module_path, _leaf, _param, _expert_index, _split_index, _split_dim in entries}

        try:
            with safe_open(shard_path, framework="pt", device="cpu") as handler:
                tensors = {name: handler.get_tensor(name) for name in unique_names}
        except RuntimeError as exc:
            log.warn("Model save: skipping shard `%s` during meta materialization due to runtime error: %s", shard, exc)
            continue

        for tensor_name, module_path, leaf, param, expert_index, split_index, split_dim in entries:
            source = tensors.get(tensor_name)
            if source is None:
                continue
            target = source
            if expert_index is not None:
                if expert_index >= target.shape[0]:
                    continue
                target = target.narrow(0, expert_index, 1).squeeze(0)
            if split_index is not None and split_dim is not None:
                if target.shape[split_dim] % 2 != 0:
                    continue
                chunk = target.shape[split_dim] // 2
                target = target.narrow(split_dim, split_index * chunk, chunk)
            if target.dtype != param.dtype:
                target = target.to(dtype=param.dtype)
            if tuple(target.shape) != tuple(param.shape):
                continue
            module = model.get_submodule(module_path)
            replacement = torch.nn.Parameter(target.detach().clone(), requires_grad=param.requires_grad)
            setattr(module, leaf, replacement)
            restored += 1

    return restored


def _materialize_meta_layers_from_source(
    model: torch.nn.Module,
    checkpoint_source,
    *,
    skip_module_types: tuple[type, ...] = (),
) -> int:
    if checkpoint_source is None or not hasattr(checkpoint_source, "materialize_submodule"):
        return 0

    layer_paths = set()
    for full_name, param in model.named_parameters():
        if not (getattr(param, "is_meta", False) or param.device.type == "meta"):
            continue
        parts = full_name.split(".")
        if "layers" in parts:
            i = parts.index("layers")
            if i + 1 < len(parts):
                layer_paths.add(".".join(parts[: i + 2]))

    materialized = 0
    for path in sorted(layer_paths):
        try:
            submodule = model.get_submodule(path)
            materialize_submodule_from_source(
                target_model=model,
                checkpoint_source=checkpoint_source,
                target_submodule=submodule,
                device=torch.device("cpu"),
                non_blocking=False,
                skip_module_types=skip_module_types,
            )
            materialized += 1
        except Exception as exc:
            log.warn("Model save: failed to materialize meta layer `%s` from the checkpoint source: %s", path, exc)

    return materialized


def _checkpoint_prefixes_for_replacement(prefix: str, checkpoint_source) -> set[str]:
    prefixes = {prefix}
    resolver = getattr(checkpoint_source, "resolve_module_path", None)
    if callable(resolver):
        resolved = resolver(prefix)
        if resolved:
            prefixes.add(resolved)
    tensor_resolver = getattr(checkpoint_source, "resolve_tensor_source", None)
    if callable(tensor_resolver):
        for leaf in ("weight", "bias"):
            try:
                checkpoint_name, _expert_index, _split_index, _split_dim = tensor_resolver(prefix, leaf)
            except Exception:
                checkpoint_name = None
            if checkpoint_name:
                prefixes.add(checkpoint_name[: -(len(leaf) + 1)] if checkpoint_name.endswith(f".{leaf}") else checkpoint_name)
    return prefixes


def _tensor_matches_prefixes(tensor_name: str, prefixes: set[str]) -> bool:
    return tensor_name in prefixes or any(tensor_name.startswith(f"{prefix}.") for prefix in prefixes)


# Buffers owned by AUTO_NF12 source storage. They are calibration scratch, not a
# checkpoint layout: a saved model must carry the dense `weight` instead.
_NF12_PAYLOAD_BUFFERS = (
    "nf12_packed",
    "nf12_escapes",
    "nf12_exp_base",
    "nf12_row_packed",
    "nf12_row_escapes",
)


def _module_declares_nf12_checkpoint(quantization, module_name: str) -> bool:
    """Report whether `module_name` is an NF12-quantized module for this config."""

    if quantization is None:
        return False
    resolver = getattr(quantization, "resolve_module_config", None)
    resolved = resolver(module_name) if callable(resolver) else None
    if resolved is not None and resolved.excluded:
        return False
    module_format = getattr(quantization, "format", None)
    if resolved is not None:
        module_format = resolved.overrides.get("format", module_format)
    return (
        resolve_quant_format(module_format, getattr(quantization, "method", None))
        == FORMAT.NF12
    )


def _validate_nf12_payload_ownership(owner, *, prefixes: Optional[List[str]] = None) -> None:
    """Refuse to serialize AUTO_NF12 source buffers under unquantized modules.

    `auto_dtype_cast` packs a dense source into `nf12_*` buffers for the length
    of one calibration forward and restores the exact source before the
    quantizer consumes it. A packed module that survives into `save()` is
    silent corruption: the writer emits `nf12_*` tensors instead of `weight`
    while `quantize_config.json` still describes the module as plain
    unquantized, and the loader leaves the dense weight uninitialised (NaN
    logits). Fail closed instead of publishing that checkpoint.
    """

    model = getattr(owner, "model", None)
    if model is None:
        return
    quantize_config = getattr(owner, "quantize_config", None)
    scope = set(prefixes) if prefixes else None
    offenders = []
    for module_name, module in model.named_modules():
        buffers = getattr(module, "_buffers", None)
        if not buffers or not any(name in buffers for name in _NF12_PAYLOAD_BUFFERS):
            continue
        if scope is not None and not _tensor_matches_prefixes(module_name, scope):
            continue
        if _module_declares_nf12_checkpoint(quantize_config, module_name):
            continue
        offenders.append(module_name or "<root>")
    if not offenders:
        return
    sample = ", ".join(sorted(offenders)[:8])
    if len(offenders) > 8:
        sample += f", ... ({len(offenders)} total)"
    raise ValueError(
        "Save aborted: AUTO_NF12 source storage is still installed on modules the "
        f"quantize config does not declare as NF12 (`{sample}`). Saving would write "
        "`nf12_*` buffers in place of `weight` for those modules, and reloading the "
        "checkpoint would leave their dense weights uninitialised (NaN logits). "
        "Restore the dense source module before saving."
    )


def _module_name(model, target_module) -> Optional[str]:
    if target_module is None:
        return None
    return next((name for name, module in model.named_modules() if module is target_module), None)


def _save_module_replacement_safetensors(
    model,
    checkpoint_source,
    replacement_prefixes: List[str],
    *,
    save_dir: str,
    metadata: Dict[str, str],
    lm_head_name: Optional[str] = None,
) -> tuple[List[str], Dict[str, str], int, List[str]]:
    """Rewrite only checkpoint shards containing replaced modules."""
    if checkpoint_source is None or not hasattr(checkpoint_source, "weight_map") or not hasattr(checkpoint_source, "root"):
        raise ValueError("Module replacement save requires a checkpoint source.")
    prefixes = sorted({prefix for prefix in replacement_prefixes if isinstance(prefix, str) and prefix})
    if not prefixes:
        raise ValueError("Module replacement save requires at least one module prefix.")

    config = getattr(model, "config", None)
    # The loaded model's snapshot already resolved tying from the decoder config
    # and the checkpoint (#4799); the config.json flag is only a fallback.
    input_prefix = _module_name(model, model.get_input_embeddings()) if hasattr(model, "get_input_embeddings") else None
    output_prefix = _module_name(model, model.get_output_embeddings()) if hasattr(model, "get_output_embeddings") else None
    resolved_tie = lm_head_is_tied(model, lm_head_name or output_prefix or "lm_head")
    tie_word_embeddings = word_embeddings_tied(config)
    if resolved_tie is not None:
        tie_word_embeddings = resolved_tie
    elif not tie_word_embeddings:
        source_config_path = os.path.join(checkpoint_source.root, "config.json")
        if os.path.exists(source_config_path):
            try:
                with open(source_config_path, "r", encoding="utf-8") as handle:
                    tie_word_embeddings = bool(json.load(handle).get("tie_word_embeddings", False))
            except (OSError, TypeError, ValueError):
                pass

    # Untying happens before endpoint quantization. If only the input endpoint
    # was requested, the cloned output head must still be serialized because
    # the saved config is no longer tied.
    if (
        tie_word_embeddings
        and input_prefix
        and output_prefix
        and input_prefix in prefixes
        and output_prefix not in prefixes
    ):
        prefixes = sorted({*prefixes, output_prefix})

    drop_by_shard: Dict[str, set[str]] = {}
    replacements_by_shard: Dict[str, Dict[str, torch.Tensor]] = {}
    removed_tensor_names: List[str] = []
    matched_shards_by_prefix: Dict[str, List[str]] = {}
    for prefix in prefixes:
        checkpoint_prefixes = _checkpoint_prefixes_for_replacement(prefix, checkpoint_source)
        matched_shards = []
        for tensor_name, shard_name in checkpoint_source.weight_map.items():
            if _tensor_matches_prefixes(tensor_name, checkpoint_prefixes):
                drop_by_shard.setdefault(shard_name, set()).add(tensor_name)
                if tensor_name not in removed_tensor_names:
                    removed_tensor_names.append(tensor_name)
                if shard_name not in matched_shards:
                    matched_shards.append(shard_name)
        matched_shards_by_prefix[prefix] = matched_shards

    tied_input_shards = list(matched_shards_by_prefix.get(input_prefix, [])) if input_prefix else []
    if tie_word_embeddings and input_prefix and not tied_input_shards:
        input_checkpoint_prefixes = _checkpoint_prefixes_for_replacement(input_prefix, checkpoint_source)
        for tensor_name, shard_name in checkpoint_source.weight_map.items():
            if _tensor_matches_prefixes(tensor_name, input_checkpoint_prefixes) and shard_name not in tied_input_shards:
                tied_input_shards.append(shard_name)

    for prefix in prefixes:
        matched_shards = matched_shards_by_prefix[prefix]
        if not matched_shards and tie_word_embeddings and prefix == output_prefix:
            matched_shards = tied_input_shards
        if not matched_shards:
            raise ValueError(f"Could not find checkpoint tensor for module `{prefix}`.")
        try:
            module = model.get_submodule(prefix)
        except AttributeError as exc:
            raise ValueError(f"Module replacement module `{prefix}` is not present in the model tree.") from exc
        replacements = replacements_by_shard.setdefault(matched_shards[0], {})
        drop_by_shard.setdefault(matched_shards[0], set())
        # This is a checkpoint write: a kernel that replaced its packed tensors
        # with a private runtime layout must fail closed here instead of
        # publishing words no loader can read. Read-only `state_dict()` callers
        # (PEFT) stay outside this context and still get the live tensors.
        with checkpoint_serialization():
            module_state = module.state_dict()
        for relative_name, tensor in module_state.items():
            replacements[f"{prefix}.{relative_name}" if relative_name else prefix] = to_cpu(tensor.detach())

    rewritten_files = []
    tensor_to_filename = {}
    total_size_bytes = 0
    runtime_prefixes = set(prefixes)
    os.makedirs(save_dir, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".gptqmodel-module-replacement-stage-", dir=save_dir) as stage:
        for shard_name, dropped_names in drop_by_shard.items():
            if not shard_name.endswith(".safetensors"):
                raise NotImplementedError("Module replacement save currently supports safetensors checkpoints only.")
            # `shard_name` comes from the checkpoint's `weight_map`. Reject an
            # absolute or `..` entry before it is joined to the source or output
            # directory: the write must never leave `save_dir`.
            source_path = resolve_checkpoint_path(
                checkpoint_source.root,
                shard_name,
                kind="checkpoint weight_map shard",
                follow_symlinks=False,
            )
            staged_path = resolve_checkpoint_path(
                stage, shard_name, kind="checkpoint weight_map shard"
            )
            os.makedirs(os.path.dirname(staged_path), exist_ok=True)
            tensors = {}
            with safe_open(source_path, framework="pt", device="cpu") as handler:
                for tensor_name in handler.keys():
                    if tensor_name in dropped_names or _tensor_matches_prefixes(tensor_name, runtime_prefixes):
                        if tensor_name not in removed_tensor_names:
                            removed_tensor_names.append(tensor_name)
                        continue
                    tensors[tensor_name] = handler.get_tensor(tensor_name)
                    tensor_to_filename[tensor_name] = shard_name
            for tensor_name, tensor in replacements_by_shard.get(shard_name, {}).items():
                tensors[tensor_name] = tensor
                tensor_to_filename[tensor_name] = shard_name
            save_file(tensors, staged_path, metadata=metadata)
            rewritten_files.append(shard_name)
            total_size_bytes += os.path.getsize(staged_path)
        _publish_staged_checkpoint(
            stage,
            save_dir,
            ".gptqmodel-module-replacement-no-index.json",
            remove_index=False,
        )
    return rewritten_files, tensor_to_filename, total_size_bytes, removed_tensor_names


def _copy_missing_checkpoint_files(
        source_dir: str,
        save_dir: str,
        *,
        include_python: bool = True,
        replace_files: frozenset[str] = frozenset(),
        skip_files: frozenset[str] = frozenset(),
) -> List[str]:
    source_root = os.path.realpath(source_dir)
    save_root = os.path.realpath(save_dir)
    if source_root == save_root:
        return []
    if os.path.commonpath([source_root, save_root]) == source_root:
        raise ValueError("Module replacement save destination must not be nested inside its checkpoint source.")
    copied = []
    for root, dirnames, filenames in os.walk(source_root):
        dirnames.sort()
        relative_root = os.path.relpath(root, source_root)
        for filename in sorted(filenames):
            if not include_python and filename.endswith(".py"):
                continue
            relative_path = os.path.normpath(os.path.join(relative_root, filename))
            if relative_path in skip_files:
                continue
            target_path = resolve_checkpoint_path(save_root, relative_path, kind="module replacement output file")
            if os.path.exists(target_path) and relative_path not in replace_files:
                continue
            source_path = os.path.join(root, filename)
            assert_auxiliary_copy_allowed(source_root, source_path, kind="module replacement auxiliary file")
            os.makedirs(os.path.dirname(target_path), exist_ok=True)
            if relative_path in replace_files:
                with _atomic_shard_path(target_path) as temporary:
                    shutil.copy2(source_path, temporary)
            else:
                shutil.copy2(source_path, target_path)
            copied.append(relative_path)
    return copied


def _copy_declared_checkpoint_auxiliary_files(owner, save_dir: str) -> List[str]:
    """Copy non-weight checkpoint files declared by the model definition.

    ``checkpoint_auxiliary_files`` lists paths relative to the selected source
    checkpoint directory (for example a speaker dictionary consumed by
    ``generate()``). The source is untrusted, so validate each relative path
    and reject symlinks that resolve outside the checkpoint tree before
    ``shutil.copy2`` follows them. A declared file the source does not ship is
    skipped: the writer cannot invent it, and older checkpoints legitimately
    omit optional assets. The skip is logged unless the definition sets
    ``warn_missing_checkpoint_auxiliary_files = False``.
    """
    source_dir = getattr(owner, "model_local_path", None)
    declared = getattr(owner, "checkpoint_auxiliary_files", ())
    warn_missing = getattr(owner, "warn_missing_checkpoint_auxiliary_files", True)
    if not source_dir or not declared:
        return []
    copied = []
    for relative in declared:
        relative = validate_relative_checkpoint_path(
            relative, kind="checkpoint auxiliary file"
        )
        source_path = os.path.join(source_dir, relative)
        if not os.path.isfile(source_path):
            if warn_missing:
                log.warn(
                    f"Model: declared checkpoint auxiliary file `{relative}` is missing "
                    f"from `{source_dir}`; the saved checkpoint will not contain it."
                )
            continue
        assert_auxiliary_copy_allowed(
            source_dir, source_path, kind="checkpoint auxiliary file"
        )
        target_path = os.path.join(save_dir, relative)
        os.makedirs(os.path.dirname(target_path), exist_ok=True)
        shutil.copy2(source_path, target_path)
        copied.append(relative)
    return copied


def _remove_weight_files(save_dir: str, base_name: str, *, keep=()) -> None:
    """Remove ``<base>.safetensors``, its index and its shards unless kept."""
    keep = set(keep)
    single_name = base_name + ".safetensors"
    shard_pattern = pcre.compile(
        rf"{pcre.escape(base_name)}-\d{{5}}-of-\d{{5}}\.safetensors"
    )

    for filename in os.listdir(save_dir):
        full_filename = join(save_dir, filename)
        if filename in keep or not isfile(full_filename):
            continue
        if filename in (single_name, single_name + ".index.json") or shard_pattern.fullmatch(filename):
            os.remove(full_filename)


def _retire_superseded_weight_shards(save_dir: str, previous_shards, expected_files) -> None:
    for shard in sorted(set(previous_shards).difference(expected_files)):
        try:
            path = resolve_checkpoint_path(save_dir, shard, kind="previous checkpoint shard")
        except CheckpointPathError:
            continue
        if isfile(path):
            os.remove(path)


def _read_safetensors_weight_map(model_local_path: str) -> Optional[Dict[str, str]]:
    index_path = join(model_local_path, "model.safetensors.index.json")
    if not os.path.exists(index_path):
        return None
    try:
        with open(index_path, "r", encoding="utf-8") as handle:
            weight_map = json.load(handle).get("weight_map", {})
    except Exception as exc:
        log.warn(f"Model: Failed to inspect original safetensors index at '{index_path}': {exc}")
        return None
    if not isinstance(weight_map, dict):
        return None
    return {
        name: filename
        for name, filename in weight_map.items()
        if isinstance(filename, str) and filename.endswith(".safetensors")
    }


def _load_native_w4a_for_save(model: torch.nn.Module, checkpoint: str, *, activation_mode: str) -> None:
    """Load native checkpoint tensors exactly into a CPU serialization shell.

    Generic CPU GPTQ linears do not declare NVFP4 calibration buffers. Register
    those buffers for NVFP4 before loading. Both W4A modes assign tensors rather
    than casting checkpoint values to the shell's FP16 dtype, which can change
    or overflow BF16 tensors. Runtime weight caches and producer buffers remain
    absent from the native checkpoint.
    """
    if activation_mode == "w4a_nvfp4":
        for module in model.modules():
            if isinstance(module, BaseQuantLinear):
                module.register_buffer("activation_global_scale_bits", torch.ones((), dtype=torch.float32).view(torch.int32))
    if checkpoint.endswith(".index.json"):
        with open(checkpoint, encoding="utf-8") as handle:
            index = json.load(handle)
        files = [join(os.path.dirname(checkpoint), name) for name in sorted(set(index["weight_map"].values()))]
    elif checkpoint.endswith(".safetensors"):
        files = [checkpoint]
    else:
        raise ValueError("W4A export requires a safetensors file or shard index")
    # The qzeros layout marker is a persistent buffer so in-process state-dict
    # transports keep it, but a checkpoint write deliberately omits it. It is
    # therefore never present in a native W4A checkpoint and must not be part of
    # the completeness check (issue #4171 item 2).
    expected = {
        name for name in model.state_dict()
        if name != QZEROS_FORMAT_BUFFER
        and not name.endswith("." + QZEROS_FORMAT_BUFFER)
    }
    seen = set()
    for path in files:
        with safe_open(path, framework="pt", device="cpu") as handle:
            values = {name: handle.get_tensor(name) for name in handle.keys()}
        if seen.intersection(values):
            raise ValueError("Duplicate native W4A tensor across checkpoint shards")
        result = model.load_state_dict(values, strict=False, assign=True)
        if result.unexpected_keys:
            raise ValueError(f"Unrecognized native W4A tensors: {result.unexpected_keys}")
        seen.update(values)
    retie_tied_weights(model)
    # A tied tensor can legitimately be omitted from safetensors. Every other
    # parameter/buffer must have been loaded, including the calibration bits.
    state = model.state_dict()
    def storage_key(value):
        return value.data_ptr(), value.dtype, tuple(value.shape)
    restored_storage = {storage_key(state[name]) for name in seen}
    missing = sorted(name for name in expected - seen if storage_key(state[name]) not in restored_storage)
    if missing:
        raise ValueError(f"Missing native W4A checkpoint tensors: {missing}")


def _load_tensors_by_selectors(
    model_local_path: str,
    prefixes: List[str],
    suffixes: Optional[List[str]] = None,
    tensor_names: Optional[List[str]] = None,
    source_files: Optional[List[str]] = None,
) -> Dict[str, torch.Tensor]:
    """Gather source tensors selected by prefix, suffix, or exact name."""

    tensors: Dict[str, torch.Tensor] = {}
    suffixes = suffixes or []
    tensor_name_set = set(tensor_names or [])

    def selected(name: str) -> bool:
        return (
            name in tensor_name_set
            or any(name.startswith(prefix) for prefix in prefixes)
            or any(name.endswith(suffix) for suffix in suffixes)
        )

    weight_map = None if source_files else _read_safetensors_weight_map(model_local_path)
    indexed_names: Dict[str, List[str]] = {}
    if weight_map is not None:
        for name, shard in weight_map.items():
            if selected(name):
                indexed_names.setdefault(shard, []).append(name)
        source_file_names = sorted(indexed_names)
    elif source_files:
        source_file_names = sorted(set(source_files))
    else:
        source_file_names = sorted(
            name for name in os.listdir(model_local_path)
            if name.endswith(".safetensors") and isfile(join(model_local_path, name))
        )

    for source_file_name in source_file_names:
        source_tensor_path = os.path.join(model_local_path, source_file_name)
        if not os.path.exists(source_tensor_path):
            continue
        try:
            with safe_open(source_tensor_path, framework="pt", device="cpu") as f:
                names = (
                    indexed_names[source_file_name]
                    if weight_map is not None
                    else (name for name in f.keys() if selected(name))
                )
                for name in names:
                    if name not in tensors:
                        tensors[name] = f.get_tensor(name)
        except Exception as exc:
            log.warn(
                f"Model: Failed to read tensors from {source_file_name} while scanning "
                f"for out-of-model selectors: {exc}"
            )
    # Prefixes absent from the index stay optional, but tensors the index declares
    # must not be silently dropped when their shard is missing or unreadable.
    missing = sorted(name for names in indexed_names.values() for name in names if name not in tensors)
    if missing:
        shards = sorted({weight_map[name] for name in missing})
        raise ValueError(
            f"Model: {len(missing)} tensors declared in the safetensors index of "
            f"`{model_local_path}` are missing from or unreadable in {shards}, e.g. {missing[:3]}."
        )
    return tensors


def _tensor_source_from_tensor(name: str, tensor: torch.Tensor) -> TensorSource:
    # Create a TensorSource wrapper so the merged tensor behaves like original state_dict entries.
    # Wrap a raw tensor into a TensorSource so it can be merged into state_dict.
    return TensorSource(
        name=name,
        torch_dtype=tensor.dtype,
        shape=tuple(tensor.shape),
        source=tensor,
    )


def _merge_selected_tensors_into_state_dict(
    prefixes: List[str],
    suffixes: List[str],
    tensor_names: List[str],
    model_local_path: str,
    state_dict: Dict[str, TensorSource],
) -> None:
    # Inject matched tensors into the ongoing state_dict before sharding.
    merged = 0
    normalized_prefixes = [prefix if prefix.endswith(".") else f"{prefix}." for prefix in prefixes]
    tensors = _load_tensors_by_selectors(
        model_local_path,
        normalized_prefixes,
        suffixes,
        tensor_names,
    )
    for name, tensor in tensors.items():
        state_dict[name] = _tensor_source_from_tensor(name, tensor)
        merged += 1
    if merged:
        log.info(
            "Model: Merged %s tensors selected by prefixes=%s suffixes=%s names=%s into the state dict",
            merged,
            normalized_prefixes,
            suffixes,
            tensor_names,
        )
    else:
        log.warn(
            "Model: No tensors matched out-of-model selectors prefixes=%s suffixes=%s names=%s",
            normalized_prefixes,
            suffixes,
            tensor_names,
        )


def _validate_exllamav3_publication_modules(owner) -> int:
    """Fail before META sync if a completed EXL3 result is still native.

    Recovery controllers may defer packed-module installation while they
    advance through activation boundaries.  Every module named by an EXL3
    quant-log row (``exl3_module``) must be present as an EXL3 module in the
    publication tree before the generic saver is allowed to materialize
    remaining META tensors.  Otherwise a native source weight can be
    reconstructed accidentally, defeating bounded recovery and potentially
    exhausting host memory on large MoE models.
    """

    modules = [
        entry["exl3_module"]
        for entry in (getattr(owner, "quant_log", None) or ())
        if isinstance(entry, dict) and "exl3_module" in entry
    ]
    if not modules:
        return 0
    if any(not isinstance(module, str) or not module for module in modules):
        raise RuntimeError(
            "EXL3 quant log contains a missing module identity"
        )
    expected = set(modules)
    actual = {
        name
        for name, module in owner.model.named_modules()
        if getattr(module, "QUANT_TYPE", None) == "exl3"
    }
    missing = sorted(expected - actual)
    if missing:
        raise RuntimeError(
            "EXL3 publication tree is missing packed modules: "
            f"actual={len(expected) - len(missing)} expected={len(expected)} "
            "missing="
            + ", ".join(missing[:8])
        )
    return len(expected)


def _exllamav3_checkpoint_passthrough_plan(owner, tensor_storage):
    """Describe an exact native checkpoint passthrough when names are stable.

    A lazy shell uses runtime module names, which can differ from the original
    safetensors keys after Transformers applies a conversion map.  Serializing
    untouched tensors from that shell silently renames native checkpoint state
    and can also materialize it unnecessarily.  When every EXL3 replacement
    has the same authoritative ``<module>.weight`` name in the source index,
    retain all other source entries byte-for-byte under their original names.
    """

    checkpoint_source = getattr(owner, "checkpoint_source", None)
    weight_map = getattr(checkpoint_source, "weight_map", None)
    source_root = getattr(checkpoint_source, "root", None)
    if not isinstance(weight_map, dict) or not weight_map:
        return None
    if not isinstance(source_root, str) or not source_root:
        return None
    if not isinstance(tensor_storage, dict) or not tensor_storage:
        return None

    quant_names = set()
    replaced_source_modules = set()
    source_candidates = getattr(
        owner,
        "exllamav3_checkpoint_module_candidates",
        None,
    )
    for module_name, entry in tensor_storage.items():
        if not isinstance(module_name, str) or not module_name:
            return None
        stored = entry.get("stored_tensors") if isinstance(entry, dict) else None
        if not isinstance(stored, dict) or not stored:
            return None
        names = set(stored)
        if any(
            not isinstance(name, str) or not name.startswith(f"{module_name}.")
            for name in names
        ):
            return None
        quant_names.update(names)
        if callable(source_candidates):
            candidates = source_candidates(module_name)
            if (
                not isinstance(candidates, (list, tuple))
                or not candidates
                or any(
                    not isinstance(candidate, str) or not candidate
                    for candidate in candidates
                )
                or len(set(candidates)) != len(candidates)
            ):
                raise RuntimeError(
                    "EXL3 checkpoint module candidates must be unique "
                    f"non-empty strings for {module_name}"
                )
        else:
            candidates = (module_name,)
        matches = [
            candidate
            for candidate in candidates
            if f"{candidate}.weight" in weight_map
        ]
        if len(matches) != 1:
            if callable(source_candidates):
                raise RuntimeError(
                    "EXL3 checkpoint module mapping is not unique for "
                    f"{module_name}: {matches}"
                )
            return None
        replaced_source_modules.add(matches[0])

    # Conversion-based architectures are eligible only when the publication
    # module identities themselves are also source-checkpoint identities. This
    # makes passthrough exact and keeps the fallback behavior for architectures
    # whose quantized prefixes require a more involved conversion contract.
    # An EXL3 module replaces the complete native module state, not only its
    # weight tensor.  Native FP8 checkpoints commonly keep auxiliary tensors
    # such as ``weight_scale_inv`` under the same prefix; preserving those
    # after replacing the weight leaks stale source state into the published
    # tensor namespace.  Match the complete authoritative source prefix.
    replaced_source_names = set()
    for name in weight_map:
        owner_name = name
        while "." in owner_name:
            owner_name = owner_name.rsplit(".", 1)[0]
            if owner_name in replaced_source_modules:
                replaced_source_names.add(name)
                break
    return {
        "checkpoint_source": checkpoint_source,
        "quant_names": frozenset(quant_names),
        "replaced_source_names": frozenset(replaced_source_names),
    }


def _torch_dtype_from_safetensors_name(name: str) -> torch.dtype:
    mapping = {
        "F64": torch.float64,
        "F32": torch.float32,
        "F16": torch.float16,
        "BF16": torch.bfloat16,
        "I64": torch.int64,
        "I32": torch.int32,
        "I16": torch.int16,
        "I8": torch.int8,
        "U8": torch.uint8,
        "BOOL": torch.bool,
    }
    optional = {
        "F8_E4M3": "float8_e4m3fn",
        "F8_E5M2": "float8_e5m2",
        "F8_E8M0": "float8_e8m0fnu",
    }
    attribute = optional.get(name)
    if attribute is not None and hasattr(torch, attribute):
        return getattr(torch, attribute)
    dtype = mapping.get(name)
    if dtype is None:
        raise ValueError(f"Unsupported safetensors dtype in checkpoint passthrough: {name}")
    return dtype


def _is_safe_relative_checkpoint_shard(shard_name: str) -> bool:
    """Return whether an index shard entry is a safe relative path.

    Safetensors indexes may reference shards in nested subdirectories, as the
    public ``reshard()`` per-layer layout does (``model.layers.0/layer.safetensors``).
    Accept those, but reject absolute or drive-qualified paths, backslashes,
    NUL bytes, and empty, ``.`` or ``..`` components so a shard cannot escape
    the checkpoint root.
    """

    try:
        validate_relative_checkpoint_path(shard_name, kind="checkpoint shard name")
    except CheckpointPathError:
        return False
    return True


def _exllamav3_owned_native_source_names(
    model,
    checkpoint_source,
    names,
) -> Optional[set]:
    """Return the subset of native source names the loaded model owns (#5029).

    The source index describes the whole on-disk checkpoint, which can contain
    entries the model never instantiated: layers above a reduced
    ``num_hidden_layers`` and MTP / next-token heads are the common cases. An
    exact passthrough that republishes them writes dense state the model does
    not have, inflating the saved checkpoint and the reload peak.

    An entry is owned when its owning module exists in the loaded model (the
    model's own state covers that module, possibly under an aliased spelling),
    or when a runtime parameter/buffer resolves to it through the checkpoint
    source's runtime -> checkpoint alias chain. ``None`` means ownership cannot
    be determined, which callers must treat as "keep every entry".
    """

    candidate_names = {str(name) for name in names}
    if not candidate_names:
        return set()

    named_modules = getattr(model, "named_modules", None)
    named_parameters = getattr(model, "named_parameters", None)
    if not callable(named_modules) or not callable(named_parameters):
        return None

    try:
        module_paths = set()
        runtime_names = set()
        for module_name, module in named_modules():
            module_paths.add(module_name)
            non_persistent = getattr(module, "_non_persistent_buffers_set", ())
            for buffer_name, _buffer in module.named_buffers(recurse=False):
                if buffer_name in non_persistent:
                    continue
                runtime_names.add(
                    f"{module_name}.{buffer_name}" if module_name else buffer_name
                )
        runtime_names.update(name for name, _parameter in named_parameters())
    except Exception:
        log.debug(
            "Model save: could not enumerate the loaded model's owned tensors",
            exc_info=True,
        )
        return None

    owned = {
        name
        for name in candidate_names
        if name.rpartition(".")[0] in module_paths
    }
    remaining = candidate_names - owned
    if remaining:
        # A converted or renamed checkpoint spells the same tensor differently.
        # Resolve every runtime name through the source's alias chain so an
        # owned tensor is never dropped just because its runtime spelling
        # differs from the checkpoint key.
        alias_resolver = getattr(checkpoint_source, "checkpoint_source_aliases", None)
        if callable(alias_resolver):
            for runtime_name in runtime_names:
                for candidate in alias_resolver(runtime_name):
                    if candidate in remaining:
                        owned.add(candidate)
                        remaining.discard(candidate)
                if not remaining:
                    break
    return owned


def _build_exllamav3_checkpoint_passthrough_state_dict(
    owner,
    plan,
    *,
    offload_root=None,
) -> Dict[str, TensorSource]:
    """Build packed EXL3 state plus exact, zero-copy native source entries."""

    quant_names = set(plan["quant_names"])
    state_dict = get_state_dict_for_save(
        owner.model,
        offload_root=offload_root,
        include_names=quant_names,
    )
    actual_quant_names = set(state_dict)
    if actual_quant_names != quant_names:
        missing = sorted(quant_names - actual_quant_names)
        unexpected = sorted(actual_quant_names - quant_names)
        raise RuntimeError(
            "EXL3 checkpoint passthrough packed tensor census differs: "
            f"actual={len(actual_quant_names)} expected={len(quant_names)} "
            f"missing={missing[:8]} unexpected={unexpected[:8]}"
        )

    checkpoint_source = plan["checkpoint_source"]
    source_root = os.path.realpath(checkpoint_source.root)
    weight_map = checkpoint_source.weight_map
    replaced = set(plan["replaced_source_names"])
    native_names = set(weight_map) - replaced
    owned_native_names = _exllamav3_owned_native_source_names(
        owner.model,
        checkpoint_source,
        native_names,
    )
    if owned_native_names is None:
        log.info(
            "Model save: checkpoint ownership is unknown; preserving all %s "
            "native source tensors.",
            len(native_names),
        )
    else:
        skipped_native_names = sorted(native_names - owned_native_names)
        native_names = owned_native_names
        if skipped_native_names:
            log.info(
                "Model save: skipped %s native source tensor(s) the loaded model "
                "does not own: %s",
                len(skipped_native_names),
                skipped_native_names[:8],
            )
    by_shard: Dict[str, List[str]] = {}
    for name in native_names:
        shard_name = weight_map.get(name)
        if not isinstance(shard_name, str) or not shard_name:
            raise RuntimeError(f"Invalid checkpoint shard for native tensor {name}")
        by_shard.setdefault(shard_name, []).append(name)

    native_sources: Dict[str, TensorSource] = {}
    for shard_name in sorted(by_shard):
        # Require a safe relative path: nested per-layer shards are valid, but
        # absolute paths, traversal, and backslashes are not. Hugging Face
        # snapshots intentionally store basename-only symlinks to the
        # repository's shared ``blobs`` directory, which is outside the
        # snapshot root after realpath resolution, so resolved paths are not
        # required to remain under the source root.
        if not _is_safe_relative_checkpoint_shard(shard_name):
            raise RuntimeError(f"Checkpoint shard name is unsafe: {shard_name}")
        shard_path = os.path.realpath(os.path.join(source_root, shard_name))
        if not os.path.isfile(shard_path):
            raise RuntimeError(f"Checkpoint shard is not a regular file: {shard_name}")
        with safe_open(shard_path, framework="pt", device="cpu") as handler:
            available = set(handler.keys())
            expected = set(by_shard[shard_name])
            missing = sorted(expected - available)
            if missing:
                raise RuntimeError(
                    f"Checkpoint shard is missing native tensors: {shard_name} {missing[:8]}"
                )
            for name in sorted(expected):
                tensor_slice = handler.get_slice(name)
                dtype = _torch_dtype_from_safetensors_name(tensor_slice.get_dtype())
                shape = tuple(tensor_slice.get_shape())
                native_sources[name] = TensorSource(
                    name=name,
                    torch_dtype=dtype,
                    shape=shape,
                    source=OffloadTensorRef(
                        path=shard_path,
                        torch_dtype=dtype,
                        shape=shape,
                        format="safetensors",
                        weight_name=name,
                    ),
                )

    collisions = set(native_sources).intersection(state_dict)
    if collisions:
        raise RuntimeError(
            "EXL3 checkpoint passthrough native/packed collision: "
            + ", ".join(sorted(collisions)[:8])
        )
    combined = {
        name: native_sources.get(name, state_dict.get(name))
        for name in sorted(set(native_sources).union(state_dict))
    }
    if any(source is None for source in combined.values()):
        raise RuntimeError("EXL3 checkpoint passthrough produced an empty tensor source")
    log.info(
        "Model save: preserving %s native source tensors under exact checkpoint names; "
        "publishing %s packed EXL3 tensors without native shell materialization.",
        len(native_sources),
        len(state_dict),
    )
    return combined


def _normalize_out_of_model_tensors_entries(
    entries: Optional[List[Union[str, Dict[str, Any]]]]
) -> tuple[List[str], List[str], List[str], List[str]]:
    # Normalize configured files/prefixes into explicit lists.
    copy_files: List[str] = []
    prefixes: List[str] = []
    suffixes: List[str] = []
    tensor_names: List[str] = []
    if not entries:
        return copy_files, prefixes, suffixes, tensor_names

    raw_entries = list(entries) if isinstance(entries, (list, tuple)) else [entries]
    for entry in raw_entries:
        if isinstance(entry, str):
            copy_files.append(entry)
            continue
        if not isinstance(entry, dict):
            raise TypeError("out_of_model_tensors entries must be dict.")

        files_value = entry.get("files")
        if files_value is not None:
            files = [files_value] if isinstance(files_value, str) else list(files_value)
            for file in files:
                if not isinstance(file, str) or not file:
                    raise ValueError("`files` entries must be non-empty strings.")
                copy_files.append(file)

        prefixes_value = entry.get("prefixes")
        if prefixes_value is not None:
            prefix_list = [prefixes_value] if isinstance(prefixes_value, str) else list(prefixes_value)
            for prefix in prefix_list:
                if not isinstance(prefix, str) or not prefix:
                    raise ValueError("`prefixes` entries must be non-empty strings.")
                prefixes.append(prefix)

        suffixes_value = entry.get("suffixes")
        if suffixes_value is not None:
            suffix_list = [suffixes_value] if isinstance(suffixes_value, str) else list(suffixes_value)
            for suffix in suffix_list:
                if not isinstance(suffix, str) or not suffix:
                    raise ValueError("`suffixes` entries must be non-empty strings.")
                suffixes.append(suffix)

        tensors_value = entry.get("tensors")
        if tensors_value is not None:
            tensors = [tensors_value] if isinstance(tensors_value, str) else list(tensors_value)
            for tensor_name in tensors:
                if not isinstance(tensor_name, str) or not tensor_name:
                    raise ValueError("`tensors` entries must be non-empty strings.")
                tensor_names.append(tensor_name)

    return copy_files, prefixes, suffixes, tensor_names


def _resolve_layer_split_group(tensor_name: str, layer_prefixes: Sequence[str]) -> tuple[str, bool]:
    for prefix in sorted((prefix for prefix in layer_prefixes if prefix), key=len, reverse=True):
        expected_prefix = f"{prefix}."
        if not tensor_name.startswith(expected_prefix):
            continue
        remainder = tensor_name[len(expected_prefix):]
        layer_idx, dot, _ = remainder.partition(".")
        if layer_idx.isdigit() and dot:
            return f"{prefix}.{layer_idx}", True

    if "." in tensor_name:
        return tensor_name.rsplit(".", 1)[0], False
    return "", False


def _module_is_leaf(model, module_name: str) -> bool:
    if not module_name:
        return False
    try:
        module = get_module_by_name(model, module_name)
    except Exception:
        return False
    return not any(True for _ in module.named_children())


def _authenticate_checkpoint_generation(save_dir, weight_map, state_dict, metadata):
    """Authenticate a complete previous generation before retaining its identity."""
    if not weight_map:
        filename = "model.safetensors"
        path = join(save_dir, filename)
        if _physical_shard_identity(path) is None:
            return None, {}
        try:
            with safe_open(path) as archive:
                weight_map = dict.fromkeys(archive.keys(), filename)
        except (OSError, ValueError):
            return None, {}
    if weight_map.keys() != state_dict.keys():
        return None, {}
    try:
        config = _read_json_object(join(save_dir, "quantize_config.json"))
    except (OSError, ValueError):
        return None, {}
    meta = config.get("meta")
    export_id = meta.get(META_FIELD_EXPORT_ID) if isinstance(meta, dict) else None
    if not isinstance(export_id, str) or not export_id:
        return None, {}

    expected_metadata = {**metadata, META_FIELD_EXPORT_ID: export_id}
    by_shard: Dict[str, list[TensorSource]] = {}
    try:
        for name, entry in state_dict.items():
            path = resolve_checkpoint_path(save_dir, weight_map[name], kind="checkpoint shard name")
            by_shard.setdefault(path, []).append(entry)
    except CheckpointPathError:
        return None, {}
    authenticated = {}
    for path, entries in by_shard.items():
        identity = _physical_shard_identity(path)
        if identity is None or not _existing_shard_matches(path, entries, expected_metadata):
            return None, {}
        if _physical_shard_identity(path) != identity:
            return None, {}
        authenticated[path] = (tuple(entry.name for entry in entries), identity)
    return export_id, authenticated


def _publish_staged_checkpoint(staging_dir: str, save_dir: str, index_name: str, *, remove_index: bool) -> None:
    """Install complete staged files and restore the previous files on a publication error."""
    files = [
        os.path.relpath(join(root, name), staging_dir)
        for root, _, names in os.walk(staging_dir)
        for name in names
    ]
    files.sort(key=lambda name: (name == index_name, name))
    if remove_index and os.path.isfile(join(save_dir, index_name)):
        files.append(index_name)

    rollback_dir = tempfile.mkdtemp(prefix=".gptqmodel-rollback-", dir=save_dir)
    saved = {}
    applied = []
    try:
        for position, name in enumerate(files):
            target = join(save_dir, name)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            if os.path.lexists(target):
                backup = join(rollback_dir, str(position))
                try:
                    os.link(target, backup, follow_symlinks=False)
                except OSError:
                    shutil.copy2(target, backup, follow_symlinks=False)
                saved[target] = backup
                source = join(staging_dir, name)
                if not os.path.islink(target) and os.path.isfile(source):
                    os.chmod(source, stat.S_IMODE(os.stat(target).st_mode))

        for name in files:
            target = join(save_dir, name)
            if remove_index and name == index_name:
                os.unlink(target)
            else:
                os.replace(join(staging_dir, name), target)
            applied.append(target)
    except BaseException:
        try:
            for target in reversed(applied):
                if target in saved:
                    os.replace(saved[target], target)
                else:
                    os.unlink(target)
        except OSError as exc:
            raise RuntimeError(f"Checkpoint recovery files remain in {rollback_dir}") from exc
        shutil.rmtree(rollback_dir)
        raise
    shutil.rmtree(rollback_dir)


def _write_checkpoint_shards(
    tensors: dict,
    dst: str,
    *,
    shard: ShardConfig,
    meta: Dict[str, str],
    model=None,
) -> dict:
    """Write one authoritative safetensors layout and retire superseded weights."""

    os.makedirs(dst, exist_ok=True)
    previous = _read_safetensors_weight_map(dst) or {}
    state_dict = {
        name: _tensor_source_from_tensor(name, tensors[name])
        for name in sorted(tensors)
    }
    # Stage every shard and the index before publishing any of them. A write
    # failure (or a full disk) must leave the previous checkpoint loadable
    # instead of replacing one shard of an older generation.
    with tempfile.TemporaryDirectory(prefix=".gptqmodel-shard-stage-", dir=dst) as stage:
        if shard.per_layer:
            files, weight_map, total_bytes = _stream_state_dict_to_layer_dirs(
                state_dict,
                dst=dst,
                meta=meta,
                shard=shard,
                model=model,
                staging_dir=stage,
            )
        else:
            files, weight_map, total_bytes = streaming_state_dict_to_shards(
                state_dict,
                dst=dst,
                meta=meta,
                limit=shard.limit,
                staging_dir=stage,
            )

        index_path = os.path.join(stage, "model.safetensors.index.json")
        os.makedirs(os.path.dirname(index_path), exist_ok=True)
        with open(index_path, "w", encoding="utf-8") as handle:
            json.dump(
                {"metadata": {"total_size": total_bytes}, "weight_map": weight_map},
                handle,
                indent=2,
            )
        _publish_staged_checkpoint(stage, dst, "model.safetensors.index.json", remove_index=False)

    _remove_weight_files(dst, "model", keep=[*files, "model.safetensors.index.json"])
    _retire_superseded_weight_shards(dst, previous.values(), files)
    return {"weight_map": weight_map, "shards": len(files), "total_bytes": total_bytes}


def _stream_state_dict_to_layer_dirs(
    state_dict: Dict[str, Any],
    dst: str,
    *,
    meta: Dict[str, str],
    shard: ShardConfig,
    model,
    staging_dir: str,
    authenticated_shards: Optional[Dict[str, tuple[tuple[str, ...], tuple[int, int, int, int]]]] = None,
) -> tuple[List[str], Dict[str, str], int]:
    layer_prefixes = shard.layer_prefixes or _detect_layer_prefixes(list(state_dict))
    grouped_state_dict: Dict[str, Dict[str, Any]] = {}
    layer_groups: Dict[str, bool] = {}
    for tensor_name, tensor_source in state_dict.items():
        group_name, is_layer_group = _resolve_layer_split_group(tensor_name, layer_prefixes)
        if shard.single_global and not is_layer_group:
            group_name = ""
        if group_name:
            try:
                validate_relative_checkpoint_path(
                    group_name, kind="per-layer group name"
                )
            except CheckpointPathError as exc:
                raise CheckpointPathError(
                    f"Unsafe per-layer group derived from checkpoint tensor "
                    f"{tensor_name!r}: {exc}"
                ) from exc
        group = grouped_state_dict.setdefault(group_name, {})
        group[tensor_name] = tensor_source
        layer_groups[group_name] = is_layer_group

    expected_files: List[str] = []
    tensor_to_filename: Dict[str, str] = {}
    total_size = 0
    for group_dir_name, group_state_dict in grouped_state_dict.items():
        is_layer_group = layer_groups[group_dir_name]
        directory = group_dir_name
        stem = "layer"
        if not is_layer_group:
            if shard.single_global:
                stem = "global"
            elif _module_is_leaf(model, group_dir_name):
                directory = ""
                stem = group_dir_name

        group_dir = join(dst, directory) if directory else dst
        relative_prefix = f"{directory}/" if directory else ""
        if directory:
            # The group name came from a checkpoint tensor. Re-resolve it at the
            # write boundary so staging cannot be redirected through a symlink.
            staged_group = resolve_checkpoint_path(
                staging_dir,
                directory,
                kind="per-layer staged group path",
            )
        else:
            staged_group = staging_dir

        group_expected_files, group_tensor_to_filename, group_total_size = streaming_state_dict_to_shards(
            group_state_dict,
            dst=group_dir,
            stem=stem,
            meta=meta,
            limit=shard.max_shard_size if is_layer_group else shard.limit,
            staging_dir=staged_group,
            authenticated_shards=authenticated_shards,
        )
        total_size += group_total_size

        expected_files.extend(relative_prefix + name for name in group_expected_files)

        for tensor_name, filename in group_tensor_to_filename.items():
            tensor_to_filename[tensor_name] = relative_prefix + filename

    return expected_files, tensor_to_filename, total_size


def _export_shell_device(qcfg) -> Optional[DEVICE]:
    """Device constraint the re-save export shell asks the kernel selector for.

    The shell only materializes the checkpoint's packed buffer layout and then
    loads the checkpoint into it; it never runs a forward pass. Some formats
    (AWQ GEMV / GEMV_FAST) only have accelerator kernels, so pinning AUTO to
    CPU rejects every candidate and fails the whole re-save with "No valid
    quant linear" (issue #4305). For those formats the shell drops the device
    constraint so the selector can still return the layout class.

    Formats that do have a CPU kernel keep asking for CPU: on an accelerator
    host, an unconstrained AUTO could otherwise pick a faster accelerator
    kernel whose in-memory buffer layout differs from the checkpoint's.
    """

    from ..utils.importer import get_auto_backend_kernel_mapping

    fmt = resolve_quant_format(qcfg.format, qcfg.method)
    method = qcfg.export_quant_method()
    candidates = get_auto_backend_kernel_mapping().get(method, {}).get(fmt, {})
    if any(
        DEVICE.ALL in cls.CONSTRAINTS.devices or DEVICE.CPU in cls.CONSTRAINTS.devices
        for cls in candidates.values()
    ):
        return DEVICE.CPU
    return None


def _correct_legacy_int3_shell_qzeros(model: torch.nn.Module) -> int:
    """Rewrite a re-save shell's raw pre-7.0 INT3 v1 qzeros.

    ``get_model_with_quantize`` fills the export shell from the original
    checkpoint. For a pre-7.0 GPT-QModel INT3 checkpoint those raw words use
    the swapped per-word constants, so serializing them under the current
    producer tag would corrupt the next load (#6375). The shell normally keeps
    the v1 layout; if a load path already applied the canonical v1 -> v2 shift,
    undo it, apply the legacy correction, then restore the logical words.
    """

    corrected = 0
    for module in model.modules():
        if (
            not isinstance(module, GPTQQuantLinear)
            or getattr(module, "bits", None) != 3
            or getattr(module, "pack_dtype", None) != torch.int32
        ):
            continue
        if module.qzero_format() == 1:
            module.qzeros.data.copy_(_correct_legacy_int3_qzeros(module.qzeros.data))
        else:
            raw = _revert_gptq_v1_qzeros_correction(module.qzeros.data, 3)
            module.qzeros.data.copy_(
                _correct_gptq_v1_qzeros(_correct_legacy_int3_qzeros(raw), 3)
            )
        corrected += 1
    return corrected


def ModelWriter(cls):
    def _eora_save(self, save_dir: str, model_save_dir: str = None):
        assert isinstance(self.quantize_config.adapter, Lora)

        assert hasattr(self, 'lora_results')

        # `save()` accepts a `pathlib.Path` for the model and `eora_dst`
        # directories; the PEFT config stores the base path as JSON text.
        save_dir = os.fspath(save_dir)
        if model_save_dir is not None:
            model_save_dir = os.fspath(model_save_dir)

        # Save the generated adapter tensors. Keep them on the model after the
        # export: a quantized model may be saved more than once, and
        # `_eora_generate()` also exports before a later `save()`. Deleting the
        # only copy after the first export left every later save without its
        # adapter (#5354).
        if self.lora_results:  # TODO REFRACTOR
            weights = {}
            target_modules = set()
            # convert the dict into safetensors compatible dict
            for key, adapter in self.lora_results.items():
                assert isinstance(adapter, Lora)
                # PEFT matches module names case-sensitively; MPT (`Wqkv`) and
                # Baichuan (`W_pack`) must keep their canonical casing in both
                # the tensor keys and `target_modules`.
                simple_module_name = key.split(".")[-1] # mlp.gate_proj => gate_proj
                target_modules.add(simple_module_name)

                # while key.startswith('model.'):
                #     key = key.removeprefix('model.') # some HF models use model. or model.model.

                # must normalize key since HF can load weights as `model.` or not based on what AutoModel is used
                weight_key = f"{HF_ADAPTER_WEIGHT_KEY_PREFIX}{key}"

                weights[f"{weight_key}.lora_A.weight"] = adapter.lora_A
                weights[f"{weight_key}.lora_B.weight"] = adapter.lora_B
                log.info(f"Adapter: EoRA weights found -> `{weight_key}.lora_A/Lora_B.weight`, rank = `{adapter.rank}`")

            weight_file_path = f"{save_dir.removesuffix('/')}/{HF_ADAPTER_FILE_NAME}"

            # Dynamic rank: export the ranks the adapters were actually built
            # with, one exact key per module. `dynamic` is first-match while
            # PEFT applies every `rank_pattern` key on its own, so copying the
            # rules verbatim would export ranks that were never trained. See
            # docs/adapter-rank-pattern-matching.md.
            rank_pattern = {}
            if getattr(self.quantize_config, "dynamic", None):
                rank_pattern = self.quantize_config.extract_adapter_rank_patterns(
                    module_ranks={
                        key: adapter.rank for key, adapter in self.lora_results.items()
                    },
                )

            # EoRA's residual targets a unit-scale correction. PEFT resolves
            # alpha per module, so mirroring dynamic ranks keeps every module's
            # `alpha / rank` ratio at one.
            alpha_pattern = dict(rank_pattern)
            lora_cfg = LoraConfig(base_model_name_or_path=model_save_dir,
                                  r=self.quantize_config.adapter.rank,
                                  lora_alpha=self.quantize_config.adapter.rank,
                                  target_modules=list(target_modules),
                                  rank_pattern=rank_pattern,
                                  alpha_pattern=alpha_pattern)
            lora_cfg.save(dst=save_dir)

            log.info(f"Adapter: Saving EoRA weights to -> `{save_dir}`")

            save_file(tensors=weights, filename=weight_file_path, metadata={"format": "pt"})

    cls.eora_save = _eora_save

    def _save_module_replacements(
            self,
            dst: Union[str, os.PathLike[str]],
            *,
            meta: Optional[Dict[str, str]] = None,
            quantizer: Optional[str] = None,
    ):
        """Save a module-replacement quantized model as a complete checkpoint."""
        save_dir = os.fspath(dst)
        if not self.quantized:
            raise ValueError("Save aborted as model is not quantized. Please call `quantize()` first.")
        prefixes = sorted({
            prefix for prefix in getattr(self, "_module_replacement_prefixes", set())
            if isinstance(prefix, str) and prefix
        })
        if not prefixes:
            raise ValueError("Module replacement save requires quantized module replacement prefixes.")
        _validate_nf12_payload_ownership(self, prefixes=prefixes)
        checkpoint_source = self.checkpoint_source or getattr(self, "_module_replacement_source", None)
        if checkpoint_source is None or not hasattr(checkpoint_source, "weight_map") or not hasattr(checkpoint_source, "root"):
            raise ValueError("Module replacement save requires a checkpoint source.")

        source_config = _read_source_config(getattr(checkpoint_source, "root", None))
        preserve_remote_code = _remote_code_export_preserved(
            source_config,
            trust_remote_code=bool(getattr(self, "trust_remote_code", False)),
        )

        source_root = os.path.realpath(checkpoint_source.root)
        save_root = os.path.realpath(save_dir)
        if source_root != save_root and os.path.commonpath((source_root, save_root)) == source_root:
            raise ValueError("Module replacement save destination must not be nested inside its checkpoint source.")
        source_files = frozenset(checkpoint_source.weight_map.values())
        index_name = getattr(checkpoint_source, "index_filename", None) or "model.safetensors.index.json"
        source_index = os.path.join(source_root, index_name)
        index = _read_json_object(source_index) if os.path.exists(source_index) else None
        conventional_files = frozenset({
            "model.safetensors", "pytorch_model.safetensors",
            "model.safetensors.index.json", "pytorch_model.safetensors.index.json",
        })
        selected_files = source_files | ({index_name} if index is not None else set())
        if any(os.path.lexists(os.path.join(save_root, name)) for name in conventional_files - selected_files):
            raise ValueError("Module replacement save destination contains another checkpoint layout.")

        os.makedirs(save_dir, exist_ok=True)

        _stamp_quantizer_meta(self.quantize_config, quantizer)

        metadata = _normalize_metadata(meta)
        metadata["format"] = "pt"
        rewritten_files, tensor_to_filename, _total_size, removed_names = _save_module_replacement_safetensors(
            self.model,
            checkpoint_source,
            prefixes,
            save_dir=save_dir,
            metadata=metadata,
            lm_head_name=self.lm_head,
        )
        _copy_missing_checkpoint_files(
            source_root, save_dir, include_python=preserve_remote_code,
            replace_files=source_files,
            skip_files=frozenset(rewritten_files) | {index_name} | (conventional_files - selected_files),
        )
        if index is not None:
            index_path = join(save_dir, index_name)
            weight_map = index.setdefault("weight_map", {})
            for tensor_name in removed_names:
                weight_map.pop(tensor_name, None)
            weight_map.update(tensor_to_filename)
            from datashoal import SafeTensors

            shard_headers = {}
            total_payload_bytes = 0
            for name, filename in weight_map.items():
                if filename not in shard_headers:
                    path = resolve_checkpoint_path(save_dir, filename, kind="checkpoint weight_map shard")
                    shard_headers[filename] = SafeTensors.wire.layout(path).wire.header()
                start, end = shard_headers[filename][name]["data_offsets"]
                total_payload_bytes += end - start
            index.setdefault("metadata", {})["total_size"] = total_payload_bytes
            with _atomic_shard_path(index_path) as temporary:
                with open(temporary, "w", encoding="utf-8") as handle:
                    handle.write(json.dumps(index, indent=2, sort_keys=True) + "\n")
        elif len(rewritten_files) > 1:
            log.warn("Module replacement save: no safetensors index found in `%s`; updated shards only.", save_dir)

        serialized_config = copy.deepcopy(self.quantize_config)
        quant_method, runtime_format = _quant_runtime_format(serialized_config)
        if quant_method == METHOD.GPTQ and runtime_format in (FORMAT.GPTQ, FORMAT.GPTQ_V2, FORMAT.GPTQ_P):
            embedding_modules = _replacement_embedding_modules(
                self, checkpoint_source.weight_map, tensor_to_filename, set(removed_names)
            )
            serialized_config.meta_set(META_FIELD_EMBEDDING_MODULES, embedding_modules)
        # A module-replacement save can pack an endpoint the source checkpoint
        # declared dense. `requantize(embed=OUTPUT/BOTH)` replaces
        # `lm_head` with a quantized module but leaves the source `lm_head`
        # flag untouched, so the saved checkpoint used to claim a dense head
        # while shipping `lm_head.qweight` (#6244). Derive the flag from the
        # module that is actually serialized: vLLM keys its `ParallelLMHead`
        # method off it, and `hf_compat_warnings` below keys the HF hazard off
        # the same flag.
        get_output_embeddings = getattr(self, "get_output_embeddings", None)
        output_head = get_output_embeddings() if callable(get_output_embeddings) else None
        if isinstance(output_head, BaseQuantLinear):
            serialized_config.lm_head = True
        for compat_warning in hf_compat_warnings(
            serialized_config,
            runtime_format,
            model=getattr(self, "model", None),
        ):
            log.warn(f"Model: {compat_warning}")
        serialized_config.save(save_dir)
        model_config = source_config if source_config is not None else _read_json_object(join(save_dir, "config.json"))
        model_config["quantization_config"] = _read_json_object(
            os.path.join(save_dir, "quantize_config.json")
        )
        runtime_config = getattr(self.model, "config", None)
        if runtime_config is not None and hasattr(runtime_config, "tie_word_embeddings"):
            tie_word_embeddings = bool(runtime_config.tie_word_embeddings)
            # The wrapper flag can claim a tie while the checkpoint stores a
            # distinct head (#4799). A packed head cannot be tied to the input
            # embedding, and the loader resolves that pair as untied, so
            # recording `true` would make the saved checkpoint unloadable.
            # Without a vocabulary head, the flag can tie encoder and decoder input tables.
            resolved_tie = lm_head_is_tied(self.model, self.lm_head) if self.lm_head else None
            if resolved_tie is not None:
                tie_word_embeddings = resolved_tie
            if isinstance(output_head, BaseQuantLinear):
                tie_word_embeddings = False
            model_config["tie_word_embeddings"] = tie_word_embeddings
        # `_copy_missing_checkpoint_files` copied the source checkpoint `.py`
        # files only when the export keeps remote-code metadata.
        _preserve_remote_code_config(
            model_config,
            source_config,
            self.model,
            trust_remote_code=bool(getattr(self, "trust_remote_code", False)),
        )
        _write_config_json(save_dir, model_config)

        if preserve_remote_code:
            copy_py_files(src=self.model_local_path, dst=save_dir)
        _save_tokenizer_and_processor(self, save_dir)
        # Generation settings are part of the save contract. The auxiliary-file
        # copy above only reproduces what the source checkpoint already had, so
        # edits made on the live model (``max_new_tokens`` and friends) would be
        # dropped unless the live config is serialized here (#5387).
        _save_live_generation_config(self.model, save_dir, require_can_generate=False)

    cls._save_module_replacements = _save_module_replacements

    def _save_quantized(
            self,
            dst: Union[str, os.PathLike[str]],
            *,
            shard: ShardConfig,
            meta: Optional[Dict[str, str]] = None,
            quantizer: Optional[str] = None,
            eora_dst: Optional[str] = None,
    ):
        """save quantized model and configs to local disk"""
        if not self.quantized:
            raise ValueError("Save aborted as model is not quantized. Please call `quantize()` first.")
        if getattr(self, "_quantized_no_module", False):
            raise ValueError("Save aborted: `quantize()` ran but quantized no module. Check the `dynamic` exclusions.")

        save_dir = os.fspath(dst)
        if shard.per_layer and not shard.layer_prefixes:
            shard = replace(shard, layer_prefixes=self.extract_layers_node())

        if getattr(self.quantize_config, "method", None) == METHOD.TT_BLOCKFLOAT:
            if quantizer is not None or eora_dst is not None:
                raise ValueError("Block float checkpoints do not support quantizer or eora_dst")
            # Block float is a pre-quantized storage format: the modules already
            # hold packed codes on the hardware grid, so the generic writer has
            # nothing to pack and would rebuild a dense model it cannot
            # represent. Export the packed state verbatim instead.
            from ..utils.tt_blockfloat_quant import (
                save_blockfloat_model,
            )

            tokenizer = getattr(self, "tokenizer", None)
            tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
            if not hasattr(tokenizer, "save"):
                tokenizer = None
            # Honour the same shard limit and header metadata the generic path
            # uses. Ignoring them silently changed the published layout and
            # dropped caller metadata.
            info = save_blockfloat_model(
                self.model,
                save_dir,
                bits=self.quantize_config.bits,
                embed_bits=int(getattr(self.quantize_config, "embed_bits", 8) or 8),
                tokenizer=tokenizer,
                meta=meta,
                shard=shard,
            )
            # Generation settings are part of the save contract. This early
            # return would otherwise drop ``generation_config.json`` and change
            # stopping behaviour on reload.
            _save_live_generation_config(self.model, save_dir, require_can_generate=False)
            log.info(
                f"Saved tt-blockfloat checkpoint to {save_dir}: "
                f"{info['layers']} packed modules, {info['payload_bytes'] / (1 << 20):.2f} MiB "
                f"in {info['shards']} shard(s)"
            )
            return info

        metadata_dict = _normalize_metadata(meta)
        max_shard_size_bytes = shard.max_shard_size if shard.per_layer else shard.limit
        if KERNEL_FEATURE.SHARDS not in self.qlinear_kernel.SUPPORTS and max_shard_size_bytes is not None:
            log.warn("Sharding is not supported for this quant. Disabling sharding.")
            shard = replace(shard, max_shard_size=None)

        (
            copy_tensor_files,
            prefix_entries,
            suffix_entries,
            tensor_name_entries,
        ) = _normalize_out_of_model_tensors_entries(
            getattr(self, "out_of_model_tensors", None)
        )
        out_of_model_state_dict: Dict[str, TensorSource] = {}
        if prefix_entries or suffix_entries or tensor_name_entries:
            _merge_selected_tensors_into_state_dict(
                prefix_entries, suffix_entries, tensor_name_entries,
                self.model_local_path, out_of_model_state_dict,
            )

        pre_quantized_size_mb = get_model_files_size(self.model_local_path)
        pre_quantized_size_gb = pre_quantized_size_mb / 1024

        # write gptqmodel tooling fingerprint to config
        _stamp_quantizer_meta(self.quantize_config, quantizer)

        _stamp_save_meta(self.quantize_config)

        # The config, quantize_config and model may be edited in place in save_quantized.
        config = copy.deepcopy(self.model.config)
        # A wrapper flag can claim a tie while the checkpoint (and the live
        # model) stores a distinct head. A packed head cannot share the input
        # embedding, and the loader resolves that pair as untied, so persist
        # the resolved decision or the saved checkpoint cannot be reloaded
        # (#4799, #9666).
        resolved_tie = lm_head_is_tied(self.model, self.lm_head) if self.lm_head else None
        if resolved_tie is not None:
            config.tie_word_embeddings = resolved_tie
        output_embeddings = self.get_output_embeddings() if callable(
            getattr(self, "get_output_embeddings", None)
        ) else None
        if isinstance(output_embeddings, BaseQuantLinear):
            config.tie_word_embeddings = False

        quantize_config = copy.deepcopy(self.quantize_config)
        _record_gguf_block_fallbacks(self, quantize_config)

        quant_method, runtime_format = _quant_runtime_format(quantize_config)

        if quant_method == METHOD.AFFINEQUANT:
            from ..nn_modules.qlinear.affinequant import AffineQuantLinear

            for name, module in self.model.named_modules():
                if not isinstance(module, AffineQuantLinear):
                    continue
                for field in ("layout_version", "use_matrix"):
                    packed_value = getattr(module, field)
                    configured_value = getattr(quantize_config, field)
                    if type(configured_value) is not type(packed_value) or configured_value != packed_value:
                        raise ValueError(
                            f"Cannot change {field} while saving an AffineQuant checkpoint: "
                            f"`{name}` was packed with {packed_value!r}, got {configured_value!r}."
                        )

        affine_gptq_checkpoint = quant_method == METHOD.GPTQ and runtime_format in (
            FORMAT.GPTQ, FORMAT.GPTQ_V2, FORMAT.GPTQ_P,
        )

        # The caller may have edited a dynamic rule after packing. A changed
        # sign policy would silently select a different decoder on reload.
        signed = isinstance(quantize_config, GPTQConfig) and quantize_config.uses_signed_scales()
        if affine_gptq_checkpoint:
            for name, module in self.model.named_modules():
                if not isinstance(module, GPTQQuantLinear):
                    continue
                expected = signed and _uses_signed_grid(
                    quantize_config.dynamic_get(name, "iterative", quantize_config.iterative)
                )
                if expected != getattr(module, "gptq_signed_scales", False):
                    raise ValueError(f"{name}: cannot change the signed scale policy after packing.")

        # Fail before writing any config when a loaded checkpoint's format was
        # changed to a layout that cannot be converted exactly.
        if self.load_quantized_model:
            resolve_resave_format_conversion(quantize_config)

        if quant_method == METHOD.AQLM:
            from ..nn_modules.qlinear.aqlm_torch import AQLMLinear

            layout_fields = (
                "layout_version", "bits", "num_codebooks", "nbits_per_codebook", "in_group_size", "out_group_size",
            )
            for name, module in self.model.named_modules():
                if not isinstance(module, AQLMLinear):
                    continue
                for field in layout_fields:
                    stored = getattr(module, field)
                    requested = getattr(quantize_config, field)
                    if stored != requested:
                        raise ValueError(
                            f"Cannot save AQLM module {name!r} with {field}={requested!r}; "
                            f"the packed module uses {stored!r}."
                        )

        checkpoint_passthrough_plan = None

        if runtime_format == FORMAT.GPTQ_V2:
            log.warn(
                f"Using 'format = {FORMAT.GPTQ_V2}': the serialized model is only supported by GPT-QModel version >= {MIN_VERSION_WITH_V2}."
            )

        for compat_warning in hf_compat_warnings(
            quantize_config,
            runtime_format,
            model=getattr(self, "model", None),
        ):
            log.warn(f"Model: {compat_warning}")

        if runtime_format == FORMAT.EXL3:
            _validate_exllamav3_publication_modules(self)
            tensor_storage = build_exllamav3_tensor_storage(self.model)
            quantize_config.tensor_storage = tensor_storage
            self.quantize_config.tensor_storage = copy.deepcopy(tensor_storage)
            checkpoint_passthrough_plan = _exllamav3_checkpoint_passthrough_plan(
                self,
                tensor_storage,
            )

        # Build the save-time shell in a local. Replacing ``self.model`` would
        # leave the caller's live model pointing at a CPU kernel that returns
        # wrong logits after ``save()``.
        model_for_save = self.model
        if self.load_quantized_model and runtime_format != FORMAT.EXL3:
            # The writer mixin is also used outside ``BaseQModel`` (tests and
            # external integrators drive it directly). ``_checkpoint_repo_path``
            # is recorded by the wrapper constructor, so fall back to the
            # selected checkpoint path instead of requiring that attribute.
            model_for_save = self.get_model_with_quantize(
                qcfg=quantize_config,
                src=getattr(
                    self,
                    "_checkpoint_repo_path",
                    getattr(self, "model_local_path", None),
                ),
            )
            live_generation_config = getattr(self.model, "generation_config", None)
            if live_generation_config is not None:
                # The save-time shell derives its generation config from the
                # model config. Preserve the live checkpoint settings instead.
                model_for_save.generation_config = copy.deepcopy(live_generation_config)

        # AWQ leaves the definition's non-decoder towers dense, and external
        # AWQ loaders only skip modules named in `modules_to_not_convert`.
        # Add the definition-owned dense containers before config.json and
        # quantize_config.json are written (#6192).
        if getattr(quantize_config, "method", None) == METHOD.AWQ:
            dense_modules = _awq_dense_base_modules(self, model_for_save)
            if dense_modules:
                declared = list(quantize_config.modules_to_not_convert or [])
                quantize_config.modules_to_not_convert = list(
                    dict.fromkeys([*declared, *dense_modules])
                )

        offload_root = self.quantize_config.offload.path if getattr(getattr(self.quantize_config, "offload", None), "enabled", False) else None

        # Ordinary shell saves need native runtime tensors materialized. Exact
        # checkpoint passthrough instead reads untouched tensors directly under
        # their authoritative source names and therefore deliberately skips
        # this memory-heavy conversion step.
        if not self.load_quantized_model and checkpoint_passthrough_plan is None:
            # A quantized module owns its packed payload, which can share the
            # `weight` leaf with the dense source checkpoint tensor. Aliasing
            # those tensors by name would overwrite the packed codes, so leave
            # every module with a `QUANT_TYPE` to `get_state_dict_for_save`,
            # which restores it from the offload bundle the quantizer wrote.
            quantized_module_types = _quantized_module_types(model_for_save)
            materialize_all_meta_from_source(
                shell_model=model_for_save,
                checkpoint_source=self.checkpoint_source,
                skip_module_types=quantized_module_types,
            )
            materialized_layers = _materialize_meta_layers_from_source(
                model_for_save,
                self.checkpoint_source,
                skip_module_types=quantized_module_types,
            )
            if materialized_layers:
                log.info(
                    "Model save: materialized %s meta layer modules from checkpoint source.",
                    materialized_layers,
                )
            restored_meta = _materialize_remaining_meta_params_from_source(
                model_for_save,
                self.checkpoint_source,
                skip_module_types=quantized_module_types,
            )
            if restored_meta:
                log.info(
                    "Model save: materialized %s remaining meta params from checkpoint source.",
                    restored_meta,
                )
        elif checkpoint_passthrough_plan is not None:
            log.info(
                "Model save: exact native checkpoint passthrough enabled; "
                "skipping native shell materialization."
            )

        if checkpoint_passthrough_plan is not None:
            state_dict = _build_exllamav3_checkpoint_passthrough_state_dict(
                self,
                checkpoint_passthrough_plan,
                offload_root=offload_root,
            )
            # Definition-declared auxiliary tensors remain part of the
            # export even when their runtime owners were never instantiated.
            # Native passthrough and packed owners retain source authority.
            for name, source in out_of_model_state_dict.items():
                if name not in checkpoint_passthrough_plan["replaced_source_names"]:
                    state_dict.setdefault(name, source)
        else:
            state_dict = get_state_dict_for_save(model_for_save, offload_root=offload_root)
            state_dict.update(out_of_model_state_dict)
        out_of_model_state_dict.clear()
        checkpoint_key_for_save = getattr(self, "checkpoint_key_for_save", None)
        if callable(checkpoint_key_for_save) and checkpoint_passthrough_plan is None:
            state_dict = _convert_checkpoint_state_dict_keys(state_dict, checkpoint_key_for_save)

        if affine_gptq_checkpoint:
            embedding_modules = _embedding_module_names_for_save(
                model_for_save, checkpoint_key_for_save
            )
            quantize_config.meta_set(META_FIELD_EMBEDDING_MODULES, embedding_modules)

        # Protect the export root before writing metadata or any split group.
        _validate_nf12_payload_ownership(self)
        _validate_offload_sources_outside_save_dir(
            state_dict,
            save_dir,
            models=(self.model, model_for_save),
            offload_root=offload_root,
        )

        model_base_name = "model"
        model_save_name = model_base_name + ".safetensors"

        metadata_dict["format"] = "pt"
        if signed:
            metadata_dict.update(
                quant_method=METHOD.GPTQ.value, checkpoint_format=FORMAT.GPTQ_V2.value, gptq_signed_scales="true",
            )
        elif quant_method == METHOD.NVFP4:
            metadata_dict.update(
                quant_method=METHOD.NVFP4.value,
                nvfp4_bits=str(quantize_config.bits),
                nvfp4_block_size=str(quantize_config.block_size),
            )
        elif quant_method == METHOD.MDBF:
            metadata_dict.update(
                quant_method=METHOD.MDBF.value,
                checkpoint_format=FORMAT.MDBF.value,
                mdbf_target_bits=str(quantize_config.target_bits),
                mdbf_envelope_rank=str(quantize_config.envelope_rank),
                mdbf_paths=str(quantize_config.paths),
            )
        elif quant_method == METHOD.CDQUANT:
            metadata_dict.update(
                quant_method=METHOD.CDQUANT.value,
                checkpoint_format=FORMAT.CDQUANT.value,
                layout_version=quantize_config.layout_version,
                cdquant_bits=str(quantize_config.bits),
                cdquant_group_size=str(quantize_config.group_size),
            )
        elif quant_method == METHOD.MIXLLM:
            metadata_dict.update(
                quant_method=METHOD.MIXLLM.value,
                checkpoint_format=FORMAT.MIXLLM.value,
                layout_version=quantize_config.layout_version,
                mixllm_bits=str(quantize_config.bits),
                mixllm_high_bits=str(quantize_config.high_bits),
                mixllm_high_percent=str(quantize_config.high_percent),
                mixllm_group_size=str(quantize_config.group_size),
            )
        elif quant_method == METHOD.OWQ:
            metadata_dict.update(
                quant_method=METHOD.OWQ.value,
                checkpoint_format=FORMAT.OWQ.value,
                layout_version=quantize_config.layout_version,
                owq_bits=str(quantize_config.bits),
                owq_weak_columns=(
                    "auto"
                    if quantize_config.weak_columns is None
                    else str(quantize_config.weak_columns)
                ),
            )
        elif quant_method == METHOD.QUIK:
            metadata_dict.update(
                quant_method=METHOD.QUIK.value,
                checkpoint_format=FORMAT.QUIK.value,
                layout_version=quantize_config.layout_version,
                quik_bits=str(quantize_config.bits),
                quik_kept_columns=(
                    "auto"
                    if quantize_config.kept_columns is None
                    else str(quantize_config.kept_columns)
                ),
                quik_activation_bits=str(quantize_config.activation_bits),
            )
        elif quant_method == METHOD.RPTQ:
            metadata_dict.update(
                quant_method=METHOD.RPTQ.value,
                checkpoint_format=FORMAT.RPTQ.value,
                layout_version=quantize_config.layout_version,
                rptq_bits=str(quantize_config.bits),
                rptq_group_size=str(quantize_config.group_size),
                rptq_activation_bits=str(quantize_config.activation_bits),
                rptq_activation_dynamic=str(quantize_config.activation_dynamic),
                rptq_clusters=str(quantize_config.clusters),
                rptq_solver=quantize_config.solver,
                rptq_hessian_mode=quantize_config.hessian_mode,
            )
        elif quant_method == METHOD.KRONQ:
            metadata_dict.update(
                quant_method=METHOD.KRONQ.value,
                checkpoint_format=FORMAT.KRONQ.value,
                layout_version=quantize_config.layout_version,
                kronq_bits=str(quantize_config.bits),
                kronq_group_size=str(quantize_config.group_size),
                kronq_rotation=str(quantize_config.rotation),
                kronq_seed=str(quantize_config.seed),
            )
        elif quant_method == METHOD.SQUEEZELLM:
            metadata_dict.update(
                quant_method=METHOD.SQUEEZELLM.value,
                checkpoint_format=FORMAT.SQUEEZELLM.value,
                layout_version=quantize_config.layout_version,
                squeezellm_bits=str(quantize_config.bits),
                squeezellm_outlier_mode=str(quantize_config.outlier_mode),
                squeezellm_sensitivity_percent=str(
                    quantize_config.sensitivity_percent
                ),
                squeezellm_outlier_percent=str(
                    quantize_config.outlier_percent
                ),
                squeezellm_outlier_iqr_range=str(
                    quantize_config.outlier_iqr_range
                ),
            )
        elif quant_method == METHOD.RECAST:
            metadata_dict.update(
                quant_method=METHOD.RECAST.value,
                checkpoint_format=FORMAT.RECAST.value,
                layout_version=quantize_config.layout_version,
                recast_bits=str(quantize_config.bits),
                recast_group_size=str(quantize_config.group_size),
                recast_mode=quantize_config.recast_mode,
            )
        elif quant_method == METHOD.AFFINEQUANT:
            metadata_dict.update(
                quant_method=METHOD.AFFINEQUANT.value,
                checkpoint_format=FORMAT.AFFINEQUANT.value,
                layout_version=quantize_config.layout_version,
                affinequant_bits=str(quantize_config.bits),
                affinequant_group_size=str(quantize_config.group_size),
                affinequant_sym=str(bool(quantize_config.sym)).lower(),
                affinequant_use_matrix=str(bool(quantize_config.use_matrix)).lower(),
            )
        elif quant_method == METHOD.DUQUANT:
            metadata_dict.update(
                quant_method=METHOD.DUQUANT.value,
                checkpoint_format=FORMAT.DUQUANT.value,
                layout_version=quantize_config.layout_version,
                duquant_bits=str(quantize_config.bits),
                duquant_group_size=str(quantize_config.group_size),
                duquant_activation_bits=str(quantize_config.activation_bits),
                duquant_block_size=str(quantize_config.block_size),
                duquant_max_rotation_steps=str(quantize_config.max_rotation_steps),
                duquant_permutation_rounds=str(quantize_config.permutation_rounds),
                duquant_alpha=str(quantize_config.alpha),
                duquant_clip_ratio_activation=str(quantize_config.clip_ratio_activation),
                duquant_clip_ratio_weight=str(quantize_config.clip_ratio_weight),
                duquant_rotation_seed=str(quantize_config.rotation_seed),
                duquant_shared_rotation=str(bool(quantize_config.shared_rotation)).lower(),
                duquant_smoothing=str(bool(quantize_config.smoothing)).lower(),
            )
        elif quant_method == METHOD.FLATQUANT:
            metadata_dict.update(
                quant_method=METHOD.FLATQUANT.value,
                checkpoint_format=FORMAT.FLATQUANT.value,
                layout_version=quantize_config.layout_version,
                flatquant_bits=str(quantize_config.bits),
                flatquant_act_bits=str(quantize_config.a_bits),
                flatquant_group_size=str(quantize_config.group_size),
                flatquant_sym=str(bool(quantize_config.sym)).lower(),
            )
        elif quant_method == METHOD.AQLM:
            metadata_dict.update(
                quant_method=METHOD.AQLM.value,
                checkpoint_format=FORMAT.AQLM.value,
                layout_version=quantize_config.layout_version,
                aqlm_bits=str(quantize_config.bits),
                aqlm_num_codebooks=str(quantize_config.num_codebooks),
                aqlm_nbits_per_codebook=str(quantize_config.nbits_per_codebook),
                aqlm_in_group_size=str(quantize_config.in_group_size),
                aqlm_out_group_size=str(quantize_config.out_group_size),
            )
        elif quant_method == METHOD.GPTVQ:
            metadata_dict.update(
                quant_method=METHOD.GPTVQ.value,
                checkpoint_format=FORMAT.GPTVQ.value,
                layout_version=quantize_config.layout_version,
                gptvq_bits=str(quantize_config.bits),
                gptvq_group_size=str(quantize_config.group_size),
                gptvq_group_columns=str(quantize_config.group_columns),
                gptvq_group_rows=str(quantize_config.group_rows),
                gptvq_vector_size=str(quantize_config.vector_size),
                gptvq_index_bits=str(quantize_config.index_bits),
                gptvq_kmeans_iters=str(quantize_config.kmeans_iters),
            )
        elif quant_method == METHOD.AAAC:
            metadata_dict.update(
                quant_method=METHOD.AAAC.value,
                checkpoint_format=FORMAT.AAAC.value,
                layout_version=quantize_config.layout_version,
                aaac_bits=str(quantize_config.bits),
                aaac_group_size=str(quantize_config.group_size),
                aaac_selection_group_size=str(quantize_config.selection_group_size),
                aaac_scale_type=str(quantize_config.scale_type),
                aaac_outer_iters=str(quantize_config.outer_iters),
                aaac_inner_iters=str(quantize_config.inner_iters),
            )
        elif quant_method == METHOD.SPQR:
            metadata_dict.update(
                quant_method=METHOD.SPQR.value,
                checkpoint_format=FORMAT.SPQR.value,
                layout_version=quantize_config.layout_version,
                spqr_bits=str(quantize_config.bits),
                spqr_group_size=str(quantize_config.group_size),
                spqr_row_group_size=str(quantize_config.row_group_size),
                spqr_outlier_relative_threshold=str(
                    quantize_config.outlier_relative_threshold
                ),
                spqr_simplified_outliers=str(
                    bool(quantize_config.simplified_outliers)
                ).lower(),
            )
        elif quant_method == METHOD.SLIM_LLM:
            metadata_dict.update(
                quant_method=METHOD.SLIM_LLM.value,
                checkpoint_format=FORMAT.SLIM_LLM.value,
                layout_version=quantize_config.layout_version,
                slim_llm_bits=str(quantize_config.bits),
                slim_llm_group_size=str(quantize_config.group_size),
                slim_llm_use_sba=str(bool(quantize_config.use_sba)).lower(),
                slim_llm_use_sqc=str(bool(quantize_config.use_sqc)).lower(),
                slim_llm_salience_weight=str(quantize_config.salience_weight),
                slim_llm_tau_radius=str(quantize_config.tau_radius),
                slim_llm_tau_steps=str(quantize_config.tau_steps),
                slim_llm_sba_tokens=str(quantize_config.sba_tokens),
            )
        elif quant_method == METHOD.FTQ:
            metadata_dict.update(quant_method=METHOD.FTQ.value, ftq_version="1", ftq_bits=str(quantize_config.bits))
        elif quant_method == METHOD.CPTC:
            metadata_dict.update(
                quant_method=METHOD.CPTC.value,
                cptc_bits=str(quantize_config.bits),
                cptc_depth=str(quantize_config.trellis_depth),
                cptc_table_q=str(quantize_config.table_q),
                cptc_codebook_format=quantize_config.codebook.format,
                cptc_block_size=str(quantize_config.block_size),
            )
            if quantize_config.yaqa:
                metadata_dict["cptc_layout"] = "yaqa"
        if shard.per_layer:
            log.warn(
                "Model: per-layer output writes one sub-directory per decoder layer. "
                "SGLang currently has a loading bug with this layout and cannot load it "
                "directly; bypass it by loading with GPT-QModel, or re-save with "
                "SaveConfig(shard=None) for SGLang deployments."
            )

        previous_map = _read_safetensors_weight_map(save_dir)
        previous_shards = set(previous_map.values()) if previous_map else set()
        authenticated_shards = {}
        if affine_gptq_checkpoint:
            export_id, authenticated_shards = _authenticate_checkpoint_generation(
                save_dir, previous_map, state_dict, metadata_dict,
            )
            if export_id is None:
                export_id = uuid.uuid4().hex
            quantize_config.meta_set(META_FIELD_EXPORT_ID, export_id)
            metadata_dict[META_FIELD_EXPORT_ID] = export_id

        os.makedirs(save_dir, exist_ok=True)
        index_save_name = model_save_name + ".index.json"
        with tempfile.TemporaryDirectory(prefix=".gptqmodel-stage-", dir=save_dir) as stage:
            if shard.per_layer:
                expected_files, tensor_to_filename, total_size_bytes = _stream_state_dict_to_layer_dirs(
                    state_dict,
                    dst=save_dir,
                    meta=metadata_dict,
                    shard=shard,
                    model=model_for_save,
                    staging_dir=stage,
                    authenticated_shards=authenticated_shards,
                )
            else:
                expected_files, tensor_to_filename, total_size_bytes = streaming_state_dict_to_shards(
                    state_dict,
                    dst=save_dir,
                    stem=model_base_name,
                    meta=metadata_dict,
                    limit=shard.limit,
                    staging_dir=stage,
                    authenticated_shards=authenticated_shards,
                )

            if self.quant_log:
                with open(os.path.join(stage, "quant_log.csv"), mode='w', newline='') as file:
                    w = csv.writer(file)
                    w.writerow([PROCESS_LOG_LAYER, PROCESS_LOG_MODULE, QUANT_LOG_LOSS,
                                QUANT_LOG_LOSS_KIND, QUANT_LOG_NSAMPLES, QUANT_LOG_DAMP, PROCESS_LOG_TIME])
                    w.writerows([[entry.get(PROCESS_LOG_LAYER), entry.get(PROCESS_LOG_MODULE), entry.get(QUANT_LOG_LOSS),
                                  entry.get(QUANT_LOG_LOSS_KIND), entry.get(QUANT_LOG_NSAMPLES), entry.get(QUANT_LOG_DAMP),
                                  entry.get(PROCESS_LOG_TIME)] for entry in self.quant_log])

            # --- start config save block ---
            # Keep the Transformers config small. EXL3's per-tensor storage map can
            # be tens of megabytes and already has an authoritative home in
            # quantize_config.json. Embedding a second copy in config.json exceeds
            # Hub's config renderer limit and makes ordinary AutoConfig loading
            # needlessly expensive. vLLM/GPTQModel load the complete EXL3 manifest
            # from the external quantization config filename.
            config.quantization_config = _quantization_config_for_model_config(
                quantize_config,
                runtime_format,
            )
            # Optimum's HF loader guesses the decoder container from a short list
            # unless the checkpoint names it. A loaded checkpoint's explicit value
            # wins so a re-save never rewrites it.
            source_quantization_config = getattr(
                getattr(self.model, "config", None), "quantization_config", None
            )
            if isinstance(source_quantization_config, dict):
                existing_block_name = source_quantization_config.get("block_name_to_quantize")
            else:
                existing_block_name = getattr(
                    source_quantization_config, "block_name_to_quantize", None
                )
            block_name = (
                existing_block_name
                if isinstance(existing_block_name, str) and existing_block_name
                else _gptq_block_name_to_quantize(self, model_for_save, quantize_config)
            )
            if block_name:
                config.quantization_config["block_name_to_quantize"] = block_name
            explicit_quantized_modules = _gptq_explicit_quantized_modules(
                quantize_config, model_for_save, owner=self
            )
            if explicit_quantized_modules is not None:
                # Optimum quantizes exactly this set; without it, dynamic `-:` and
                # definition `:!` exclusions load as uninitialized Marlin layers in
                # plain HF.
                if callable(checkpoint_key_for_save) and checkpoint_passthrough_plan is None:
                    explicit_quantized_modules = [
                        sorted(
                            _checkpoint_module_key(name, checkpoint_key_for_save)
                            for name in group
                        )
                        for group in explicit_quantized_modules
                    ]
                config.quantization_config["modules_in_block_to_quantize"] = (
                    explicit_quantized_modules
                )
            def strip_attn_impl_fields(target: Any) -> Dict[str, Any]:
                removed: Dict[str, Any] = {}
                for attr in ("attn_implementation", "resolved_attn"):
                    if hasattr(target, attr):
                        original = getattr(target, attr)
                        try:
                            delattr(target, attr)
                            removed[attr] = original
                        except AttributeError:
                            # Some config properties, including Qwen2's
                            # attention implementation, have no deleter.
                            continue
                return removed

            generation_config = getattr(model_for_save, "generation_config", None)
            removed_config_attention_attrs: Dict[str, Any] = {}
            removed_generation_attention_attrs: Dict[str, Any] = {}
            preserve_remote_code = False

            try:
                removed_config_attention_attrs = strip_attn_impl_fields(config)
                if generation_config is not None:
                    removed_generation_attention_attrs = strip_attn_impl_fields(generation_config)

                # Save model metadata directly. Calling model.save_pretrained with
                # an empty state_dict deletes resumable shards in recent
                # Transformers releases because they are absent from the supplied
                # (empty) checkpoint.
                preserve_remote_code = _save_model_configs_without_weights(
                    model_for_save,
                    stage,
                    self.model_local_path,
                    trust_remote_code=bool(getattr(self, "trust_remote_code", False)),
                    export_config=config,
                )
            finally:
                for attr, value in removed_config_attention_attrs.items():
                    setattr(config, attr, value)
                if generation_config is not None:
                    for attr, value in removed_generation_attention_attrs.items():
                        setattr(generation_config, attr, value)

            gen_config_path = os.path.join(stage, "generation_config.json")
            if sanitize_generation_config_file(gen_config_path):
                log.info("Model: Sanitized `generation_config.json` before packaging.")

            # Save `quantize_config.json`
            prepare_quantize_config_for_save = getattr(self, "prepare_quantize_config_for_save", None)
            if callable(prepare_quantize_config_for_save):
                prepare_quantize_config_for_save(quantize_config)
            # `-:` exclusions may be regexes. vLLM/SGLang consume
            # `modules_to_not_convert` as plain substrings, so resolve them to the
            # modules this checkpoint actually left dense (#6190).
            resolve_excluded_modules = getattr(quantize_config, "resolve_excluded_modules", None)
            if callable(resolve_excluded_modules):
                resolve_excluded_modules(model_for_save)
            quantize_config.save(stage)

            if quantize_config.dynamic:
                # Transformers sorts nested keys, but dynamic rules use first-match order.
                saved_quant_config = _read_json_object(os.path.join(stage, "quantize_config.json"))
                saved_config = _read_json_object(os.path.join(stage, "config.json"))
                saved_config["quantization_config"]["dynamic"] = (
                    saved_quant_config["dynamic"]
                )
                excluded = saved_quant_config.get("modules_to_not_convert")
                if excluded:
                    saved_config["quantization_config"]["modules_to_not_convert"] = excluded
                else:
                    saved_config["quantization_config"].pop("modules_to_not_convert", None)
                _write_config_json(stage, saved_config)

            # --- end config save block ---

            if quant_method == METHOD.VPTQ:
                from ..nn_modules.qlinear.vptq_torch import VPTQLinear

                # Key the exact output dimensions by the packed names the decoder reads.
                shapes = {}
                for name, module in model_for_save.named_modules():
                    if isinstance(module, VPTQLinear):
                        indices_key = f"{name}.indices"
                        if callable(checkpoint_key_for_save):
                            indices_key = checkpoint_key_for_save(indices_key)
                        shape = [module.out_features, module.in_features]
                        shapes[indices_key.removesuffix(".indices")] = (
                            {"shape": shape, "transpose": True}
                            if getattr(module, "dense_weight_transposed", False)
                            else shape
                        )
                with _atomic_shard_path(join(stage, VPTQ_WEIGHT_SHAPES_FILE)) as temporary:
                    with open(temporary, "w", encoding="utf-8") as handle:
                        handle.write(json.dumps(shapes, indent=2, sort_keys=True) + "\n")

            needs_index = shard.per_layer or len(expected_files) > 1
            if needs_index:
                index = {
                    "metadata": {"total_size": total_size_bytes},
                    "weight_map": tensor_to_filename,
                }
                with open(join(stage, index_save_name), "w", encoding="utf-8") as f:
                    f.write(json.dumps(index, indent=2, sort_keys=True) + "\n")
            _publish_staged_checkpoint(stage, save_dir, index_save_name, remove_index=not needs_index)

        log.info("Model: Saved quantized config metadata to `%s`.", save_dir)
        total_size_mb = total_size_bytes / (1024 * 1024)
        _remove_weight_files(save_dir, model_base_name, keep=[*expected_files, index_save_name])
        _retire_superseded_weight_shards(save_dir, previous_shards, expected_files)

        # A stale legacy export in the output directory would shadow the
        # canonical files written above on the next load.
        # Only the exact AutoGPTQ name this config resolves to is removed
        # (#5723); exports for other bit/group layouts keep their files.
        legacy_bits = getattr(self.quantize_config, "bits", None)
        legacy_group_size = getattr(self.quantize_config, "group_size", None)
        if legacy_bits is not None and legacy_group_size is not None:
            _remove_weight_files(save_dir, f"gptq_model-{legacy_bits}bit-{legacy_group_size}g")

        state_dict.clear()

        # Only a training run owns exportable EoRA tensors. Inference adapters are inputs.
        if self.quantize_config.adapter and getattr(self, "lora_results", None):
            _eora_save(self, save_dir=eora_dst if eora_dst else self.quantize_config.adapter.path, model_save_dir=save_dir)

        # Copy any requested safetensors files without modifying the index
        for tensor_file_name in copy_tensor_files:
            original_tensor_path = os.path.join(self.model_local_path, tensor_file_name)
            if not os.path.exists(original_tensor_path):
                log.warn(
                    f"Model: out_of_model_tensors configured with '{tensor_file_name}', "
                    f"but the file was not found at '{original_tensor_path}'"
                )
                continue

            assert_auxiliary_copy_allowed(
                self.model_local_path, original_tensor_path, kind="out_of_model_tensors file"
            )
            target_tensor_path = os.path.join(save_dir, tensor_file_name)
            shutil.copy2(original_tensor_path, target_tensor_path)
            log.info(
                f"Model: Copied {tensor_file_name} from original model directory to quantized model directory"
            )

        # If the saved model is a loaded quantized model, do not calculate the size diff.
        if not self.load_quantized_model:
            total_size_gb = total_size_mb / 1024
            size_diff_mb = pre_quantized_size_mb - total_size_mb
            size_diff_gb = size_diff_mb / 1024
            percent_diff = (size_diff_mb / pre_quantized_size_mb) * 100
            log.info(f"Pre-Quantized model size: {pre_quantized_size_mb:.2f}MB, {pre_quantized_size_gb:.2f}GB")
            log.info(f"Quantized model size: {total_size_mb:.2f}MB, {total_size_gb:.2f}GB")
            log.info(f"Size difference: {size_diff_mb:.2f}MB, {size_diff_gb:.2f}GB - {percent_diff:.2f}%")

        # Copy .py files only when the export actually keeps remote-code
        # metadata: a definition-owned config loads from package code, and its
        # source `auto_map` was dropped above.
        if preserve_remote_code:
            copy_py_files(src=self.model_local_path, dst=save_dir)

        _save_tokenizer_and_processor(self, save_dir)

        _copy_declared_checkpoint_auxiliary_files(self, save_dir)

        if self.tokenizer:
            # Use source model's tokenizer_class for cross-version compatibility
            # (transformers 5.0 save_pretrained writes "TokenizersBackend" which older versions can't load)
            source_tokenizer_config = get_tokenizer_config(self.model_local_path)
            source_tokenizer_class = source_tokenizer_config.get("tokenizer_class")

            if source_tokenizer_class:
                # fix https://github.com/huggingface/transformers/issues/35832
                # if source tokenizer_class lacks "Fast" suffix but tokenizer is actually fast, add it
                if (not source_tokenizer_class.endswith("Fast")) and isinstance(self.tokenizer.tokenizer, TokenizersBackend):
                    source_tokenizer_class = source_tokenizer_class + "Fast"

                saved_tokenizer_config = get_tokenizer_config(save_dir)
                if saved_tokenizer_config.get("tokenizer_class") != source_tokenizer_class:
                    saved_tokenizer_config["tokenizer_class"] = source_tokenizer_class
                    with open(os.path.join(save_dir, "tokenizer_config.json"), "w", encoding="utf-8") as f:
                        json.dump(saved_tokenizer_config, f, indent=2, ensure_ascii=False)


    cls._save_quantized = _save_quantized

    def get_model_with_quantize(self, qcfg, src):

        # Re-saving a loaded quantized model rebuilds the shell here. transformers'
        # ``from_config`` wraps construction in ``local_torch_dtype``, a
        # process-global ``torch.set_default_dtype``; without the shared lock this
        # save-side build races concurrent loads (issue #4204, regression of #4129).
        from .loader import model_load_lock

        selection = getattr(self, "_checkpoint_selection", None)
        if selection is not None:
            # Reopen the same checkpoint the load selected. Prefer the
            # materialized directory: a save must not resolve a moving Hub
            # branch again, and a local read cannot drift from the weights.
            if selection.local_path is not None:
                src = selection.local_path
                config_load_kwargs = dict(selection.local_kwargs)
            else:
                src = selection.source
                config_load_kwargs = dict(selection.hub_kwargs)
        else:
            config_load_kwargs = dict(getattr(self, "_config_load_kwargs", {}) or {})
        trust_remote_code = resolve_trust_remote_code(
            src, trust_remote_code=self.trust_remote_code, **config_load_kwargs
        )
        config = load_model_config(
            src,
            trust_remote_code=trust_remote_code,
            **config_load_kwargs,
        )
        model_dtype = get_config_dtype(config)

        with model_load_lock():
            # Only transformers' ``local_torch_dtype`` window mutates the
            # process-global default dtype, and that window holds the writer
            # itself (#5304); compiled forwards may overlap the rest of the
            # shell rebuild (#5268).
            model = self.loader.build(
                config, dtype=model_dtype, trust_remote_code=trust_remote_code
            )

            # Re-saving a loaded quantized checkpoint must rebuild the shell the
            # loader built: the same per-expert MoE linears (issue #4589) and the
            # same quantized slots, including `dynamic`-quantized embedding
            # endpoints (#5207).
            from .loader import (
                _canonicalize_checkpoint_dynamic,
                _canonicalize_external_checkpoint_filters,
                _defuse_export_shell,
                _select_export_shell_modules,
            )

            _defuse_export_shell(type(self), model)
            _canonicalize_external_checkpoint_filters(self, model, qcfg, self.checkpoint_file_name)
            if qcfg.method in (METHOD.GPTQ, METHOD.QESC):
                _canonicalize_checkpoint_dynamic(self, model, qcfg, self.checkpoint_file_name)
            modules = _select_export_shell_modules(
                self, model, qcfg, config, checkpoint_dir=src,
                checkpoint=self.checkpoint_file_name,
            )

            make_quant(
                model,
                qcfg=qcfg,
                quant_result=modules,
                backend=BACKEND.AUTO,
                lm_head_name=self.lm_head,
                pack=True,
                # Layout-only selection: see ``_export_shell_device``.
                device=_export_shell_device(qcfg),
                # Register quantized-module biases at the checkpoint/model width
                # so a bf16/fp32 bias cannot overflow an fp16 placeholder
                # before ``load_weights`` copies it in.
                bias_dtype=model_dtype,
            )

        # A definition may reattach runtime modules that ``make_quant`` did not
        # replace (for example DiffusionGemma's tied decoder leaves). The
        # checkpoint fill below runs the same unmaterialized-parameter guard as
        # the loader, so apply the hook before it, exactly like the load path
        # (#5514, #5716).
        model = type(self).after_make_quant(model)

        # The export shell starts with zero-filled buffers, so its live qzeros
        # layout must be declared before the checkpoint words land. accelerate
        # refills every key a shard omits from these buffers; without the
        # declaration a stale v1 placeholder would relabel the shard's v2 words
        # and convert them again (issue #4166). The native W4A load assigns the
        # raw words directly and needs the same declaration: otherwise the shell
        # labels them with its own (target) format and a re-save shifts every
        # zero point by one (issue #4323).
        source_format = getattr(qcfg, "_checkpoint_format_on_disk", None)
        if source_format is None:
            source_format = resolve_quant_format(qcfg.format, qcfg.method)
        # Prime every GPTQ qzero checkpoint layout, not only the continuous
        # gptq/gptq_v2 pair. Planar gptq_p (5/6/7-bit) also stores logical
        # v2 words; leaving the shell's placeholder v1 label makes the save
        # hook apply the v1->v2 shift a second time and changes every zero
        # point (#9613).
        qzeros_layout = checkpoint_qzeros_layout(source_format)
        if qzeros_layout is not None:
            for module in model.modules():
                if isinstance(module, GPTQQuantLinear):
                    module._checkpoint_format_on_disk = source_format
                    module.qzero_format(format=qzeros_layout)
        if qcfg.activation_mode in {"w4afp8", "w4a_nvfp4"}:
            _load_native_w4a_for_save(model, self.checkpoint_file_name, activation_mode=qcfg.activation_mode)
            # Validate a requested layout change, but do not apply the v1/v2
            # shift here: ``_load_from_state_dict`` already normalized the live
            # words to this kernel's runtime layout, and ``_save_to_state_dict``
            # converts that layout to the target checkpoint format. Applying
            # ``convert_loaded_qzeros_for_format_change`` would shift a second
            # time.
            resolve_resave_format_conversion(qcfg)
        else:
            shell_key_converter = _export_shell_key_converter(self, model)
            load_weights(
                model,
                # The checkpoint may use a legacy layout; fill the shell under
                # its runtime names (issue #4802).
                key_converter=shell_key_converter,
                # Do not cast the export shell. Each quantized module
                # allocates its buffers in the checkpoint's storage dtype
                # (packed FP8 weight, FP16 GPTQ scales, FP32 QQQ
                # ``s_channel``), and the loader's ``dtype=None`` path copies a
                # checkpoint tensor into that existing dtype. Passing the model
                # dtype narrowed every packed/scale buffer to bf16/fp16, so an
                # FP8 re-save was no longer loadable and GPTQ/QQQ re-saves were
                # lossy (issue #4303).
                dtype=None,
                src=self.checkpoint_file_name,
                # The shell allocates non-quantized buffers (for example a
                # quantized module's bias) in the model dtype. When a legacy
                # checkpoint stores one at another dtype, restore the
                # checkpoint value instead of republishing the narrowed shell
                # slot (issue #4379).
                restore_checkpoint_buffer_dtypes=True,
                # Load each tensor exactly once through an explicit placement
                # (an in-place load would run the whole module
                # ``load_state_dict`` path once per shard).
                placement=Placement.single("cpu"),
            )
            _validate_export_shell_quantized_slots(
                model, self.checkpoint_file_name, key_converter=shell_key_converter,
            )
            legacy_int3_producer = getattr(qcfg, "_legacy_int3_qzero_producer", None)
            if legacy_int3_producer is not None:
                corrected = _correct_legacy_int3_shell_qzeros(model)
                if corrected:
                    log.info(
                        "Model: rewrote pre-7.0 INT3 qzeros from GPT-QModel %s to "
                        "the canonical v1 layout on %s modules (#6375).",
                        legacy_int3_producer,
                        corrected,
                    )
            resave_conversion = resolve_resave_format_conversion(qcfg)
            if resave_conversion is not None:
                source_format, target_format = resave_conversion
                converted = convert_loaded_qzeros_for_format_change(
                    model, source_format, target_format,
                )
                log.info(
                    "Model: converted qzeros for format change `%s` -> `%s` on %s modules.",
                    source_format,
                    target_format,
                    converted,
                )
        # The rebuilt shell now carries the target layout; do not convert again
        # if its state dict is serialized directly.
        target_format = resolve_quant_format(qcfg.format, qcfg.method)
        for module in model.modules():
            if isinstance(module, GPTQQuantLinear):
                module._checkpoint_format_on_disk = target_format
        torch_empty_cache()
        return model

    cls.get_model_with_quantize = get_model_with_quantize

    return cls
