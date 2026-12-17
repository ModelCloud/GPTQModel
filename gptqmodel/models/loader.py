# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
# Marlin format: IST-DASLab contributors, MIT, https://github.com/IST-DASLab/marlin
# BitBLAS format: Microsoft Research contributors, Apache-2.0, https://github.com/microsoft/BitBLAS

from __future__ import annotations

import copy
import difflib
import inspect
import json
import os
import shutil
import threading
import time
import weakref
from contextlib import nullcontext
from functools import lru_cache, partial, wraps
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from itertools import chain
from types import MethodType
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Union

import pcre
import torch

from .. import _model_global_state
from ..utils.artifact_security import UnsafeModelArtifactError, validate_checkpoint_artifacts
from ..utils.hf import _compile_keep_in_fp32_matcher
from ..utils.kernel import KernelConfig, configure_kernel
from ..utils.modelscope import ensure_modelscope_available
from ..utils.p2p import P2PConfig, configure_p2p
from ..utils.rocm import IS_ROCM, warn_unsupported_rocm
from ..utils.structure import print_module_tree
from ..utils.tied_weights import (
    lm_head_is_tied,
    resolve_tied_weights_keys,
    retie_tied_weights,
    snapshot_materialized_tied_weights,
    tied_weights_keys,
    word_embeddings_tied,
)
from ..weight_loader.source import CheckpointSource
from ..weight_loader.translate import CheckpointTranslator


if ensure_modelscope_available():
    from modelscope import snapshot_download
else:
    from huggingface_hub import snapshot_download

try:
    from huggingface_hub.errors import IncompleteSnapshotError
except ImportError:  # pragma: no cover - huggingface_hub < 2 has no such check
    class IncompleteSnapshotError(Exception):
        """Placeholder for a Hub version that never raises this error."""

from packaging.version import InvalidVersion, Version

from gptqmodel_torch import defusing as defuser

from ..adapter.adapter import Adapter, normalize_adapter
from ..adapter.remote import configure_explicit_remote_adapter, resolve_checkpoint_adapter_path
from ..nn_modules.exllamav3 import ExllamaV3Linear
from ..nn_modules.exllamav3_torch import ExllamaV3TorchLinear
from ..nn_modules.qlinear import BaseQuantLinear, GPTQQuantLinear, checkpoint_qzeros_layout
from ..nn_modules.qlinear.allspark import AllSparkLinear
from ..nn_modules.qlinear.allspark_awq import AllSparkAwqLinear
from ..nn_modules.qlinear.exllamav2 import ExllamaV2Linear
from ..nn_modules.qlinear.fitq import FITQLinear
from ..nn_modules.qlinear.fp8 import TorchFP8Linear
from ..nn_modules.qlinear.tetra_torch import TetraLinear
from ..nn_modules.qlinear.vptq_torch import VPTQLinear
from ..quantization import QuantizeConfig
from ..quantization.config import (
    FORMAT,
    METHOD,
    MIN_VERSION_WITH_V2,
    AutoModuleDecoderConfig,
    BaseQuantizeConfig,
    configure_dynamic_override_cache_for_model,
    dynamic_override_cache_stats,
    log_dynamic_override_cache_stats,
    resolve_model_rotation,
    resolve_quant_format,
)
from ..quantization.dtype import device_supports_dtype, device_supports_native_fp4, quark_floatx_formats
from ..utils.backend import (
    BACKEND,
    NATIVE_TTNN_BACKENDS,
    PROFILE,
    backend_for_activation,
    normalize_backend,
    normalize_profile,
)
from ..utils.backend_config import Backend, RuntimeConfig, resolve_backend_config, resolve_quantize_backend
from ..utils.exllamav3 import replace_exllamav3_placeholders
from ..utils.hf import (
    INTERNAL_CHECKPOINT_SELECTION_KWARG,
    INTERNAL_HF_GGUF_FILE_KWARG,
    CheckpointSelection,
    align_generation_config_pad_token,
    assert_loaded_model_state,
    get_config_selection_kwargs,
    get_hf_config_dtype,
    get_hf_gguf_load_kwargs,
    has_native_transformers_model_support,
    load_hf_tokenizer,
    load_model_config,
    normalize_model_id_or_path_for_hf_gguf,
    normalize_torch_dtype_kwarg,
    resolve_checkpoint_subfolder,
    resolve_trust_remote_code,
    set_hf_config_dtype,
    suspend_hf_weight_init,
)
from ..utils.importer import (
    _selector_devices,
    auto_select_device,
    coerce_placement,
    expand_selector_device_family,
    get_kernel_for_backend,
    normalize_device_placement,
    select_quant_linear,
    selector_device_family,
)
from ..utils.inspect import safe_kwargs_call
from ..utils.logger import setup_logger
from ..utils.model import (
    apply_no_placement,
    auto_dtype,
    co_locate_shared_module_aliases,
    convert_gptq_v1_to_v2_format,
    find_config_seq_len,
    find_modules,
    get_checkpoints,
    get_layers_with_prefixes,
    get_module_by_name_prefix,
    get_module_name,
    gptqmodel_post_init,
    has_cpu_offload_hooks,
    is_embeddings_module_quantized,
    load_checkpoint_in_model_then_tie_weights,
    make_quant,
    no_placement_module_names,
    placement_entries,
    simple_dispatch_model,
    validate_checkpoint_qweights,
)
from ..utils.remote_code import get_class_from_dynamic_module
from ..utils.torch import xla_device_count
from ._const import DEVICE, EXPERT_INDEX_PLACEHOLDER, HAS_NPU, normalize_device
from .ports.runtime import PretrainedConfig, is_flash_attn_2_available


if TYPE_CHECKING:
    from ..utils import internal_gguf


def __getattr__(name: str):
    """Resolve optional GGUF imports and legacy global-state names."""
    if name in ("_ModelGlobalStateLock", "_MODEL_GLOBAL_STATE_LOCK"):
        return getattr(_model_global_state, name)
    if name == "internal_gguf":
        from ..utils import internal_gguf as value
    elif name == "GGUFTorchLinear":
        from ..nn_modules.qlinear.gguf import GGUFTorchLinear as value
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


log = setup_logger()


def _model_keep_in_fp32_strict_names(model) -> Optional[List[str]]:
    """Concrete runtime tensor names the model pins to fp32 for every half dtype.

    transformers 5.x declares these on ``_keep_in_fp32_modules_strict`` and
    keeps them fp32 for fp16 *and* bf16. The checkpoint loader only honors
    ``keep_in_fp32_modules`` for fp16, so the quantized-load path restores
    them explicitly (issue #5151). Buffers are included: the DeepSeek-V3 /
    GLM-4.x routers store ``e_score_correction_bias`` as a buffer, and ERNIE
    declares the ``gate.weight`` parameter.
    """

    matcher = _compile_keep_in_fp32_matcher(
        model, attrs=("_keep_in_fp32_modules_strict",)
    )
    if matcher is None:
        return None

    names = [
        name for name, _ in model.named_parameters() if matcher(name)
    ]
    names.extend(name for name, _ in model.named_buffers() if matcher(name))
    return names or None


# A source layout can need several declared renames before a key matches the
# runtime shell (``deepseek_v4``: ``layers.N.attn.norm.weight`` needs
# ``\.attn\.`` -> ``.self_attn.`` and then ``\.norm\.`` -> ``.kv_norm.``).
# Bound the walk so two rules that rename each other cannot cycle.
_MAX_CHECKPOINT_KEY_RENAMES = 8


def _runtime_checkpoint_names(model) -> frozenset[str]:
    """Names of every parameter and buffer the runtime shell can receive.

    A GPT-QModel writer stores runtime names, so a checkpoint key in this set is
    already in the layout the checkpoint loader has to load. Tied weights keep both names
    because ``remove_duplicate=False`` does not collapse them by storage.
    Config-like stand-ins without modules return an empty set, which leaves the
    raw Transformers conversion map in charge.
    """

    named_parameters = getattr(model, "named_parameters", None)
    named_buffers = getattr(model, "named_buffers", None)
    if not callable(named_parameters) or not callable(named_buffers):
        return frozenset()

    names = {name for name, _ in named_parameters(remove_duplicate=False)}
    names.update(name for name, _ in named_buffers(remove_duplicate=False))
    return frozenset(names)


def _checkpoint_key_converter(cls, model, *, to_runtime: bool):
    r"""Return the key converter the quantized loader should apply.

    A definition may declare an explicit ``checkpoint_key_for_load`` /
    ``checkpoint_key_for_save``. Every other family falls back to its
    Transformers checkpoint conversion map, inferred from the live model, so a
    legacy-layout checkpoint (Transformers 4.x keys such as ``model.layers.*``
    and ``visual.*``) is remapped to the runtime names.

    That map describes a *source* layout only, and some families declare
    patterns wide enough to also match runtime keys. ``deepseek_v4`` renames
    ``\.norm\.`` -> ``.kv_norm.`` for the source key
    ``layers.N.attn.norm.weight``, which also matches the runtime
    ``model.norm.weight``; no runtime parameter is called
    ``model.kv_norm.weight``, so the renamed final norm was reported missing
    (#5131). The converter is therefore idempotent on the shell's own names: a
    key that already names a runtime parameter or buffer is never renamed, and
    a rename chain is only adopted when it lands on one. Converting a
    checkpoint written by GPT-QModel is the identity.
    """

    from gptqmodel_torch.attention_keys import canonicalize_attention_key
    from gptqmodel_torch.checkpoint_keys import (
        canonicalize_checkpoint_leaf,
        canonicalize_container_key,
        canonicalize_moe_router,
    )

    explicit = getattr(
        cls,
        "checkpoint_key_for_load" if to_runtime else "checkpoint_key_for_save",
        None,
    )
    if not callable(explicit):
        explicit = None

    try:
        mapping = cls.resolve_hf_conversion_map_reversed(target_model=model)
    except Exception:
        log.debug("Loader: could not infer an HF checkpoint conversion map", exc_info=True)
        mapping = None
    # Runtime names only exist for the load direction. The save direction is
    # asked for checkpoint-side names (for example quantized module aliases),
    # where a module name is not a parameter name.
    runtime_names = _runtime_checkpoint_names(model) if to_runtime else frozenset()

    def has_module(path: str) -> bool:
        prefix = path + "."
        return any(runtime.startswith(prefix) for runtime in runtime_names)

    def rename_once(name: str) -> str:
        if explicit is not None:
            return explicit(name)
        if mapping is None:
            return name
        return CheckpointTranslator.convert_hf_checkpoint_key(name, mapping, to_runtime=to_runtime)

    def canonical(name: str) -> str:
        return canonicalize_moe_router(
            canonicalize_checkpoint_leaf(
                canonicalize_attention_key(canonicalize_container_key(name, exists=has_module))
            )
        )

    def convert(name: str) -> str:
        renamed = rename_once(name)
        if name in runtime_names:
            # Idempotence check: the key already resolves on this shell, so a
            # matching source-side pattern must not rename it again.
            if renamed != name:
                log.debug(
                    "Loader: keeping runtime checkpoint key `%s`; the HF conversion map "
                    "would rename it to `%s`, which is not a parameter of this model",
                    name,
                    renamed,
                )
            return name

        if not to_runtime:
            return renamed

        candidate = canonical(renamed)
        if candidate in runtime_names:
            return candidate

        # ``canonicalize_moe_router`` turns a dense ``mlp.gate`` into
        # ``mlp.router``. Families that mix dense and routed layers only have
        # the router on some layers, so fall back to the leaf-only rename.
        leaf_candidate = canonicalize_checkpoint_leaf(canonicalize_attention_key(renamed))
        if leaf_candidate in runtime_names:
            return leaf_candidate

        # Some shells keep a released projection leaf inside a renamed
        # attention container or MoE router submodule. For example,
        # ``SiglipMultiheadAttentionPoolingHead`` keeps ``head.self_attn.out_proj``
        # while ``ZayaRouterMLP`` keeps ``mlp.router.router_mlp.fc1``/``fc2``,
        # where rewriting ``out_proj`` -> ``out`` or ``fc1`` -> ``up`` misses.
        # Accept container-only and container+router renames when the leaf
        # rewrite misses.
        container_candidate = canonicalize_container_key(renamed, exists=has_module)
        if container_candidate in runtime_names:
            return container_candidate

        router_candidate = canonicalize_moe_router(container_candidate)
        if router_candidate in runtime_names:
            return router_candidate

        if renamed == name:
            return renamed

        # A source layout can need several renames before it matches the shell.
        # Adopt the first chain result that resolves on this model; otherwise
        # keep the single rename so families whose map matches once are
        # unchanged.
        current = renamed
        for _ in range(_MAX_CHECKPOINT_KEY_RENAMES):
            candidate = rename_once(current)
            if candidate == current:
                break
            if candidate in runtime_names:
                return candidate
            canonical_candidate = canonical(candidate)
            if canonical_candidate in runtime_names:
                return canonical_candidate
            current = candidate
        return renamed

    return convert


def _canonicalize_external_checkpoint_filters(owner, model, qcfg, checkpoint) -> None:
    """Bind producer module filters to the live owners of their checkpoint weights."""

    inclusions = qcfg.external_module_inclusions()
    exclusions = getattr(qcfg, "_external_exclusion_patterns", ())
    if not inclusions and not exclusions:
        return

    from ..quantization.config import _external_exclusion_dynamic_pattern
    from ..utils.model import _checkpoint_tensor_keys

    source_keys = _checkpoint_tensor_keys(checkpoint)
    if not source_keys:
        return
    exclude_patterns = tuple(
        pcre.compile(pattern) for value in exclusions
        if (pattern := _external_exclusion_dynamic_pattern(value)) is not None
    )
    source_modules = {
        name.rsplit(".", 1)[0] for name in source_keys
        if name.endswith((".weight", ".qweight"))
    }
    runtime_modules = find_modules(model)
    convert = _checkpoint_key_converter(owner, model, to_runtime=True)
    additional_inclusions = []
    additional_exclusions = {}
    for source in sorted(source_modules.difference(runtime_modules)):
        included = inclusions and any(source.endswith(pattern) for pattern in inclusions)
        excluded = any(pattern.match(source) for pattern in exclude_patterns)
        if not included and not excluded:
            continue
        # Quantized slots do not exist yet, so resolve the owner through the
        # runtime shell's dense weight. The actual payload is read later.
        runtime = convert(f"{source}.weight").removesuffix(".weight")
        if runtime not in runtime_modules or runtime in source_modules:
            continue
        if included:
            additional_inclusions.append(runtime)
        if excluded:
            additional_exclusions[f"-:^{pcre.escape(runtime)}$"] = {}

    if additional_inclusions:
        qcfg._external_module_inclusions = tuple(dict.fromkeys((*inclusions, *additional_inclusions)))
    if additional_exclusions:
        qcfg.dynamic = {**additional_exclusions, **(qcfg.dynamic or {})}


def _canonicalize_checkpoint_dynamic(owner, model, qcfg, checkpoint) -> None:
    """Resolve dynamic module rules against checkpoint-owned runtime weights."""

    if not qcfg.dynamic or qcfg.format not in (FORMAT.CPTC, FORMAT.GPTQ, FORMAT.GPTQ_V2, FORMAT.GPTQ_P):
        return

    from ..quantization.config import dynamic_matching_pattern
    from ..utils.model import _checkpoint_tensor_keys

    runtime_modules = find_modules(model)
    source_modules = {
        key.rsplit(".", 1)[0]
        for key in _checkpoint_tensor_keys(checkpoint) or ()
        if key.endswith((".cptc_packed", ".qweight", ".weight"))
    }
    convert = _checkpoint_key_converter(owner, model, to_runtime=True)
    ranks = {pattern: index for index, pattern in enumerate(qcfg.dynamic)}
    changes = {}
    for source in sorted(source_modules.difference(runtime_modules)):
        # Quantized placeholders are built after this phase, so resolve each
        # source through the dense weight of its current module owner.
        runtime = convert(f"{source}.weight").removesuffix(".weight")
        if runtime not in runtime_modules or runtime in source_modules:
            continue
        source_rule = dynamic_matching_pattern(qcfg.dynamic, source)
        runtime_rule = dynamic_matching_pattern(qcfg.dynamic, runtime)
        if qcfg.format != FORMAT.CPTC:
            # Preserve GPTQ's first match across the released and runtime
            # names. CPTC retains its existing checkpoint-name precedence.
            if source_rule is None or ranks[source_rule] >= ranks.get(runtime_rule, len(ranks)):
                continue
            previous_rule = changes.get(runtime)
            if previous_rule is not None and ranks[previous_rule] <= ranks[source_rule]:
                continue
        if source_rule != runtime_rule:
            changes[runtime] = source_rule

    if not changes:
        return

    # Materialize the effective rule for each concrete owner so the same
    # decisions survive a re-save under canonical checkpoint names.
    converted = {}
    for runtime in runtime_modules:
        if runtime in changes:
            source_rule = changes[runtime]
            rule = (
                False if source_rule is not None and source_rule.startswith("-:")
                else qcfg.dynamic.get(source_rule)
            )
        else:
            rule = qcfg.dynamic_get(runtime)
        if rule is None:
            continue
        pattern = f"^{pcre.escape(runtime)}$"
        if rule is False:
            converted[f"-:{pattern}"] = {}
        else:
            converted[f"+:{pattern}"] = rule
    qcfg.dynamic = converted


def _native_quantized_loader_enabled(policy: Optional[KernelConfig] = None) -> bool:
    """Resolve the GGUF parser selection from the load policy.

    ``policy`` is the ``KernelConfig`` the public call resolved; ``None`` uses the
    policy installed for the current load. Nothing here reads the environment:
    the same call options must select the same parser in every process.
    """
    from ..utils.kernel import resolve_kernel_config

    return bool(resolve_kernel_config(policy).gguf_native_quantized_loader)


def _ggml_quantization_type():
    """Import the GGUF enum only when a GGUF checkpoint is actually present."""
    from ..utils.internal_gguf import GGMLQuantizationType

    return GGMLQuantizationType


def _quantized_checkpoint_basenames(qcfg) -> List[str]:
    """Checkpoint base names to probe, in resolution order.

    ``save_quantized`` always writes the canonical ``model`` base name. The
    legacy AutoGPTQ name is only a fallback: probing it first silently loaded a
    stale export when a directory held both files (issue #5723).
    """
    return ["model", f"gptq_model-{qcfg.bits}bit-{qcfg.group_size}g"]


def _checkpoint_uses_per_layer_dirs(index_path: str) -> bool:
    """Whether a shard index stores its shards in sub-directories.

    ``split_by='layer'`` (and the per-layer ``reshard`` layouts) write
    ``<layer>/layer.safetensors``; a flat checkpoint stores every shard beside
    the index. Only the nested form needs the SGLang load caveat.
    """

    try:
        with open(index_path, encoding="utf-8") as handle:
            weight_map = json.load(handle).get("weight_map", {})
    except (OSError, ValueError):
        return False
    return isinstance(weight_map, dict) and any(
        "/" in str(shard) for shard in weight_map.values()
    )


def _log_per_layer_checkpoint_layout(index_path: str) -> None:
    """Explain the per-layer layout when a load opens one."""

    if not _checkpoint_uses_per_layer_dirs(index_path):
        return
    log.info(
        "Loader: `%s` uses a per-layer directory layout (`split_by='layer'` or "
        "`reshard` with a per-layer `ShardLayout`). SGLang currently has a loading "
        "bug with this layout and cannot load it directly; bypass it by loading with "
        "GPT-QModel, or re-save it with split_by=None for SGLang deployments.",
        index_path,
    )


ATTN_IMPLEMENTATION = "attn_implementation"

_EXTERNAL_BACKEND_FORMATS = {
    BACKEND.VLLM: {
        FORMAT.GPTQ,
        FORMAT.GEMM,
    },
    BACKEND.SGLANG: {
        FORMAT.GPTQ,
        FORMAT.GPTQ_V2,
        FORMAT.GEMM,
        FORMAT.MARLIN,
    },
}

# Checkpoint layouts only some backends can read: key -> (backends admitted as requested, what AUTO
# resolves to, error type, message). The AUTO resolution is admitted too; a callable one reads the quantize
# config. Native GGUF checkpoints are keyed by GGML tensor type; the loader resolves EXL3's AUTO by device.
_CHECKPOINT_BACKENDS = {
    "Q1_0": ((BACKEND.GGUF_TORCH, BACKEND.GGUF_TRITON, BACKEND.MLX), BACKEND.AUTO, ValueError,
             "Native Q1_0 GGUF checkpoints support AUTO, GGUF_TORCH, GGUF_TRITON, or MLX. "
             "Actual backend: `{backend}`."),
    "Q2_0": ((BACKEND.MLX,), BACKEND.GGUF_TORCH, ValueError,
             "Native Q2_0 GGUF checkpoints require GGUF_TORCH or MLX. Actual backend: `{backend}`."),
    FORMAT.EXL3: ((BACKEND.EXL3_EXLLAMA_V3, BACKEND.EXL3_TORCH, BACKEND.MLX), BACKEND.AUTO, TypeError,
                  "FORMAT.EXL3 requires AUTO, EXL3_EXLLAMA_V3, EXL3_TORCH, or MLX backend."),
    FORMAT.BITSANDBYTES: ((BACKEND.MLX,), BACKEND.BITSANDBYTES, TypeError,
                          "FORMAT.BITSANDBYTES requires AUTO, BITSANDBYTES, or MLX backend."),
    # MLX transcodes the AWQ/GPTQ packing of Marlin and BitBLAS checkpoints into its Metal layout.
    FORMAT.MARLIN: ((BACKEND.MLX,), BACKEND.MARLIN, TypeError,
                    "FORMAT.MARLIN requires BACKEND.AUTO or BACKEND.MARLIN: actual = `{backend}`."),
    FORMAT.BITBLAS: ((BACKEND.MLX,), lambda qcfg: BACKEND.AWQ_BITBLAS if qcfg.quant_method == METHOD.AWQ
                     else BACKEND.GPTQ_BITBLAS, TypeError,
                     "FORMAT.BITBLAS requires BACKEND.AUTO or BACKEND.{auto.name}: actual = `{backend}`."),
}
# vLLM and SGLang read these checkpoints themselves, so they are admitted after the engine hand-off.
_KERNEL_ADMITTED_FORMATS = (FORMAT.MARLIN, FORMAT.BITBLAS)
_ROTATION_BACKENDS = ((BACKEND.GPTQ_TRITON, BACKEND.GPTQ_W4AFP8, BACKEND.GPTQ_W4A_NVFP4), BACKEND.GPTQ_TORCH,
                      NotImplementedError, "`rotation` is only supported with `gptq_torch`, `gptq_triton`, "
                      "`gptq_w4afp8`, or `gptq_w4a_nvfp4` backend, got `{backend}`.")
# Kernels that cannot load a sharded checkpoint -> (name, whether they also require fp16/bf16).
_UNSHARDED_KERNELS = {BACKEND.MACHETE: ("Machete", False), BACKEND.MARLIN: ("Marlin", True),
                      BACKEND.SWORDFISH: ("Swordfish", True)}


def _admit_checkpoint_backend(entry, backend, qcfg):
    """Resolve AUTO for a checkpoint layout, or raise if it cannot use ``backend``."""
    if entry is None:
        return backend
    admitted, auto, error, message = entry
    if backend in admitted:
        return backend
    if callable(auto):
        auto = auto(qcfg)
    if backend in (BACKEND.AUTO, auto):
        return auto
    raise error(message.format(backend=backend, auto=auto))


def _auto_select_mlx_backend(
    backend,
    device,
    config,
    qcfg,
    quant_method,
    format_code,
    adapter,
    dtype: Optional[torch.dtype] = None,
):
    """Select MLX when its Metal runtime can use the checkpoint directly."""
    if backend != BACKEND.AUTO or adapter is not None or qcfg.dynamic or resolve_model_rotation(qcfg):
        return backend
    if dtype is None:
        dtype = get_hf_config_dtype(config)
    if quant_method == METHOD.GGUF and getattr(getattr(qcfg, "runtime_bits", None), "name", None) not in {
            "q1_0", "q1_0_g128", "q2_0", "q4_0", "q8_0", "q4_k", "q4_k_s", "q4_k_m",
            "q5_k", "q5_k_s", "q5_k_m", "q6_k"}:
        return backend
    if quant_method == METHOD.BITSANDBYTES:
        # CPU bitsandbytes is faster for token decode on this host; explicit
        # backend=MLX remains available for larger batches.
        return backend
    if selector_device_family(device) != DEVICE.MPS:
        return backend
    if quant_method == METHOD.EXL3:
        # The existing EXL3 Torch cache is faster for token decode on M5 Ultra.
        return backend
    try:
        from mlx_lm.utils import _get_classes

        select_quant_linear(
            bits=qcfg.bits,
            group_size=qcfg.group_size,
            desc_act=qcfg.desc_act,
            sym=qcfg.sym,
            backend=BACKEND.MLX,
            format=format_code,
            quant_method=quant_method,
            device=DEVICE.MPS,
            pack_dtype=qcfg.pack_dtype,
            dtype=dtype,
        )
        _get_classes(config.to_dict())
    except (ImportError, ValueError, NotImplementedError):
        return backend
    log.info("Loader: selected MLX Metal for Apple Silicon inference")
    return BACKEND.MLX


def native_floatx_source_format(
    config: PretrainedConfig,
    *,
    model_local_path: Optional[str] = None,
) -> Optional[str]:
    """Return the native floatx weight format declared by a source checkpoint.

    NVIDIA ModelOpt checkpoints have used both ``config.json`` and the separate
    ``hf_quant_config.json`` sidecar for this metadata.  The latter is needed
    for older FP8 exports whose model config has no ``quantization_config``.
    """

    from ..utils.mimo import is_mimo_mixed_source

    if is_mimo_mixed_source(config):
        return "mimo_mixed"

    payloads = []
    quantization_config = getattr(config, "quantization_config", None)
    if isinstance(quantization_config, dict):
        payloads.append(quantization_config)

    if model_local_path:
        sidecar_path = os.path.join(model_local_path, "hf_quant_config.json")
        try:
            with open(sidecar_path, "r", encoding="utf-8") as handle:
                sidecar = json.load(handle)
            if isinstance(sidecar, dict):
                payloads.append(sidecar.get("quantization", sidecar))
        except (OSError, ValueError, TypeError) as exc:
            log.debug(
                "Loader: native floatx sidecar `%s` is optional; continuing without it: %s",
                sidecar_path,
                exc,
            )

    algorithms = []
    for payload in payloads:
        # Hugging Face's Qwen FP8 exports declare ``quant_method: fp8`` while
        # ModelOpt uses ``quant_algo``.  Both are native floatx source
        # checkpoints when a caller supplies a fresh GPTQ/AWQ config.
        for key in ("quant_algo", "quant_format", "format", "quant_method"):
            value = payload.get(key)
            if isinstance(value, str):
                algorithms.append(value.lower())

        groups = payload.get("config_groups")
        if isinstance(groups, dict):
            algorithms.extend(
                str(group.get("format", "")).lower()
                for group in groups.values()
                if isinstance(group, dict)
            )
        algorithms.extend(quark_floatx_formats(payload))

    if any("mxfp4" in algorithm for algorithm in algorithms) and any(
        "mxfp8" in algorithm for algorithm in algorithms
    ):
        return "mixed-mx"
    if any("mxfp4" in algorithm for algorithm in algorithms):
        return "mxfp4"
    if any("mxfp8" in algorithm for algorithm in algorithms):
        return "mxfp8"
    if any("nvfp8" in algorithm for algorithm in algorithms):
        return "nvfp8"
    if any("fp4" in algorithm for algorithm in algorithms):
        return "nvfp4"
    if any("fp8" in algorithm for algorithm in algorithms):
        return "fp8"
    return None


def configure_native_floatx_source_quantization(
    config: PretrainedConfig,
    quantize_config: BaseQuantizeConfig,
    *,
    device: Union[DEVICE, torch.device, str],
    model_local_path: Optional[str] = None,
    model_dtype: torch.dtype = torch.bfloat16,
) -> Optional[str]:
    """Configure floatx checkpoint sources for module-local W4A16 quantization.

    The shell model remains on ``meta`` while the looper asks the lazy
    checkpoint reader for one linear module at a time.  That module is decoded
    into FP16/BF16 only for the duration of its GPTQ/AWQ pass, rather than expanding
    every source weight to FP16/BF16 at model load.
    """

    source_format = native_floatx_source_format(config, model_local_path=model_local_path)
    if source_format is None or quantize_config.method not in (
        METHOD.GPTQ,
        METHOD.ADMMQ,
        METHOD.AWQ,
    ):
        return None

    preprocessors = list(getattr(quantize_config, "preprocessors", None) or [])
    decode_dtype = torch.bfloat16
    if source_format == "mimo_mixed":
        if quantize_config.method == METHOD.AWQ:
            raise ValueError("MiMo mixed-source AWQ quantization is not supported; use GPTQ.")
        if model_dtype not in (torch.float16, torch.bfloat16):
            raise ValueError(
                "MiMo mixed-source GPTQ quantization requires dtype=torch.float16 or dtype=torch.bfloat16; "
                f"got {model_dtype}. FP32 is supported for direct/offline source decoding only."
            )
        decode_dtype = model_dtype
        for preprocessor in preprocessors:
            if isinstance(preprocessor, AutoModuleDecoderConfig) and preprocessor.target_dtype != model_dtype:
                raise ValueError(
                    "MiMo mixed-source AutoModuleDecoderConfig.target_dtype "
                    f"({preprocessor.target_dtype}) must match the model dtype ({model_dtype})."
                )

    decode_dtype_name = "BF16" if decode_dtype == torch.bfloat16 else "FP16"
    target_device = device.to_torch_device() if isinstance(device, DEVICE) else torch.device(device)
    if not device_supports_dtype(target_device, decode_dtype, require_validation=True):
        raise EnvironmentError(
            f"Floatx source quantization requires validated {decode_dtype_name} linear support on the "
            f"quantization device. Device `{target_device}` does not provide it."
        )

    # GPTQ's Hessian is part of the quantization mathematics, not a property
    # of the packed source weight.  Preserve the normal FP32 collection path
    # even when the source forward view is floatx.
    hessian = getattr(quantize_config, "hessian", None)
    if hessian is not None and getattr(hessian, "staging_dtype", torch.float32) != torch.float32:
        log.warning(
            "Loader: native %s source requires FP32 Hessian collection; overriding hessian.staging_dtype=%s.",
            source_format.upper(),
            getattr(hessian, "staging_dtype", None),
        )
        hessian.staging_dtype = torch.float32

    native_dtype_supported = False
    native_dtype_name = None
    if source_format == "fp8":
        # NVIDIA ModelOpt FP8 checkpoints use E4M3 for weights.  The exact
        # tensor dtype is checked again per module before the wrapper is built.
        native_dtype = getattr(torch, "float8_e4m3fn", None)
        native_dtype_name = "float8_e4m3fn"
        native_dtype_supported = bool(
            native_dtype is not None
            and device_supports_dtype(target_device, native_dtype, require_validation=True)
        )
    elif source_format == "nvfp4":
        native_dtype_name = "float4_e2m1fn_x2"
        native_dtype_supported = device_supports_native_fp4(
            target_device,
            require_validation=True,
        )
    else:
        # MX block scales need a format-specific GEMM kernel.  The auto
        # decoder can still feed quantization from dense module-local FP16/BF16.
        # MiMo's mixed packing and TP-local QKV scales require dense decoding.
        native_dtype_name = source_format

    # This is deliberately transient runtime state: it is not part of the
    # exported W4 config.  A per-module check still guards mixed/odd shards,
    # but the expensive capability probe happens before model construction.
    quantize_config._native_floatx_forward_plan = {
        "source_format": source_format,
        "device": str(target_device),
        "bf16_validated": decode_dtype == torch.bfloat16,
        "native_dtype": native_dtype_name,
        "native_validated": native_dtype_supported,
        "mode": "native" if native_dtype_supported else "decode",
        "hessian_accumulation_dtype": "float32",
    }

    if native_dtype_supported:
        log.info(
            "Loader: native %s Hessian forward is validated on %s; BF16 decode will be deferred until %s optimization.",
            source_format.upper(),
            target_device,
            quantize_config.method.value.upper(),
        )
    else:
        log.warning(
            "Loader: native %s forward is unavailable on %s; using decoded %s for Hessian collection. "
            "Quantization remains supported, but calibration may be slower.",
            source_format.upper(),
            target_device,
            decode_dtype_name,
        )

    if not any(isinstance(preprocessor, AutoModuleDecoderConfig) for preprocessor in preprocessors):
        preprocessors.append(AutoModuleDecoderConfig(target_dtype=decode_dtype))
        quantize_config.preprocessors = preprocessors

    # Direct HF loading coerces packed floatx weights into the shell dtype and
    # loses their scale metadata. CheckpointSource preserves the original storage and
    # is what makes module-local decoding possible.
    if not quantize_config.offload_to_disk:
        log.info(
            "Loader: enabling checkpoint-backed module decoding for native %s source weights.",
            source_format.upper(),
        )
        quantize_config.offload_to_disk = True

    log.info(
        "Loader: detected native %s source; automatically enabled %s auto_module_decoder for %s.",
        source_format.upper(),
        decode_dtype_name,
        quantize_config.method.value.upper(),
    )
    return source_format


def _validate_external_backend_format(backend: BACKEND, format_code: FORMAT) -> None:
    supported_formats = _EXTERNAL_BACKEND_FORMATS.get(backend)
    if supported_formats is None or format_code in supported_formats:
        return
    supported = ", ".join(f"FORMAT.{item.name}" for item in sorted(supported_formats, key=lambda item: item.name))
    raise ValueError(f"{backend} backend only supports {supported}: actual = {format_code}")


def _explicit_requested_devices(
    device, *, validate_families: bool = True
) -> Optional[List[torch.device]]:
    """Return the concrete accelerators when the caller named specific devices.

    `device=("cuda:1", "cuda:2")` is a request for exactly those two GPUs.
    Before this helper both the layer-wise placement map and the quantization
    device pool ignored the sequence and expanded to *every* visible
    accelerator, so asking for two GPUs silently used all four. An abstract
    family selector or a bare `cuda` keeps the historical family-wide path.
    A sequence of one or more concrete ordinals requests exactly those devices. Integer
    ordinals use the active accelerator namespace. Mixing a concrete ordinal
    with an abstract selector is ambiguous and must not expand the request.

    ``validate_families`` keeps the single-capability-group rule, which exists
    because one inference kernel is selected for the whole placement map
    (#4632/#4705/#4734). A *quantization* pool is not an inference map -- it
    runs the dense model on CPU and picks no kernel for the pool -- so the
    quantization entry points pass ``False`` and may span generations, exactly
    like the default pool already does (#4875).
    """
    if not isinstance(device, (tuple, list)):
        return None

    targets = _selector_devices(device)
    concrete = [
        target for target in targets
        if isinstance(target, torch.device) and target.type != "cpu" and target.index is not None
    ]
    if not concrete:
        return None
    if len(concrete) != len(targets):
        raise ValueError(
            "A device sequence cannot mix concrete accelerator ordinals with abstract selectors; "
            "use only concrete ordinals or one accelerator family."
        )
    if validate_families:
        selector_device_family(targets)  # validate every selected family/capability
    return concrete


def _explicit_layerwise_devices(device) -> Optional[List[str]]:
    """String form of :func:`_explicit_requested_devices` for map rendering."""
    requested = _explicit_requested_devices(device)
    return [str(target) for target in requested] if requested is not None else None


def _layerwise_device_count(device, backend: Optional[BACKEND] = None) -> int:
    """Return the visible device count for layer-wise checkpoint placement.

    The XLA family needs an explicit opt-out for the native TTNN backend.
    ``xla_device_count()`` initializes the PJRT plugin, and with
    ``pjrt-plugin-tt`` that opens and claims every Tenstorrent chip. The native
    TTNN backend owns those chips through TT-Metal instead, and TT-Metal allows
    exactly one owner per chip, so probing PJRT here poisoned the very next
    ``ttnn.open_device`` in ``post_init`` with a TT_FATAL ownership assert.
    Reading the PCIe device count names the same chips without opening one.
    """
    explicit = _explicit_layerwise_devices(device)
    if explicit is not None:
        return len(explicit)

    family = selector_device_family(device) or DEVICE.CPU
    if family in (DEVICE.CUDA, DEVICE.ROCM):
        return torch.cuda.device_count()
    if family == DEVICE.XPU:
        return torch.xpu.device_count()
    if family == DEVICE.NPU:
        return torch.npu.device_count()
    if family == DEVICE.XLA:
        if _native_ttnn_backend(backend):
            from ..utils.ttnn_runtime import ttnn_device_count

            return ttnn_device_count()
        return xla_device_count()
    return 1


def _layerwise_device_strings(
    device, num_gpus: int, backend: Optional[BACKEND] = None
) -> list[str]:
    """Render layer-wise placement targets using the selected accelerator.

    Like :func:`_layerwise_device_count`, this must not initialize PJRT for the
    native TTNN backend: ``xla_device_count()`` opens and claims every chip, and
    the checkpoint would then be dispatched onto ``xla:N`` through a runtime
    that cannot coexist with the TT-Metal mesh ``post_init`` opens.
    """
    explicit = _explicit_layerwise_devices(device)
    if explicit is not None:
        return explicit[:num_gpus]

    family = selector_device_family(device) or DEVICE.CPU
    if family in (DEVICE.CUDA, DEVICE.ROCM):
        if torch.cuda.is_available():
            return [f"cuda:{index}" for index in range(num_gpus)]
        raise RuntimeError("CUDA is not available")
    if family == DEVICE.XPU:
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            return [f"xpu:{index}" for index in range(num_gpus)]
        raise RuntimeError("XPU is not available")
    if family == DEVICE.NPU:
        if HAS_NPU:
            return [f"npu:{index}" for index in range(num_gpus)]
        raise RuntimeError("NPU is not available")
    if family == DEVICE.XLA:
        if _native_ttnn_backend(backend):
            from ..utils.ttnn_runtime import ttnn_device_count

            if ttnn_device_count() >= num_gpus:
                return [f"xla:{index}" for index in range(num_gpus)]
            raise RuntimeError("no Tenstorrent devices are visible to TTNN")
        if xla_device_count() >= num_gpus:
            return [f"xla:{index}" for index in range(num_gpus)]
        raise RuntimeError("XLA is not available")
    return ["cpu"] * num_gpus


def _native_ttnn_backend(backend: BACKEND) -> bool:
    """Return whether ``backend`` owns its chips without the Torch/XLA runtime."""
    return backend in NATIVE_TTNN_BACKENDS


def _apply_native_ttnn_ordinal(model, ordinal: int) -> None:
    """Pin every native TTNN kernel in ``model`` to the requested chip.

    The kernels open the process-wide mesh from ``post_init``, so the ordinal
    has to be set before that runs. Only modules that expose the native
    placement hook are touched; other backends never reach this helper.
    """

    for module in model.modules():
        if hasattr(module, "_requested_device_id"):
            module.ttnn_device_id = ordinal


def _module_tensor_bytes(module: torch.nn.Module) -> int:
    """Return the resident bytes of a module's own parameters and buffers.

    Meta tensors keep their shape and element size, so the estimate works
    before the checkpoint is materialized. A tied weight is one tensor object
    and is counted once.
    """
    seen = set()
    total = 0
    for tensor in chain(module.parameters(), module.buffers()):
        if not isinstance(tensor, torch.Tensor):
            continue
        key = id(tensor)
        if key in seen:
            continue
        seen.add(key)
        total += tensor.numel() * tensor.element_size()
    return total


def _budget_entries(budget) -> List[tuple[str, int]]:
    """Ordered ``(device, bytes)`` budgets of a :meth:`Placement.budget` target.

    ``accel:N`` labels resolve to this host's accelerator family; ``"cpu"``
    stays the CPU (offload) budget. The order is the placement priority.
    """

    from ..weight_loader import Target

    budgets: List[tuple[str, int]] = []
    seen = set()
    for label, size in budget.budgets:
        if label == "disk":
            raise ValueError("A quantized load cannot budget `disk`; use `cpu` for offload.")
        name = "cpu" if label == "cpu" else str(Target.parse(label).execution)
        if name in seen:
            raise ValueError(f"Placement.budget names `{name}` more than once.")
        if size <= 0:
            raise ValueError(f"Placement.budget[{label!r}] must be greater than zero.")
        seen.add(name)
        budgets.append((name, size))
    return budgets


def _placement_budget(placement):
    """The budget target of ``placement`` (root rule), or ``None``."""

    if placement is None:
        return None
    root = placement.rules.get("")
    return root if root is not None and root.is_budget else None


def _placement_offloads(placement) -> bool:
    """Whether a placement keeps some weights off their execution device (CPU or disk).

    A CPU-offloaded layer runs ``post_init`` on CPU and a disk-offloaded one has
    no tensors at all during ``post_init``, so AUTO must not pick a kernel that
    needs resident accelerator tensors there (#5022, #5194); both also leave
    meta / offloaded tensors that the post-load state check must accept.
    """

    if placement is None:
        return False
    budget = _placement_budget(placement)
    if budget is not None:
        return any(label in ("cpu", "disk") for label, _ in budget.budgets)
    return any(not target.is_policy and target.offloaded for target in placement.rules.values())


def _assign_greedy_device_ids(
    sizes: Sequence[int],
    budgets: List[Optional[int]],
    labels: Optional[Sequence[str]] = None,
) -> List[int]:
    """Place each unit on the first device that still has room, in order.

    ``budgets`` is mutated so the caller can keep reserving room for the
    embedding and output head. A unit that does not fit anywhere is an error:
    silently exceeding a memory cap is what the caller asked us not to do.
    """
    cursor = 0
    assignments: List[int] = []
    for index, size in enumerate(sizes):
        while cursor < len(budgets) and budgets[cursor] is not None and budgets[cursor] < size:
            cursor += 1
        if cursor >= len(budgets):
            label = labels[index] if labels is not None else f"unit {index}"
            raise ValueError(
                f"the placement budget cannot hold `{label}` ({size} bytes); increase a "
                "device budget or add a `cpu` entry."
            )
        assignments.append(cursor)
        if budgets[cursor] is not None:
            budgets[cursor] -= size
    return assignments


def _fit_layerwise_auxiliaries(model, assignment, budget_entries, reserved, tied_head_weight):
    """Check the final placement bytes and fit additional tensor owners."""

    modules = dict(model.named_modules())
    sizes = dict.fromkeys(assignment, 0)
    for name, tensor in chain(model.named_parameters(), model.named_buffers()):
        if name == tied_head_weight:
            continue
        owner = name
        while owner not in sizes and owner:
            owner = owner.rpartition(".")[0]
        if owner not in sizes:
            raise ValueError(f"the placement budget has no owner for `{name}`.")
        sizes[owner] += tensor.nbytes

    available = dict(budget_entries)
    for name, device in assignment.items():
        if name in reserved:
            available[device] -= sizes[name]
            if available[device] < 0:
                raise ValueError(f"the placement budget for `{device}` cannot hold `{name}`.")

    has_accelerator = any(device != "cpu" for device in available)
    for name, preferred in assignment.items():
        if name in reserved:
            continue
        size = sizes[name]
        if available[preferred] < size:
            # A parameterless structural module needs its buffers resident
            # on an accelerator when the rest of the stream runs there.
            structural = next(modules[name].parameters(), None) is None
            preferred = next((
                device for device, remaining in available.items()
                if size <= remaining and not (device == "cpu" and has_accelerator and structural)
            ), None)
            if preferred is None:
                raise ValueError(f"the placement budget cannot hold `{name}` ({size} bytes).")
            assignment[name] = preferred
        available[preferred] -= size


def _build_layerwise_assignment(
    model,
    device,
    layers: List[torch.nn.Module],
    ignore_modules: List[Union[torch.nn.Module, str]],
    backend: BACKEND,
    num_gpus: Optional[int] = None,
    budget=None,
) -> Dict[str, str]:
    """
    Build a deterministic alternating module -> device assignment for multi-GPU loading.
    Designed for quantized GPTQ models.

    Rules:
      • Input embedding(s) → GPU 0
      • Each repeating layer → alternate across GPUs (round-robin)
      • Output head (lm_head / embed_out):
          – If weight-tied with input embedding → GPU 0
          – Else → last GPU
      • Ignore modules (e.g., norms, projections) → co-located with last layer’s GPU
    """

    if num_gpus is None:
        num_gpus = _layerwise_device_count(device, backend)
    if num_gpus < 1:
        family = selector_device_family(device) or DEVICE.CPU
        raise RuntimeError(f"No devices detected for accelerator family `{family.value}`")

    if budget is not None:
        # A memory budget names the devices that may be used. It replaces
        # the visible-device round-robin so an unlisted GPU is never
        # touched, and a `cpu` budget becomes the offload target.
        budget_entries = _budget_entries(budget)
        device_strs = [name for name, _ in budget_entries]
        device_budgets: Optional[List[Optional[int]]] = [
            size for _, size in budget_entries
        ]
        num_gpus = len(device_strs)
    else:
        device_budgets = None
        device_strs = _layerwise_device_strings(device, num_gpus, backend)

    device_ids = list(range(num_gpus))
    assignment: Dict[str, str] = {}
    layers = list(dict.fromkeys(layers))
    mod2name = {m: n for n, m in model.named_modules()}

    def assign(mod, device_id, *, override=False):
        if mod is None:
            return
        name = mod2name.get(mod)
        if name is None:
            return
        if override:
            assignment[name] = device_strs[device_id]
        else:
            assignment.setdefault(name, device_strs[device_id])

    def default_fallback_device_id() -> int:
        if device_budgets is None:
            return device_ids[-1]
        # A parameterless module (rotary embeddings, for example)
        # cannot carry a ``CpuOffload`` hook: its
        # `pre_forward` reads `next(module.parameters())`. Keep the
        # structural modules on an accelerator when one is budgeted.
        return next(
            (index for index, name in enumerate(device_strs) if name != "cpu"),
            device_ids[-1],
        )

    # -------------------------------------------------------------
    # 1–3. Assign input embeddings, layers, and ignored modules
    # -------------------------------------------------------------
    # Input embeddings → GPU 0
    try:
        in_emb = model.get_input_embeddings()
    except NotImplementedError:
        log.warning("Model does not implement get_input_embeddings. Skipping input embeddings assignment.")
        in_emb = None

    # Alternating layers
    layer_name2devid: Dict[str, int] = {}
    in_emb_device_id: Optional[int] = None

    if device_budgets is not None:
        units = ([in_emb] if in_emb is not None else []) + list(layers)
        sizes = [_module_tensor_bytes(unit) for unit in units]
        labels = [mod2name.get(unit, "<unnamed>") for unit in units]
        placements = _assign_greedy_device_ids(sizes, device_budgets, labels)
        for unit, dev_id in zip(units, placements):
            assign(unit, dev_id)
            if unit is in_emb:
                in_emb_device_id = dev_id
            lname = mod2name.get(unit)
            if lname is not None:
                layer_name2devid[lname] = dev_id
    else:
        assign(in_emb, device_ids[0])
        if in_emb is not None:
            in_emb_device_id = device_ids[0]
        for i, layer in enumerate(layers):
            gpu = device_ids[i % num_gpus]
            assign(layer, gpu)
            lname = mod2name.get(layer)
            if lname is not None:
                layer_name2devid[lname] = gpu

    reserved = set(assignment)

    # Ignored modules - skip input embeddings to avoid overriding GPU 0 assignment
    # Iterate over modules that should be ignored during default layer-wise mapping
    for entry in ignore_modules:
        if isinstance(entry, str):
            try:
                mod = model.get_submodule(entry)
            except AttributeError:
                continue
        else:
            mod = entry
        # Preserve GPU-0 placement for the input embedding module if it exists
        if in_emb is not None and mod is in_emb:
            continue  # Skip input embedding to preserve GPU 0 assignment
        # Retrieve the module’s fully-qualified name
        name = mod2name.get(mod)
        if name is None:
            continue
        # Walk up the module hierarchy to find the closest ancestor that already has a device assignment
        owner = name
        dev_id = None
        while owner:
            if owner in layer_name2devid:
                dev_id = layer_name2devid[owner]
                break
            if "." not in owner:
                break
            owner = owner.rsplit(".", 1)[0]
        # If no ancestor is found, fall back to the default device
        if dev_id is None:
            dev_id = default_fallback_device_id()
        # Assign the current module to the determined device
        assign(mod, dev_id)
    # -------------------------------------------------------------
    # 4. Handle lm_head / output projection explicitly
    # -------------------------------------------------------------
    # Look for lm_head or similar projection
    head = getattr(model, "lm_head", None)
    if head is None:
        for cand in ("embed_out", "output_projection", "output_head"):
            if hasattr(model, cand):
                head = getattr(model, cand)
                break

    tied_head_weight = None
    head_name = mod2name.get(head)
    if head_name is not None:
        resolved_tie = lm_head_is_tied(model)
        if resolved_tie is None:
            resolved_tie = word_embeddings_tied(getattr(model, "config", None))
        tie_cfg = bool(resolved_tie)
        if in_emb is not None and tie_cfg:
            # A tied head is the same tensor as the input embedding, so
            # it follows that placement instead of consuming budget.
            assign(head, in_emb_device_id if in_emb_device_id is not None else device_ids[0], override=True)
            tied_head_weight = f"{head_name}.weight"
        elif device_budgets is not None:
            head_size = _module_tensor_bytes(head)
            placement = _assign_greedy_device_ids(
                [head_size], device_budgets, [mod2name.get(head, "<head>")]
            )
            assign(head, placement[0], override=True)
        else:
            assign(head, device_ids[-1], override=True)
        reserved.add(head_name)

    # -------------------------------------------------------------
    # 5. Safety check: ensure all params are covered
    # -------------------------------------------------------------
    module_names = set(mod2name.values())

    def assign_leftover_params(missing_params):
        # Map any leftover params (rare) to the default device.
        if not missing_params:
            return
        fallback_device = default_fallback_device_id()
        for param_name in missing_params:
            owner = param_name
            while owner and owner not in module_names:
                if "." not in owner:
                    owner = ""
                else:
                    owner = owner.rsplit(".", 1)[0]
            if owner:
                assignment.setdefault(owner, device_strs[fallback_device])
            else:
                log.info(f"Loader: unable to map param '{param_name}' to a module; skipping fallback assignment.")

    missing = [
        n for n, _ in chain(model.named_parameters(), model.named_buffers())
        if not any(n == k or n.startswith(k + ".") for k in assignment)
    ]
    assign_leftover_params(missing)

    # -------------------------------------------------------------
    # 6. Prune parent assignments that would override child devices
    # -------------------------------------------------------------
    for name, device_str in list(assignment.items()):
        if not name:
            continue
        child_devices = {
            assignment[child_name]
            for child_name in assignment
            if child_name != name and child_name.startswith(f"{name}.")
        }
        if child_devices and (len(child_devices) > 1 or device_str not in child_devices):
            log.info(f"Loader: dropping parent '{name}' from assignment to preserve child placements.")
            assignment.pop(name, None)

    # Collect parameters/buffers that were not assigned to any device in the current assignment
    missing_after_prune = [
        n for n, _ in chain(model.named_parameters(), model.named_buffers())
        if not any(n == k or n.startswith(k + ".") for k in assignment)
    ]
    # If any tensors remain unmapped, assign them to the last GPU as a fallback
    assign_leftover_params(missing_after_prune)
    assignment = co_locate_shared_module_aliases(model, assignment)
    if budget is not None:
        _fit_layerwise_auxiliaries(model, assignment, budget_entries, reserved & assignment.keys(), tied_head_weight)
    # optional logging for debug
    log.info(f"Loader: Built map across {num_gpus} GPU(s), "
          f"{len(assignment)} entries. First 8: {list(assignment.items())[:8]}")

    return assignment


def _resolve_default_layerwise_device(device, backend: BACKEND):
    """Keep explicit device sequences intact instead of collapsing singletons."""
    requested = _explicit_requested_devices(device)
    if requested is not None:
        return tuple(requested)
    normalized = normalize_device_placement(device, None)
    selected = auto_select_device(normalized, backend)
    if _native_ttnn_backend(backend):
        # ``expand_selector_device_family`` asks PJRT for an addressable device
        # count, which initializes the Tenstorrent PJRT plugin and claims every
        # chip. The native TTNN backend opens its own mesh and never consumes an
        # ``xla:N`` ordinal, so keep the abstract family unexpanded here.
        return selected
    # The default placement stays inside one compute-capability group so a host
    # that mixes GPU generations still loads with no placement arguments (#4705).
    resolved = expand_selector_device_family(selected, single_capability_group=True)
    # Keep the resolved group explicit even when it holds one card. A scalar
    # reads as an abstract family downstream: ``_layerwise_device_count`` then
    # falls back to ``torch.cuda.device_count()`` and the map builder places
    # layers on every visible GPU, including the generation the group excluded
    # (#4734). The multi-device case already returns a tuple, so a one-card
    # group must too, or the mixed-capability guard is bypassed instead of
    # honored.
    if isinstance(resolved, torch.device) and resolved.index is not None and resolved.type != "cpu":
        return (resolved,)
    return resolved


_REMOVED_PLACEMENT_KWARGS = {
    "device_map": "placement=",
    "max_memory": "placement=Placement.budget({...})",
    "offload_folder": "offload_dir=",
    "offload_state_dict": "nothing (CPU tensors are file-backed by the reader)",
    "offload_buffers": "nothing",
}


def _reject_accelerate_placement_kwargs(api_name: str, kwargs) -> None:
    """GPT-QModel does not consume Accelerate's placement vocabulary.

    ``None`` is not a placement request. Integrations such as evalution pass
    their default ``device_map=None`` through unconditionally; refusing it
    broke every evalution-backed load before the model was read. Drop the
    ``None`` entries so they cannot reach Transformers either, and keep the
    loud error for every actual value.
    """

    for name, replacement in _REMOVED_PLACEMENT_KWARGS.items():
        if name not in kwargs:
            continue
        if kwargs[name] is not None:
            raise TypeError(
                f"{api_name}() does not accept `{name}`: GPT-QModel does not consume Accelerate's "
                f"placement arguments. Use {replacement} (gptqmodel.weight_loader.Placement)."
            )
        kwargs.pop(name)


def resolve_accel_device(device):
    """``device=`` accepts the backend-neutral ``accel:N`` (also inside a pool)."""

    from ..weight_loader import ACCEL, Target

    if isinstance(device, (tuple, list)):
        return type(device)(resolve_accel_device(item) for item in device)
    if isinstance(device, str):
        family, _, index = device.strip().partition(":")
        if family == ACCEL:
            if not index.isdigit():
                raise ValueError(
                    f"device={device!r}: `device` names one accelerator; use placement={device!r} for a policy."
                )
            return str(Target.parse(device.strip()).execution)
    return device


def _validate_device_and_placement_agree(device, placement) -> None:
    """Reject a `device` request that contradicts an explicit `placement`."""

    requested_family = selector_device_family(normalize_device_placement(device, None))
    placed_family = selector_device_family(normalize_device_placement(None, placement))
    if requested_family != placed_family:
        requested_name = requested_family.value if requested_family is not None else None
        placed_name = placed_family.value if placed_family is not None else None
        raise ValueError(
            f"`device={device!r}` conflicts with `placement={placement!r}`: "
            f"`device` selects {requested_name} but `placement` selects {placed_name}. "
            "Pass one placement argument, or make them agree."
        )


def _indexed_device_request(device) -> Optional[str]:
    """Return an indexed ``device`` request as a placement string, if any.

    A bare integer is an accelerator ordinal, matching the documented
    ``device=(0, 1)`` sequence semantics. Resolve
    it to the active accelerator's concrete ``<family>:N`` target here so it
    becomes a full-model map instead of a family selector that the layer-wise
    resolver would spread across every visible GPU (#4384). A host without an
    active accelerator cannot interpret the ordinal, so the selector
    conversion raises rather than silently treating it as CPU.
    """

    if isinstance(device, int) and not isinstance(device, bool):
        if device < 0:
            raise ValueError(f"device={device} is not an accelerator ordinal; ordinals start at 0.")
        targets = _selector_devices(device)
        assert targets is not None
        target = targets[0]
        # Fail here with the visible range rather than later with the
        # runtime's "invalid device ordinal".
        runtime = getattr(torch, target.type, None)
        count = runtime.device_count() if hasattr(runtime, "device_count") else None
        if count is not None and device >= count:
            raise ValueError(
                f"device={device} is not a visible {target.type} ordinal; this process sees "
                f"{count} {target.type} device(s)."
            )
        return str(target)

    if isinstance(device, str) and ":" in device:
        return device
    if isinstance(device, torch.device) and device.index is not None:
        return str(device)
    return None


def _xla_chip_ordinals(value) -> Optional[List[int]]:
    """Return the concrete ``xla:N`` ordinals a placement value names.

    ``None`` when the value names no XLA chip: CPU, an abstract family such as
    a bare ``xla``, or a placement policy. Only an explicit index
    names a chip, so ``xla`` keeps the default chip 0 without pinning it.
    Sequences are flattened so a device pool reports every chip it names.
    """

    if value is None:
        return None
    if isinstance(value, (tuple, list, set)):
        collected: List[int] = []
        for item in value:
            ordinals = _xla_chip_ordinals(item)
            if ordinals:
                collected.extend(ordinals)
        return collected or None
    if isinstance(value, DEVICE):
        return None
    if isinstance(value, str) and value.strip().lower() == "cpu":
        return None
    try:
        target = value if isinstance(value, torch.device) else torch.device(value)
    except (RuntimeError, ValueError, TypeError):
        return None
    if target.type != "xla" or target.index is None:
        return None
    return [int(target.index)]


def _native_ttnn_chip_ordinal(device, placement) -> Optional[int]:
    """Resolve the chip a native TTNN load asked for, if it named one.

    The native kernel stages packed weights on the host and uploads them
    through TT-Metal, so an indexed ``xla:N`` request selects the chip that
    ``open_mesh`` opens; it must not become checkpoint placement
    (#5853). A request that names several chips is rejected: the native kernel
    owns one mesh per process and a per-layer ``xla:N`` placement would initialize
    the PJRT runtime, which cannot coexist with that mesh. A memory budget is a
    layer-wise request and names no single chip.
    """

    if _placement_budget(placement) is not None:
        return None

    ordinals: List[int] = list(_xla_chip_ordinals(device) or [])
    if placement is not None:
        for target in placement.rules.values():
            if not target.is_policy:
                ordinals.extend(_xla_chip_ordinals(target.execution) or [])
    named = sorted(set(ordinals))
    if not named:
        return None
    if len(named) > 1:
        raise ValueError(
            f"the native TTNN backend opens one chip per process, but this load "
            f"requests chips {named} (`device={device!r}`, `placement={placement!r}`). "
            "Pass a single `xla:N` device (or `xla` for chip 0); the mesh size is "
            "chosen by the kernel, not by checkpoint placement."
        )
    return named[0]


def _resolve_native_ttnn_placement(device, placement):
    """Resolve placement for a backend that owns its chips without PJRT.

    Returns ``(requested, explicit, ordinal)``. A named chip keeps the
    execution device indexed for kernel selection while the checkpoint itself
    is pinned to CPU staging. Without an ordinal the request stands.
    """

    from ..weight_loader import Placement

    placement = coerce_placement(placement)
    requested, explicit = _normalize_placement_request(device, placement)
    ordinal = _native_ttnn_chip_ordinal(device, placement)
    if ordinal is not None:
        # The indexed device selects the chip, not checkpoint storage. Keeping
        # `requested` None lets `device` stay `xla:N` for kernel selection
        # instead of collapsing to the CPU staging placement.
        requested, explicit = None, Placement.single("cpu")
    return requested, explicit, ordinal


def _normalize_placement_request(device, placement):
    """Resolve ``device`` / ``placement`` into ``(requested, explicit)`` placements.

    ``requested`` is what kernel selection and runtime adapters see;
    ``explicit`` is the placement the checkpoint loads and dispatches with
    (``None``: GPT-QModel's layer-wise builder decides, possibly under a
    ``Placement.budget``). An indexed ``device`` such as ``"cuda:0"`` is
    shorthand for a whole-model placement unless a budget is given.
    """

    from ..weight_loader import Placement

    placement = coerce_placement(placement)
    if _placement_budget(placement) is not None:
        # `_resolve_budget_device` checks `device` against the budget (#4068).
        return placement, None
    if placement is not None and device is not None:
        _validate_device_and_placement_agree(device, placement)
    if placement is not None:
        return placement, placement
    explicit_device = _indexed_device_request(device)
    if explicit_device is not None:
        whole = Placement.single(explicit_device)
        return whole, whole
    return None, None


def _dense_placement(device, placement, resolved_device):
    """Return the placement for the dense (non-quantized) Transformers load.

    An explicit ``device="cpu"`` on a CUDA host must stay a CPU load: the
    requested device does not only select the dtype (#5373). An explicit
    ``placement`` wins; otherwise the requested device becomes a whole-model
    placement and no device at all means ``accel:auto``. ``None`` is returned
    only for a device pool, which ``_resolve_dense_placement`` splits
    layer-wise over the pool.
    """

    from ..weight_loader import Placement

    placement = coerce_placement(placement)
    if placement is not None:
        return placement
    if isinstance(resolved_device, tuple):
        return None
    if device is None:
        return Placement.single("accel:auto")
    # ``_indexed_device_request`` keeps an accelerator ordinal that the family
    # resolution below drops (``device=1`` resolves to the CUDA family).
    target = _indexed_device_request(device)
    if target is None:
        if isinstance(resolved_device, DEVICE):
            target = str(resolved_device.to_torch_device())
        elif isinstance(resolved_device, torch.device):
            target = str(resolved_device)
        else:
            return None
    return Placement.single(target)


def _resolve_budget_device(budget, device) -> Optional[Union[DEVICE, tuple]]:
    """Resolve the devices a :meth:`Placement.budget` may place weights on.

    The budget is the authoritative list of devices that may hold weights
    (#4082), so kernel selection must see exactly the accelerator devices it
    names. Expanding the family to every visible GPU made the mixed-capability
    check reject budgets that never touched the other card (#4632).

    Returns ``DEVICE.CPU`` for a CPU-only budget, the tuple of concrete
    accelerator devices for an accelerator budget, and ``None`` without a
    budget. An explicit ``device`` that contradicts the budget is rejected.
    """

    if budget is None:
        return None
    accelerators: List[torch.device] = []
    for name, _ in _budget_entries(budget):
        if name == "cpu":
            continue
        target = torch.device(name)
        if target not in accelerators:
            accelerators.append(target)

    requested_family = selector_device_family(device) if device is not None else None
    if not accelerators:
        if requested_family is not None and requested_family != DEVICE.CPU:
            raise ValueError(
                "The placement budget has no accelerator entry, so it can only place layers "
                f"on CPU; that contradicts `device={device!r}`. Add an accelerator "
                "budget, or omit `device`/pass `device='cpu'` for CPU-only placement."
            )
        return DEVICE.CPU

    if requested_family is not None and requested_family != DEVICE.CPU:
        budget_family = selector_device_family(tuple(accelerators))
        if requested_family != budget_family:
            raise ValueError(
                f"`device={device!r}` selects {requested_family.value} but the placement budget "
                f"funds {budget_family.value} devices ({', '.join(str(d) for d in accelerators)}). "
                "Pass one placement argument, or make them agree."
            )
        explicit = _explicit_requested_devices(
            device if isinstance(device, (tuple, list)) else (device,)
        )
        if explicit is not None:
            missing = [target for target in explicit if target not in accelerators]
            if missing:
                raise ValueError(
                    f"`device={device!r}` names {', '.join(str(d) for d in missing)} but "
                    "the placement budget does not fund it. Add that device to the budget, or "
                    "drop it from `device`."
                )
    return tuple(accelerators)


def _external_runtime_device_kwargs(device, requested_placement) -> Dict[str, Union[str, int]]:
    device_family = selector_device_family(device) or DEVICE.CPU
    runtime_kwargs: Dict[str, Union[str, int]] = {"device": device_family.type}
    if requested_placement is None or device_family not in {DEVICE.CUDA, DEVICE.ROCM, DEVICE.XPU, DEVICE.NPU, DEVICE.XLA}:
        return runtime_kwargs
    targets = {
        target.execution for target in requested_placement.rules.values() if not target.is_policy
    }
    if len(targets) != 1:
        return runtime_kwargs
    explicit_device = targets.pop()
    if explicit_device.type != "cpu" and explicit_device.index is not None:
        runtime_kwargs["base_gpu_id"] = explicit_device.index
    return runtime_kwargs


def _build_sglang_runtime_kwargs(
    *,
    kwargs: Dict[str, object],
    device,
    requested_placement,
    resolved_dtype,
) -> Dict[str, object]:
    """Build SGLang kwargs from the already-resolved quantized-load options.

    ``dtype`` is a from_quantized argument rather than a runtime passthrough
    option. Put the final value into the kwargs mapping exactly once so the
    adapter cannot retain its historical hard-coded float16 default or receive
    duplicate dtype keywords.
    """
    runtime_kwargs = dict(kwargs)
    # The loaded HF config is passed explicitly below and is not an SGLang
    # ServerArgs field if a caller happened to include it in passthrough kwargs.
    runtime_kwargs.pop("config", None)
    for key, value in _external_runtime_device_kwargs(device, requested_placement).items():
        runtime_kwargs.setdefault(key, value)
    runtime_kwargs["dtype"] = resolved_dtype
    return runtime_kwargs


def _normalize_sglang_load_dtype(dtype):
    """Resolve an explicit SGLang dtype string before the generic auto path."""
    if not isinstance(dtype, str) or dtype == "auto":
        return dtype

    name = dtype.removeprefix("torch.")
    normalized = getattr(torch, name, None)
    if not isinstance(normalized, torch.dtype):
        raise ValueError(f"Invalid SGLang dtype string: {dtype}")
    return normalized


def _should_print_module_tree() -> bool:
    """Keep expensive module-tree dumps opt-in during model loading."""

    raw = os.environ.get("GPTQMODEL_PRINT_MODULE_TREE")
    if raw is None:
        return False
    return raw.strip().lower() in {"1", "true", "yes", "on", "y", "t"}


def _call_before_model_load(cls, *, model_local_path: str, load_quantized_model: bool) -> None:
    """Run a definition's pre-load hook for every load path.

    `before_model_load` is a plain method on the definition class, not an
    instance method: no model instance exists yet, so the class is passed as
    the receiver. Definitions that patch remote modules guard their work, so
    running the hook for quantize and quantized reload in the same process is
    idempotent. Native (non-quantized) loads need the same hook because the
    mask-helper and config patches it installs are also required by
    `generate()`/`forward()` on an unquantized model.
    """

    cls.before_model_load(
        cls,
        model_local_path=model_local_path,
        load_quantized_model=load_quantized_model,
    )


def _maybe_print_module_tree(model) -> None:
    """Print the module tree only when explicitly requested for debugging."""

    if _should_print_module_tree():
        print_module_tree(model=model)


# Vendored Transformers families live at
# ``gptqmodel.models.ports.native.<family>.<module>.<Class>``; Defuser keys its
# runtime patches, expert specs and construction-time replacements by the
# matching ``transformers.models.<family>.<module>.<Class>`` path.
_VENDORED_CLASS_PREFIX = "gptqmodel.models.ports.native."
_DEFUSER_CLASS_PREFIX = "transformers.models."
_DEFUSING_MODULE_PREFIX = f"{defuser.__name__}."


def _defuser_module_path(module_class) -> Optional[str]:
    """Return Defuser's ``transformers.models`` module for a vendored class, else None."""

    module_path = getattr(module_class, "__module__", "") or ""
    if not module_path.startswith(_VENDORED_CLASS_PREFIX):
        return None
    return _DEFUSER_CLASS_PREFIX + module_path[len(_VENDORED_CLASS_PREFIX):]


def _new_defuser_alias(original):
    alias = type(original.__name__, (original,), {
        "__module__": _defuser_module_path(original),
        "__qualname__": original.__qualname__,
        "_gptqmodel_defusing_alias": True,
    })
    # GradientCheckpointingLayer wraps forward on every subclass. Inherit the
    # vendored forward until Defuser decides whether to replace it.
    if "forward" in vars(alias):
        delattr(alias, "forward")
    return alias


def _defuser_bound_forwards(module, state):
    return {
        name: method.__func__
        for name in ("forward", "_old_forward")
        if isinstance(method := state.get(name), MethodType)
        and method.__self__ is module
        and (method.__func__.__module__.startswith(_DEFUSING_MODULE_PREFIX) or method.__func__ is _routed_experts_forward)
    }


# Defuser's construction-time replacement blocks whose expert loop is
# ``run_routed_experts`` (or the identical
# Glm4MoeLite loop). GPT-QModel builds the vendored block and converts its
# experts afterwards, so the converted experts get ``_routed_experts_forward``,
# which feeds every expert the same token rows in the same order as that loop.
_ROUTED_EXPERTS_REPLACEMENTS = frozenset(
    f"{_DEFUSING_MODULE_PREFIX}modeling.unfused_moe.{name}"
    for name in (
        "mixtral.LinearMixtralSparseMoeBlock",
        "qwen2_moe.LinearQwen2MoeSparseMoeBlock",
        "qwen3_moe.LinearQwen3MoeSparseMoeBlock",
        "qwen3_next.LinearQwen3NextSparseMoeBlock",
        "qwen3_omni_moe.LinearQwen3OmniMoeThinkerTextSparseMoeBlock",
        "qwen3_omni_moe.LinearQwen3OmniMoeTalkerTextSparseMoeBlock",
        "glm4_moe_lite.LinearGlm4MoeLiteMoE",
    )
)


def _routed_experts_forward(self, hidden_states, top_k_index, top_k_weights):
    """Run Defuser-converted per-expert linears in the eager routed-loop order.

    Matches ``run_routed_experts`` (and the Transformers eager experts loop):
    experts are visited in ascending index, each expert receives its token rows
    ordered by top-k slot and then token (``torch.where`` over the
    ``[top_k, tokens]`` mask), and weighted outputs are accumulated with
    ``index_add_``. Calibration statistics that depend on row order (AWQ scale
    search) therefore stay bit-identical to the replacement block.
    """

    shape = hidden_states.shape
    hidden_dim = shape[-1]
    hidden_states = hidden_states.reshape(-1, hidden_dim)
    top_k_index = top_k_index.reshape(hidden_states.shape[0], -1)
    top_k_weights = top_k_weights.reshape(hidden_states.shape[0], -1).to(hidden_states.dtype)
    final_hidden_states = torch.zeros_like(hidden_states)

    expert_mask = torch.nn.functional.one_hot(top_k_index, num_classes=self.num_experts).permute(2, 1, 0)
    expert_hit = torch.nonzero(expert_mask.sum(dim=(-1, -2)), as_tuple=False).flatten()
    for expert_idx in expert_hit.tolist():
        expert = getattr(self, str(expert_idx))
        top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
        current_state = hidden_states[token_idx]
        if hasattr(expert, "gate"):
            gate_out = expert.gate(current_state)
            up_out = expert.up(current_state)
            if hasattr(self, "_apply_gate"):
                from gptqmodel_torch.defusing.modeling.moe_experts_interface import _fuse_gate_up

                current = self._apply_gate(_fuse_gate_up(self, gate_out, up_out))
            else:
                current = self.act_fn(gate_out) * up_out
        else:
            current = self.act_fn(expert.up(current_state))
        current = expert.down(current) * top_k_weights[token_idx, top_k_pos, None]
        final_hidden_states.index_add_(0, token_idx, current.to(final_hidden_states.dtype))

    return final_hidden_states.reshape(shape)


def _bind_converted_experts_forwards(routed_blocks) -> None:
    """Select the routed slot order for blocks using the generic expert forward."""

    from gptqmodel_torch.defusing.modeling.moe_experts_interface import linear_loop_experts_forward

    for block in routed_blocks:
        experts = getattr(block, "experts", None)
        if experts is not None and getattr(experts.forward, "__func__", None) is linear_loop_experts_forward:
            experts.forward = MethodType(_routed_experts_forward, experts)


def _reduce_defused_module(module, protocol):
    alias = type(module)
    original = alias.__bases__[0]
    state = module.__getstate__().copy()
    forwards = _defuser_bound_forwards(module, state)
    for name in forwards:
        del state[name]
    # Pickle resolves a bound method by attribute name on its owner. Defuser
    # binds its functions as "forward", so persist the importable functions
    # and bind them again after the module's state has been loaded.
    compact_experts = "_compact_expert_repr_installed" in vars(alias)
    omni = getattr(getattr(alias, "generate", None), "_defuser_qwen3_omni_text_runtime", False)
    return _new_defused_module, (original, compact_experts, omni), (state, forwards)


def _new_defused_module(original, compact_experts, omni):
    return object.__new__(_restored_defuser_alias(original, compact_experts, omni))


@lru_cache(maxsize=128)
def _restored_defuser_alias(original, compact_experts, omni):
    # Rebuild the private subclass in a fresh process without inserting it
    # into a vendored or Transformers module under a synthetic global name.
    alias = _new_defuser_alias(original)
    module = object.__new__(alias)
    if compact_experts:
        from gptqmodel_torch.defusing.modeling.moe_experts_interface import _install_compact_expert_repr

        _install_compact_expert_repr(module)
    if omni:
        from gptqmodel_torch.defusing.modeling.model_patches import patch_qwen3_omni_text_runtime

        patch_qwen3_omni_text_runtime(module)
    alias.__module__ = original.__module__
    alias.__reduce_ex__ = _reduce_defused_module
    alias.__setstate__ = _set_defused_module_state
    return alias


def _set_defused_module_state(module, state_and_forwards):
    state, forwards = state_and_forwards
    type(module).__bases__[0].__setstate__(module, state)
    for name, forward in forwards.items():
        setattr(module, name, MethodType(forward, module))


class _DefuserClassPathAliases:
    """Present vendored module classes to Defuser under their Transformers class path.

    Each vendored instance temporarily gets a per-class subclass whose only
    difference is ``__module__`` (``transformers.models.<family>.<module>``),
    so every Defuser lookup by class path or class name matches exactly as it
    does for the Transformers class. On exit an instance whose alias Defuser
    left untouched gets its vendored class back. Instances with Defuser
    behavior retain a subclass with a pickle reconstruction recipe.
    """

    def __init__(self, model):
        self.model = model
        self.aliases = {}
        self.alias_names = {}

    def _modules(self):
        modules = getattr(self.model, "modules", None)
        return list(modules()) if callable(modules) else []

    def _alias(self, module_class):
        alias = self.aliases.get(module_class)
        if alias is None:
            alias = _new_defuser_alias(module_class)
            self.aliases[module_class] = alias
            self.alias_names[alias] = (module_class, set(vars(alias)))
        return alias

    def __enter__(self):
        for module in self._modules():
            module_class = type(module)
            if (
                _defuser_module_path(module_class) is None
                or module_class.__reduce_ex__ is _reduce_defused_module
            ):
                continue
            module.__class__ = self._alias(module_class)
        return self

    def __exit__(self, *exc):
        extended = {
            alias for alias, (_, names) in self.alias_names.items() if set(vars(alias)) - names
        }
        retained = set()
        for module in self._modules():
            alias = type(module)
            entry = self.alias_names.get(alias)
            if entry is None:
                continue
            if alias in extended or _defuser_bound_forwards(module, vars(module)):
                retained.add(alias)
            else:
                module.__class__ = entry[0]
        for alias in retained:
            alias.__module__ = self.alias_names[alias][0].__module__
            alias.__reduce_ex__ = _reduce_defused_module
            alias.__setstate__ = _set_defused_module_state
        return False


def _convert_model_with_defuser(cls, model, cleanup_original: bool) -> bool:
    with _DefuserClassPathAliases(model):
        converted = _run_defuser_conversion(cls, model, cleanup_original)
        routed_blocks = _apply_vendored_construction_replacements(model)
        _bind_converted_experts_forwards(routed_blocks)

    after_conversion = getattr(cls, "after_defuser_conversion", None)
    # Model-specific finalizers may also normalize metadata that Defuser does
    # not own. Run them after the conversion attempt, including models with
    # no matching registration.
    if callable(after_conversion):
        after_conversion(model)

    return converted


def _apply_vendored_construction_replacements(model) -> list:
    """Give vendored classes Defuser's construction-time block replacements.

    Apply the registry's class-keyed replacements to vendored instances after
    construction, inside ``_DefuserClassPathAliases``. The generic expert pass
    already splits fused MoE blocks per expert
    with the replacement block's parameter names; a dense replacement (for
    example ``Glm4vTextMLP`` -> ``LinearGlm4vTextMLP``) splits ``gate_up_proj``
    with Defuser's own runtime split, which has the replacement's forward.
    Returns the MoE blocks whose replacement runs the routed expert loop, so
    their converted experts can keep that loop's token order.
    """

    from gptqmodel_torch.defusing.model_registry import (
        MODEL_CONFIG,
        PATCH,
        normalize_module_class_path,
    )
    from gptqmodel_torch.defusing.modeling.runtime_defusion import patch_split_gate_up_mlp

    model_type = getattr(getattr(model, "config", None), "model_type", None)
    if not callable(getattr(model, "modules", None)):
        return []
    replaced = {}
    for original, replacement in MODEL_CONFIG.get(model_type, {}).get(PATCH.REPLACE_MODULE, ()):
        if not isinstance(original, str) or not isinstance(replacement, str):
            raise TypeError(f"Defuser replacement entries for {model_type!r} must be pairs of dotted class paths.")
        replaced[original] = replacement
    routed_blocks = []
    if not replaced:
        return routed_blocks
    for module in list(model.modules()):
        module_class = type(module)
        class_path = normalize_module_class_path(
            f"{module_class.__module__}.{module_class.__name__}"
        )
        replacement = replaced.get(class_path)
        if replacement is None:
            continue
        if replacement in _ROUTED_EXPERTS_REPLACEMENTS:
            routed_blocks.append(module)
        if isinstance(getattr(module, "gate_up_proj", None), torch.nn.Linear):
            patch_split_gate_up_mlp(module, variant="standard")
    return routed_blocks


def _run_defuser_conversion(cls, model, cleanup_original: bool) -> bool:
    options = {}
    if rules := getattr(cls, "defuser_module_filter", None):
        options["filter"] = rules
    converted = defuser.convert_model(model, cleanup_original=cleanup_original, **options)

    # Defuser gates `convert_model()` on its own model registry. Model types
    # that GPT-QModel supports through the generic Transformers experts
    # interface (native Kimi-Linear / MiMo-V2-Flash) have no registry entry,
    # so run Defuser's generic replacement pass explicitly instead of leaving
    # the fused 3-D expert parameters unquantized.
    if not converted and getattr(cls, "defuser_generic_experts", False):
        from gptqmodel_torch.defusing.modeling.update_module import update_module

        update_module(model, cleanup_original=cleanup_original)
        converted = True

    defuser_module_paths = getattr(cls, "defuser_module_paths", ())
    if defuser_module_paths:
        for module_path in defuser_module_paths:
            module, _ = get_module_by_name_prefix(model, module_path)
            if module is None:
                log.warn("Loader: defuser module path `%s` was not found.", module_path)
                continue
            converted = defuser.convert_model(module, cleanup_original=cleanup_original) or converted

    return converted


# Fused expert projections that Defuser splits from one 3-D tensor into a
# per-expert ``nn.Linear``. These names match
# ``gptqmodel_torch.defusing.modeling.moe_experts_interface.KNOWN_PROJECTION_PATTERNS``.
def _meta_fused_expert_params(model) -> int:
    """Park fused 3-D expert projections on meta before Defuser splits them.

    Defuser's tensor defusion copies the whole fused projection to the host and
    materializes one dense bf16 ``nn.Linear`` per expert. On the quantized-load
    path those linears are replaced by quantized kernels and filled from the
    checkpoint right afterwards, so the copies only inflate host memory: an
    OLMoE-1B-7B 4-bit reload peaked at 12.17 GiB RssAnon for a 3.66 GiB
    checkpoint (issue #4400).

    Defuser skips tensors that already live on meta, so move the fused
    projections (and their fused biases) there first; the checkpoint loader
    then materializes the packed weights straight from disk. Only call this
    from the quantized-load path: quantization needs the fused values in host
    memory so Defuser can produce real per-expert linears to quantize.

    Returns the number of parameters/buffers moved.
    """

    from gptqmodel_torch.defusing.modeling.moe_experts_interface import KNOWN_PROJECTION_PATTERNS

    moved = 0
    for module in model.modules():
        for projection in KNOWN_PROJECTION_PATTERNS:
            weight = module._parameters.get(projection)
            if weight is None:
                weight = module._buffers.get(projection)
            if not isinstance(weight, torch.Tensor) or weight.dim() != 3:
                continue
            # The fused bias is a 2-D (num_experts, out_features) sibling.
            for attr in (projection, f"{projection}_bias"):
                parameter = module._parameters.get(attr)
                buffer = module._buffers.get(attr)
                tensor = parameter if parameter is not None else buffer
                if not isinstance(tensor, torch.Tensor) or tensor.device.type == "meta":
                    continue
                empty = torch.empty_like(tensor, device="meta")
                if parameter is not None:
                    module._parameters[attr] = torch.nn.Parameter(
                        empty, requires_grad=parameter.requires_grad
                    )
                else:
                    module._buffers[attr] = empty
                moved += 1
    return moved


def _materialize_meta_expert_linears(model) -> int:
    """Restore real CPU storage for the linears Defuser built on meta.

    Defuser materializes meta expert projections as meta ``nn.Linear`` shells
    (see :func:`_meta_fused_expert_params`). ``to_empty`` allocates their
    uninitialized storage without touching pages, so the host RSS stays flat;
    ``make_quant`` then replaces them with kernels whose own buffers are
    created on a real device. Without this step those kernels would inherit a
    meta shell, leaving non-checkpoint buffers (``qzeros_format``, ``input_perm``,
    ...) on meta and breaking the later ``model.to(device)`` dispatch.

    Only fully-meta modules are touched, so the real CPU weights built by
    ``from_config`` are never discarded.

    Returns the number of modules materialized.
    """

    moved = 0
    for module in model.modules():
        tensors = [*module._parameters.values(), *module._buffers.values()]
        tensors = [tensor for tensor in tensors if isinstance(tensor, torch.Tensor)]
        if not tensors or not any(tensor.device.type == "meta" for tensor in tensors):
            continue
        if any(tensor.device.type != "meta" for tensor in tensors):
            continue
        module.to_empty(device="cpu")
        moved += 1
    return moved


def _defuse_export_shell(cls, model) -> None:
    """Give a quantized shell the per-expert linears its checkpoint fills.

    ``from_config`` builds fused 3-D expert parameters that ``make_quant``
    cannot replace (issue #4589). The quantized load and the quantized re-save
    therefore both park them on meta (issue #4400), let Defuser build the
    per-expert linears, then give those meta shells uninitialized host storage.
    """

    _meta_fused_expert_params(model)
    _convert_model_with_defuser(cls, model, cleanup_original=True)
    _materialize_meta_expert_linears(model)


def _select_export_shell_modules(owner, model, qcfg, config, *, checkpoint_dir, module_tree_context=None):
    """Return the modules ``make_quant`` turns into quantized slots for a checkpoint.

    Shared by ``from_quantized`` and ``get_model_with_quantize`` so the load
    and the re-save shells cannot drift. ``owner`` is the definition class
    (loader) or instance (writer). The tree planners run inside
    ``module_tree_context``; an instance already binds its effective tree to
    them. ``should_quantize_module`` runs outside that context.
    """

    with module_tree_context or nullcontext():
        modules = find_modules(model)
        ignore_modules = [owner.lm_head] + owner.get_base_modules(model)
        layer_prefixes = owner.extract_layers_node()
        # Some supported models (Decision Transformer) are not causal LMs and
        # do not implement the embedding accessors; Transformers raises
        # NotImplementedError for them. They have no tied input/output
        # embedding to preserve, so treat them as absent.
        try:
            input_embeddings = model.get_input_embeddings()
        except NotImplementedError:
            input_embeddings = None
        try:
            output_embeddings = model.get_output_embeddings()
        except NotImplementedError:
            output_embeddings = None
        input_embed_name = get_module_name(model, input_embeddings) if input_embeddings is not None else None
        output_embed_name = get_module_name(model, output_embeddings) if output_embeddings is not None else None
        # A checkpoint may quantize the input embedding and/or the output head
        # through `dynamic`; keep those so `make_quant` builds their slots (#5207).
        input_embed_quantized, output_embed_quantized = is_embeddings_module_quantized(
            model_dir=checkpoint_dir,
            input_embed_name=input_embed_name,
            output_embed_name=output_embed_name,
        )
        declared = {
            item.split(":", 1)[0]
            for sublist in owner.simple_layer_modules(config, qcfg)
            for item in sublist
        }
    external_inclusions = qcfg.external_module_inclusions()
    for name in list(modules.keys()):
        if input_embed_quantized and name == input_embed_name:
            continue
        if output_embed_quantized and name == output_embed_name:
            continue

        # allow loading of quantized lm_head
        if qcfg.lm_head and name == owner.lm_head:
            continue

        layer_prefix = next(
            (f"{prefix}." for prefix in layer_prefixes if name.startswith(f"{prefix}.")),
            None,
        )
        # A module outside every layer list has no relative name and is never
        # declared, so it is dropped below.
        relative = name[len(layer_prefix):] if layer_prefix is not None else None
        if relative is not None:
            layer_index, separator, remainder = relative.partition(".")
            relative = remainder if separator and layer_index.isdigit() else relative
        relative_match = relative is not None and any(
            relative == leaf or (relative.startswith(f"{leaf}.") and EXPERT_INDEX_PLACEHOLDER in leaf)
            for leaf in declared
        )
        inclusion_match = (
            external_inclusions is None
            or relative is None
            or any(
                relative.endswith(entry) or name.endswith(entry)
                for entry in external_inclusions
            )
        )
        if any(
                name == ignore_module or name.startswith(f"{ignore_module}.")
                for ignore_module in ignore_modules
        ) or not relative_match or not inclusion_match:
            # log non-lm-head quantized modules only
            if name is not owner.lm_head:
                log.info(f"The layer {name} is not quantized.")
            del modules[name]
            continue

        if not owner.should_quantize_module(model, name, modules[name], qcfg):
            log.info(f"The layer {name} is not quantized.")
            del modules[name]
    return modules


def _definition_model_class(definition, config: PretrainedConfig):
    """Return the model class ``definition`` builds for ``config``, or None.

    Resolved from the definition's own loader, never from a checkpoint-supplied
    name looked up on the ``transformers`` package (``config.architectures`` is
    checkpoint data and would import an arbitrary Transformers model module).
    """

    from .local import LocalModelLoader, _local_class
    from .ports.runtime import PreTrainedModel

    loader = getattr(definition, "loader", None)
    if not isinstance(loader, LocalModelLoader):
        # Unsupported model (BaseQModel's Transformers Auto* loader): the class
        # that Auto* builds for this config type.
        mapping = getattr(loader, "_model_mapping", None)
        try:
            return mapping[type(config)] if mapping is not None else None
        except (KeyError, ValueError):
            return None

    target = _local_class(loader.model_class)
    resolver = getattr(target, "_model_class", None)
    if callable(resolver):
        # Native* loaders: the vendored class registered for config.model_type.
        try:
            return resolver(config)
        except (TypeError, ValueError):
            return None
    if isinstance(target, type) and issubclass(target, PreTrainedModel):
        return target
    # Port factory: the package class its module names for this architecture,
    # else the vendored class registered for config.model_type.
    def _package_model(candidate):
        return (
            isinstance(candidate, type)
            and issubclass(candidate, PreTrainedModel)
            and candidate.__module__.startswith("gptqmodel.")
        )

    architectures = getattr(config, "architectures", None) or ()
    name = architectures[0] if architectures and isinstance(architectures[0], str) else None
    if name is not None and name.isidentifier():
        found = getattr(import_module(target.__module__), name, None)
        if _package_model(found):
            return found
    from .ports.native.auto import _registry, _resolve

    model_type = getattr(config, "model_type", None)
    for table in (_registry.CAUSAL_LM, _registry.IMAGE_TEXT_TO_TEXT, _registry.MULTIMODAL_LM, _registry.MODEL):
        if model_type in table:
            found = _resolve(table, model_type, "model")
            if _package_model(found):
                return found
    return None


def _model_class_supports_flash_attn(model_class) -> bool | None:
    if model_class is None:
        return None
    if hasattr(model_class, "_supports_flash_attn_2"):
        return bool(getattr(model_class, "_supports_flash_attn_2"))
    if hasattr(model_class, "_supports_flash_attn"):
        return bool(getattr(model_class, "_supports_flash_attn"))
    return None


def _supports_flash_attn_2(definition, config: PretrainedConfig) -> bool:
    """Detect whether the class ``definition`` builds exposes FA2 kernels."""

    return bool(_model_class_supports_flash_attn(_definition_model_class(definition, config)))


def _iter_nested_pretrained_configs(config: PretrainedConfig):
    """Yield config and all nested PretrainedConfig nodes once."""

    stack = [config]
    visited = set()

    while stack:
        cur = stack.pop()
        if not isinstance(cur, PretrainedConfig):
            continue

        node_id = id(cur)
        if node_id in visited:
            continue
        visited.add(node_id)
        yield cur

        for value in vars(cur).values():
            if isinstance(value, PretrainedConfig):
                stack.append(value)
            elif isinstance(value, dict):
                for sub in value.values():
                    if isinstance(sub, PretrainedConfig):
                        stack.append(sub)
            elif isinstance(value, (list, tuple, set)):
                for sub in value:
                    if isinstance(sub, PretrainedConfig):
                        stack.append(sub)


def _override_attn_implementation(config: PretrainedConfig, attn_implementation: str) -> None:
    """Apply attention implementation override to root and nested configs."""

    for sub_config in _iter_nested_pretrained_configs(config):
        try:
            sub_config._attn_implementation = attn_implementation
        except Exception:
            # Some remote configs may expose read-only wrappers; ignore safely.
            pass


def _set_paged_attention_safe_cuda_graphs(model) -> None:
    """Disable CUDA graph capture for paged attention by default.

    ``transformers`` continuous batching defaults ``use_cuda_graph=True`` for flash-attention
    paths, but ``flash_attn_with_kvcache`` is not currently CUDA-graph capture-safe. Setting
    the model's default ``continuous_batching_config`` keeps paged Flash Attention working for
    direct ``generate_batch`` / ``init_continuous_batching`` callers without requiring a monkey
    patch.
    """
    if not hasattr(model, "config") or not isinstance(model.config, PretrainedConfig):
        return

    attn = getattr(model.config, "_attn_implementation", None) or getattr(
        model.config, "attn_implementation", None
    )
    if not isinstance(attn, str) or "paged" not in [part.strip() for part in attn.split("|")]:
        return

    try:
        from .ports.runtime import ContinuousBatchingConfig, GenerationConfig
    except Exception:
        return

    gen_config = getattr(model, "generation_config", None)
    if gen_config is None:
        try:
            gen_config = GenerationConfig.from_model_config(model.config)
        except Exception:
            return
        model.generation_config = gen_config

    cb_config = getattr(gen_config, "continuous_batching_config", None)
    if not isinstance(cb_config, ContinuousBatchingConfig):
        gen_config.continuous_batching_config = ContinuousBatchingConfig(use_cuda_graph=(False, False))
    elif getattr(cb_config, "use_cuda_graph", None) is None:
        cb_config.use_cuda_graph = (False, False)


def _setup_rotation_online_had(
    model, rotation: Optional[str], module_plan=None, layer_prefixes=None, *, placement=None, dtype=None,
) -> None:
    """Attach online Hadamard transform state to QuantLinear modules for rotation inference.

    Rotation (QuaRot/SpinQuant/Hadamard) fuses an orthogonal ``Q`` and an exact
    Hadamard ``H`` into the weights. The ``H`` must be re-applied to activations
    at inference before the quantized matmul for ``mlp.down_proj``. The per-head
    Hadamard fused into ``v_proj``/``o_proj`` cancels inside the attention path,
    so ``self_attn.o_proj`` does not require an online transform. Only the
    ``rotation`` string is persisted; ``had_K``/``K`` are recomputed from the
    model dimensions at load time.
    """
    if not rotation:
        return

    from ..quantization.rotation.hadamard_utils import get_hadK

    if rotation not in {"hadamard", "random"}:
        raise ValueError(f"Unsupported rotation mode: `{rotation}`")

    activation_dtype = dtype if dtype is not None else getattr(model, "dtype", None)
    online_count = 0
    for name, module in model.named_modules():
        if not isinstance(module, BaseQuantLinear):
            continue

        relative = None
        if module_plan is not None:
            for prefix in layer_prefixes or ():
                if name.startswith(f"{prefix}."):
                    relative = name[len(prefix) + 1:]
                    break
            if relative is not None:
                _, separator, remainder = relative.partition(".")
                relative = remainder if separator and _.isdigit() else relative
        is_down_projection = (
            relative is not None and "down" in module_plan.roles(relative)
            if module_plan is not None
            else name.endswith("mlp.down_proj")
        )
        if is_down_projection:
            intermediate_size = module.in_features
            had_K, K = get_hadK(intermediate_size)
            module.online_full_had = True
            module.K = K
            if had_K is not None:
                device = module.runtime_device()
                if device is not None and device.type == "meta":
                    device = placement.resolve(name).execution if placement is not None else None
                module.set_had_K(had_K.to(device=device, dtype=activation_dtype))
            online_count += 1

    if online_count == 0:
        log.warn(
            f"Rotation `{rotation}` requested but no `mlp.down_proj` QuantLinear "
            "modules were found; online Hadamard transform was not applied."
        )


def _is_accelerated_attention_device(device: object) -> bool:
    """Return True when the selected device can run CUDA/ROCm flash attention."""

    if isinstance(device, (tuple, list)):
        return bool(device) and _is_accelerated_attention_device(device[0])

    if isinstance(device, torch.device):
        return device.type in {"cuda", "hip"}
    if isinstance(device, DEVICE):
        return device in {DEVICE.CUDA, DEVICE.ROCM}
    if isinstance(device, str):
        return device in {"cuda", "rocm", "hip"}
    return False


def _resolve_native_gguf_profile(
    *,
    native_gguf_qspec: Optional["internal_gguf.GGUFQuantizedCheckpointSpec"],
    profile: PROFILE,
) -> PROFILE:
    """Resolve user profile intent for native GGUF checkpoints."""
    from ..utils import internal_gguf

    if (
        native_gguf_qspec is not None
        and native_gguf_qspec.tensor_qtype == internal_gguf.GGMLQuantizationType.Q1_0
        and profile == PROFILE.AUTO
    ):
        log.info("Loader: Q1_0 PROFILE.AUTO resolved to PROFILE.FAST.")
        return PROFILE.FAST
    return profile


def _should_use_dense_native_gguf_path(
    *,
    native_gguf_qspec: Optional["internal_gguf.GGUFQuantizedCheckpointSpec"],
    profile: PROFILE,
) -> bool:
    """Fast Bonsai mode stays on the dense HF GGUF import path."""
    from ..utils import internal_gguf

    return (
        native_gguf_qspec is not None
        and native_gguf_qspec.tensor_qtype == internal_gguf.GGMLQuantizationType.Q1_0
        and profile == PROFILE.FAST
    )


def parse_version_string(version_str: str):
    try:
        return Version(version_str)
    except InvalidVersion:
        raise ValueError(f"Invalid version format: {version_str}")


def parse_requirement(req):
    req = req.strip()
    for op in [">=", "<=", ">", "<", "=="]:
        if op in req:
            pkg, version_required = req.split(op, 1)
            return pkg.strip(), op, version_required.strip()
    if req:
        return req, None, None
    raise ValueError(f"Unsupported version constraint in: {req}")


def compare_versions(installed_version, required_version, operator):
    installed = parse_version_string(installed_version)
    required = parse_version_string(required_version)
    if operator == ">":
        return installed > required
    elif operator == ">=":
        return installed >= required
    elif operator == "<":
        return installed < required
    elif operator == "<=":
        return installed <= required
    elif operator == "==":
        return installed == required
    else:
        raise ValueError(f"Unsupported operator: {operator}")


# transformers' ``from_pretrained`` / ``from_config`` mutate process-wide state:
# they save, set and restore ``torch.set_default_dtype``
# (``transformers/modeling_utils.py``) and build parameters through meta-device
# and no-init contexts. Two loads in different threads interleave those changes
# and hand back models with mixed fp16/fp32 parameters, a meta ``lm_head`` and
# untied embeddings (issue #4129). Model construction is serialized process-wide
# through this lock; ``quantize()`` on already-loaded models stays concurrent.
_MODEL_LOAD_LOCK = threading.RLock()


def model_load_lock():
    """Return the process-wide, re-entrant lock guarding model construction.

    Every site that builds a model through transformers -- ``from_pretrained``,
    ``from_quantized``, the save-side shell rebuild, the dequant path and the
    TT block-float path -- must enter this same lock. Look the lock up through
    this accessor (not a module-level import of ``_MODEL_LOAD_LOCK``) so the
    single lock object is shared and can be spied on in tests.
    """

    return _MODEL_LOAD_LOCK


model_global_state_lock = _model_global_state.model_global_state_lock
_model_global_state.enable_write_guards()


def _default_dtype_outside_construction() -> torch.dtype:
    """Read torch's default dtype while no construction window can be open.

    transformers' ``local_torch_dtype`` window saves, sets and restores the
    process default dtype in the constructing thread. A bare
    ``torch.get_default_dtype()`` at load entry or exit can therefore observe
    another thread's temporary dtype and report a change the load did not make
    (#5421). The writer excludes every construction window, so the value read
    here is the process's settled default dtype.
    """

    with model_global_state_lock():
        return torch.get_default_dtype()


def _serialized_model_load(method):
    """Serialize a model-construction entry point across threads."""

    @wraps(method)
    def wrapper(*args, **kwargs):
        if model_global_state_lock().holds_reader():
            # The calling thread is inside a compiled call, which holds the
            # shared side of the global-state lock. A load needs the writer;
            # waiting for it here could deadlock against another load that
            # holds the model-load lock and is waiting for this reader. Fail
            # loudly instead of hanging the process.
            raise RuntimeError(
                "a model load cannot start inside a compiled call: the compiled "
                "call holds the shared model-global-state lock"
            )
        with model_load_lock():
            return method(*args, **kwargs)

    return wrapper


class _TrackedKwargs(dict):
    """Keyword dict that records every key consumed by ``pop``.

    ``from_quantized`` accepts a long list of keyword options and consumes
    them with ``pop`` (HF cache selection, placement, GGUF internals, ...).
    Recording the pops keeps the strict unknown-keyword check derived from the
    code instead of a hand-maintained allow-list that drifts when an option is
    added or removed (#4945).
    """

    __slots__ = ("consumed",)

    # Tracking metadata is not a value: two tracked dicts compare equal only
    # when both their contents and their consumed keys agree. Comparisons with
    # a plain dict keep the ordinary dict semantics.
    __hash__ = None

    def __init__(self, *args, consumed=(), **kwargs):
        super().__init__(*args, **kwargs)
        self.consumed = set(consumed)

    def __eq__(self, other):
        if isinstance(other, _TrackedKwargs):
            return dict.__eq__(self, other) and self.consumed == other.consumed
        if isinstance(other, dict):
            return dict.__eq__(self, other)
        return NotImplemented

    def __ne__(self, other):
        result = self.__eq__(other)
        if result is NotImplemented:
            return result
        return not result

    def pop(self, key, *default):
        self.consumed.add(key)
        return super().pop(key, *default)


def _accepted_quantized_load_kwargs(cls, consumed):
    """Keyword names a quantized load accepts, derived from its own code.

    The explicit parameters are bound by Python. The keyword-only options are
    exactly the keys ``from_quantized`` pops, plus the Hub snapshot-download
    options it forwards while resolving a remote checkpoint.
    """

    try:
        parameters = inspect.signature(cls.from_quantized).parameters
    except (TypeError, ValueError):
        # A callable without an inspectable signature (some C builtins) cannot
        # contribute parameters; the recorded pops still describe the set.
        parameters = {}
    accepted = {
        name for name in parameters if name not in {"cls", "kwargs", "model_id_or_path"}
    }
    accepted.update(consumed)
    try:
        accepted.update(inspect.signature(snapshot_download).parameters)
    except (TypeError, ValueError):
        # A shim without a Python signature: the Hub options are then simply
        # not offered as close-match suggestions.
        pass
    return accepted


def _raise_unexpected_quantized_load_kwargs(cls, leftover, accepted):
    details = []
    for key in sorted(leftover):
        matches = difflib.get_close_matches(key, sorted(accepted), n=1)
        details.append(
            f"`{key}`" + (f" (did you mean `{matches[0]}`?)" if matches else "")
        )
    raise TypeError(
        f"{cls.__name__}.from_quantized: unexpected keyword argument(s) for a "
        "quantized checkpoint: "
        + ", ".join(details)
        + ". A quantized load accepts "
        + ", ".join(f"`{name}`" for name in sorted(accepted))
        + "."
    )


def _is_meta_shell_build_error(exc: Exception) -> bool:
    # Some trust_remote_code model constructors call int()/item() on tensors
    # during __init__, which breaks when the shell is built on the meta device.
    message = str(exc)
    return "cannot be called on meta tensors" in message and ".item()" in message


def _is_broken_transformers_dynamic_module_error(exc: Exception) -> bool:
    if not isinstance(exc, FileNotFoundError):
        return False
    missing_path = str(getattr(exc, "filename", "") or exc)
    return "transformers_modules" in missing_path and missing_path.endswith(".py")


def _resolve_dense_placement(model, placement, *, devices=None):
    """The concrete placement of a dense (CPU-loaded) Transformers model.

    * an explicit placement is bound to the model (``accel:auto`` and budgets
      resolve here);
    * without one, a device pool is split layer-wise over the pool
      (:func:`plan_layers`), and no device at all means ``accel:auto``.
    """

    from ..weight_loader import Placement, plan_layers

    if placement is None:
        if devices:
            targets = [str(device) for device in devices]
            bound = plan_layers(model, targets)
            log.info("Loader: device pool %s -> layer split.\n%s", targets, bound.describe())
            return bound
        placement = Placement.single("accel:auto")
    bound = placement.bind(model)
    if bound is not placement:
        log.info("Loader: %r bound to the model.\n%s", placement, bound.describe())
    return bound


def _placement_pool(resolved_device):
    """Concrete devices of a resolved device pool (``None`` for a single target)."""

    if not isinstance(resolved_device, tuple):
        return None
    pool = []
    for entry in resolved_device:
        to_torch = getattr(entry, "to_torch_device", None)
        pool.append(to_torch() if callable(to_torch) else torch.device(entry))
    return pool


def _place_hf_loaded_model(model, placement, *, devices=None, offload_dir=None):
    """Apply the placement Transformers is never handed (it would need Accelerate)."""

    from ..weight_loader import WeightLoader

    if placement is None and devices is None:
        return model
    bound = _resolve_dense_placement(model, placement, devices=devices)
    return WeightLoader(bound, offload_dir=offload_dir).place(model)


def _hf_loader_from_pretrained_with_dynamic_module_retry(
    loader,
    model_local_path: str,
    *,
    source_dir: Optional[str] = None,
    placement=None,
    placement_devices=None,
    offload_dir=None,
    **kwargs,
):
    """Build a model through ``loader.from_pretrained``.

    transformers runs model construction inside ``local_torch_dtype``, a
    process-global default-dtype window, and dynamo's ``preserve_global_state``
    restores that dtype around every trace. A compiled call re-tracing inside
    the window can therefore restore bf16 after the load restored fp32, or trip
    ``assert_loaded_model_state`` (#5127/#5209), so that window must exclude
    compiled forwards.

    The writer is taken by ``local_torch_dtype`` itself (#5304), not here: the
    window is milliseconds of a load, while the surrounding call is the whole
    dense load (weight I/O, dtype casts, device placement, packing and kernel
    post-init). Taking it here stalled every optimized forward for the full
    load duration. The window-level guard also covers each call site and the
    quantize path automatically, so a new site cannot be added unguarded.

    Placement never goes through Transformers: the model loads on CPU (no
    ``device_map``, which would need Accelerate) and
    :class:`~gptqmodel.weight_loader.WeightLoader` applies ``placement`` /
    ``placement_devices`` explicitly.
    """

    _reject_accelerate_placement_kwargs("from_pretrained", kwargs)
    try:
        model = loader.from_pretrained(model_local_path, **kwargs)
        return _place_hf_loaded_model(model, placement, devices=placement_devices, offload_dir=offload_dir)
    except Exception as exc:
        if not _is_broken_transformers_dynamic_module_error(exc):
            raise

        missing_path = str(getattr(exc, "filename", "") or "")
        missing_name = os.path.basename(missing_path)
        # The selected checkpoint directory owns the checkpoint's Python
        # files. A nested load must not repair from the repository root.
        source_path = os.path.join(source_dir or model_local_path, missing_name)
        if missing_path and os.path.isfile(source_path):
            os.makedirs(os.path.dirname(missing_path), exist_ok=True)
            shutil.copy2(source_path, missing_path)
            log.warn(
                "Loader: repaired missing dynamic-module file by copying `%s` -> `%s`.",
                source_path,
                missing_path,
            )

        retry_kwargs = dict(kwargs)
        retry_kwargs["force_download"] = True
        log.warn(
            "Loader: detected broken transformers dynamic-module cache while loading `%s`; "
            "retrying once with force_download=True: %s",
            model_local_path,
            exc,
        )
        model = loader.from_pretrained(model_local_path, **retry_kwargs)
        return _place_hf_loaded_model(model, placement, devices=placement_devices, offload_dir=offload_dir)


def _direct_cpu_build(cls, model_local_path, checkpoint_dir, config, init_kwargs, gguf_kwargs, *, stored_kwargs):
    """Load the quantization source straight to CPU (no-offload path and meta-shell fallback).

    The model gets its own copy of ``config``, is defused like a shell model, and
    records ``stored_kwargs`` as its ``_model_init_kwargs``.
    """

    model = _hf_loader_from_pretrained_with_dynamic_module_retry(
        cls.loader, model_local_path, source_dir=checkpoint_dir, config=config, **init_kwargs, **gguf_kwargs
    )
    if getattr(model, "config", None) is config:
        model.config = copy.deepcopy(config)
    _convert_model_with_defuser(cls, model, cleanup_original=False)
    model._model_init_kwargs = stored_kwargs
    _maybe_print_module_tree(model=model)
    # The direct path has no CheckpointSource. Resolve the declared ties from
    # the materialized parameters so every consumer (quantize guard, cleanup,
    # writer) sees the same answer as the lazy path: a config flag must not
    # re-tie a distinct checkpoint head (#4799, #9667).
    snapshot_materialized_tied_weights(model)
    return model


def _load_tt_blockfloat_model(
    model_cls,
    *,
    model_local_path,
    dtype,
    trust_remote_code=False,
    checkpoint_selection=None,
):
    """Build a native block-float model and wrap it as a ``BaseQModel``.

    The checkpoint stores decoder weights as packed mantissa codes plus one
    exponent per block of 16 values, on the grid the Tenstorrent hardware
    unpacks natively. There is no GPTQ packing to bind, so the decoder linears
    become ``TTBlockfloatLinear`` modules that keep that storage, and the
    embedding, norms and head come from the checkpoint's own payloads.
    """

    from .tt_blockfloat_loader import (
        build_tt_blockfloat_model,
        quantize_config_from_checkpoint,
    )

    # ``dtype`` is passed through as-is: ``None``/the normaliser's "not
    # provided" sentinel means "the checkpoint's declared precision", which is
    # what the GPTQ/AWQ routes get from ``from_pretrained``. Forcing float32
    # here doubled the resident model for no numerical gain.
    checkpoint_dir = (
        checkpoint_selection.require_local_path()
        if checkpoint_selection is not None
        else model_local_path
    )
    model, restored, info = build_tt_blockfloat_model(checkpoint_dir, dtype=dtype)

    seq_len = find_config_seq_len(model.config.to_dict(), _SEQ_LEN_KEYS)
    model.seqlen = seq_len if seq_len is not None else 4096

    qcfg = quantize_config_from_checkpoint(checkpoint_dir)
    quantization_config = info.get("quantization_config") or {}
    widths = quantization_config.get("bits_per_layer")
    width_label = (
        "/".join(str(w) for w in sorted(set(widths.values()))) + "-bit"
        if isinstance(widths, dict) and widths
        else f"{info['bits']}-bit"
    )
    log.info(
        f"Loader: tt-blockfloat checkpoint: {len(restored)} quantized modules "
        f"({width_label} codes, block {quantization_config.get('block', 16)}, "
        f"{quantization_config.get('embed_bits', '?')}-bit embedding)"
    )
    return model_cls(
        model=model,
        quantized=True,
        quantize_config=qcfg,
        load_quantized_model=True,
        trust_remote_code=trust_remote_code,
        model_local_path=checkpoint_dir,
        checkpoint_selection=checkpoint_selection,
    )


def _reject_native_awq_gemv_on_rocm(
    export_quant_method, format_code, backend=None, device=None
) -> None:
    """Refuse a GEMV load only when the target placement itself is ROCm.

    ``FORMAT.GEMV`` is read by the native CUDA AWQ extension
    (``gemv_forward``/``gemmv2_forward``), which hipcc cannot build: the
    sources include ``cuda_fp16.h`` and CUDA-only inline asm, and the hipified
    warp-sync reduction rejects wave32.  Without this check an AUTO load fails
    later with a bare "No valid quant linear", so point at the layout and
    kernels that do run on ROCm.

    The gate keys on the *target* device family, not on the installed torch
    build (#5219).  A ROCm wheel can still serve ``device="cpu"``, where
    ``AwqGEMVTorchLinear`` reads the identical packed layout, so refusing every
    load in a HIP process would break a supported placement for a reason that
    has nothing to do with where the weights run.

    ``FORMAT.GEMV_FAST`` / ``FORMAT.LLM_AWQ`` are not refused here: their
    portable Torch readers declare ROCm and read the identical interleaved
    layout, so AUTO resolves to them on ROCm (issue #5109).  An explicit
    selection of the CUDA-only native kernel still fails through
    ``select_quant_linear`` with the device-family message.
    """

    if not IS_ROCM:
        return
    if export_quant_method != METHOD.AWQ:
        return
    if format_code != FORMAT.GEMV:
        return
    # The portable Triton GEMV reads the GEMV layout without the extension, so an
    # explicit selection of it is a supported ROCm placement.
    if backend == BACKEND.AWQ_GEMV_TRITON:
        return
    # ``device=None`` means the caller did not resolve a placement; keep the
    # conservative refusal.  A resolved non-ROCm family (CPU, XPU, ...) falls
    # through to ``select_quant_linear``, whose ``PORTABLE_FALLBACK`` pass picks
    # a reader that declares that family.
    if device is not None and selector_device_family(device) != DEVICE.ROCM:
        return

    from ..nn_modules.qlinear.gemv_awq import AWQ_GEMV_ROCM_UNSUPPORTED

    raise NotImplementedError(AWQ_GEMV_ROCM_UNSUPPORTED)


# The GEMV/GEMV_FAST/LLM_AWQ layouts are read by kernels that declare
# ``SUPPORTS_DTYPES = [torch.float16]``. AUTO has not resolved a concrete kernel
# at load time, but every kernel AUTO can select for these layouts is fp16-only,
# so the format alone decides the dtype.
_AWQ_FP16_ONLY_FORMATS = (FORMAT.GEMV, FORMAT.GEMV_FAST, FORMAT.LLM_AWQ)


def _coerce_quantized_awq_dtype(
    *, backend: BACKEND, qcfg: QuantizeConfig, dtype, explicit_dtype: bool = False
):
    """Return a dtype the selected AWQ kernel can actually execute.

    An unsupported explicit ``dtype=`` is a configuration conflict, so raise
    here instead of letting layer-0 finalize fail after calibration has already
    run. An auto-selected dtype is fixed to fp16 and logged, and the loader then
    materializes the whole model in that dtype so the forward cannot mix dtypes.
    """
    if qcfg.quant_method not in (METHOD.AWQ, METHOD.PARO):
        return dtype
    if not isinstance(dtype, torch.dtype):
        return dtype

    format_code = resolve_quant_format(qcfg.format, qcfg.method)
    if backend in (None, BACKEND.AUTO, BACKEND.AUTO_TRAINABLE):
        if format_code not in _AWQ_FP16_ONLY_FORMATS:
            return dtype
        supported_dtypes = [torch.float16]
        kernel_name = f"FORMAT.{format_code.name} AWQ GEMV"
    else:
        try:
            qlinear = get_kernel_for_backend(backend, qcfg.quant_method, format_code)
        except ValueError:
            return dtype
        supported_dtypes = getattr(qlinear, "SUPPORTS_DTYPES", None) or []
        kernel_name = qlinear.__name__

    if dtype in supported_dtypes or torch.float16 not in supported_dtypes:
        return dtype

    if explicit_dtype:
        raise ValueError(
            f"`dtype={dtype}` is not supported by {kernel_name}: it only supports "
            f"{supported_dtypes}. Pass `dtype=torch.float16`, or use a GEMM format "
            "(for example `FORMAT.GEMM`) that supports bfloat16."
        )

    log.info(
        f"Loader: Auto fix `dtype` from `{dtype}` to `torch.float16` for "
        f"`{kernel_name}`"
    )
    return torch.float16


def check_versions(model_class, requirements: List[str]):
    if requirements is None:
        return
    for req in requirements:
        pkg, operator, version_required = parse_requirement(req)
        try:
            installed_version = version(pkg)
            if operator is None:
                continue
            if not compare_versions(installed_version, version_required, operator):
                raise ValueError(f"{model_class} requires version {req}, but current {pkg} version is {installed_version} ")
        except PackageNotFoundError:
            if operator is None:
                raise ValueError(f"{model_class} requires package {pkg}, but {pkg} not installed.")
            raise ValueError(f"{model_class} requires version {req}, but {pkg} not installed.")


def _partial_snapshot_has_load_inputs(
    snapshot_path: str,
    *,
    subfolder: Optional[str],
    gguf_file: Optional[str],
) -> bool:
    """Whether a cached snapshot missing non-load files still has the load's entry point.

    Transformers resolves a Hub id through ``config.json`` (or the selected
    GGUF file) and only fetches what it reads. A download filtered with
    ``--include``/``--exclude`` therefore legitimately lacks READMEs, git
    metadata and duplicate ``original/*`` weights. GPT-QModel reads the
    snapshot as a directory, so it accepts the same partial cache only when
    the file that selects the checkpoint is present; otherwise the Hub's
    incomplete-snapshot error is the accurate diagnostic.
    """

    checkpoint_dir = resolve_checkpoint_subfolder(snapshot_path, subfolder)
    if os.path.isfile(os.path.join(checkpoint_dir, "config.json")):
        return True
    if gguf_file:
        for base in (checkpoint_dir, snapshot_path):
            if os.path.isfile(os.path.join(base, gguf_file)):
                return True
    return False


def get_model_local_path(pretrained_model_id_or_path, *, checkpoint_selection=None, **kwargs):
    if checkpoint_selection is None:
        return _resolve_model_local_path(pretrained_model_id_or_path, **kwargs)
    kwargs[INTERNAL_HF_GGUF_FILE_KWARG] = checkpoint_selection.selection_kwargs.get("gguf_file")
    root = _resolve_model_local_path(pretrained_model_id_or_path, **kwargs)
    validate_checkpoint_artifacts(resolve_checkpoint_subfolder(root, checkpoint_selection.subfolder), kwargs)
    return root


def _resolve_model_local_path(pretrained_model_id_or_path, **kwargs):
    is_local = os.path.isdir(pretrained_model_id_or_path)
    if is_local or os.path.isabs(pretrained_model_id_or_path):
        return os.path.normpath(pretrained_model_id_or_path)
    gguf_file = kwargs.pop(INTERNAL_HF_GGUF_FILE_KWARG, None)

    def _log_removed(removed: list[str]):
        log.debug("Loader: dropping unsupported snapshot_download kwargs: %s", ", ".join(removed))

    try:
        return safe_kwargs_call(
            snapshot_download,
            pretrained_model_id_or_path,
            kwargs=kwargs,
            on_removed=_log_removed,
        )
    except IncompleteSnapshotError as exc:
        # huggingface_hub 2.x fails the whole snapshot when the Hub is
        # unreachable and the cached tree lists any file not on disk. A
        # filtered pre-download (`--include`/`--exclude`) is a supported
        # offline cache as long as the load inputs are present (#6172). Stay
        # on the cached snapshot: the caller is already offline or asked for
        # `local_files_only`, so there is no network fallback to attempt.
        snapshot_path = getattr(exc, "snapshot_path", None)
        if snapshot_path is None or not _partial_snapshot_has_load_inputs(
            snapshot_path,
            subfolder=kwargs.get("subfolder"),
            gguf_file=gguf_file,
        ):
            raise
        log.info(
            "Loader: using partial cached snapshot `%s` for `%s`; "
            "the missing files are not load inputs",
            snapshot_path,
            pretrained_model_id_or_path,
        )
        return snapshot_path


def _requires_tokenizer(cls) -> bool:
    """Whether a definition needs the text path for this load.

    Read defensively: only ``BaseQModel`` and its subclasses inherit the
    ``require_load_tokenizer`` default that #4894 added, so plain-class test
    doubles and third-party definitions raised ``AttributeError`` at this call
    site (#4923, #4941). An absent attribute means "text model", which is the
    behaviour every definition had before #4894; a definition that really has no
    tokenizer declares ``require_load_tokenizer = False``.
    """

    return bool(getattr(cls, "require_load_tokenizer", True))


def _get_tokenizer_load_kwargs(model_init_kwargs: Dict) -> Dict:
    """Tokenizer options that must match the config/weight selection.

    A nested checkpoint keeps its tokenizer beside the config, so forwarding
    only ``gguf_file`` would load the repository-root tokenizer (or fail when
    the root has none) while the weights came from the requested subfolder.
    """

    kwargs = get_config_selection_kwargs(model_init_kwargs)
    kwargs.update(get_hf_gguf_load_kwargs(model_init_kwargs))
    return kwargs


def _load_tokenizer(
    cls, model_local_path, tokenizer_override, *, config, trust_remote_code, selection_kwargs, **extra
):
    """Load the wrapper's tokenizer, or ``None`` for a definition without a text path.

    Definitions that declare no tokenizer (Decision Transformer) never ship one and
    calibrate on named tensors. An explicit tokenizer is authoritative, including
    its pad token, when the checkpoint ships no usable tokenizer (#6361).
    """

    if not _requires_tokenizer(cls):
        return None
    if tokenizer_override is not None:
        return load_hf_tokenizer(
            tokenizer_override, model_config=config, trust_remote_code=trust_remote_code, return_tokenicer=True
        )
    # The local port reuses the normalized Tokenicer wrapper.
    return load_hf_tokenizer(
        model_local_path, model_config=config, trust_remote_code=trust_remote_code, return_tokenicer=True,
        **_get_tokenizer_load_kwargs(selection_kwargs), **extra,
    )


_SEQ_LEN_KEYS = ("max_position_embeddings", "max_seq_len", "seq_length", "n_positions", "multimodal_max_length")


def _set_model_seqlen(model) -> None:
    """Set ``model.seqlen`` from the first sequence-length key in its config, else 4096."""

    config_seq_len = find_config_seq_len(model.config.to_dict(), _SEQ_LEN_KEYS)
    if config_seq_len is None:
        log.warn("Model: can't get model's sequence length from model config, will set to 4096.")
        config_seq_len = 4096
    model.seqlen = config_seq_len


def _resolve_local_gguf_checkpoint_path(model_local_path: str, hf_gguf_load_kwargs: Dict[str, str]) -> Optional[str]:
    gguf_file = hf_gguf_load_kwargs.get("gguf_file")
    if not gguf_file:
        return None

    checkpoint_path = os.path.join(str(model_local_path), gguf_file)
    if not os.path.isfile(checkpoint_path):
        return None
    _ensure_safe_gguf(checkpoint_path)
    return checkpoint_path


def _ensure_safe_gguf(checkpoint_path: str) -> None:
    """Refuse a GGUF file whose bytes are not fully accounted for (padding, holes, overlaps)."""

    from ..weight_loader import ensure_safe_checkpoint

    ensure_safe_checkpoint([checkpoint_path])


def _resolve_native_quantized_gguf_checkpoint(
    model_local_path: str,
    hf_gguf_load_kwargs: Dict[str, str],
    *,
    policy: Optional[KernelConfig] = None,
) -> tuple[Optional[str], Optional[internal_gguf.GGUFQuantizedCheckpointSpec]]:
    if not _native_quantized_loader_enabled(policy):
        return None, None

    gguf_checkpoint_path = _resolve_local_gguf_checkpoint_path(model_local_path, hf_gguf_load_kwargs)
    if gguf_checkpoint_path is None:
        return None, None

    from ..utils import internal_gguf

    try:
        spec = internal_gguf.inspect_quantized_checkpoint(gguf_checkpoint_path)
    except UnsafeModelArtifactError:
        raise
    except Exception as exc:
        log.debug("Loader: failed to inspect GGUF checkpoint `%s`: %s", gguf_checkpoint_path, exc)
        return None, None

    if spec is None:
        return None, None
    return gguf_checkpoint_path, spec


def _resolve_model_slot(model: torch.nn.Module, name: str) -> tuple[torch.nn.Module, str]:
    module_name, _, attr_name = name.rpartition(".")
    module = model.get_submodule(module_name) if module_name else model
    return module, attr_name


def _lookup_model_slot_tensor(model: torch.nn.Module, name: str) -> torch.Tensor:
    module, attr_name = _resolve_model_slot(model, name)
    if attr_name in module._parameters:
        return module._parameters[attr_name]
    if attr_name in module._buffers:
        return module._buffers[attr_name]
    raise KeyError(f"Loader: model slot `{name}` does not exist.")


def _assign_model_slot_tensor(model: torch.nn.Module, name: str, tensor: torch.Tensor) -> None:
    module, attr_name = _resolve_model_slot(model, name)
    tensor = tensor.contiguous()

    if attr_name in module._parameters:
        current = module._parameters[attr_name]
        if current is not None and (tensor.device != current.device or tensor.dtype != current.dtype):
            tensor = tensor.to(device=current.device, dtype=current.dtype)
        requires_grad = current.requires_grad if isinstance(current, torch.nn.Parameter) else False
        module._parameters[attr_name] = torch.nn.Parameter(tensor, requires_grad=requires_grad)
        return

    if attr_name in module._buffers:
        current = module._buffers[attr_name]
        if current is not None and (tensor.device != current.device or tensor.dtype != current.dtype):
            tensor = tensor.to(device=current.device, dtype=current.dtype)
        module._buffers[attr_name] = tensor
        return

    raise KeyError(f"Loader: model slot `{name}` does not exist.")


def _build_gguf_tensor_key_mapping(model: torch.nn.Module, config: PretrainedConfig) -> dict[str, str]:
    """Map GGUF tensor names to the model's runtime parameter names.

    GGUF publishes ``blk.N.<component>.<weight|bias>``; the package-owned
    ``internal_gguf`` name map owns the architecture aliases, so GGUF loading
    does not import the framework's modeling GGUF helper.
    """
    from ..utils import internal_gguf

    model_type = {"cohere": "command-r", "qwen2_moe": "qwen2moe", "qwen3_moe": "qwen3moe"}.get(
        config.model_type, config.model_type
    )
    arch = next(
        (key for key, value in internal_gguf.MODEL_ARCH_NAMES.items() if value == model_type),
        None,
    )
    if arch is None:
        raise NotImplementedError(f"Loader: native quantized GGUF loading has no name map for `{model_type}`.")
    name_map = internal_gguf.get_tensor_name_map(arch, config.layers_hidden)

    mapping: dict[str, str] = {}

    def collect(module: torch.nn.Module, prefix: str) -> None:
        for hf_name in module.state_dict():
            name, suffix = hf_name, ""
            if hf_name.endswith((".weight", ".bias")):
                name, suffix = hf_name.rsplit(".", 1)
                suffix = "." + suffix
            gguf_name = name_map.get_name(name)
            if gguf_name is not None:
                mapping.setdefault(gguf_name + suffix, prefix + hf_name)
        for child_name, child in module.named_children():
            collect(child, f"{prefix}{child_name}.")

    collect(model, "")
    return mapping


def _load_quantized_gguf_checkpoint_into_model(
    *,
    model: torch.nn.Module,
    gguf_checkpoint_path: str,
    tensor_key_mapping: dict[str, str],
) -> None:
    from ..nn_modules.qlinear.gguf import GGUFTorchLinear
    from ..utils import internal_gguf

    reader = internal_gguf.GGUFReader(gguf_checkpoint_path)
    loaded: set[str] = set()

    for tensor in reader.tensors:
        target_name = tensor_key_mapping.get(tensor.name)
        if target_name is None:
            continue

        module_name, _, attr_name = target_name.rpartition(".")
        target_module = model.get_submodule(module_name) if module_name else model
        resolved_target_name = target_name

        if isinstance(target_module, GGUFTorchLinear) and attr_name == "weight":
            resolved_target_name = f"{module_name}.qweight" if module_name else "qweight"
            # ``astype`` is the array's own copy-and-cast, so it keeps the old
            # ``np.array(..., dtype=uint8, copy=True, order="C")`` semantics
            # (by-value cast, C-order, native byte order) without importing
            # NumPy into this module. ``as_tensor`` rejects big-endian dtypes
            # and negative strides, both of which the raw memmap view can carry.
            packed = torch.as_tensor(
                tensor.data.astype("uint8", copy=True), dtype=torch.uint8
            )
            expected = _lookup_model_slot_tensor(model, resolved_target_name)
            if tuple(packed.shape) != tuple(expected.shape):
                raise RuntimeError(
                    f"Loader: GGUF qweight shape mismatch for `{resolved_target_name}`. "
                    f"Expected {tuple(expected.shape)}, got {tuple(packed.shape)}."
                )
            _assign_model_slot_tensor(model, resolved_target_name, packed)
            loaded.add(resolved_target_name)
            continue

        reference = _lookup_model_slot_tensor(model, resolved_target_name)
        weights = internal_gguf.dequantize_to_torch(
            tensor.data,
            tensor.tensor_type,
            device=reference.device,
            dtype=reference.dtype,
        )
        _assign_model_slot_tensor(model, resolved_target_name, weights)
        loaded.add(resolved_target_name)

    missing_qweights = []
    for module_name, module in model.named_modules():
        if not isinstance(module, GGUFTorchLinear):
            continue
        qweight_name = f"{module_name}.qweight" if module_name else "qweight"
        if qweight_name not in loaded:
            missing_qweights.append(qweight_name)
    if missing_qweights:
        raise RuntimeError(
            "Loader: GGUF checkpoint did not populate required quantized weights: "
            + ", ".join(sorted(missing_qweights))
        )

    retie_tied_weights(model)


def _resolve_exl3_auto_backend(device, *, cuda_available: Optional[bool] = None) -> "BACKEND":
    """Pick the EXL3 kernel for ``backend=AUTO``.

    The CUDA family keeps the native tensor-core kernel. On ROCm
    ``exl3_gemm.cu`` forwards to ``exl3_gemm_hip.cu``, which runs a native
    wave32 WMMA GEMM and the packed HIP GEMV on RDNA4 (gfx120x) and reconstruct
    + hgemm everywhere else. AUTO selects that native wrapper only when every
    selected device is a supported RDNA4 target and the EXL3 extension is
    usable; CDNA, other ROCm targets and hosts whose build has no HIP ops keep
    the portable ``EXL3_TORCH`` kernel instead of selecting a path that cannot
    load.
    """

    if cuda_available is None:
        cuda_available = torch.cuda.is_available()
    if not cuda_available:
        return BACKEND.EXL3_TORCH
    device_family = selector_device_family(device)
    if device_family == DEVICE.CUDA:
        return BACKEND.EXL3_EXLLAMA_V3
    if device_family == DEVICE.ROCM:
        targets = _selector_devices(device) or ()
        if targets and all(ExllamaV3Linear.supports_device(target) for target in targets):
            return BACKEND.EXL3_EXLLAMA_V3
    return BACKEND.EXL3_TORCH


def _apply_requested_module_tree(
    definition_cls,
    model,
    module_tree,
    quantize_config,
    *,
    allow_auto: bool,
) -> None:
    """Attach an explicit or auto-detected module tree to a loaded model.

    ``None`` keeps the existing fail-closed behavior.  A list/tuple is an
    explicit declaration.  ``"auto"`` asks the definition's structural
    discovery to build one complete variant per concurrent decoder stack; it is
    only valid for an unquantized source because a quantized checkpoint no
    longer exposes the dense ``Linear`` leaves discovery looks for.
    """

    if module_tree is None:
        return

    if isinstance(module_tree, str):
        if module_tree != "auto":
            raise ValueError(
                f"module_tree={module_tree!r} is not supported; "
                "pass a tree declaration (list/tuple) or 'auto'."
            )
        if quantize_config is None:
            raise ValueError(
                "module_tree='auto' requires a quantize_config so the quantization "
                "method is known; omit module_tree when loading only for evaluation."
            )
        if not allow_auto:
            raise ValueError(
                "module_tree='auto' requires an unquantized source model loaded through "
                "from_pretrained(); quantized checkpoints need an explicit module tree."
            )
        detected = definition_cls._auto_detect_module_tree(
            model, getattr(quantize_config, "method", None)
        )
        if detected is None:
            model_type = getattr(getattr(model, "config", None), "model_type", "<unknown>")
            raise ValueError(
                f"module_tree='auto' could not resolve any quantizable decoder branch for "
                f"model_type {model_type!r}. Register an explicit model definition or pass "
                "an explicit module tree declaration."
            )
        model.gptqmodel_effective_module_tree = copy.deepcopy(detected)
        return

    if not isinstance(module_tree, (list, tuple)):
        raise TypeError(
            "module_tree must be None, 'auto', or a list/tuple tree declaration; "
            f"got {type(module_tree).__name__}."
        )

    model.gptqmodel_effective_module_tree = copy.deepcopy(module_tree)


def _align_override_generation_pad_token(instance, tokenizer, tokenizer_override):
    """Apply a caller-supplied tokenizer's pad id to the loaded generation config.

    ``autofix_hf_model_config`` preserves a ``pad_token_id`` that the
    checkpoint's ``generation_config.json`` declares (#6402). An explicit
    tokenizer is the documented #6361 repair for a checkpoint whose own
    tokenizer was empty or unusable, so it stays authoritative -- and only the
    loader knows whether the caller supplied one.
    """

    if tokenizer_override is not None and tokenizer is not None:
        align_generation_config_pad_token(instance.model, tokenizer)


def ModelLoader(cls):
    @classmethod
    def from_pretrained(
            cls,
            pretrained_model_id_or_path: str,
            quantize_config: BaseQuantizeConfig,
            backend: Backend = BACKEND.AUTO,
            profile: Union[str, int, PROFILE] = PROFILE.AUTO,
            trust_remote_code: bool = False,
            dtype: [str | torch.dtype] = "auto",
            placement=None,
            device: Optional[Union[str, int, torch.device, Sequence[Union[str, int, torch.device]]]] = None,
            fuse: bool = False,
            p2p: Optional[Union[P2PConfig, Dict]] = None,
            kernel: Optional[Union[KernelConfig, Dict]] = None,
            module_tree: Optional[Union[str, List[Any], tuple]] = None,
            runtime: Optional[RuntimeConfig] = None,
            **model_init_kwargs,
    ):
        checkpoint_selection = model_init_kwargs.pop(
            INTERNAL_CHECKPOINT_SELECTION_KWARG, None
        )
        _reject_accelerate_placement_kwargs(f"{cls.__name__}.from_pretrained", model_init_kwargs)
        device = resolve_accel_device(device)
        placement = coerce_placement(placement)
        # A caller-supplied tokenizer replaces the checkpoint's own. It is not a
        # model-construction kwarg, so consume it here before any HF call.
        tokenizer_override = model_init_kwargs.pop("tokenizer", None)
        backend, kernel = resolve_quantize_backend(backend, quantize_config, kernel, runtime)
        if p2p is not None and quantize_config is not None:
            # The loopers read this field and install it before enabling peers.
            quantize_config.p2p = P2PConfig(**p2p) if isinstance(p2p, dict) else p2p

        default_dtype_before = _default_dtype_outside_construction()

        pretrained_model_id_or_path = normalize_model_id_or_path_for_hf_gguf(
            pretrained_model_id_or_path,
            model_init_kwargs,
            api_name=f"{cls.__name__}.from_pretrained",
        )

        dtype = normalize_torch_dtype_kwarg(
            model_init_kwargs,
            api_name=f"{cls.__name__}.from_pretrained",
            explicit_dtype=dtype,
        )
        requested_dtype = dtype if isinstance(dtype, torch.dtype) else None
        backend = normalize_backend(backend)
        profile = normalize_profile(profile)
        hf_gguf_load_kwargs = get_hf_gguf_load_kwargs(model_init_kwargs)
        model_init_kwargs_without_internal = dict(model_init_kwargs)
        model_init_kwargs_without_internal.pop(INTERNAL_HF_GGUF_FILE_KWARG, None)

        tokenizer_trust_remote_code = model_init_kwargs_without_internal.pop("tokenizer_trust_remote_code", trust_remote_code)
        config_load_kwargs = {**get_config_selection_kwargs(model_init_kwargs_without_internal), **hf_gguf_load_kwargs}
        # One selection for this load: Hub/Transformers calls keep the original
        # source plus selection kwargs; filesystem-only consumers receive the
        # materialized selected directory without a second `subfolder`.
        if checkpoint_selection is None:
            checkpoint_selection = CheckpointSelection.from_selection_kwargs(
                pretrained_model_id_or_path, config_load_kwargs
            )
        model_local_path = get_model_local_path(
            pretrained_model_id_or_path, checkpoint_selection=checkpoint_selection, **model_init_kwargs_without_internal
        )
        # Every GGUF source (dense import or native quantized) is validated
        # before transformers or GPT-QModel reads a tensor from it.
        _resolve_local_gguf_checkpoint_path(model_local_path, hf_gguf_load_kwargs)
        checkpoint_selection = checkpoint_selection.materialize(model_local_path)
        config_load_kwargs = checkpoint_selection.hub_kwargs
        checkpoint_dir = checkpoint_selection.require_local_path()
        trust_remote_code = resolve_trust_remote_code(
            model_local_path, trust_remote_code=trust_remote_code, **config_load_kwargs
        )

        model_init_kwargs_without_internal["trust_remote_code"] = trust_remote_code

        config = load_model_config(model_local_path, **model_init_kwargs_without_internal, **hf_gguf_load_kwargs)

        from ..utils.mimo import is_mimo_mixed_source

        mimo_source = is_mimo_mixed_source(config)

        atten_impl = model_init_kwargs.get("attn_implementation", None)

        if atten_impl is not None and atten_impl != "auto":
            log.info(f"Loader: overriding attn_implementation in config to `{atten_impl}`")
            _override_attn_implementation(config, atten_impl)

        # A quantization load selects no inference kernel for its pool, so an
        # explicit sequence may span compute capabilities (#4875).
        resolved_device = normalize_device_placement(
            device, placement, validate_families=False
        )
        resolved_device = auto_select_device(resolved_device, backend)

        if dtype is None or dtype == "auto" or not isinstance(dtype, torch.dtype):
            dtype_device = selector_device_family(resolved_device)
            if isinstance(quantize_config, BaseQuantizeConfig) and quantize_config.device is not None:
                # The dense source is materialized on CPU and each layer is
                # moved to the quantization device for calibration, so an
                # auto-selected dtype must follow that device rather than the
                # accelerator this host happens to expose. Otherwise a CPU
                # quantization on an MPS/CUDA host loads and re-saves the
                # non-quantized weights in the host's dtype (fp16 on MPS) and
                # a CPU reload resolves a different one (bf16), breaking an
                # exact dtype-preserving round trip.
                dtype_device = selector_device_family(normalize_device(quantize_config.device))
            dtype = auto_dtype(
                config=config,
                device=dtype_device,
                quant_inference=False,
            )

        # Resolve fp16-only AWQ kernels (the GEMV layouts) before the shell
        # model is materialized, so every module -- including the non-quantized
        # ones -- loads in one dtype and the failure cannot surface in layer-0
        # finalize after calibration.
        if isinstance(quantize_config, BaseQuantizeConfig):
            dtype = _coerce_quantized_awq_dtype(
                backend=backend,
                qcfg=quantize_config,
                dtype=dtype,
                explicit_dtype=requested_dtype is not None,
            )

        if isinstance(dtype, torch.dtype) and get_hf_config_dtype(config) != dtype:
            # Align config metadata with the dtype we will materialize weights in.
            set_hf_config_dtype(config, dtype)

        # Do this before tokenizer/model construction so an unsupported target
        # fails immediately rather than after a lengthy checkpoint load.
        if isinstance(quantize_config, BaseQuantizeConfig):
            requested_quant_device = (
                auto_select_device(None, None)
                if quantize_config.device is None
                else normalize_device(quantize_config.device)
            )
            configure_native_floatx_source_quantization(
                config,
                quantize_config,
                device=requested_quant_device,
                model_local_path=checkpoint_dir,
                model_dtype=dtype,
            )

        tokenizer = _load_tokenizer(
            cls, model_local_path, tokenizer_override, config=config,
            trust_remote_code=tokenizer_trust_remote_code, selection_kwargs=model_init_kwargs,
        )

        gguf_checkpoint_path, native_gguf_qspec = _resolve_native_quantized_gguf_checkpoint(
            checkpoint_dir,
            hf_gguf_load_kwargs,
            policy=kernel,
        )
        effective_profile = _resolve_native_gguf_profile(
            native_gguf_qspec=native_gguf_qspec,
            profile=profile,
        )

        if quantize_config is None:
            if native_gguf_qspec is not None:
                if _should_use_dense_native_gguf_path(
                    native_gguf_qspec=native_gguf_qspec,
                    profile=effective_profile,
                ):
                    if backend != BACKEND.AUTO:
                        log.info(
                            "Loader: PROFILE.%s uses dense GGUF import for `%s`; backend `%s` is ignored.",
                            effective_profile.name,
                            gguf_checkpoint_path,
                            backend.value,
                        )
                else:
                    redirect_kwargs = dict(model_init_kwargs)
                    redirect_kwargs.pop("tokenizer_trust_remote_code", None)
                    # An absent override must stay absent: a definition that
                    # validates its load arguments rejects `tokenizer=None`
                    # (#6403).
                    if tokenizer_override is not None:
                        redirect_kwargs["tokenizer"] = tokenizer_override
                    log.info(
                        "Loader: detected native quantized GGUF checkpoint `%s`; redirecting `%s` to from_quantized() with PROFILE.%s.",
                        gguf_checkpoint_path,
                        cls.__name__,
                        effective_profile.name,
                    )
                    return cls.from_quantized(
                        model_id_or_path=pretrained_model_id_or_path,
                        placement=placement,
                        device=device,
                        backend=backend,
                        kernel=kernel,
                        dtype=dtype,
                        trust_remote_code=trust_remote_code,
                        tokenizer_trust_remote_code=tokenizer_trust_remote_code,
                        module_tree=module_tree,
                        **{INTERNAL_CHECKPOINT_SELECTION_KWARG: checkpoint_selection},
                        **redirect_kwargs,
                    )

            if hf_gguf_load_kwargs:
                # The dense GGUF import runs inside transformers, whose checkpoint
                # hook is process-wide. Install this call's policy first (we hold
                # the model-load lock) so the dequant device and loader choice
                # come from these arguments rather than the previous load.
                configure_kernel(kernel)
            hf_model_init_kwargs = dict(model_init_kwargs_without_internal)
            dense_placement = _dense_placement(device, placement, resolved_device)
            hf_model_init_kwargs["dtype"] = dtype
            hf_model_init_kwargs.update(hf_gguf_load_kwargs)
            if (
                native_gguf_qspec is not None
                and native_gguf_qspec.tensor_qtype == _ggml_quantization_type().Q1_0
                and atten_impl in {None, "auto"}
                and _is_accelerated_attention_device(resolved_device)
                and (config.model_type == "qwen3" or _supports_flash_attn_2(cls, config))
                and is_flash_attn_2_available()
            ):
                hf_model_init_kwargs[ATTN_IMPLEMENTATION] = "flash_attention_2"
                log.info("Loader: Auto enabling flash_attention_2 for dense Bonsai PROFILE.%s.", effective_profile.name)
            # Load a non-quantized model, but do not perform quantization. For example, for evaluation.
            _call_before_model_load(
                cls,
                model_local_path=checkpoint_dir,
                load_quantized_model=False,
            )
            # transformers' ``from_pretrained`` wraps model construction in
            # ``local_torch_dtype`` (a process-global default-dtype window).
            # The helper takes the global-state writer for that call.
            model = _hf_loader_from_pretrained_with_dynamic_module_retry(
                cls.loader,
                model_local_path,
                source_dir=checkpoint_dir,
                placement=dense_placement,
                placement_devices=None if dense_placement is not None else _placement_pool(resolved_device),
                config=config,
                **hf_model_init_kwargs,
            )
            model._model_init_kwargs = hf_model_init_kwargs
            _maybe_print_module_tree(model=model)
            _apply_requested_module_tree(
                cls, model, module_tree, quantize_config, allow_auto=False
            )

            checkpoint_source = None

            instance = cls(
                model,
                checkpoint_source=checkpoint_source,
                quantized=False,
                fusion_enabled=fuse,
                quantize_config=quantize_config,
                tokenizer=tokenizer,
                trust_remote_code=trust_remote_code,
                model_local_path=model_local_path,
                processor_load_kwargs=get_config_selection_kwargs(model_init_kwargs),
                config_load_kwargs=config_load_kwargs,
                checkpoint_selection=checkpoint_selection,
            )
            _set_paged_attention_safe_cuda_graphs(instance.model)

            _align_override_generation_pad_token(instance, tokenizer, tokenizer_override)

            # A ``cpu>`` / ``disk>`` placement keeps offloaded weights in its
            # hook's weights map with meta placeholders by design.
            assert_loaded_model_state(
                model,
                api_name=f"{cls.__name__}.from_pretrained",
                default_dtype_before=default_dtype_before,
                expected_dtype=requested_dtype,
                require_uniform_dtype=True,
                require_materialized=not has_cpu_offload_hooks(model),
            )
            return instance

        load_start = time.perf_counter()

        if quantize_config is None or not isinstance(quantize_config, BaseQuantizeConfig):
            raise AttributeError("`quantize_config` must be passed and be an instance of BaseQuantizeConfig.")

        quantize_config.calculate_bits_per_weight()

        if quantize_config.device is not None:
            if device is not None or placement is not None:
                raise AttributeError("Passing device or placement is not allowed when QuantizeConfig.device is set. Non-quantized model is always loaded as cpu. Please set QuantizeConfig.device for accelerator used in quantization or do not set for auto-selection.")

        if quantize_config.desc_act not in cls.supports_desc_act:
            raise ValueError(f"{cls} only supports desc_act={cls.supports_desc_act}, "
                             f"but quantize_config.desc_act is {quantize_config.desc_act}.")

        native_support = has_native_transformers_model_support(
            model_local_path, cls.loader, **get_config_selection_kwargs(model_init_kwargs_without_internal), **hf_gguf_load_kwargs
        )
        if cls.require_trust_remote_code and not trust_remote_code and not native_support:
            raise ValueError(
                f"{pretrained_model_id_or_path} requires trust_remote_code=True. Please set trust_remote_code=True to load this model."
            )

        check_versions(cls, cls.require_pkgs)

        with suspend_hf_weight_init():
            # normalize and auto select quantization device is not passed
            if quantize_config.device is None:
                # A quantization pool may span compute capabilities; the
                # single-capability rule only guards inference kernel selection
                # (#4875).
                requested_devices = _explicit_requested_devices(
                    device, validate_families=False
                )
                # `quantize_config.device` only carries an accelerator family
                # (ordinals are stripped by `normalize_device`), so an explicit
                # device list is expressed through the compute filter.
                quantize_config.device = auto_select_device(None, None)
                if requested_devices is not None and quantize_config.compute_device_filter is None:
                    wanted = {str(target) for target in requested_devices}
                    quantize_config.compute_device_filter = (
                        lambda devices, _wanted=wanted: [
                            target for target in devices if str(target) in _wanted
                        ]
                    )
            else:
                quantize_config.device = normalize_device(quantize_config.device)

            # enforce some values despite user specified. The non-quantized
            # source always loads on CPU (Transformers' default; GPT-QModel
            # never hands Transformers a placement).
            model_init_kwargs_without_internal["dtype"] = dtype
            model_init_kwargs_without_internal["_fast_init"] = cls.require_fast_init
            #model_init_kwargs["low_cpu_mem_usage"] = True

            _call_before_model_load(
                cls,
                model_local_path=checkpoint_dir,
                load_quantized_model=False,
            )
            from ..utils.hf import build_shell_model

            # XIELUActivation will use some weights when activation init, so can't use init_empty_weights
            if hasattr(config, "hidden_act") and config.hidden_act == "xielu":
                quantize_config.offload_to_disk = False

            if quantize_config.offload_to_disk:
                shell_config = copy.deepcopy(config)
                try:
                    model = build_shell_model(cls.loader, config=shell_config, **model_init_kwargs_without_internal)
                except RuntimeError as exc:
                    if not _is_meta_shell_build_error(exc):
                        raise
                    if mimo_source:
                        raise RuntimeError(
                            "MiMo mixed sources require a checkpoint-backed shell; "
                            "direct HF loading cannot preserve their packed layout."
                        ) from exc

                    log.warn(
                        "Loader: meta-device shell build failed for `%s`; falling back to direct CPU load without checkpoint_source: %s",
                        model_local_path,
                        exc,
                    )
                    log.info("Loader: loading model directly to CPU (meta shell unsupported; checkpoint_source disabled)")
                    fallback_init_kwargs = model_init_kwargs_without_internal.copy()
                    fallback_init_kwargs["low_cpu_mem_usage"] = False
                    # Records the kwargs without the GGUF selection, unlike the
                    # no-offload load below.
                    model = _direct_cpu_build(
                        cls, model_local_path, checkpoint_dir, config, fallback_init_kwargs,
                        hf_gguf_load_kwargs, stored_kwargs=fallback_init_kwargs,
                    )
                    checkpoint_source = None
                else:
                    _convert_model_with_defuser(cls, model, cleanup_original=False)
                    shell_model_init_kwargs = dict(model_init_kwargs_without_internal)
                    shell_model_init_kwargs.update(hf_gguf_load_kwargs)
                    model._model_init_kwargs = shell_model_init_kwargs
                    _maybe_print_module_tree(model=model)
                    checkpoint_source = CheckpointSource.from_checkpoint(
                        model_local_path=model_local_path,
                        config=config if mimo_source else model.config,
                        model_init_kwargs=shell_model_init_kwargs,
                        module_tree=copy.deepcopy(getattr(cls, "module_tree", None)),
                        hf_conversion_map_reversed=copy.deepcopy(
                            cls.resolve_hf_conversion_map_reversed(target_model=model)
                        ),
                        target_model=model,
                        checkpoint_aliases=getattr(cls, "lazy_checkpoint_aliases", ()),
                        zero_pad_row_suffixes=getattr(cls, "lazy_zero_pad_row_suffixes", ()),
                    )

                    if checkpoint_source is None:
                        raise RuntimeError(
                            f"Loader: can't open model path `{model_local_path}` for offload_to_disk."
                        )

                    log.info(
                        "Loader: using checkpoint-backed source for `%s`",
                        model_local_path,
                    )
            else:
                log.info("Loader: loading model directly to CPU (not using meta device or checkpoint_source)")
                model = _direct_cpu_build(
                    cls, model_local_path, checkpoint_dir, config, model_init_kwargs_without_internal,
                    hf_gguf_load_kwargs, stored_kwargs={**model_init_kwargs_without_internal, **hf_gguf_load_kwargs},
                )
                checkpoint_source = None

        _apply_requested_module_tree(
            cls, model, module_tree, quantize_config, allow_auto=True
        )

        _set_model_seqlen(model)

        model.eval()

        instance = cls(
            model,
            checkpoint_source=checkpoint_source,
            quantized=False,
            fusion_enabled=fuse,
            quantize_config=quantize_config,
            tokenizer=tokenizer,
            trust_remote_code=trust_remote_code,
            model_local_path=model_local_path,
            processor_load_kwargs=get_config_selection_kwargs(model_init_kwargs),
            config_load_kwargs=config_load_kwargs,
            checkpoint_selection=checkpoint_selection,
        )
        _set_paged_attention_safe_cuda_graphs(instance.model)

        if quantize_config.dynamic:
            log_dynamic_override_cache_stats(
                instance._dynamic_cache_stats_before, dynamic=quantize_config.dynamic,
            )

        timer = getattr(instance, "quant_region_timer", None)
        if timer is not None:
            source_label = getattr(instance, "model_local_path", None) or str(pretrained_model_id_or_path)
            timer.record("model_load", time.perf_counter() - load_start, source=source_label)

        # ``offload_to_disk`` builds a meta shell that ``CheckpointSource`` fills in
        # later, so only the default-dtype invariant applies to it. A ``cpu>`` /
        # ``disk>`` placement keeps offloaded weights in its hook's weights map
        # with meta placeholders by design, like ``from_quantized`` below.
        materialized = checkpoint_source is None
        _align_override_generation_pad_token(instance, tokenizer, tokenizer_override)
        assert_loaded_model_state(
            model,
            api_name=f"{cls.__name__}.from_pretrained",
            default_dtype_before=default_dtype_before,
            expected_dtype=requested_dtype if materialized else None,
            require_uniform_dtype=materialized,
            require_materialized=materialized and not has_cpu_offload_hooks(model),
        )
        return instance

    # Model construction is unsafe with GIL=0 and torch.compile/graphs: run the
    # whole load eagerly when an outer torch.compile would otherwise trace it.
    cls.from_pretrained = classmethod(
        torch.compiler.disable(_serialized_model_load(from_pretrained.__func__))
    )

    @classmethod
    def from_quantized(
            cls,
            model_id_or_path: Optional[str],
            placement=None,
            device: Optional[Union[str, int, torch.device, Sequence[Union[str, int, torch.device]]]] = None,
            backend: Backend = BACKEND.AUTO,
            adapter: Optional[Adapter | Dict] = None,
            dtype: [str | torch.dtype] = "auto",
            trust_remote_code: bool = False,
            allow_remote_adapter: bool = False,
            adapter_revision: Optional[str] = None,
            adapter_sha256: Optional[str] = None,
            fuse: bool = False,
            p2p: Optional[Union[P2PConfig, Dict]] = None,
            kernel: Optional[Union[KernelConfig, Dict]] = None,
            module_tree: Optional[Union[str, List[Any], tuple]] = None,
            runtime: Optional[RuntimeConfig] = None,
            **kwargs,
    ):
        kwargs = _TrackedKwargs(kwargs)
        checkpoint_selection = kwargs.pop(INTERNAL_CHECKPOINT_SELECTION_KWARG, None)
        # A caller-supplied tokenizer replaces the checkpoint's own. It is not a
        # runtime/model-construction kwarg, so consume it here before any HF call.
        tokenizer_override = kwargs.pop("tokenizer", None)
        backend, kernel = resolve_backend_config(backend, kernel, runtime)
        warn_unsupported_rocm()

        # Tenstorrent loads can leave the GDDR hot from the previous model. Pace
        # this one before any device is claimed. The native TTNN backend also
        # gates its own mesh open; the two gates share one rate limit, so a load
        # never pays the cooldown twice.
        if normalize_backend(backend) in NATIVE_TTNN_BACKENDS | {BACKEND.GPTQ_TT_XLA}:
            from ..utils.tt_thermal import before_device_open

            before_device_open(owner=f"{cls.__name__}.from_quantized[{normalize_backend(backend).value}]")

        # Install the peer-to-peer policy before any multi-device load so the
        # pre-enablement below and the inference-time copies use it.
        configure_p2p(p2p)
        # Install the kernel policy before any quantized module is built.
        kernel_policy = configure_kernel(kernel)

        # A load must not reset dynamo's caches: ``torch._dynamo.reset()``
        # discards every compiled frame in the process, including the graphs of
        # other models that are already ``optimize()``d and still serving, and
        # running it while another thread executes one of those frames crashed
        # dynamo's frame evaluation (#5209). The load's bf16 default-dtype
        # window is instead serialized with every compiled call through
        # ``model_load_lock()`` (``gptqmodel/utils/torch.py``), so a concurrent
        # trace can neither capture nor restore it. Compiled frames that belong
        # to a discarded model are dropped with it: ``release_compile_trace_garbage``
        # reclaims the trace cycles that keep a dropped model alive (#5020), so a
        # load does not need a process-wide reset for them.
        default_dtype_before = _default_dtype_outside_construction()
        model_id_or_path = normalize_model_id_or_path_for_hf_gguf(
            model_id_or_path,
            kwargs,
            api_name=f"{cls.__name__}.from_quantized",
        )
        dtype = normalize_torch_dtype_kwarg(
            kwargs,
            api_name=f"{cls.__name__}.from_quantized",
            explicit_dtype=dtype,
        )
        requested_dtype = dtype if isinstance(dtype, torch.dtype) else None
        hf_gguf_load_kwargs = get_hf_gguf_load_kwargs(kwargs)
        kwargs_without_internal = _TrackedKwargs(kwargs)
        kwargs_without_internal.consumed.update(kwargs.consumed)
        kwargs_without_internal.pop(INTERNAL_HF_GGUF_FILE_KWARG, None)
        # A definition may declare model-config fields the unquantized load
        # forwards to the config constructor. Consume them here so the strict
        # unknown-kwarg check accepts them and the config sees the override.
        config_overrides = {
            name: kwargs_without_internal.pop(name)
            for name in getattr(cls, "quantized_load_config_kwargs", ())
            if name in kwargs_without_internal
        }
        _reject_accelerate_placement_kwargs(f"{cls.__name__}.from_quantized", kwargs_without_internal)
        # Directory for ``disk>`` targets of an explicit placement.
        offload_dir = kwargs_without_internal.pop("offload_dir", None)
        device = resolve_accel_device(device)
        tokenizer_trust_remote_code = kwargs_without_internal.pop("tokenizer_trust_remote_code", trust_remote_code)
        # Resolve the backend first: whether an indexed `device` is checkpoint
        # placement depends on the runtime that will own the chip (#5853).
        backend = normalize_backend(backend)
        native_ttnn_ordinal = None
        if _native_ttnn_backend(backend):
            requested_placement, explicit_placement, native_ttnn_ordinal = (
                _resolve_native_ttnn_placement(device, placement)
            )
        else:
            requested_placement, explicit_placement = _normalize_placement_request(device, placement)
        budget = _placement_budget(requested_placement)
        # Kept for the block-float route, which builds on CPU and must not
        # silently ignore a placement request the caller made.
        requested_device = device

        # A budget that names only CPU can only place weights on CPU, so the
        # kernel must be a CPU kernel. The placement builder already honours the
        # budget; without this the selected CUDA kernel crashes on the first
        # CPU-resident layer's forward.
        budget_device = _resolve_budget_device(budget, device)
        if budget_device is not None:
            device = budget_device
            requested_placement = None

        # A CPU-resident layer runs `post_init` on CPU. AUTO must therefore not
        # select a CUDA-only kernel for a map that offloads some layers.
        # The native TTNN backend stages every layer on the host by design, so
        # its `{"": "cpu"}` staging map is not the offload path; the
        # kernel's `post_init` runs there and uploads on purpose (#5853).
        cpu_offload = False
        if not _native_ttnn_backend(backend):
            cpu_offload = _placement_offloads(explicit_placement) or (
                budget is not None and any(label == "cpu" for label, _ in budget.budgets)
            )

        if requested_placement is None:
            # Preserve explicit sequences; normalization reduces a singleton
            # sequence to a scalar, which would broaden the layer-wise map.
            device = _resolve_default_layerwise_device(device, backend)
        else:
            # The explicit placement determines placement and kernel targets.
            device = auto_select_device(normalize_device_placement(None, requested_placement), backend)

        config_load_kwargs = {**get_config_selection_kwargs(kwargs_without_internal), **hf_gguf_load_kwargs}
        if checkpoint_selection is None:
            checkpoint_selection = CheckpointSelection.from_selection_kwargs(
                model_id_or_path, config_load_kwargs
            )
        model_local_path = get_model_local_path(
            model_id_or_path, checkpoint_selection=checkpoint_selection, **kwargs_without_internal
        )
        # Every GGUF source (dense import or native quantized) is validated
        # before transformers or GPT-QModel reads a tensor from it.
        _resolve_local_gguf_checkpoint_path(model_local_path, hf_gguf_load_kwargs)
        checkpoint_selection = checkpoint_selection.materialize(model_local_path)
        config_load_kwargs = checkpoint_selection.hub_kwargs
        trust_remote_code = resolve_trust_remote_code(
            model_local_path, trust_remote_code=trust_remote_code, **config_load_kwargs
        )

        """load quantized model from local disk"""
        if (
            cls.require_trust_remote_code
            and not trust_remote_code
            and not has_native_transformers_model_support(model_local_path, cls.loader, **config_load_kwargs)
        ):
            raise ValueError(
                f"{model_id_or_path} requires trust_remote_code=True. Please set trust_remote_code=True to load this model."
            )

        check_versions(cls, cls.require_pkgs)

        # Parameters related to loading from Hugging Face Hub. They are
        # consumed before the block-float redirect so both routes validate the
        # caller's keywords the same way.
        cache_dir = kwargs_without_internal.pop("cache_dir", None)
        force_download = kwargs_without_internal.pop("force_download", False)
        resume_download = kwargs_without_internal.pop("resume_download", False)
        proxies = kwargs_without_internal.pop("proxies", None)
        local_files_only = kwargs_without_internal.pop("local_files_only", False)
        use_auth_token = kwargs_without_internal.pop("use_auth_token", None)
        revision = kwargs_without_internal.pop("revision", None)
        subfolder = kwargs_without_internal.pop("subfolder", "")
        # The selection was materialized once above. The quantize config, the
        # checkpoint shards, and a relative adapter manifest all read that same
        # directory; it must stay inside the checkpoint the caller named.
        checkpoint_dir = checkpoint_selection.require_local_path()
        commit_hash = kwargs_without_internal.pop("_commit_hash", None)
        attn_implementation = kwargs_without_internal.pop("attn_implementation", None)
        # ``QuantizeConfig.from_pretrained`` consumes ``format`` below. Pop it
        # here so the strict keyword check sees it as accepted.
        format_override = kwargs_without_internal.pop("format", None)

        # A quantized load has no ``from_pretrained`` passthrough, so a
        # leftover keyword used to reach ``QuantizeConfig.from_pretrained`` and
        # vanish. A typo of a real option therefore "succeeded" and changed
        # nothing (#4945), unlike the unquantized path where the HF
        # constructor raises. VLLM/SGLang are explicit passthrough engines and
        # consume their own runtime options.
        if backend not in (BACKEND.VLLM, BACKEND.SGLANG):
            accepted = _accepted_quantized_load_kwargs(cls, kwargs_without_internal.consumed)
            # The Hub staging options (`token`, `max_workers`, `local_dir`,
            # `endpoint`, ...) are forwarded un-popped to `snapshot_download`
            # above, so they are consumed by the load even though they never
            # reach `pop`. Comparing against the accepted set keeps the check
            # and its message consistent: rejecting a keyword the message lists
            # as accepted made `GPTQModel.load(repo, token=...)` always fail
            # (#5007).
            leftover = set(kwargs_without_internal) - accepted
            if leftover:
                _raise_unexpected_quantized_load_kwargs(cls, leftover, accepted)

        # A native block-float checkpoint carries none of the GPTQ keys this
        # loader binds (qweight/qzeros/scales/g_idx): it stores packed mantissa
        # codes plus one exponent per block of 16 values. Route it before any
        # GPTQ parsing, otherwise every decoder layer reads as missing. The
        # probe and the build both use the resolved checkpoint directory, so
        # `subfolder=` selects the same artifact as passing that directory
        # directly instead of falling through to the GPTQ config parser. The
        # guards above still apply -- this path builds the model through
        # transformers like any other, so the same version and
        # trust_remote_code rules hold.
        from .tt_blockfloat_loader import is_tt_blockfloat_checkpoint

        if is_tt_blockfloat_checkpoint(checkpoint_dir):
            if backend not in (BACKEND.AUTO, BACKEND.TT_BLOCKFLOAT):
                raise ValueError(
                    f"tt-blockfloat checkpoint load supports the AUTO and TT_BLOCKFLOAT "
                    f"backends, got backend={backend.value!r}."
                )
            if requested_placement is not None or (
                requested_device is not None
                and str(requested_device).split(":")[0].lower() != "cpu"
            ):
                # The block-float kernel is the portable correctness reference,
                # not the device path. Accepting a placement request here and
                # ignoring it would report a device the model is not on.
                raise NotImplementedError(
                    "tt-blockfloat checkpoints load on CPU; the block-float "
                    "kernel is a correctness reference and device placement is "
                    "the caller's dispatch step. Omit device/placement, or pass "
                    "device='cpu'."
                )
            return _load_tt_blockfloat_model(
                cls,
                model_local_path=checkpoint_dir,
                dtype=dtype,
                trust_remote_code=trust_remote_code,
                checkpoint_selection=checkpoint_selection,
            )

        cached_file_kwargs = {
            "cache_dir": cache_dir,
            "force_download": force_download,
            "proxies": proxies,
            "resume_download": resume_download,
            "local_files_only": local_files_only,
            "use_auth_token": use_auth_token,
            "revision": revision,
            "subfolder": subfolder,
            "_raise_exceptions_for_missing_entries": False,
            "_commit_hash": commit_hash,
            "attn_implementation": attn_implementation,
        }
        processor_load_kwargs = get_config_selection_kwargs({**kwargs_without_internal, **cached_file_kwargs})

        # == step1: prepare configs and file names == #
        config: PretrainedConfig = load_model_config(
            model_local_path,
            trust_remote_code=trust_remote_code,
            **cached_file_kwargs,
            **hf_gguf_load_kwargs,
            **config_overrides,
        )

        if backend == BACKEND.SGLANG:
            # SGLang accepts string dtype names, but the generic loader's
            # non-torch dtype path means "auto". Preserve explicit strings by
            # resolving them before auto_dtype consults the model config.
            dtype = _normalize_sglang_load_dtype(dtype)

        if dtype is None or dtype == "auto" or not isinstance(dtype, torch.dtype) :
            # TODO FIX ME for `dynamic`, non-quantized modules should be in native type
            dtype = auto_dtype(
                config=config,
                device=selector_device_family(device),
                quant_inference=True,
            )

        if isinstance(dtype, torch.dtype) and get_hf_config_dtype(config) != dtype:
            # Ensure flash attention kernels see an explicit dtype instead of relying on defaults.
            set_hf_config_dtype(config, dtype)

        gguf_checkpoint_path, native_gguf_qspec = _resolve_native_quantized_gguf_checkpoint(
            checkpoint_dir,
            hf_gguf_load_kwargs,
            policy=kernel,
        )
        if native_gguf_qspec is not None:
            qcfg = QuantizeConfig(
                bits=native_gguf_qspec.bits_alias,
                method=METHOD.GGUF,
                lm_head=native_gguf_qspec.lm_head_quantized,
            )
        else:
            qcfg = QuantizeConfig.from_pretrained(
                checkpoint_dir,
                format=format_override,
                **kwargs_without_internal,
            )

        # Runtime policy belongs to this checkpoint's modules, not whichever
        # model most recently installed a process policy. It is a resolved
        # policy, not a caller-supplied `kernel=`, so keep it out of qcfg.kernel.
        qcfg._resolved_kernel = kernel

        if adapter is None:
            if allow_remote_adapter or adapter_revision is not None or adapter_sha256 is not None:
                raise ValueError(
                    "Loader: remote adapter options require an explicit `adapter=` argument; "
                    "checkpoint metadata cannot authorize remote adapter downloads."
                )
            if qcfg.adapter is not None and qcfg.adapter.path not in (None, ""):
                qcfg.adapter.path = resolve_checkpoint_adapter_path(qcfg.adapter.path, checkpoint_dir)
        else:
            qcfg.adapter = normalize_adapter(adapter)
            configure_explicit_remote_adapter(
                qcfg.adapter,
                allow_remote=allow_remote_adapter,
                revision=adapter_revision,
                sha256=adapter_sha256,
            )

        export_quant_method = qcfg.export_quant_method()
        format_code = resolve_quant_format(qcfg.format, qcfg.method)
        # Remember the layout the tensors actually have on disk.  A re-save
        # after mutating `quantize_config.format` must convert qzeros instead
        # of copying the old words under a new label.
        qcfg._checkpoint_format_on_disk = format_code
        # Pre-7.0 GPT-QModel wrote INT3 v1 qzeros with swapped per-word
        # constants. Record the producer so a re-save can correct the raw
        # checkpoint words before publishing them under the current version
        # (#6375).
        producer_lookup = getattr(qcfg, "legacy_int3_qzeros_producer", None)
        qcfg._legacy_int3_qzero_producer = (
            producer_lookup() if callable(producer_lookup) else None
        )
        qcfg._checkpoint_layout_snapshot = {
            "format": format_code,
            "bits": qcfg.bits,
            "group_size": qcfg.group_size,
            "sym": qcfg.sym,
            "desc_act": qcfg.desc_act,
            "pack_dtype": qcfg.pack_dtype,
        }
        backend = normalize_backend(backend, quant_method=export_quant_method)
        backend = backend_for_activation(qcfg.activation_mode, backend)
        backend = _auto_select_mlx_backend(
            backend, device, config, qcfg, export_quant_method, format_code, adapter, dtype
        )

        admission_key = native_gguf_qspec.tensor_qtype.name if native_gguf_qspec is not None else format_code
        if admission_key not in _KERNEL_ADMITTED_FORMATS:
            backend = _admit_checkpoint_backend(_CHECKPOINT_BACKENDS.get(admission_key), backend, qcfg)
        if format_code == FORMAT.EXL3:
            if backend == BACKEND.AUTO:
                backend = _resolve_exl3_auto_backend(device)
            if backend == BACKEND.EXL3_EXLLAMA_V3:
                if not torch.cuda.is_available():
                    raise ValueError("EXL3_EXLLAMA_V3 loading requires CUDA or ROCm; use EXL3_TORCH instead.")
                ExllamaV3Linear.validate_device(device)

        _reject_native_awq_gemv_on_rocm(export_quant_method, format_code, backend, device)

        dtype = _coerce_quantized_awq_dtype(
            backend=backend,
            qcfg=qcfg,
            dtype=dtype,
            explicit_dtype=requested_dtype is not None,
        )

        qcfg.calculate_bits_per_weight()

        # The tokenizer must come from the same directory and revision as the
        # config and weights; a nested checkpoint keeps it in the subfolder.
        tokenizer = _load_tokenizer(
            cls, model_local_path, tokenizer_override, config=config,
            trust_remote_code=tokenizer_trust_remote_code,
            selection_kwargs={
                "cache_dir": cache_dir, "force_download": force_download, "resume_download": resume_download,
                "proxies": proxies, "local_files_only": local_files_only, "use_auth_token": use_auth_token,
                "revision": revision, "subfolder": subfolder,
            },
            **hf_gguf_load_kwargs,
        )

        if backend == BACKEND.VLLM or backend == BACKEND.SGLANG:
            runtime_generate = None
            _validate_external_backend_format(backend, format_code)

            if backend == BACKEND.VLLM:
                from ..utils.vllm import (
                    get_vllm_device,
                    get_vllm_model_config,
                    load_model_by_vllm,
                    vllm_generate,
                )

                model = load_model_by_vllm(
                    model=checkpoint_dir,
                    trust_remote_code=trust_remote_code,
                    **kwargs_without_internal,
                )

                model.config = get_vllm_model_config(model)
                model.config.name_or_path = str(model_id_or_path)
                runtime_device = get_vllm_device(model)
                if runtime_device is not None:
                    model.device = runtime_device
                runtime_generate = vllm_generate

            elif backend == BACKEND.SGLANG:
                from ..utils.sglang import load_model_by_sglang, sglang_generate

                sglang_kwargs = _build_sglang_runtime_kwargs(
                    kwargs=kwargs_without_internal,
                    device=device,
                    requested_placement=requested_placement,
                    resolved_dtype=dtype,
                )
                model, hf_config = load_model_by_sglang(
                    model=checkpoint_dir,
                    trust_remote_code=trust_remote_code,
                    config=config,
                    **sglang_kwargs,
                )
                model.config = hf_config
                model.config.name_or_path = str(model_id_or_path)
                runtime_generate = sglang_generate
            instance = cls(
                model,
                quantized=True,
                fusion_enabled=fuse,
                quantize_config=qcfg,
                tokenizer=tokenizer,
                qlinear_kernel=None,
                load_quantized_model=True,
                trust_remote_code=trust_remote_code,
                model_local_path=model_local_path,
                processor_load_kwargs=processor_load_kwargs,
                config_load_kwargs=config_load_kwargs,
                checkpoint_selection=checkpoint_selection,
            )
            instance._runtime_generate = runtime_generate
            _align_override_generation_pad_token(instance, tokenizer, tokenizer_override)
            _set_paged_attention_safe_cuda_graphs(instance.model)
            return instance

        if format_code in _KERNEL_ADMITTED_FORMATS:
            # CUDA uses the shared Marlin backend and lets the checkpoint
            # method/format route to the GPTQ or AWQ sub-kernel.
            backend = _admit_checkpoint_backend(_CHECKPOINT_BACKENDS[format_code], backend, qcfg)

        if backend in [BACKEND.GPTQ_BITBLAS, BACKEND.AWQ_BITBLAS]:
            from ..nn_modules.qlinear.bitblas import BITBLAS_AVAILABLE, bitblas_unavailable_reason
            # ``is False`` (not ``not``) keeps the pre-lazy semantics: an
            # explicit ``None``/``0`` override means "unknown", not "absent".
            if BITBLAS_AVAILABLE is False:
                raise ValueError(bitblas_unavailable_reason())

        model_local_path = str(model_local_path)
        if native_gguf_qspec is not None:
            is_sharded = False
            model_save_name = gguf_checkpoint_path
        else:
            if format_code == FORMAT.EXL3:
                possible_model_basenames = ["model"]
            else:
                possible_model_basenames = _quantized_checkpoint_basenames(qcfg)

            extensions = [".safetensors"]

            # Retrieve (and if necessary download) the quantized checkpoint(s).
            is_sharded, resolved_archive_file, true_model_basename = get_checkpoints(
                model_id_or_path=checkpoint_dir,
                extensions=extensions,
                possible_model_basenames=possible_model_basenames,
                **checkpoint_selection.local_kwargs,
            )

            # bin files have security issues: disable loading by default
            if ".bin" in resolved_archive_file:
                raise ValueError(
                    "Loading of .bin files are not allowed due to safety. Please convert your model to safetensor or pytorch format."
                )

            model_save_name = resolved_archive_file  # In case a model is sharded, this would be `model.safetensors.index.json` which may later break.
            if is_sharded:
                _log_per_layer_checkpoint_layout(resolved_archive_file)

        qcfg.runtime_format = format_code

        # == step2: convert model to gptq-model (replace Linear with QuantLinear) == #
        gguf_tensor_key_mapping = None
        with suspend_hf_weight_init():
            _call_before_model_load(
                cls,
                model_local_path=checkpoint_dir,
                load_quantized_model=True,
            )

            supports_flash_attn = _model_class_supports_flash_attn(_definition_model_class(cls, config))

            args = {}
            if supports_flash_attn and selector_device_family(device) in [DEVICE.CUDA, DEVICE.ROCM]:
                if attn_implementation is not None:
                    args[ATTN_IMPLEMENTATION] = attn_implementation
                elif is_flash_attn_2_available():
                    args = {ATTN_IMPLEMENTATION: "flash_attention_2"}
                    log.info("Loader: Auto enabling flash attention2")
            args["dtype"] = dtype

            try:
                # ``from_config`` opens transformers' ``local_torch_dtype``
                # window, and that window holds the model-global-state writer
                # (#5304). Nothing else in this call is exclusive, so weight
                # I/O, packing and kernel post-init stay concurrent with
                # optimized forwards (#5209, #5268).
                model = cls.loader.from_config(
                    config, trust_remote_code=trust_remote_code, **args
                )
            except FileNotFoundError as exc:
                # trust_remote_code dynamic-module caches can be incomplete for
                # legacy Deci files; rebuild missing shim + refresh once.
                missing_path = str(exc)
                if (
                    trust_remote_code
                    and "transformers_modules" in missing_path
                    and "No such file or directory" in missing_path
                ):
                    missing_file = None
                    if "'" in missing_path:
                        parts = missing_path.split("'")
                        if len(parts) >= 2:
                            missing_file = parts[1]

                    if (
                        missing_file
                        and missing_file.endswith("__configuration_llama.py")
                        and not os.path.exists(missing_file)
                    ):
                        os.makedirs(os.path.dirname(missing_file), exist_ok=True)
                        with open(missing_file, "w", encoding="utf-8") as fp:
                            fp.write("from gptqmodel.models.ports.native.llama.configuration_llama import *\n")

                    auto_map = getattr(config, "auto_map", None) or {}
                    class_ref = auto_map.get("AutoModelForCausalLM")
                    if isinstance(class_ref, str):
                        get_class_from_dynamic_module(
                            class_ref,
                            str(getattr(config, "_name_or_path", "")),
                            force_download=True,
                        )

                    model = cls.loader.from_config(
                        config, trust_remote_code=trust_remote_code, **args
                    )
                else:
                    raise
            # ``from_pretrained`` records the caller's id/path on the config
            # (and the model); ``from_config`` does not, so a quantized load
            # otherwise reports "" or the quantizer's stale ``_name_or_path``
            # through ``config.name_or_path`` (#6189).
            model.config.name_or_path = str(model_id_or_path)
            model.name_or_path = str(model_id_or_path)
            # This path replaces the fused experts with quantized kernels and
            # fills them from the checkpoint, so keep Defuser's per-expert
            # copies off the host (issue #4400).
            _defuse_export_shell(cls, model)
            model.checkpoint_file_name = model_save_name
            if native_gguf_qspec is not None:
                gguf_tensor_key_mapping = _build_gguf_tensor_key_mapping(model, config)

            _canonicalize_external_checkpoint_filters(cls, model, qcfg, model_save_name)
            _canonicalize_checkpoint_dynamic(cls, model, qcfg, model_save_name)
            dynamic_cache_stats_before = dynamic_override_cache_stats(qcfg.dynamic) if qcfg.dynamic else None
            _apply_requested_module_tree(
                cls, model, module_tree, qcfg, allow_auto=False
            )
            effective_module_tree = cls._resolve_effective_module_tree(model, qcfg)
            if effective_module_tree is None:
                raise ValueError(
                    f"Unsupported model_type {config.model_type}: no explicit module_tree is registered."
                )
            model.gptqmodel_effective_module_tree = copy.deepcopy(effective_module_tree)

            with cls._module_tree_context(effective_module_tree):
                extract_layers_node = cls.extract_layers_node()
                if qcfg.dynamic:
                    planning_layer_modules = cls.full_layer_modules(
                        model_config=config,
                        is_awq_quantize=qcfg.method == METHOD.AWQ,
                        include_capture_only=True,
                    )
                    configure_dynamic_override_cache_for_model(
                        model, qcfg,
                        layer_modules=planning_layer_modules,
                        layer_prefixes=extract_layers_node,
                    )
                    model._gptqmodel_dynamic_cache_prepared_for = weakref.ref(qcfg)
                    model._gptqmodel_dynamic_cache_stats_before = dynamic_cache_stats_before
                # Get the first layer to determine layer type
                layers, _ = get_layers_with_prefixes(model, extract_layers_node)

                # `_build_layerwise_assignment` below places these base modules.
                ignore_modules = [cls.lm_head] + cls.get_base_modules(model)

            modules = _select_export_shell_modules(
                cls, model, qcfg, config,
                checkpoint_dir=checkpoint_dir,
                module_tree_context=cls._module_tree_context(effective_module_tree),
            )

            if resolve_model_rotation(qcfg):
                if format_code not in (FORMAT.GPTQ, FORMAT.GPTQ_V2):
                    raise NotImplementedError(
                        f"`rotation` is only supported for GPTQ/GPTQ_V2 checkpoints, got `{format_code}`."
                    )
                backend = normalize_backend(backend, quant_method=qcfg.export_quant_method())
                backend = _admit_checkpoint_backend(_ROTATION_BACKENDS, backend, qcfg)

            if format_code == FORMAT.EXL3:
                if not isinstance(qcfg.tensor_storage, dict) or not qcfg.tensor_storage:
                    raise ValueError("EXL3 checkpoints require `quantization_config.tensor_storage` metadata.")

                exl3_module_cls = (ExllamaV3TorchLinear if backend in (BACKEND.EXL3_TORCH, BACKEND.MLX)
                                   else ExllamaV3Linear)
                replace_exllamav3_placeholders(
                    model=model,
                    module_names=list(qcfg.tensor_storage.keys()),
                    tensor_storage=qcfg.tensor_storage,
                    module_cls=exl3_module_cls,
                    kernel=kernel_policy,
                    key_converter=_checkpoint_key_converter(cls, model, to_runtime=True),
                )
                preload_qlinear_kernel = exl3_module_cls
            else:
                preload_qlinear_kernel = make_quant(
                    model,
                    qcfg=qcfg,
                    quant_result=modules,
                    backend=backend,
                    lm_head_name=cls.lm_head,
                    device=device,
                    dtype=dtype,
                    is_sharded=is_sharded,
                    cpu_offload=cpu_offload,
                )

        # The shell replaced only the modules named by `module_tree`. Let the
        # definition reattach any runtime modules it shares with those leaves
        # before the checkpoint is loaded: the unmaterialized-parameter guard
        # inside `load_checkpoint_in_model_then_tie_weights` would otherwise
        # reject the sibling branch before `after_model_load` can fix it
        # (#5514).
        model = cls.after_make_quant(model)

        validate_checkpoint_qweights(
            model,
            model_save_name,
            format_code,
            key_converter=_checkpoint_key_converter(cls, model, to_runtime=True),
        )


        log.info(f"Loader: device = {device}")
        from ..weight_loader import Placement as _Placement
        from ..weight_loader import Target as _Target

        cpu_target = _Target.parse("cpu")
        if explicit_placement is None:
            if _native_ttnn_backend(backend):
                # The native TTNN kernel owns the chips through TT-Metal and
                # uploads a layer's packed weights on demand in its forward, so
                # its parameters stay on the host. A layer-wise ``xla:N`` placement
                # would instead dispatch the checkpoint through PJRT, which
                # opens and claims every chip and therefore collides with the
                # mesh ``post_init`` opens (TT-Metal allows one owner per chip).
                # The collision surfaces as a TT_FATAL reading a stale device,
                # so keep the whole model on CPU for this backend.
                entries = {"": cpu_target}
                log.info("Loader: native TTNN backend keeps packed weights on CPU until forward upload.")
            else:
                layers, _ = get_layers_with_prefixes(model, extract_layers_node)
                num_gpus = _layerwise_device_count(device, backend)
                layerwise = _build_layerwise_assignment(
                    model, device, layers, ignore_modules, backend, num_gpus,
                    budget=budget,
                )
                # The builder's "cpu" budget slots are CPU offload executing on
                # the first accelerator it placed layers on.
                accelerators = [value for value in layerwise.values() if value != "cpu"]
                entries = {
                    name: _Target.parse(f"cpu>{accelerators[0]}" if value == "cpu" and accelerators else value)
                    for name, value in layerwise.items()
                }
        else:
            # The meta shell is tied only after the checkpoint load, so bind with
            # the pairs it will tie: otherwise a rule that splits a tied head
            # from its embedding survives and the shared tensor lands on the
            # head's device behind the embedding's placement (#6513).
            tied_pairs = tied_weights_keys(model)
            if tied_pairs is None:
                tied_pairs = resolve_tied_weights_keys(model)
            entries = placement_entries(
                model,
                explicit_placement.bind(
                    model,
                    dtype=dtype,
                    tied_groups=[[target, source] for target, source in tied_pairs.items()],
                ),
            )
            log.info(f"Loader: honoring explicit placement request: {explicit_placement!r}")
        original_entries = dict(entries)
        # Checkpoint loading needs non-overlapping entries: parent and child entries
        # would otherwise make the loader read the same PLE tensor on both devices.
        entries = apply_no_placement(model, entries)
        if entries != original_entries:
            cpu_modules = sorted(no_placement_module_names(model))
            log.info(f"Loader: keeping no-placement modules on CPU: {cpu_modules}")
        # Runtime dispatch keeps the parent entry so layer inputs still move to
        # the right GPU, while the explicit CPU leaf blocks recursive PLE moves.
        dispatch_entries = dict(original_entries)
        dispatch_entries.update(dict.fromkeys(no_placement_module_names(model), cpu_target))
        load_placement = _Placement(entries)
        dispatch_placement = _Placement(dispatch_entries)
        log.info(f"Loader: placement = {load_placement!r}")
        if load_placement.needs_offload_dir and offload_dir is None:
            offload_dir = getattr(qcfg, "offload_to_disk_path", None)

        # Multi-device loading moves shards between GPUs. Pre-enable peer access
        # once so the first transfer is already direct (PyTorch would otherwise
        # enable it lazily on that first copy). Best effort: never blocks the
        # load. Device maps may hold strings, ints or torch.device values.
        from ..utils.p2p import enable_for_devices

        map_devices = [
            device_ for device_ in dispatch_placement.execution_devices() if device_.type != "cpu"
        ]
        if len(map_devices) > 1:
            enable_for_devices(map_devices)

        load_checkpoint_in_model = native_gguf_qspec is None
        # compat: runtime convert checkpoint gptq(v1) to gptq_v2 format
        keep_in_fp32_strict_modules = _model_keep_in_fp32_strict_names(model)

        if format_code in [FORMAT.GPTQ, FORMAT.GEMM, FORMAT.PARO]:
            load_checkpoint_in_model_then_tie_weights(
                model,
                dtype=dtype,
                keep_in_fp32_strict_modules=keep_in_fp32_strict_modules,
                # `checkpoint` may be one shard file, a shard index or a directory
                # (`weight_loader.checkpoint_files` resolves all three).
                checkpoint=model_save_name,
                placement=load_placement,
                offload_dir=offload_dir,
                key_converter=_checkpoint_key_converter(cls, model, to_runtime=True),
            )

            load_checkpoint_in_model = False

            if format_code == FORMAT.GPTQ:
                # validate sym=False v1 loading needs to be protected for models produced with new v2 format codebase
                if not qcfg.sym and not qcfg.is_quantized_by_gptaq() and not qcfg.is_quantized_by_foem():
                    raise ValueError(
                        f"Format: Loading of a sym=False model with format={FORMAT.GPTQ} is only supported if produced by gptqmodel version >= {MIN_VERSION_WITH_V2}"
                    )

                if any(
                    isinstance(m, BaseQuantLinear) and getattr(m, "REQUIRES_FORMAT_V2", False)
                    for m in model.modules()
                ):
                    model = convert_gptq_v1_to_v2_format(
                        model,
                        cfg=qcfg,
                        qlinear_kernel=preload_qlinear_kernel,
                    )

                    qcfg.runtime_format = FORMAT.GPTQ_V2

        kernel_limits = _UNSHARDED_KERNELS.get(backend)
        if kernel_limits is not None and (
                backend != BACKEND.MARLIN
                or preload_qlinear_kernel == ExllamaV2Linear
                or format_code == FORMAT.MARLIN):
            kernel_name, half_only = kernel_limits
            if is_sharded:
                raise ValueError(
                    f"Format: The loading of sharded checkpoints with {kernel_name} is currently not supported."
                )
            # Marlin (both sub-kernels, Ampere+) and Swordfish compute in fp16 and bf16 only.
            if half_only and dtype not in (torch.float16, torch.bfloat16):
                raise ValueError(f"{kernel_name} kernel requires dtype=torch.float16 or dtype=torch.bfloat16.")

        if backend in [BACKEND.GPTQ_BITBLAS, BACKEND.AWQ_BITBLAS]:
            from ..utils.bitblas import prepare_model_for_bitblas_load

            # Prepare model for bitblas load.
            # If is bitblas serialized load then load directly. Otherwise, convert to bitblas.
            model = prepare_model_for_bitblas_load(
                model=model,
                qcfg=qcfg,
                quant_linear_class=preload_qlinear_kernel,
                dtype=dtype,
                model_save_name=model_save_name,
                placement=load_placement,
                desc_act=qcfg.desc_act,
                sym=qcfg.sym,
                load_checkpoint_in_model=load_checkpoint_in_model,
            )

        # If we use marlin or bitblas to load the quantized model, the model is already a converted model,
        # and we no longer need to call load_checkpoint_in_model()
        if load_checkpoint_in_model and backend not in [
            BACKEND.MACHETE,
            BACKEND.GPTQ_BITBLAS,
            BACKEND.AWQ_BITBLAS,
        ]:
            keep_in_fp32_modules = []
            fp32_bf16_buffer_names = []
            packed_fp8_buffer_dtypes = {}
            for name, module in model.named_modules():
                prefix = f"{name}." if name else ""
                if isinstance(module, TorchFP8Linear):
                    packed_fp8_buffer_dtypes[f"{prefix}weight"] = module.fp8_dtype
                if getattr(module, "weight_scale_inv", None) is not None:
                    scale_name = f"{prefix}weight_scale_inv"
                    keep_in_fp32_modules.append(scale_name)
                    fp32_bf16_buffer_names.append(scale_name)
                if getattr(module, "bias", None) is not None and (
                    getattr(module, "weight_scale_inv", None) is not None
                    or hasattr(module, "gguf_tensor_qtype")
                    or isinstance(module, (VPTQLinear, TetraLinear, FITQLinear, AllSparkLinear, AllSparkAwqLinear))
                ):
                    keep_in_fp32_modules.append(f"{prefix}bias")
                    is_gguf_linear = False
                    if hasattr(module, "gguf_tensor_qtype"):
                        from ..nn_modules.qlinear.gguf import GGUFTorchLinear

                        is_gguf_linear = isinstance(module, GGUFTorchLinear)
                    if is_gguf_linear or isinstance(module, (TorchFP8Linear, VPTQLinear, TetraLinear, FITQLinear,
                                                             AllSparkLinear, AllSparkAwqLinear)):
                        fp32_bf16_buffer_names.append(f"{prefix}bias")
            load_checkpoint_in_model_then_tie_weights(
                model,
                dtype=dtype,
                keep_in_fp32_modules=keep_in_fp32_modules or None,
                keep_in_fp32_strict_modules=keep_in_fp32_strict_modules,
                fp32_bf16_buffer_names=fp32_bf16_buffer_names,
                packed_fp8_buffer_dtypes=packed_fp8_buffer_dtypes,
                # `checkpoint` may be one shard file, a shard index or a directory
                # (`weight_loader.checkpoint_files` resolves all three).
                checkpoint=model_save_name,
                placement=load_placement,
                offload_dir=offload_dir,
                key_converter=_checkpoint_key_converter(cls, model, to_runtime=True),
            )

            if checkpoint_qzeros_layout(format_code) == 2:
                # Native v2 and planar gptq_p checkpoints store logical zero
                # points; the v1->v2 conversion above only runs for v1
                # checkpoints. Mark the loaded modules so decoders and repack
                # bookkeeping read the words as v2 instead of misreading every
                # zero point one high.
                for m in model.modules():
                    if isinstance(m, GPTQQuantLinear):
                        m.qzero_format(format=2)

        if native_gguf_qspec is not None:
            model = simple_dispatch_model(model, dispatch_placement, offload_dir=offload_dir)
            _load_quantized_gguf_checkpoint_into_model(
                model=model,
                gguf_checkpoint_path=gguf_checkpoint_path,
                tensor_key_mapping=gguf_tensor_key_mapping,
            )
        else:
            # TODO: Why are we using this custom function and not dispatch_model?
            model = simple_dispatch_model(model, dispatch_placement, offload_dir=offload_dir)

        if format_code == FORMAT.EXL3:
            qlinear_kernel = (ExllamaV3TorchLinear if backend in (BACKEND.EXL3_TORCH, BACKEND.MLX)
                              else ExllamaV3Linear)
        else:
            qlinear_kernel = select_quant_linear(
                bits=qcfg.runtime_bits,
                dynamic=qcfg.dynamic,
                group_size=qcfg.group_size,
                desc_act=qcfg.desc_act,
                sym=qcfg.sym,
                backend=backend,
                format=format_code,
                quant_method=export_quant_method,
                device=device,
                pack_dtype=qcfg.pack_dtype,
                is_sharded=is_sharded,
                cpu_offload=cpu_offload,
            )

        # == step4: set seqlen == #
        _set_model_seqlen(model)

        if native_ttnn_ordinal is not None:
            # `post_init` opens the mesh, so the ordinal must be on every kernel
            # before that call rather than after the model is built.
            _apply_native_ttnn_ordinal(model, native_ttnn_ordinal)

        if format_code != FORMAT.EXL3:
            # Any post-initialization that require device information, for example buffers initialization on device.
            model = gptqmodel_post_init(model, use_act_order=qcfg.desc_act, quantize_config=qcfg)

        model.eval()

        if backend == BACKEND.MLX:
            import tempfile
            try:
                from mlx_lm import load
                from mlx_lm.utils import save_config, save_model

                from ..utils.mlx import _convert_gptq_to_mlx_weights, mlx_generate
            except ModuleNotFoundError as exception:
                raise type(exception)(
                    "GPT-QModel load mlx model required dependencies are not installed.",
                    "Please install via `pip install gptqmodel[mlx] --no-build-isolation`.",
                )

            with tempfile.TemporaryDirectory() as temp_dir:
                mlx_weights, mlx_config = _convert_gptq_to_mlx_weights(checkpoint_dir, model, qcfg.to_dict(), cls.lm_head)
                if (mlx_config.pop("_gptqmodel_group16_runtime", False)
                        or mlx_config.pop("_gptqmodel_custom_mlx_runtime", False)):
                    model = mlx_weights
                else:
                    save_model(temp_dir, mlx_weights, donate_model=True)
                    save_config(mlx_config, config_path=temp_dir + "/config.json")
                    tokenizer.save_pretrained(temp_dir)

                    model, _ = load(temp_dir)

        # Record the layout the tensors had on disk so a later
        # `model.save_pretrained()` can emit checkpoint-layout qzeros instead of
        # the kernel's converted runtime words.
        if hasattr(model, "modules"):
            for module in model.modules():
                if isinstance(module, GPTQQuantLinear):
                    module._checkpoint_format_on_disk = format_code

        instance = cls(
            model,
            quantized=True,
            fusion_enabled=fuse,
            quantize_config=qcfg,
            tokenizer=tokenizer,
            qlinear_kernel=qlinear_kernel,
            load_quantized_model=True,
            trust_remote_code=trust_remote_code,
            model_local_path=model_local_path,
            effective_module_tree=effective_module_tree,
            processor_load_kwargs=processor_load_kwargs,
            config_load_kwargs=config_load_kwargs,
            checkpoint_selection=checkpoint_selection,
        )
        if backend == BACKEND.MLX:
            instance._runtime_generate = partial(mlx_generate, tokenizer=tokenizer)
            instance._mlx_runtime = True
        _align_override_generation_pad_token(instance, tokenizer, tokenizer_override)
        _setup_rotation_online_had(
            instance.model,
            resolve_model_rotation(qcfg),
            module_plan=instance.module_plan(),
            layer_prefixes=instance.extract_layers_node(),
            placement=dispatch_placement,
            dtype=dtype,
        )
        _set_paged_attention_safe_cuda_graphs(instance.model)
        if qcfg.dynamic:
            log_dynamic_override_cache_stats(instance._dynamic_cache_stats_before, dynamic=qcfg.dynamic)
        # Quantized loads keep their own scale dtypes, so the strict dtype
        # contract only applies to dense loads. A CPU-offloaded map may hold
        # meta placeholders by design, so only the default-dtype invariant is
        # asserted there.
        assert_loaded_model_state(
            model,
            api_name=f"{cls.__name__}.from_quantized",
            default_dtype_before=default_dtype_before,
            require_materialized=not cpu_offload,
        )
        return instance

    cls.from_quantized = classmethod(_serialized_model_load(from_quantized.__func__))

    return cls
