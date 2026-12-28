# SPDX-License-Identifier: Apache-2.0
"""Quantization continuation composed from processor and packed-module state."""

import hashlib
import inspect
import json
import math
import os
import random
import signal
import sys
import tempfile
import threading
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import fields, is_dataclass, replace
from enum import Enum
from pathlib import Path

import torch
from datashoal import SafeTensors as st

from ..adapter.adapter import Lora
from ..models.ports.runtime import config_format_version
from ..quantization.config import (
    METHOD,
    _rescomp_active_from_override,
    resolve_model_rotation,
)
from ..utils.auto_dtype_cast import AutoNF12HookedLinear
from ..utils.checkpoint_paths import (
    CheckpointPathError,
    assert_source_read_allowed,
    resolve_checkpoint_path,
)
from ..utils.device_telemetry import emit_device_telemetry
from ..utils.host import to_cpu
from ..utils.model import set_module
from ..utils.offload import _materialize_meta_nonpersistent_buffers
from ..utils.tensor import tensor_bytes
from ..weight_loader import CheckpointSession, safe_open  # targeted mmaps, never a whole shard
from .checkpoint_devices import checkpoint_device_topology
from .checkpoint_modules import (
    is_packed_module,
    packed_module_config,
    restore_packed_module,
)
from .checkpoint_store import CheckpointError, CheckpointStore
from .checkpoint_tensor_schema import (
    bundle_tensor_schema,
    parse_tensor_schema,
    tensor_schema_from_layout,
    validate_bundle_tensor_schema,
)
from .continuation import ContinuationCodec
from .loop_processor import CheckpointSupport, checkpoint_chain_supported


_CHECKPOINT_IDENTITY_VERSION = 3
_CALIBRATION_IDENTITY_VERSION = 2
_IDENTITY_EXCLUDED_CONFIG_FIELDS = {
    "offload_to_disk_path",
    "_offload_temp_dir",
    "telemetry",
}


def _loaded_numpy():
    """Return NumPy only if the process already imported it.

    Importing NumPy here would make GPT-QModel pull it in. A process only has a
    global NumPy RNG worth checkpointing if it already uses NumPy, so consult
    ``sys.modules`` instead of importing.
    """
    return sys.modules.get("numpy")


def _capture_numpy_rng():
    """Snapshot the already-loaded NumPy global RNG, if there is one."""
    np = _loaded_numpy()
    if np is None:
        return None
    algorithm, keys, *rest = np.random.get_state()
    return (algorithm, keys.tolist(), *rest)


def _restore_numpy_rng(saved) -> bool:
    """Restore and verify a snapshot from :func:`_capture_numpy_rng`."""
    if saved is None:
        return True
    np = _loaded_numpy()
    if np is None:
        return False
    algorithm, keys, *rest = saved
    np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32), *rest))
    actual = np.random.get_state()
    return (actual[0], actual[1].tolist(), *actual[2:]) == saved


def _checkpoint_identity_value(value, *, preserve_mapping_order=False):
    """Convert a quantization setting into a deterministic JSON value.

    QuantizeConfig.to_dict() is an export format and intentionally omits
    runtime-only and method-specific fields. Checkpoint identity needs the
    complete algorithm configuration instead, including nested dataclasses
    and adapter settings.
    """
    if value is None or type(value) in (bool, int, str):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise CheckpointError("checkpoint identity cannot contain non-finite floats")
        return value
    if isinstance(value, Enum):
        return _checkpoint_identity_value(value.value)
    if isinstance(value, (Path, torch.device, torch.dtype)):
        return str(value)
    if isinstance(value, Lora):
        return {
            "type": f"{type(value).__module__}.{type(value).__qualname__}",
            "rank": value.rank,
            "path": value.path,
        }
    if isinstance(value, torch.Tensor):
        tensor = to_cpu(value.detach()).contiguous()
        raw = tensor_bytes(tensor)
        return {
            "dtype": str(tensor.dtype),
            "shape": list(tensor.shape),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
    if isinstance(value, Mapping):
        if preserve_mapping_order:
            return [
                [str(key), _checkpoint_identity_value(item)]
                for key, item in value.items()
            ]
        return {
            str(key): _checkpoint_identity_value(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_checkpoint_identity_value(item) for item in value]
    if isinstance(value, (set, frozenset)):
        normalized = [_checkpoint_identity_value(item) for item in value]
        return sorted(normalized, key=lambda item: json.dumps(item, sort_keys=True))
    if is_dataclass(value) and not isinstance(value, type):
        return {
            "type": f"{type(value).__module__}.{type(value).__qualname__}",
            "fields": {
                field.name: _checkpoint_identity_value(
                    getattr(value, field.name),
                    preserve_mapping_order=field.name == "dynamic",
                )
                for field in fields(value)
            },
        }
    if callable(value):
        code = getattr(value, "__code__", None)
        code_digest = None
        if code is not None:
            code_digest = hashlib.sha256(
                code.co_code
                + repr(code.co_consts).encode()
                + repr(code.co_names).encode()
            ).hexdigest()
        source = None
        try:
            source = inspect.getsource(value)
        except (OSError, TypeError):
            pass
        return {
            "type": f"{type(value).__module__}.{type(value).__qualname__}",
            "module": getattr(value, "__module__", None),
            "qualname": getattr(value, "__qualname__", None),
            "code_sha256": code_digest,
            "source_sha256": hashlib.sha256(source.encode()).hexdigest()
            if source is not None
            else None,
        }
    raise CheckpointError(
        f"unsupported value in checkpoint quantization identity: {type(value).__name__}"
    )


def _checkpoint_quantization_identity(config):
    """Return the complete algorithm identity for a quantization config."""
    identity = {"version": _CHECKPOINT_IDENTITY_VERSION}
    for field in fields(config):
        if field.name in _IDENTITY_EXCLUDED_CONFIG_FIELDS:
            continue
        value = getattr(config, field.name)
        if field.name == "dynamic" and isinstance(value, Mapping):
            runtime_exclusions = getattr(
                config,
                "_runtime_dynamic_exclusions",
                (),
            )
            if runtime_exclusions:
                value = {
                    key: item
                    for key, item in value.items()
                    if key not in runtime_exclusions
                }
            if not value:
                value = None
        if field.name == "meta" and isinstance(value, Mapping):
            value = dict(value)
            value.pop("offload_to_disk_path", None)
            value.pop("telemetry", None)
        identity[field.name] = _checkpoint_identity_value(
            value,
            preserve_mapping_order=field.name == "dynamic",
        )
    return identity


def _checkpoint_runtime_dynamic_rules(config):
    """Capture runtime calibration exclusions separately from checkpoint identity."""
    dynamic = getattr(config, "dynamic", None) or {}
    exclusions = getattr(config, "_runtime_dynamic_exclusions", ()) or ()
    if isinstance(exclusions, str):
        raise CheckpointError("invalid runtime dynamic exclusions")
    rules = {}
    for pattern in exclusions:
        if (
            not isinstance(pattern, str)
            or pattern not in dynamic
            or not isinstance(dynamic[pattern], Mapping)
        ):
            raise CheckpointError("runtime dynamic exclusion is missing its rule")
        rules[pattern] = dict(dynamic[pattern])
    return rules


def _validate_checkpoint_runtime_dynamic_rules(rules):
    if rules is None:
        return {}
    if not isinstance(rules, Mapping):
        raise CheckpointError("invalid checkpoint runtime dynamic exclusions")
    validated = {}
    for pattern, rule in rules.items():
        if not isinstance(pattern, str) or not isinstance(rule, Mapping):
            raise CheckpointError("invalid checkpoint runtime dynamic exclusion")
        validated[pattern] = dict(rule)
    return validated


def _restore_checkpoint_runtime_dynamic_rules(config, rules):
    """Merge runtime calibration exclusions back into the resumable config."""
    validated = _validate_checkpoint_runtime_dynamic_rules(rules)
    if not validated:
        return
    dynamic = dict(config.dynamic or {})
    dynamic.update(validated)
    config.dynamic = dynamic
    runtime_exclusions = set(
        getattr(config, "_runtime_dynamic_exclusions", ()) or ()
    )
    runtime_exclusions.update(validated)
    config._runtime_dynamic_exclusions = runtime_exclusions


def checkpoint_calibration_batch_sizes(config, model) -> tuple[int | None, int | None] | None:
    """Resolve published batch sizes before computing calibration identity."""
    if config.resume == "never":
        return None
    root = config.resolve_path(model.quantize_config.offload_to_disk_path)
    if not (Path(root) / "CURRENT").exists():
        return None
    with CheckpointStore(replace(config, path=root)) as store:
        return store.published_calibration_batch_sizes()


def _signal_handler_is_python(ctypes, libc, handler) -> bool:
    """Whether ``handler`` is CPython's process-wide signal dispatcher."""
    try:
        dladdr = libc.dladdr
        dladdr.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        dladdr.restype = ctypes.c_int
        info = ctypes.create_string_buffer(32)
        if not dladdr(ctypes.c_void_p(handler), info):
            return handler > 1
        fname = ctypes.c_char_p.from_buffer(info).value
        if not fname:
            return handler > 1
        name = os.path.basename(fname.decode(errors="replace")).lower()
        return "python" in name and "libllvm" not in name and "libclang" not in name
    except (AttributeError, OSError):
        return handler > 1


class _SignalDispositionGuard:
    """Keep checkpoint signal handlers installed across native overwrites.

    Some native compiler/JIT libraries temporarily register their own
    SIGINT/SIGTERM handlers and then restore the action that was active when
    they started. When that starts before ``checkpoint_session`` installs its
    handlers, the restore silently puts SIG_DFL back and the next signal
    kills the process instead of requesting a checkpoint. Re-install the
    captured Python action whenever the process-wide disposition changes
    while the session is active.
    """

    _POLL_SECONDS = 0.005
    _ACTION_SIZE = 256

    def __init__(self, ctypes, sigaction, expected):
        self._ctypes = ctypes
        self._sigaction = sigaction
        self._expected = expected
        self._stop = threading.Event()
        self._thread = None

    @classmethod
    def start(cls, handlers, request_stop):
        if os.name != "posix":
            return None
        try:
            import ctypes

            libc = ctypes.CDLL(None, use_errno=True)
            sigaction = libc.sigaction
            sigaction.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
            sigaction.restype = ctypes.c_int
        except (OSError, AttributeError):
            return None
        expected = {}
        for sig in handlers:
            for _ in range(3):
                signal.signal(sig, request_stop)
                action = ctypes.create_string_buffer(cls._ACTION_SIZE)
                if sigaction(int(sig), None, action) != 0:
                    break
                handler = ctypes.c_void_p.from_buffer(action).value or 0
                if _signal_handler_is_python(ctypes, libc, handler):
                    expected[sig] = (action, handler)
                    break
            else:
                # Native code won every capture race; leave the caller's
                # handlers installed without a guard rather than guard the
                # wrong disposition.
                return None
        if not expected:
            return None
        guard = cls(ctypes, sigaction, expected)
        guard._thread = threading.Thread(
            target=guard._run,
            name="checkpoint-signal-guard",
            daemon=True,
        )
        guard._thread.start()
        return guard

    def _run(self):
        current = self._ctypes.create_string_buffer(self._ACTION_SIZE)
        while not self._stop.is_set():
            for sig, (expected, installed) in self._expected.items():
                if self._sigaction(int(sig), None, current) != 0:
                    continue
                observed = self._ctypes.c_void_p.from_buffer(current).value or 0
                if observed != installed:
                    self._sigaction(int(sig), expected, None)
            self._stop.wait(self._POLL_SECONDS)

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None


@contextmanager
def checkpoint_session(config, model, *, calibration_batch_size=None, adapter_calibration_batch_size=None):
    from .checkpoint import CheckpointExtension

    if threading.current_thread() is not threading.main_thread():
        raise ValueError(
            "checkpoint quantization must run on the main thread for signal handling"
        )
    if not model.quantize_config.offload_to_disk:
        raise ValueError("checkpoint requires quantize_config.offload_to_disk=True")
    checkpoint_root = config.resolve_path(model.quantize_config.offload_to_disk_path)
    if config.path == "auto":
        # The automatic checkpoint location follows the existing disk-offload
        # root. An explicit path remains independent and can be durable across
        # separately loaded model/config objects.
        config = replace(config, path=checkpoint_root)
    checkpoint_options = {
        name: size
        for name, size in (
            ("calibration_batch_size", calibration_batch_size),
            ("adapter_calibration_batch_size", adapter_calibration_batch_size),
        )
        if size is not None
    }
    with CheckpointExtension(config, QuantizationCheckpointAdapter(), **checkpoint_options) as extension:
        attempt = tempfile.mkdtemp(prefix="attempt-", dir=extension.store.root)
        # Checkpointed quantization deliberately uses the same disk-offload
        # mechanism as ordinary quantization, but each attempt gets a private
        # directory so a failed run cannot overwrite a prior attempt's bundles.
        # Keep that directory as run-owned state instead of writing it through
        # ``model.quantize_config``: the config is commonly shared by several
        # models, and a later model's automatic checkpoint would otherwise
        # resolve inside this model's explicit checkpoint directory (#5361).
        previous_attempt = getattr(model, "_checkpoint_offload_attempt_root", None)
        model._checkpoint_offload_attempt_root = attempt
        handlers = {
            sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)
        }

        def request_stop(signum, frame):
            extension.request_stop()

        guard = None
        try:
            for sig in handlers:
                signal.signal(sig, request_stop)
            guard = _SignalDispositionGuard.start(handlers, request_stop)
            yield extension
        finally:
            if guard is not None:
                guard.stop()
            if previous_attempt is None:
                try:
                    del model._checkpoint_offload_attempt_root
                except AttributeError:
                    pass
            else:
                model._checkpoint_offload_attempt_root = previous_attempt
            for sig, handler in handlers.items():
                signal.signal(sig, handler)


# Architectures the checkpoint adapter has been validated on. The adapter walks
# ``named_modules()`` and stores per-module state, so the gate is about proven
# support rather than a structural requirement - see the PR that added qwen2.
CHECKPOINT_MODEL_TYPES = frozenset({"llama", "qwen2", "qwen3_moe"})


def validate_checkpoint_support(model, *, embed_quant_config=None, adapter=None):
    config = model.quantize_config
    if config.method == METHOD.OSTQUANT:
        raise NotImplementedError(
            "OSTQuant does not support `checkpoint` resume; the transform "
            "stage runs on the full model before the first layer is packed."
        )
    if config.method == METHOD.TSGO:
        raise NotImplementedError(
            "TSGO does not support `checkpoint` resume because its "
            "solver state is not resumable across layer boundaries."
        )
    if config.method == METHOD.VQROUND:
        raise NotImplementedError(
            "VQRound does not support `checkpoint` resume because its "
            "vector-quantized rounding state is not resumable across layer boundaries."
        )
    if (
        config.method not in set(METHOD)
        or not config.true_sequential
        or getattr(config, "gptaq", None) is not None
        or getattr(config, "foem", None) is not None
        or _rescomp_active_from_override(getattr(config, "rescomp", None))
        or getattr(config, "jointq", None) is not None
        or any(
            isinstance(rule, Mapping) and rule.get("jointq") not in (None, False)
            for pattern, rule in (config.dynamic or {}).items()
            if not pattern.startswith("-")
        )
        or any(
            isinstance(rule, Mapping)
            and _rescomp_active_from_override(rule.get("rescomp"))
            for pattern, rule in (config.dynamic or {}).items()
            if not pattern.startswith("-")
        )
        or (adapter is not None and type(adapter) is not Lora)
        or config.lm_head
        or embed_quant_config is not None
        or resolve_model_rotation(config)
        or (config.adapter is not None and type(config.adapter) is not Lora)
    ):
        raise NotImplementedError(
            "checkpoint requires sequential quantization without GPTAQ/FOEM/JointQ/ResComp "
            "or embedding/lm_head quantization"
        )
    model_type = model.model.config.model_type
    # MDBF only restores packed affine projections and untouched source
    # tensors. It has no architecture-owned calibration continuation.
    if config.method is not METHOD.MDBF and model_type not in CHECKPOINT_MODEL_TYPES:
        supported = ", ".join(sorted(CHECKPOINT_MODEL_TYPES))
        raise NotImplementedError(
            f"checkpoint state adapters currently support {supported}; "
            f"got `{model_type}`"
        )
    if not config.offload_to_disk:
        raise ValueError("checkpoint currently requires offload_to_disk=True")


def _source_identity(model):
    source = getattr(model, "checkpoint_source", None)
    session = source.session if source is not None else CheckpointSession(model.model_local_path)
    root = Path(session.root)
    shards = sorted(set(session.weight_map.values()))
    result = {}
    for name in ["config.json", *shards]:
        try:
            path = Path(
                resolve_checkpoint_path(
                    str(root), name, kind="source file", follow_symlinks=False
                )
            )
            # Hugging Face snapshot files are symlinks into the sibling blob
            # store, so hash through the link while still rejecting links that
            # escape the source tree for any other reason.
            assert_source_read_allowed(str(root), str(path), kind="source file")
        except CheckpointPathError as exc:
            raise CheckpointError(str(exc)) from exc
        with path.open("rb") as stream:
            result[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


class QuantizationCheckpointAdapter:
    # The continuation version gates the tensor descriptor. Manifest identity
    # keeps the previous generation's number so a v6 checkpoint still loads;
    # the state's own version selects the legacy reader.
    VERSION = 7
    IDENTITY_VERSION = 6
    SUPPORTED_VERSIONS = frozenset({IDENTITY_VERSION, VERSION})

    def bind(self, context):
        self.execution = context.execution
        if self.execution is None:
            raise CheckpointError("checkpoint requires execution placement state")
        self.model = context.model
        roles = tuple(
            getattr(getattr(processor, "lifecycle", None), "checkpointing", CheckpointSupport.UNSUPPORTED)
            for processor in context.processors
        )
        if not checkpoint_chain_supported(roles):
            raise NotImplementedError(
                "checkpoint has no state adapter for this processor chain"
            )
        self.processors = context.processors
        self.processor = context.processors[0]
        self.shared_state = context.shared_state
        self.offload = Path(self.model.quantize_config.offload_to_disk_path)
        self._artifacts = {}
        config = _checkpoint_quantization_identity(self.model.quantize_config)
        self._quantization_identity = config
        identity = {
            "adapter_version": self.IDENTITY_VERSION,
            "device_topology": checkpoint_device_topology(
                self.execution.execution_device_pools()
            ),
            "source": _source_identity(self.model),
            "quantization": config,
            "calibration": {
                "version": _CALIBRATION_IDENTITY_VERSION,
                "sha256": ContinuationCodec.sha256(
                    [
                        processor.inputs_cache.unwrap()
                        for processor in self.processors
                    ],
                    self.offload,
                ),
            },
            "processors": [type(processor).__name__ for processor in self.processors],
            "packed_kernel": str(self.model.qlinear_kernel),
            "runtime": {
                "torch": torch.__version__,
                "transformers": config_format_version(),
            },
        }
        self._identity = identity
        return identity

    def compatible_identity(self, expected, actual):
        """Return ``actual`` with a legacy calibration digest, if it matches.

        Releases before #7866 stored the calibration fingerprint as a bare
        digest computed from the expanded tensor list. The encoder now hashes
        the object-reference layout, so an old manifest cannot match the new
        digest even when the calibration inputs are identical. Recompute the
        legacy layout only after the normal comparison fails; current
        checkpoints never pay for materializing spilled batches.
        """

        expected_calibration = expected.get("calibration")
        actual_calibration = actual.get("calibration")
        if not isinstance(expected_calibration, str) or not isinstance(
            actual_calibration, dict
        ):
            return None
        if actual_calibration.get("version") != _CALIBRATION_IDENTITY_VERSION:
            return None
        if expected_calibration == actual_calibration.get("sha256"):
            # A checkpoint written after #7866 but before this fingerprint
            # was versioned already uses the current digest.
            candidate = dict(actual)
            candidate["calibration"] = expected_calibration
            return candidate
        legacy = ContinuationCodec.sha256_legacy(
            [processor.inputs_cache.unwrap() for processor in self.processors],
            self.offload,
        )
        if legacy != expected_calibration:
            return None
        candidate = dict(actual)
        candidate["calibration"] = expected_calibration
        return candidate

    def capture(self, pending=None):
        """Capture a quiesced boundary.

        ``pending`` holds the processed but not yet finalized modules of the
        running layer at a subset step; their results resume that layer.
        """
        artifacts = {}
        module_configs = {}
        # Forward-only NF12 views of untouched source weights inside a running
        # layer (subset steps): the resumed run rebuilds them from the source.
        transient = []
        for name, module in self.model.model.named_modules():
            if isinstance(module, AutoNF12HookedLinear):
                transient.append(name)
                continue
            if not is_packed_module(module):
                continue
            bundle = self._artifacts.get(
                name, self.offload / name / "module.safetensors"
            )
            if bundle.exists():
                artifacts[name] = bundle
                # Reusing a committed artifact: describe that artifact's
                # header, not the meta placeholder that stands in for it.
                tensor_schema = tensor_schema_from_layout(
                    bundle_tensor_schema(bundle)
                )
            else:
                artifacts[name] = st.dumps(
                    {
                        key: to_cpu(value.detach()).contiguous()
                        for key, value in module.state_dict().items()
                    }
                )
                tensor_schema = None
            module_configs[name] = packed_module_config(
                module,
                self.model.quantize_config,
                module_name=name,
                tensor_schema=tensor_schema,
            )
        quantization_identity = getattr(self, "_quantization_identity", None)
        if (
            quantization_identity is not None
            and _checkpoint_quantization_identity(self.model.quantize_config)
            != quantization_identity
        ):
            raise CheckpointError(
                "quantization configuration changed during checkpoint capture"
            )
        numpy_rng = _capture_numpy_rng()
        processor_states = [
            processor.continuation_state_dict() for processor in self.processors
        ]
        pending_results = {}
        for name, module in (pending or {}).items():
            result = self.processor.module_result_state_dict(module)
            if result is None:
                raise CheckpointError(f"no subset-boundary result for {name}")
            pending_results[name] = result
        # Scaling methods also mutate non-quantized weights (e.g. layer norms).
        # Preserve every materialized direct parameter/buffer, including device
        # tags; untouched lazy meta tensors remain backed by the source model.
        dense = {}
        dense_aliases = {}
        tensor_owners = {}
        for name, module in self.model.model.named_modules():
            if any(
                name == owner or name.startswith(owner + ".")
                for owner in (*module_configs, *transient)
            ):
                continue
            values = {
                key: value
                for key, value in (
                    *module.named_parameters(recurse=False),
                    *module.named_buffers(recurse=False),
                )
                if value.device.type != "meta"
            }
            if values:
                dense[name] = values
                for key, value in values.items():
                    location = (name, key)
                    owner = tensor_owners.setdefault(id(value), location)
                    if owner != location:
                        dense_aliases[f"{name}.{key}"] = owner
        with self.processor.lock:
            state = {
                "version": self.VERSION,
                "shared_state": self.shared_state,
                "processors": processor_states,
                "dense": dense,
                "dense_aliases": dense_aliases,
                "modules": module_configs,
                "runtime_dynamic_exclusions": _checkpoint_runtime_dynamic_rules(
                    self.model.quantize_config
                ),
                "execution": self.execution.execution_state_dict(),
                "rng": torch.random.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all()
                if torch.cuda.is_initialized()
                else [],
                "python_rng": random.getstate(),
                "numpy_rng": numpy_rng,
            }
            if pending_results:
                state["pending"] = pending_results
            # The caller serializes immediately while the boundary is quiescent;
            # preserve source device tags until the codec writes CPU-owned copies.
        emit_device_telemetry(
            "checkpoint_execution_captured",
            execution=state["execution"],
            cuda_rng_indices=list(range(len(state["cuda_rng"]))),
        )
        return state, artifacts

    def committed(self, artifacts):
        # Completed modules are immutable for the remainder of quantization.
        # Reuse store objects, not copies of earlier offload bundles.
        self._artifacts = artifacts

    def restore(self, state, artifacts):
        module_artifacts = {
            name for name in artifacts if not name.startswith("__spill__/")
        }
        if (
            state["version"] not in self.SUPPORTED_VERSIONS
            or set(state["modules"]) != module_artifacts
        ):
            raise CheckpointError("incompatible quantization continuation schema")
        if len(state["processors"]) != len(self.processors):
            raise CheckpointError("checkpoint processor count differs")
        config = self.model.quantize_config
        runtime_dynamic_exclusions = _validate_checkpoint_runtime_dynamic_rules(
            state.get("runtime_dynamic_exclusions", {})
        )
        self.execution.load_execution_state_dict(state["execution"])
        actual_execution = self.execution.execution_state_dict()
        matched = actual_execution == state["execution"]
        emit_device_telemetry(
            "checkpoint_execution_restored",
            expected=state["execution"],
            actual=actual_execution,
            matched=matched,
        )
        if not matched:
            raise CheckpointError("checkpoint execution placement restore mismatch")
        restored = {}
        dense_targets = []
        for location, owner in state.get("dense_aliases", {}).items():
            if (
                not isinstance(location, str)
                or "." not in location
                or not isinstance(owner, (list, tuple))
                or len(owner) != 2
                or not all(isinstance(part, str) for part in owner)
            ):
                raise CheckpointError("invalid dense tensor alias")
            name, key = location.rsplit(".", 1)
            owner_name, owner_key = owner
            value = state["dense"].get(name, {}).get(key)
            owner_value = state["dense"].get(owner_name, {}).get(owner_key)
            if (
                not isinstance(value, torch.Tensor)
                or not isinstance(owner_value, torch.Tensor)
                or value.device != owner_value.device
                or value.dtype != owner_value.dtype
                or value.shape != owner_value.shape
                or not torch.equal(
                    value.contiguous().reshape(-1).view(torch.uint8),
                    owner_value.contiguous().reshape(-1).view(torch.uint8),
                )
            ):
                raise CheckpointError("checkpoint dense tensor alias differs")
        for name, values in state["dense"].items():
            original = self.model.model.get_submodule(name)
            for key, value in values.items():
                target = getattr(original, key, None)
                if (
                    not isinstance(target, torch.Tensor)
                    or target.shape != value.shape
                    or target.dtype != value.dtype
                ):
                    raise CheckpointError(
                        f"checkpoint dense tensor schema differs: {name}.{key}"
                    )
                dense_targets.append(
                    (
                        original,
                        key,
                        value,
                        isinstance(target, torch.nn.Parameter),
                        target.requires_grad,
                    )
                )
        # Validate every module and bundle before replacing anything in the model.
        for name, module_config in state["modules"].items():
            if any(
                not part or not part.replace("_", "").isalnum()
                for part in name.split(".")
            ):
                raise CheckpointError("invalid checkpoint module name")
            original = self.model.model.get_submodule(name)
            if (
                getattr(original, "in_features", None) != module_config["in_features"]
                or getattr(original, "out_features", None) != module_config["out_features"]
            ):
                raise CheckpointError(f"checkpoint module dimensions differ: {name}")
            module = restore_packed_module(
                module_config,
                name=name,
                config=config,
                kernel=self.model.qlinear_kernel,
                lm_head_name=self.model.lm_head,
            )
            tensor_schema = module_config.get("tensor_schema")
            if (
                tensor_schema is None
                and state["version"] == self.VERSION
                and module_config.get("kind") != "exl3"
            ):
                raise CheckpointError(
                    "incompatible quantization continuation schema"
                )
            if tensor_schema is not None:
                # The descriptor was checked against the kernel rules while
                # restoring the template. Now check the artifact header that
                # will feed the offload index.
                parsed = parse_tensor_schema(tensor_schema, name=name)
                bundle = bundle_tensor_schema(artifacts[name])
                validate_bundle_tensor_schema(bundle, tensor_schema, name=name)
                expected = {
                    key: (tuple(value.shape), value.dtype)
                    for key, value in module.state_dict().items()
                }
                if expected != parsed:
                    raise CheckpointError(f"checkpoint tensor schema differs: {name}")
            else:
                # Reader for previously committed generations: they recorded
                # constructor fields and per-kernel defaults, not a descriptor.
                expected = {
                    key: (tuple(value.shape), value.dtype)
                    for key, value in module.state_dict().items()
                }
                if bundle_tensor_schema(artifacts[name]) != expected:
                    raise CheckpointError(f"checkpoint tensor schema differs: {name}")
            restored[name] = module
        # Restored modules are file-backed by their checkpoint artifact: the
        # module's own ``_load_from_state_dict`` converts the checkpoint layout
        # (e.g. GPTQ v1 qzeros) into its live layout, large tensors stay
        # zero-copy views of the artifact (weight_loader targeted mmaps), and no
        # meta placeholder or offload hook is left behind (#4562, #4380).
        for name, module in restored.items():
            with safe_open(artifacts[name], framework="pt", device="cpu") as tensors:
                module.load_state_dict(
                    {key: tensors.get_tensor(key) for key in tensors.keys()},  # noqa: SIM118 -- not iterable
                    assign=True,
                )
            # state_dict() omits non-persistent buffers, so a template built on
            # meta still holds them there (#4777).
            _materialize_meta_nonpersistent_buffers(module)
            set_module(self.model.model, name, module)
        for module, key, value, parameter, requires_grad in dense_targets:
            setattr(
                module,
                key,
                torch.nn.Parameter(value, requires_grad=requires_grad)
                if parameter
                else value,
            )
        for location, (owner_name, owner_key) in state.get("dense_aliases", {}).items():
            name, key = location.rsplit(".", 1)
            owner = self.model.model.get_submodule(owner_name)
            setattr(
                self.model.model.get_submodule(name), key, getattr(owner, owner_key)
            )
        _restore_checkpoint_runtime_dynamic_rules(
            config, runtime_dynamic_exclusions
        )
        for processor, processor_state in zip(self.processors, state["processors"]):
            processor.load_continuation_state_dict(processor_state)
        self.restored_results = dict(state.get("pending", {}))
        self.shared_state.clear()
        self.shared_state.update(state["shared_state"])
        torch.random.set_rng_state(state["rng"])
        if state["cuda_rng"]:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        random.setstate(state["python_rng"])
        numpy_rng_matched = _restore_numpy_rng(state["numpy_rng"])
        actual_cuda = torch.cuda.get_rng_state_all() if state["cuda_rng"] else []
        rng_matched = (
            torch.equal(torch.random.get_rng_state(), state["rng"])
            and len(actual_cuda) == len(state["cuda_rng"])
            and all(
                torch.equal(actual, expected)
                for actual, expected in zip(actual_cuda, state["cuda_rng"])
            )
            and random.getstate() == state["python_rng"]
            and numpy_rng_matched
        )
        emit_device_telemetry(
            "checkpoint_rng_restored",
            matched=rng_matched,
            cuda_rng_indices=list(range(len(actual_cuda))),
        )
        if not rng_matched:
            raise CheckpointError("checkpoint RNG state restore mismatch")
        self._artifacts = artifacts
        emit_device_telemetry(
            "checkpoint_adapter_restored",
            packed_module_count=len(restored),
            packed_tensor_devices=sorted(
                {
                    str(tensor.device)
                    for module in restored.values()
                    for tensor in module.state_dict().values()
                }
            ),
            packed_storage="disk"
            if all(module_config.get("kind") != "exl3" for module_config in state["modules"].values())
            else "mixed",
            cuda_rng_indices=list(range(len(state["cuda_rng"]))),
        )


# Compatibility for callers of the original GPTQ-only adapter.
GPTQCheckpointAdapter = QuantizationCheckpointAdapter
