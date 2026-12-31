# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

"""Kernel discovery, registration and backend selection.

Kernel modules under ``gptqmodel.nn_modules.qlinear`` are imported lazily. The
classes in that package are the shipped, implicitly selectable kernels.
``iter_quant_linear_kernels()`` remains a live view of every selectable
``BaseQuantLinear`` subclass in the interpreter, for introspection only.

Explicit backend lookup, the AUTO maps and the portable fallback share one
inventory: the shipped package kernels plus classes passed to
``register_kernel()``. Defining a subclass outside the package (a test double,
a downstream plugin, a notebook experiment) therefore cannot displace a
built-in owner merely by being imported. A downstream kernel that relied on
implicit discovery must opt in explicitly::

    from gptqmodel.utils.importer import register_kernel

    @register_kernel
    class MyLinear(SomeKernelBase):
        TRAITS = frozenset({...})
        SUPPORTS = frozenset({...})
        CONSTRAINTS = KernelConstraints(...)

Registration rejects a backend/method/format triple already owned by a
different kernel and leaves the prior inventory usable. Membership and the
derived AUTO maps are published under the registry lock, so a registration is
never observed half-applied. See ``docs/backend-selection.md``.
"""

import importlib
import os
import pkgutil
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Mapping
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple, Type, Union

import torch
from packaging.version import InvalidVersion, Version

from gptqmodel.adapter.adapter import Adapter
from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT

from ..models._const import DEVICE, normalize_device
from ..nn_modules.qlinear import (
    BaseQuantLinear,
    GPTQQuantLinear,
    PackableQuantLinear,
    PackedGroupedQuantLinear,
    new_validation_error,
)
from ..quantization import FORMAT, METHOD
from ..quantization.config import (
    _normalize_format,
    _normalize_quant_bits,
    _normalize_quant_method,
    quant_bits_width,
)
from ..utils.env import env_flag
from ..utils.logger import setup_logger
from . import BACKEND
from .backend import NATIVE_TTNN_BACKENDS, normalize_backend
from .rocm import IS_ROCM
from .torch import (
    HAS_CUDA,
    HAS_MPS,
    HAS_NPU,
    HAS_XPU,
    is_xla_available,
    model_global_state_lock,
    xla_device_count,
)


# Transformers' own ``device_map`` vocabulary. GPT-QModel APIs never accept a
# ``device_map``; these only interpret the map Transformers / Optimum hand the
# HF bridge (``hf_select_quant_linear*``) when a user loads through plain
# Transformers.
_HF_DEVICE_MAP_KEYWORDS = {"auto", "balanced", "sequential"}
_HF_DEVICE_MAP_PREFIXES = ("balanced_low_",)
_HF_OFFLOAD_TARGETS = {"disk", "meta"}


message_logged = False
log = setup_logger()


# PR #2983 changed the GPTQ ``qzeros`` width from ``out_features // 32 * bits``
# (floor) to ``ceil(out_features * bits / 32)``. v7.3.4 is the first release
# that contains it, so an older ``meta.quantizer`` marker identifies a
# checkpoint whose symmetric ``qzeros`` tail may be missing.
FIRST_VERSION_WITH_CEIL_QZEROS = "7.3.4"
_HF_LEGACY_QZEROS_CLASSES: Dict[tuple, Type[BaseQuantLinear]] = {}
_HF_LEGACY_QZEROS_CLASSES_LOCK = threading.RLock()


# A selector device is deliberately kept separate from ``DEVICE``.  DEVICE is
# the kernel declaration's *support family* (CUDA, CPU, ...), whereas a
# torch.device carries the concrete ordinal needed for capability checks and
# per-device module placement.
SelectorDevice = Union[DEVICE, torch.device]
SelectorDevices = Union[SelectorDevice, Sequence[SelectorDevice]]
_VALIDATION_CACHE_MAXSIZE = 1024
_VALIDATION_CACHE = OrderedDict()
_VALIDATION_CACHE_LOCK = threading.RLock()
# Incremented by every ``clear_validation_cache()``. A validation that started
# before a reset must not publish its (possibly pre-reset) answer afterwards.
_VALIDATION_CACHE_GENERATION = 0


def _device_family(device: SelectorDevice) -> DEVICE:
    if isinstance(device, DEVICE):
        if IS_ROCM and device == DEVICE.CUDA:
            # HIP exposes AMD devices through the ``cuda`` namespace, so the
            # CUDA family cannot exist on a ROCm host.
            return DEVICE.ROCM
        return device
    device = torch.device(device)
    if IS_ROCM and device.type == "cuda":
        return DEVICE.ROCM
    try:
        return DEVICE(device.type)
    except ValueError as exc:
        raise ValueError(f"Unsupported selector device family `{device.type}`") from exc


def _current_accelerator_type() -> Optional[str]:
    """Return the runtime device type used by integer device-map ordinals."""
    accelerator_api = getattr(torch, "accelerator", None)
    current_accelerator = getattr(accelerator_api, "current_accelerator", None)
    if current_accelerator is None:
        return None
    try:
        accelerator = current_accelerator()
    except Exception:
        return None
    if accelerator is None:
        return None
    accelerator_type = getattr(accelerator, "type", None)
    if accelerator_type is None:
        try:
            accelerator_type = torch.device(accelerator).type
        except (RuntimeError, ValueError):
            return None
    # ROCm uses CUDA's torch device namespace. _device_family maps it back to
    # DEVICE.ROCM when the HIP runtime is active.
    return str(accelerator_type).lower()


def _current_accelerator() -> Optional[torch.device]:
    """Return the build accelerator only when the runtime exposes a device.

    ``torch.accelerator.current_accelerator()`` reports the accelerator the
    wheel was built for, even on a host with no usable device: the default
    Linux CUDA wheel on a GPU-less machine still reports ``cuda``. A keyword
    device map must resolve to CPU there instead of selecting a CUDA-only
    kernel and building a layer-wise map over zero devices (#6165).
    """

    accelerator = torch.accelerator.current_accelerator()
    if accelerator is None:
        return None
    try:
        if torch.accelerator.device_count() < 1:
            return None
    except Exception:
        # An accelerator whose device count cannot be queried has no device
        # this process can place weights on.
        return None
    return accelerator


def _as_selector_device(value) -> SelectorDevice:
    """Convert one public device value without discarding an ordinal."""
    if isinstance(value, DEVICE):
        if value == DEVICE.ALL:
            return value
        return value
    if isinstance(value, torch.device):
        return value
    if isinstance(value, int):
        # Integer device-map values are ordinals in the active
        # accelerator namespace (CUDA/ROCm, XPU, or NPU), not always CUDA.
        accelerator_type = _current_accelerator_type()
        if accelerator_type is None:
            raise ValueError("Integer device-map values require an active accelerator")
        return torch.device(f"{accelerator_type}:{value}")
    if isinstance(value, str):
        text = value.strip().lower()
        if text == DEVICE.ROCM.value:
            # ROCm is represented by CUDA torch.device values at runtime, but
            # keep the support family so non-ROCm mocks and kernel selection do
            # not silently turn it into NVIDIA CUDA.
            return DEVICE.ROCM
        try:
            return torch.device(text)
        except (RuntimeError, ValueError) as exc:
            # Preserve the old DEVICE error wording for symbolic families.
            try:
                return DEVICE(text)
            except ValueError:
                raise ValueError(f"Invalid device `{value}`") from exc
    raise ValueError(f"device must be a string, int, torch.device, or DEVICE, got {type(value)}")


def _selector_devices(device: Optional[SelectorDevices]) -> Optional[tuple[SelectorDevice, ...]]:
    if device is None:
        return None
    if isinstance(device, (str, int, torch.device, DEVICE)):
        values = (_as_selector_device(device),)
    else:
        if isinstance(device, (bytes, bytearray)):
            raise ValueError("device sequence must contain device values")
        values = tuple(_as_selector_device(item) for item in device)
    if not values:
        raise ValueError("device sequence must not be empty")

    # Keep first-seen ordering.  This makes multi-GPU selection deterministic
    # while still avoiding repeated capability probes for duplicate map values.
    result = []
    for value in values:
        if value not in result:
            result.append(value)
    return tuple(result)


def _device_capability(device: SelectorDevice):
    """Return one device's capability, if its runtime exposes one."""
    if isinstance(device, DEVICE):
        # An explicit AMD-family inspection must not probe an unrelated
        # NVIDIA device, even when performed by a CUDA-build process.
        if device != DEVICE.CUDA:
            return None
        target = device.to_torch_device()
    else:
        target = torch.device(device)
    if target.type == "cuda":
        # HIP's capability tuple is not an NVIDIA SM version. Do not include
        # it in selector validation/cache keys for AMD devices.
        if IS_ROCM:
            return None
        try:
            return tuple(torch.cuda.get_device_capability(target))
        except Exception:
            return None
    getter = getattr(getattr(torch, target.type, None), "get_device_capability", None)
    if getter is not None:
        try:
            return tuple(getter(target))
        except Exception:
            return None
    return None


def _selector_device_descriptor(device: SelectorDevice):
    if isinstance(device, DEVICE):
        target = device.to_torch_device() if device != DEVICE.ALL else None
        return (
            "family",
            device.value,
            None if target is None else target.type,
            None if target is None else target.index,
            _device_capability(device),
        )
    target = torch.device(device)
    try:
        family = _device_family(target).value
    except ValueError:
        # Validation contracts may carry non-placement devices such as meta.
        # Keep those cacheable without treating them as selector families.
        family = target.type
    return (
        "torch",
        family,
        target.type,
        target.index,
        _device_capability(target),
    )


def _freeze_validation_value(value):
    if isinstance(value, (str, int, float, bool, type(None), torch.dtype)):
        return value
    if isinstance(value, (torch.device, DEVICE)):
        return _selector_device_descriptor(value)
    if isinstance(value, dict):
        return tuple(sorted((_freeze_validation_value(k), _freeze_validation_value(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple, set, frozenset)):
        items = (_freeze_validation_value(item) for item in value)
        return tuple(sorted(items, key=repr)) if isinstance(value, (set, frozenset)) else tuple(items)
    if isinstance(value, Adapter):
        # Adapters can carry mutable runtime state.  Never retain one in the
        # cache value or use its mutable representation as a cache key.
        return (type(value), id(value))
    try:
        hash(value)
    except TypeError:
        return (type(value), id(value))
    return value


def _validation_method_identity(cls, name: str):
    for parent in cls.__mro__:
        descriptor = parent.__dict__.get(name)
        if descriptor is not None:
            return id(descriptor)
    return None


def validate_quant_linear(cls: Type[BaseQuantLinear], **kwargs):
    """Validate one kernel contract with a bounded, device-aware cache.

    The cache stores only immutable status/error metadata.  In particular, an
    exception object (which carries traceback and mutable state) is recreated
    for every caller.
    """
    requested_device = kwargs.get("device")
    if isinstance(requested_device, (str, int)):
        kwargs = dict(kwargs)
        kwargs["device"] = _as_selector_device(requested_device)
        requested_device = kwargs["device"]
    if requested_device is not None and not isinstance(requested_device, (str, int, torch.device, DEVICE)):
        targets = _selector_devices(requested_device)
        assert targets is not None
        last_result = (True, None)
        for target in targets:
            target_kwargs = dict(kwargs)
            target_kwargs["device"] = target
            last_result = validate_quant_linear(cls, **target_kwargs)
            if not last_result[0]:
                return last_result
        return last_result

    key = (
        cls,
        _validation_method_identity(cls, "validate"),
        _validation_method_identity(cls, "cached_validate_once"),
        tuple(sorted((name, _freeze_validation_value(value)) for name, value in kwargs.items())),
    )
    with _VALIDATION_CACHE_LOCK:
        cached = _VALIDATION_CACHE.get(key)
        if cached is not None:
            _VALIDATION_CACHE.move_to_end(key)
            ok, error_type, error_message = cached
            return ok, new_validation_error(error_type, error_message)
        generation = _VALIDATION_CACHE_GENERATION

    try:
        result = cls.validate(**kwargs)
        ok, error = result
    except Exception as exc:
        ok, error = False, exc

    error_type = type(error) if isinstance(error, BaseException) else (ValueError if error is not None else None)
    error_message = str(error) if error is not None else None
    cached = (bool(ok), error_type, error_message)
    with _VALIDATION_CACHE_LOCK:
        if generation != _VALIDATION_CACHE_GENERATION:
            # A backend reset ran while ``validate()`` was in flight. Its answer
            # may predate the reset, so publishing it would undo the reset. The
            # kernel-level ``cached_validate_once()`` cache may also have been
            # repopulated by this call; drop it so the next lookup re-probes.
            class_cache_clear = getattr(cls.cached_validate_once, "cache_clear", None)
            if class_cache_clear is not None:
                class_cache_clear()
            return bool(ok), new_validation_error(error_type, error_message)
        _VALIDATION_CACHE[key] = cached
        _VALIDATION_CACHE.move_to_end(key)
        while len(_VALIDATION_CACHE) > _VALIDATION_CACHE_MAXSIZE:
            _VALIDATION_CACHE.popitem(last=False)
    return bool(ok), new_validation_error(error_type, error_message)


def clear_validation_cache() -> None:
    global _VALIDATION_CACHE_GENERATION

    with _VALIDATION_CACHE_LOCK:
        _VALIDATION_CACHE.clear()
        _VALIDATION_CACHE_GENERATION += 1


def selector_device_family(device: Optional[SelectorDevices]) -> Optional[DEVICE]:
    """Return the support family for placement-only loader decisions."""
    targets = _selector_devices(device)
    if not targets:
        return None
    _validate_selector_device_families(targets)
    return _device_family(targets[0])


def _compute_capability_group(
    devices: tuple[SelectorDevice, ...],
) -> tuple[SelectorDevice, ...]:
    """Devices that share the first entry's compute capability.

    Kernel selection needs one capability, so a default placement that expands
    to every visible GPU refuses the whole load on a host that mixes
    generations (a 4090 next to a 5090) even when the model fits on one card
    (#4705). Entries whose capability cannot be queried are kept.
    """

    if len(devices) < 2:
        return devices
    first = devices[0]
    if _device_family(first) not in (DEVICE.CUDA, DEVICE.ROCM):
        return devices
    capability = _device_capability(first)
    if capability is None:
        return devices
    kept = tuple(
        device
        for device in devices
        if _device_family(device) not in (DEVICE.CUDA, DEVICE.ROCM)
        or _device_capability(device) in (None, capability)
    )
    return kept or devices


def expand_selector_device_family(
    device: SelectorDevices, *, single_capability_group: bool = False
) -> SelectorDevice | tuple[SelectorDevice, ...]:
    """Expand one abstract accelerator family to all visible physical devices.

    ``single_capability_group`` keeps the expansion inside the first device's
    compute-capability group. The default placement uses it: without a
    placement argument a mixed-generation host must still load, and the caller
    can always ask for the full span with ``device=`` / ``placement=``
    (including ``Placement.budget(...)``) (#4705).
    """
    targets = _selector_devices(device)
    assert targets is not None
    if len(targets) != 1:
        return targets[0] if len(targets) == 1 else targets

    target = targets[0]
    if isinstance(target, DEVICE):
        family = target
    elif isinstance(target, torch.device) and target.index is None and target.type in {"cuda", "xpu", "npu", "xla"}:
        family = _device_family(target)
    else:
        return target

    if family not in (DEVICE.CUDA, DEVICE.ROCM, DEVICE.XPU, DEVICE.NPU, DEVICE.XLA):
        return family

    if family == DEVICE.XLA:
        count = xla_device_count()
        devices = tuple(torch.device(f"xla:{index}") for index in range(count))
        _validate_selector_device_families(devices)
        return devices[0] if len(devices) == 1 else devices

    runtime_type = "cuda" if family == DEVICE.ROCM else family.type
    runtime = getattr(torch, runtime_type, None)
    count_getter = getattr(runtime, "device_count", None)
    if count_getter is None:
        return family
    try:
        count = count_getter()
    except Exception:
        return family
    if count < 1:
        return family

    devices = tuple(torch.device(f"{runtime_type}:{index}") for index in range(count))
    if single_capability_group:
        devices = _compute_capability_group(devices)
    _validate_selector_device_families(devices)
    return devices[0] if len(devices) == 1 else devices


def _supports_pack_api(cls: Type[BaseQuantLinear]) -> bool:
    # Some kernels expose a ``pack`` method only because they share the
    # runtime interface, but deliberately reject raw-weight packing and are
    # valid only as repack/load targets (for example TorchInt8).  Do not
    # advertise those classes when ``select_quant_linear(..., pack=True)`` is
    # used by the public HF packing API.
    if KERNEL_FEATURE.RAW_PACKING not in getattr(cls, "SUPPORTS", ()):
        return False
    return (
        issubclass(cls, PackableQuantLinear)
        or (hasattr(cls, "pack") and callable(getattr(cls, "pack")))
        or (hasattr(cls, "pack_block") and callable(getattr(cls, "pack_block")))
    )


def _iter_dynamic_contracts(
    dynamic,
    bits: int,
    group_size: int,
    desc_act: bool,
    sym: bool,
    pack_dtype: torch.dtype,
    format_value: FORMAT,
):
    """Yield distinct resolved quantization configs from base + optional dynamic overrides.

    When `dynamic` is provided, auto-selection tests each kernel against the union of
    resolved (bits, group_size, desc_act, sym, pack_dtype) contracts. This lets a
    mixed-bitwidth model use a kernel that only supports 4-bit weights for its 4-bit
    layers even when the base `bits` is 3.
    """

    base_contract = {
        "bits": bits,
        "group_size": group_size,
        "desc_act": desc_act,
        "sym": sym,
        "pack_dtype": pack_dtype,
    }
    if not dynamic:
        yield base_contract
        return

    seen = {(bits, group_size, desc_act, sym, pack_dtype)}
    yield base_contract

    for pattern, overrides in dynamic.items():
        if not isinstance(overrides, dict):
            continue
        if isinstance(pattern, str) and pattern.startswith("-"):
            continue
        if overrides is None:
            continue

        contract_bits = overrides.get("bits", bits)
        if contract_bits is not None:
            contract_bits = _normalize_quant_bits(contract_bits, format_value=format_value)
            if format_value != FORMAT.FTQ:
                contract_bits = quant_bits_width(contract_bits)
        else:
            contract_bits = bits

        contract = {
            "bits": contract_bits,
            "group_size": overrides.get("group_size", group_size),
            "desc_act": overrides.get("desc_act", desc_act),
            "sym": overrides.get("sym", sym),
            "pack_dtype": overrides.get("pack_dtype", pack_dtype),
        }
        key = (
            contract["bits"],
            contract["group_size"],
            contract["desc_act"],
            contract["sym"],
            contract["pack_dtype"],
        )
        if key in seen:
            continue
        seen.add(key)
        yield contract


def _iter_live_kernel_classes() -> List[Type[BaseQuantLinear]]:
    """Walk the live subclass graph and return selectable kernel classes."""

    kernels = []
    seen = set()

    def _walk(cls):
        for subcls in cls.__subclasses__():
            if subcls in seen:
                continue
            seen.add(subcls)
            _walk(subcls)
            if (
                "CONSTRAINTS" in subcls.__dict__
                and (KERNEL_FEATURE.BACKEND_SELECTION in getattr(subcls, "SUPPORTS", ()))
            ):
                kernels.append(subcls)

    _walk(BaseQuantLinear)
    return kernels


def iter_quant_linear_kernels() -> List[Type[BaseQuantLinear]]:
    """Return every selectable kernel subclass in the live interpreter.

    Importing the kernel packages at ``gptqmodel`` import time would pull in
    optional backends (bitsandbytes, BitBLAS, llama-cpp, ...) plus the modules
    that depend on them. Discovery therefore imports them on first use only.

    This is the introspection view: it includes out-of-package subclasses that
    are not part of the selectable inventory. Use ``_registry_kernel_classes()``
    (or a backend/AUTO lookup) for the classes that can actually be selected.
    """

    # This is an explicit discovery request, so retry a backing-off failure now
    # instead of waiting for its timer.
    _import_all_qlinear_kernels(force_retry=True)
    return _iter_live_kernel_classes()


def infer_quant_methods(cls: Type[BaseQuantLinear]) -> List[METHOD]:
    return [
        METHOD(method) if isinstance(method, METHOD) else METHOD(str(method).lower())
        for method in cls.CONSTRAINTS.methods
    ]


def get_kernel_backends(cls: Type[BaseQuantLinear], quant_method: Optional[METHOD] = None) -> List[BACKEND]:
    """Return declared backends, resolving legacy aliases for the requested method."""
    backends = []
    for backend in cls.CONSTRAINTS.backends:
        if not isinstance(backend, BACKEND):
            backend = BACKEND(str(backend).lower())
        backends.append(normalize_backend(backend, quant_method=quant_method))
    return backends


def _declares_format(cls: Type[BaseQuantLinear], fmt: FORMAT) -> bool:
    """Whether ``cls`` declares support for ``fmt`` (enum or string key)."""

    formats = cls.CONSTRAINTS.formats or {}
    if fmt in formats:
        return True
    wanted = fmt.value
    return any(
        (key.value if isinstance(key, FORMAT) else str(key).lower()) == wanted
        for key in formats
    )


def _declares_method(cls: Type[BaseQuantLinear], method: METHOD) -> bool:
    """Whether ``cls`` declares support for ``method`` (enum or string entry)."""

    methods = cls.CONSTRAINTS.methods or ()
    if method in methods:
        return True
    wanted = method.value
    return any(
        (entry.value if isinstance(entry, METHOD) else str(entry).lower()) == wanted
        for entry in methods
    )


def get_kernel_for_backend(backend: BACKEND, quant_method: METHOD, fmt: FORMAT) -> Type[BaseQuantLinear]:
    """Return the kernel declared for one backend/method/format triple.

    A backend may own more than one sub-kernel.  For example, ``BACKEND.MARLIN``
    is declared by both the GPTQ and AWQ Marlin implementations; the
    quantization method and checkpoint format pick the concrete one.

    Only the selectable inventory is consulted: shipped kernels plus explicit
    ``register_kernel()`` entries. An out-of-package subclass that merely
    inherits a shipped kernel's declarations stays introspectable but cannot
    take over this lookup.
    """
    backend = normalize_backend(backend, quant_method=quant_method)
    matches = []
    for cls in _registry_kernel_classes():
        if backend not in get_kernel_backends(cls, quant_method):
            continue
        if not _declares_method(cls, quant_method):
            continue
        if not _declares_format(cls, fmt):
            continue
        matches.append(cls)

    if not matches:
        raise ValueError(f"Unsupported backend: `{backend}` for `{quant_method}` with format `{fmt}`")
    if len(matches) > 1:
        raise ValueError(
            f"Multiple kernels matched backend `{backend}` for `{quant_method}` with format `{fmt}`: "
            f"{', '.join(cls.__name__ for cls in matches)}"
        )
    return matches[0]


_QLINEAR_MODULE_NAMES = None
_QLINEAR_IMPORTED = set()
# Import bookkeeping is mutated by every discovery entry point
# (``iter_quant_linear_kernels()``, ``get_kernel_for_backend()`` and the map
# builder) and read by the map builder, so all of it is guarded by this lock.
# It is re-entrant because a kernel module may trigger discovery from its own
# import (``importlib`` returns the partially initialized module, so the nested
# pass terminates).
_QLINEAR_IMPORTS_LOCK = threading.RLock()
# Out-of-package kernels that opted into selection through ``register_kernel()``.
# Shipped package kernels are discovered lazily from the live class graph; this
# ordered mapping is the only implicit-discovery replacement. It is mutated
# under ``_QLINEAR_IMPORTS_LOCK`` and published with the derived AUTO maps under
# ``_REGISTRY_BUILD_LOCK``.
_REGISTERED_KERNELS: "OrderedDict[Type[BaseQuantLinear], None]" = OrderedDict()
# Kernel module name -> failure kind for modules that did not import.
#   "optional": an optional dependency is genuinely not installed (``mlx``,
#               ``tvm``, ...). No retry inside this process can help, so this
#               must neither mark the registry incomplete nor be retried.
#   "retryable": a transient failure (shared library not on the loader path yet,
#               an extension installed later, ``sys.modules`` poisoned by a
#               test). Retried with exponential backoff, so recovery is never
#               permanently blocked but a persistently broken optional stack is
#               not re-imported on every kernel selection either.
_QLINEAR_FAILED: Dict[str, str] = {}
# Retry scheduling for ``"retryable"`` failures. ``_QLINEAR_RETRY_AT`` is a
# ``time.monotonic()`` deadline; ``_QLINEAR_RETRY_ATTEMPTS`` drives the delay.
_QLINEAR_RETRY_AT: Dict[str, float] = {}
_QLINEAR_RETRY_ATTEMPTS: Dict[str, int] = {}
_QLINEAR_RETRY_BASE_SECONDS = 0.5
_QLINEAR_RETRY_MAX_SECONDS = 30.0


def _classify_import_failure(exc: BaseException) -> str:
    """Classify a kernel import failure as ``optional`` or ``retryable``.

    A ``ModuleNotFoundError`` for an external package means an optional backend
    is simply not installed; retrying cannot change that before a restart.
    Everything else (``OSError`` loading a shared library, an ``ImportError``
    raised from inside a kernel module) may recover when the environment
    changes, so it stays retryable. An explicitly blocked module
    (``sys.modules[name] = None``) raises ``ModuleNotFoundError`` naming that
    package, but it is a temporary test/environment state, not evidence that the
    dependency is absent, so it must stay retryable too.
    """

    if isinstance(exc, ModuleNotFoundError):
        missing = getattr(exc, "name", None) or ""
        if missing and missing in sys.modules and sys.modules[missing] is None:
            return "retryable"
        if missing and not missing.startswith("gptqmodel"):
            return "optional"
    return "retryable"


def _qlinear_module_names() -> List[str]:
    """Return the importable module names of the shipped ``qlinear`` package."""

    global _QLINEAR_MODULE_NAMES
    if _QLINEAR_MODULE_NAMES is None:
        from ..nn_modules import qlinear as qlinear_pkg

        _QLINEAR_MODULE_NAMES = [
            module_info.name
            for module_info in pkgutil.iter_modules(qlinear_pkg.__path__)
            if not module_info.name.startswith("_")
        ]
    return _QLINEAR_MODULE_NAMES


def _import_all_qlinear_kernels(*, force_retry: bool = False) -> None:
    """Import every kernel module, retrying only recoverable failures.

    A module that cannot be imported right now (shared library not on the
    loader path yet, extension installed later, ``sys.modules`` poisoned by a
    test) is *not* remembered as imported, so a later call retries it. Caching
    the failure would hide that kernel for the rest of the process, and
    ``build_kernel_support_maps.cache_clear()`` could not repair it.

    A module whose optional dependency is simply absent (``mlx`` on a CUDA
    host, ``tvm`` for the BitBLAS target detector) is remembered as
    ``optional`` and skipped: retrying it on every map lookup would add the
    cost of a failing import to every kernel selection and packing call.

    Retryable failures back off exponentially (without a permanent attempt
    limit), so a persistently broken optional stack cannot serialize every map
    lookup while a library that appears later is still picked up. An explicit
    discovery request (``force_retry``) bypasses the backoff: a caller asking
    for a specific backend should not wait for the timer.
    """

    from ..nn_modules import qlinear as qlinear_pkg

    with _QLINEAR_IMPORTS_LOCK:
        now = time.monotonic()
        for name in _qlinear_module_names():
            if name in _QLINEAR_IMPORTED:
                continue
            kind = _QLINEAR_FAILED.get(name)
            if kind == "optional":
                # Missing optional dependency: no retry can help until restart.
                continue
            if (
                kind == "retryable"
                and not force_retry
                and _QLINEAR_RETRY_AT.get(name, 0.0) > now
            ):
                continue
            try:
                importlib.import_module(f"{qlinear_pkg.__name__}.{name}")
            except (ImportError, OSError) as exc:
                log.debug(f"Skipping qlinear module import `{name}`: {exc}")
                kind = _classify_import_failure(exc)
                _QLINEAR_FAILED[name] = kind
                if kind == "retryable":
                    attempts = _QLINEAR_RETRY_ATTEMPTS.get(name, 0) + 1
                    _QLINEAR_RETRY_ATTEMPTS[name] = attempts
                    delay = min(
                        _QLINEAR_RETRY_BASE_SECONDS * (2 ** (attempts - 1)),
                        _QLINEAR_RETRY_MAX_SECONDS,
                    )
                    _QLINEAR_RETRY_AT[name] = time.monotonic() + delay
                else:
                    _QLINEAR_RETRY_AT.pop(name, None)
                    _QLINEAR_RETRY_ATTEMPTS.pop(name, None)
                continue
            _QLINEAR_IMPORTED.add(name)
            _QLINEAR_FAILED.pop(name, None)
            _QLINEAR_RETRY_AT.pop(name, None)
            _QLINEAR_RETRY_ATTEMPTS.pop(name, None)


def _retryable_imports_pending() -> bool:
    """Whether any retryable import failure is remembered."""

    with _QLINEAR_IMPORTS_LOCK:
        return any(kind == "retryable" for kind in _QLINEAR_FAILED.values())


def _retryable_retry_due_locked() -> bool:
    """Whether a retryable failure is due for another attempt (lock held)."""

    now = time.monotonic()
    return any(
        kind == "retryable" and _QLINEAR_RETRY_AT.get(name, 0.0) <= now
        for name, kind in _QLINEAR_FAILED.items()
    )


def _registry_snapshot():
    """Return ``(imported_modules, retry_due)`` as one atomic observation."""

    with _QLINEAR_IMPORTS_LOCK:
        return frozenset(_QLINEAR_IMPORTED), _retryable_retry_due_locked()


def _imported_kernel_module_count() -> int:
    """Number of kernel modules imported so far (test/introspection helper)."""

    with _QLINEAR_IMPORTS_LOCK:
        return len(_QLINEAR_IMPORTED)


def _reset_kernel_module_imports() -> None:
    """Forget imported modules and failure classification so all are re-probed."""

    with _QLINEAR_IMPORTS_LOCK:
        _QLINEAR_IMPORTED.clear()
        _QLINEAR_FAILED.clear()
        _QLINEAR_RETRY_AT.clear()
        _QLINEAR_RETRY_ATTEMPTS.clear()


def _is_shipped_kernel_class(cls: Type[BaseQuantLinear]) -> bool:
    """Whether ``cls`` is defined by the shipped ``qlinear`` package."""

    from ..nn_modules import qlinear as qlinear_pkg

    package = qlinear_pkg.__name__
    prefix = f"{package}."
    # A kernel may live in a submodule (``...qlinear.marlin``) or be defined
    # directly in the package ``__init__`` (``...qlinear``).
    module = getattr(cls, "__module__", "")
    return module == package or module.startswith(prefix)


def _registry_kernel_classes() -> List[Type[BaseQuantLinear]]:
    """Return the single inventory of selectable kernel implementations.

    The inventory is seeded by the existing lazy package discovery: every
    selectable class defined under ``gptqmodel.nn_modules.qlinear``. Classes
    passed to ``register_kernel()`` are appended. Out-of-package subclasses that
    were merely imported are *not* selectable; ``iter_quant_linear_kernels()``
    still reports them for introspection.

    This is deliberately a function, not a cached tuple: a kernel module whose
    import failed can recover later, and its classes must then join the
    inventory so the map wrapper notices the changed import snapshot and
    rebuilds. Registration invalidates the derived maps under the registry
    lock, so callers always observe one consistent membership.
    """

    with _QLINEAR_IMPORTS_LOCK:
        # Explicit discovery request: retry a backing-off failure now.
        _import_all_qlinear_kernels(force_retry=True)
        classes = [
            cls for cls in _iter_live_kernel_classes()
            if _is_shipped_kernel_class(cls)
        ]
        for cls in _REGISTERED_KERNELS:
            if cls not in classes:
                classes.append(cls)
        return classes


def get_kernel_inventory() -> List[Type[BaseQuantLinear]]:
    """Return the inventory of kernel classes eligible for selection.

    This is the public view of the registry that :func:`get_kernel_for_backend`,
    the AUTO maps and the portable fallback all read: the shipped kernels
    discovered under ``gptqmodel.nn_modules.qlinear`` plus every class passed to
    :func:`register_kernel`.

    Use it to confirm that a downstream registration took effect::

        from gptqmodel.utils.importer import get_kernel_inventory, register_kernel

        register_kernel(MyLinear)
        assert MyLinear in get_kernel_inventory()

    For introspection of every ``BaseQuantLinear`` subclass in the interpreter,
    including unregistered out-of-package classes that are *not* selectable, use
    ``iter_quant_linear_kernels()`` instead.
    """

    return _registry_kernel_classes()


_REGISTRY_BUILD_LOCK = threading.Lock()
_REGISTRY_BUILD_OWNER = None


_BUILT_MODULES = None


def _registry_maps_final() -> bool:
    """Whether the cached maps are complete and no retry is currently due."""

    if not _build_kernel_support_maps_cached.cache_info().currsize:
        return False
    imported, retry_due = _registry_snapshot()
    return not retry_due and imported == _BUILT_MODULES


@lru_cache(maxsize=1)
def _build_kernel_support_maps_cached():
    global _BUILT_MODULES

    # Discover the classes first: ``iter_quant_linear_kernels()`` imports the
    # kernel modules, so snapshotting the import state before this walk would
    # miss a module that recovers on this pass and make the next lookup rebuild
    # the maps even though the returned map already contains its kernel.
    classes = _registry_kernel_classes()
    # Snapshot the modules this build saw. A module that failed to import is not
    # in ``_QLINEAR_IMPORTED``; if it recovers later, the wrapper notices the
    # difference and rebuilds instead of serving a map that omits it forever.
    _BUILT_MODULES, _ = _registry_snapshot()
    # Build auto-select order and format support from kernel declarations.
    auto_entries = {}
    support_entries = {}

    for cls in classes:
        supports_formats = cls.CONSTRAINTS.formats
        if not isinstance(supports_formats, Mapping):
            raise ValueError(f"{cls.__name__}.CONSTRAINTS.formats must be a dict of FORMAT -> priority.")

        for method in infer_quant_methods(cls):
            for backend in get_kernel_backends(cls, method):
                for fmt, priority in supports_formats.items():
                    if not isinstance(fmt, FORMAT):
                        fmt = FORMAT(str(fmt).lower())
                    if not isinstance(priority, int):
                        raise ValueError(f"{cls.__name__}.CONSTRAINTS.formats[{fmt}] priority must be an int.")

                    support_entries.setdefault(method, {}).setdefault(fmt, []).append((priority, backend))
                    # Priority <= 0 keeps format support but opts out of auto-selection.
                    if priority > 0:
                        auto_entries.setdefault(method, {}).setdefault(fmt, []).append((priority, backend, cls))

    supports_backend_map = {}
    auto_select_backend_order_map = {}

    for method, fmt_entries in support_entries.items():
        supports_backend_map[method] = {}
        for fmt, entries in fmt_entries.items():
            entries.sort(key=lambda item: (item[0], item[1].value), reverse=True)
            seen_backends = set()
            ordered_backends = []
            for _, backend in entries:
                if backend in seen_backends:
                    continue
                seen_backends.add(backend)
                ordered_backends.append(backend)
            supports_backend_map[method][fmt] = ordered_backends

    for method, fmt_entries in auto_entries.items():
        auto_select_backend_order_map[method] = {}
        for fmt, entries in fmt_entries.items():
            entries.sort(key=lambda item: (item[0], item[1].value), reverse=True)
            ordered = OrderedDict()
            for _, backend, cls in entries:
                if backend in ordered:
                    continue
                ordered[backend] = cls
            auto_select_backend_order_map[method][fmt] = ordered

    return auto_select_backend_order_map, supports_backend_map


def build_kernel_support_maps():
    """Return the cached ``(auto_map, supports_map)`` pair.

    ``lru_cache`` alone is not single-flight: concurrent cold-start callers each
    build their own copy and only the last result is retained, so a caller can
    hold and mutate a map nobody will ever read again. Every retrieval takes the
    build lock, so a ``cache_clear()`` can never turn a warm hit into an
    unlocked miss that races the next builder and returns a different map
    object.

    The build imports every kernel module while the lock is held. A kernel that
    reads this mapping from its own import would re-enter the build; that is
    reported as an error instead of deadlocking on the non-reentrant lock.
    """

    global _REGISTRY_BUILD_OWNER

    if _REGISTRY_BUILD_OWNER == threading.get_ident():
        raise RuntimeError(
            "build_kernel_support_maps() was re-entered while building the kernel registry. "
            "A kernel module must not read the auto-select maps at import time; move the "
            "lookup to call time."
        )
    with _REGISTRY_BUILD_LOCK:
        _REGISTRY_BUILD_OWNER = threading.get_ident()
        try:
            # Re-check under the lock: a racing caller may have built or reset
            # the cache while this call waited.
            if _registry_maps_final():
                return _build_kernel_support_maps_cached()
            # A retryable import may be due, or a kernel may have recovered
            # through an explicit discovery call. Re-attempt, then rebuild only
            # if the set of imported modules actually changed.
            _import_all_qlinear_kernels()
            if _registry_snapshot()[0] != _BUILT_MODULES:
                _build_kernel_support_maps_cached.cache_clear()
            return _build_kernel_support_maps_cached()
        finally:
            _REGISTRY_BUILD_OWNER = None


# Keep the ``lru_cache`` introspection helpers that callers/tests already use
# against ``build_kernel_support_maps`` even though the public entry point is now
# a lock-guarded wrapper.
build_kernel_support_maps.cache_info = _build_kernel_support_maps_cached.cache_info


_MISSING = object()


def _invalidate_kernel_support_maps_locked() -> None:
    """Drop the derived maps. The caller must hold ``_REGISTRY_BUILD_LOCK``.

    Membership changes are only useful to readers if the cached maps cannot
    outlive them, so registration publishes both under the same lock. A real
    module attribute that shadows the lazy accessor (``monkeypatch`` or an
    explicit test override) is removed only when it is exactly the cached map;
    distinct overrides are left alone, matching ``cache_clear()``.
    """

    global _BUILT_MODULES

    namespace = sys.modules[__name__].__dict__
    if _build_kernel_support_maps_cached.cache_info().currsize:
        auto_map, supports_map = _build_kernel_support_maps_cached()
        for name, cached in (
            ("AUTO_BACKEND_KERNEL_MAPPING", auto_map),
            ("BACKEND_TO_METHOD_FORMAT_MAPPING", supports_map),
        ):
            if namespace.get(name, _MISSING) is cached:
                namespace.pop(name, None)

    _build_kernel_support_maps_cached.cache_clear()
    _BUILT_MODULES = None


def _clear_kernel_registry_caches() -> None:
    """Drop the map cache, stale module attributes and kernel import state.

    ``monkeypatch.undo()`` writes the value it read back as a real module
    attribute. Since that value is the cached map itself, it would shadow every
    later rebuild and make the two mapping accessors disagree. Remove attributes
    that are exactly the cached map, while leaving distinct explicit overrides
    in place.
    """

    global _REGISTRY_BUILD_OWNER

    # A reset must not race an in-progress build: clearing the snapshot while a
    # builder is between recording it and publishing the maps would make later
    # lookups treat an incomplete registry as final. Take the same lock, and
    # keep the same-thread re-entry guard so a kernel cannot reset the registry
    # from its own import (it would deadlock the non-reentrant lock).
    if _REGISTRY_BUILD_OWNER == threading.get_ident():
        raise RuntimeError(
            "build_kernel_support_maps.cache_clear() was re-entered while building the "
            "kernel registry. A kernel module must not reset the registry at import time; "
            "move the reset to call time."
        )
    with _REGISTRY_BUILD_LOCK:
        _REGISTRY_BUILD_OWNER = threading.get_ident()
        try:
            _invalidate_kernel_support_maps_locked()
            _reset_kernel_module_imports()
        finally:
            _REGISTRY_BUILD_OWNER = None


build_kernel_support_maps.cache_clear = _clear_kernel_registry_caches


def _kernel_declaration_triples(
    cls: Type[BaseQuantLinear],
) -> List[Tuple[BACKEND, METHOD, FORMAT]]:
    """Return the normalized ``(backend, method, format)`` triples ``cls`` claims."""

    formats = cls.CONSTRAINTS.formats
    if not isinstance(formats, Mapping) or not formats:
        raise ValueError(
            f"{cls.__name__}.CONSTRAINTS.formats must be a non-empty dict of FORMAT -> priority."
        )
    if not cls.CONSTRAINTS.backends:
        raise ValueError(f"{cls.__name__}.CONSTRAINTS.backends must declare at least one backend.")
    if not cls.CONSTRAINTS.methods:
        raise ValueError(f"{cls.__name__}.CONSTRAINTS.methods must declare at least one method.")

    # Normalize and validate every format/priority pair before returning a
    # triple, using the same rules the map builder applies. Registration must
    # be at least as strict as the builder: a class whose priority is not an
    # int used to register successfully and then make *every* later lookup
    # raise, leaving the process unable to select any kernel.
    normalized_formats = {}
    for fmt, priority in formats.items():
        if not isinstance(fmt, FORMAT):
            try:
                fmt = FORMAT(str(fmt).lower())
            except ValueError as exc:
                raise ValueError(
                    f"{cls.__name__}.CONSTRAINTS.formats key `{fmt!r}` is not a FORMAT: {exc}"
                ) from exc
        if not isinstance(priority, int):
            raise ValueError(
                f"{cls.__name__}.CONSTRAINTS.formats[{fmt}] priority must be an int, "
                f"got `{priority!r}`."
            )
        normalized_formats[fmt] = priority

    triples = []
    seen = set()
    for method in infer_quant_methods(cls):
        for backend in get_kernel_backends(cls, method):
            for fmt in normalized_formats:
                triple = (backend, method, fmt)
                if triple in seen:
                    continue
                seen.add(triple)
                triples.append(triple)
    return triples


def register_kernel(cls: Type[BaseQuantLinear]) -> Type[BaseQuantLinear]:
    """Add an out-of-package kernel to the selectable inventory.

    Shipped kernels are discovered lazily from
    ``gptqmodel.nn_modules.qlinear``. A downstream kernel (or a test double)
    that lives elsewhere must call this function, either directly or as a
    decorator::

        @register_kernel
        class MyLinear(BaseQuantLinear):
            ...

    Registration publishes membership and invalidates the derived AUTO maps
    under the registry lock. The backend/method/format triples the class
    declares must be unclaimed after method-specific backend alias resolution.
    Each class must satisfy the same capability declarations required by
    kernel validation. A class may not replace a shipped owner (or a
    previously registered one) by reusing its triple. A conflict raises
    ``ValueError`` naming both owners and leaves the inventory unchanged.

    ``CONSTRAINTS.formats`` priorities keep their usual meaning: ``0`` is an
    explicit-only reader that is skipped by AUTO but remains reachable through
    ``get_kernel_for_backend()`` and, when it declares ``PORTABLE_FALLBACK``,
    through the portable fallback.

    ``no KERNEL_FEATURE.BACKEND_SELECTION`` is a hard opt-out, not a default:
    registration rejects such a class instead of overriding it. That flag marks
    a class the selector must never pick (a quantized-embeddings module, a
    compile-only probe), so letting an explicit registration inject it would
    defeat the reason it exists.
    """

    global _REGISTRY_BUILD_OWNER

    if not isinstance(cls, type) or not issubclass(cls, BaseQuantLinear):
        raise TypeError(
            f"register_kernel() expects a BaseQuantLinear subclass, got `{cls!r}`."
        )

    # ``no KERNEL_FEATURE.BACKEND_SELECTION`` is a hard exclusion the discovery
    # walk honours, so registration must not be able to undo it: a class the
    # selector is forbidden to pick would otherwise re-enter the inventory
    # through ``_REGISTERED_KERNELS``.
    if KERNEL_FEATURE.BACKEND_SELECTION not in getattr(cls, "SUPPORTS", ()):
        raise ValueError(
            f"Cannot register kernel `{cls.__name__}`: it omits "
            "`KERNEL_FEATURE.BACKEND_SELECTION`, which removes it from backend "
            "selection. Add that feature (and check the class really is a "
            "selectable linear kernel) before registering it."
        )

    # Validate the declarations before taking any lock so a malformed class
    # cannot publish a partially built inventory entry.
    cls.verify_supports_params()
    triples = _kernel_declaration_triples(cls)
    if cls.supports(KERNEL_FEATURE.RAW_PACKING) and not _supports_pack_api(cls):
        raise ValueError(f"{cls.__name__} declares RAW_PACKING without a packing implementation")

    # A kernel module must not mutate the registry while the map builder is
    # importing it: the build lock is not re-entrant. Registration from a
    # downstream module's import is fine because the builder only imports the
    # shipped package.
    if _REGISTRY_BUILD_OWNER == threading.get_ident():
        raise RuntimeError(
            "register_kernel() was re-entered while building the kernel registry. "
            "Register a downstream kernel at its module import, not from a shipped "
            "kernel module's import."
        )

    with _REGISTRY_BUILD_LOCK:
        _REGISTRY_BUILD_OWNER = threading.get_ident()
        try:
            with _QLINEAR_IMPORTS_LOCK:
                if cls in _REGISTERED_KERNELS:
                    return cls

                inventory = _registry_kernel_classes()
                if cls in inventory:
                    # A shipped kernel is already selectable; registration is a
                    # no-op rather than a conflicting self-registration.
                    return cls

                owners = {}
                for owner in inventory:
                    for triple in _kernel_declaration_triples(owner):
                        owners.setdefault(triple, []).append(owner)

                for triple in triples:
                    for owner in owners.get(triple, ()):
                        if owner is cls:
                            continue
                        backend, method, fmt = triple
                        raise ValueError(
                            f"Cannot register kernel `{cls.__name__}`: backend "
                            f"`{backend.value}`, method `{method.value}` with format "
                            f"`{fmt.value}` is already owned by `{owner.__name__}`. "
                            "Register a distinct backend/method/format triple."
                        )

                # Publish membership and invalidate derived maps together.
                _REGISTERED_KERNELS[cls] = None
            _invalidate_kernel_support_maps_locked()
        finally:
            _REGISTRY_BUILD_OWNER = None
    return cls


def _module_override(name: str):
    """Return a real module attribute that shadows the lazy accessor, if any.

    Before this change the two names were plain module globals, so
    ``monkeypatch.setattr(importer, NAME, ...)`` replaced what the selectors
    read. Keep that working: a real entry in ``__dict__`` wins over the cache.
    """

    return sys.modules[__name__].__dict__.get(name, _MISSING)


def get_auto_backend_kernel_mapping():
    """Return the auto-select ``METHOD -> FORMAT -> BACKEND -> kernel`` mapping.

    The kernel registry is built on first use so that ``import gptqmodel`` does
    not import every optional backend. The mapping object is cached, so callers
    that mutate it (tests, tooling) keep observing the same instance.
    """

    override = _module_override("AUTO_BACKEND_KERNEL_MAPPING")
    if override is not _MISSING:
        return override
    return build_kernel_support_maps()[0]


def get_backend_to_method_format_mapping():
    """Return the cached ``METHOD -> FORMAT -> [BACKEND]`` support mapping."""

    override = _module_override("BACKEND_TO_METHOD_FORMAT_MAPPING")
    if override is not _MISSING:
        return override
    return build_kernel_support_maps()[1]


_LAZY_EXPORTS = ("AUTO_BACKEND_KERNEL_MAPPING", "BACKEND_TO_METHOD_FORMAT_MAPPING")


def __getattr__(name: str):
    # Backwards-compatible lazy module attributes. Importing gptqmodel must not
    # materialize the kernel registry; attribute/from-import access still does.
    if name == "AUTO_BACKEND_KERNEL_MAPPING":
        return get_auto_backend_kernel_mapping()
    if name == "BACKEND_TO_METHOD_FORMAT_MAPPING":
        return get_backend_to_method_format_mapping()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    # ``__getattr__`` names are invisible to ``dir()`` and ``import *`` unless
    # they are advertised. Keep the pre-change star-import surface intact.
    return sorted(set(globals()) | set(_LAZY_EXPORTS))




def debug_print_kernel_maps():
    def render_tree(title, tree):
        # Simple ANSI palette for depth coloring, aligned with print_module_tree.
        depth_colors = [
            "\033[36m",  # cyan
            "\033[33m",  # yellow
            "\033[35m",  # magenta
            "\033[32m",  # green
            "\033[34m",  # blue
            "\033[31m",  # red
        ]
        trunk_color = "\033[90m"
        reset = "\033[0m"

        lines = [title]
        methods = sorted(tree.keys(), key=lambda m: m.value)
        for mi, method in enumerate(methods):
            method_last = mi == len(methods) - 1
            method_prefix = "└─ " if method_last else "├─ "
            method_name = f"{depth_colors[0]}{method.value}{reset}"
            lines.append(f"{trunk_color}{method_prefix}{reset}{method_name}")
            fmt_prefix = "   " if method_last else "│  "
            formats = sorted(tree[method].keys(), key=lambda f: f.value)
            for fi, fmt in enumerate(formats):
                fmt_last = fi == len(formats) - 1
                fmt_trunk = "└─ " if fmt_last else "├─ "
                fmt_name = f"{depth_colors[1]}{fmt.value}{reset}"
                lines.append(f"{trunk_color}{fmt_prefix}{fmt_trunk}{reset}{fmt_name}")
                child_prefix = fmt_prefix + ("   " if fmt_last else "│  ")
                entries = tree[method][fmt]
                for bi, entry in enumerate(entries):
                    entry_last = bi == len(entries) - 1
                    entry_trunk = "└─ " if entry_last else "├─ "
                    entry_name = f"{depth_colors[2]}{entry}{reset}"
                    lines.append(f"{trunk_color}{child_prefix}{entry_trunk}{reset}{entry_name}")
        return "\n".join(lines)

    auto_tree = {}
    for method, fmt_map in get_auto_backend_kernel_mapping().items():
        auto_tree[method] = {}
        for fmt, backend_map in fmt_map.items():
            entries = [f"{backend.value} -> {cls.__name__}" for backend, cls in backend_map.items()]
            auto_tree[method][fmt] = entries

    supports_tree = {}
    for method, fmt_map in get_backend_to_method_format_mapping().items():
        supports_tree[method] = {}
        for fmt, backends in fmt_map.items():
            supports_tree[method][fmt] = [backend.value for backend in backends]

    print(render_tree("AUTO KERNEL SELECTION MAPPING", auto_tree))
    print(render_tree("KERNEL BACKEND to METHOD/FORMAT MAPPING", supports_tree))


# ``DEBUG`` deliberately does not dump the maps here: printing them requires
# building the registry, which would import every kernel (and optional backend)
# at ``import gptqmodel`` and defeat the lazy registry this module provides.
# Call ``debug_print_kernel_maps()`` explicitly, or set ``GPTQMODEL_DEBUG_KERNEL_MAPS=1``
# when you accept the eager import cost.
if env_flag("GPTQMODEL_DEBUG_KERNEL_MAPS", default="0"):
    debug_print_kernel_maps()


def _is_hf_device_map_keyword(value: str) -> bool:
    lowered = value.strip().lower()
    if lowered in _HF_DEVICE_MAP_KEYWORDS:
        return True
    return any(lowered.startswith(prefix) for prefix in _HF_DEVICE_MAP_PREFIXES)


def _is_hf_offload_target(value: str) -> bool:
    return value.strip().lower() in _HF_OFFLOAD_TARGETS


def _validate_selector_device_families(
    devices: Sequence[SelectorDevice], *, hint: Optional[str] = None
) -> None:
    families = {_device_family(device) for device in devices if device != DEVICE.ALL}
    if len(families) > 1:
        raise ValueError(
            "Quantized kernel selection does not support a device map spanning "
            f"different accelerator families: {', '.join(sorted(f.value for f in families))}."
        )

    device_capabilities = [
        (device, _device_capability(device))
        for device in devices
        if _device_family(device) in (DEVICE.CUDA, DEVICE.ROCM)
    ]
    capabilities = {capability for _, capability in device_capabilities if capability is not None}
    if len(capabilities) > 1:
        rendered = ", ".join(
            f"{device}=" + ".".join(str(part) for part in capability)
            for device, capability in device_capabilities
            if capability is not None
        )
        # GPTQModel.load rejects `max_memory` (#6473); the Transformers bridge
        # shares this message and still takes it (#6569).
        remedy = hint or (
            "Place the model on one capability group with `device=\"cuda:N\"`, "
            "a `placement=Placement.budget({...})` that names one card "
            "(`max_memory` with Transformers' `from_pretrained`), or a "
            "`CUDA_VISIBLE_DEVICES` list."
        )
        raise ValueError(
            "Quantized kernel selection does not support a device map spanning "
            f"different GPU compute capabilities: {rendered}. {remedy}"
        )


def _all_accelerators_device(
    accelerator, *, defer_placement: bool = False
) -> SelectorDevice | tuple[SelectorDevice, ...]:
    if accelerator is None:
        return DEVICE.CPU

    family = _device_family(torch.device(accelerator.type))
    if not defer_placement:
        return expand_selector_device_family(family)

    # A homogeneous host keeps the historical expansion, so the selected kernel
    # stays identical to the one a resolved map would pick. Only a host whose
    # visible GPUs span capability groups defers to the family: there the
    # placement is still unknown, and a kernel valid on every visible device is
    # the only choice that can serve any resolved budget (#5084).
    if family not in (DEVICE.CUDA, DEVICE.ROCM, DEVICE.XPU, DEVICE.NPU):
        return family
    runtime_type = "cuda" if family == DEVICE.ROCM else family.type
    runtime = getattr(torch, runtime_type, None)
    count_getter = getattr(runtime, "device_count", None)
    if count_getter is None:
        return family
    try:
        count = count_getter()
    except Exception:
        return family
    if count < 1:
        return family
    devices = tuple(torch.device(f"{runtime_type}:{index}") for index in range(count))
    if len(_compute_capability_group(devices)) == len(devices):
        return devices[0] if len(devices) == 1 else devices
    return family


def hf_normalize_device_device_map(
    device: Optional[Union[str, torch.device]],
    device_map: Optional[Union[str, Dict]],
) -> SelectorDevice | tuple[SelectorDevice, ...]:
    """Normalize the placement a Transformers/Optimum quantizer hook receives.

    Transformers calls ``preprocess_model`` before it resolves the map from
    ``max_memory``, so an Accelerate-style keyword map (``"auto"``, ``"balanced"``,
    ``"sequential"``) is not a placement yet. Expanding it to every visible GPU
    made kernel selection refuse budgets that never touch the other card
    (#5084). Keep the accelerator *family* instead: a family selector makes
    every kernel validate against all visible devices, rather than picking a
    kernel for a card the budget may exclude.
    """
    return _normalize_device_selection(
        device=device,
        device_map=device_map,
        default=DEVICE.CPU,
        defer_keyword_placement=True,
    )


def coerce_placement(placement):
    """A :class:`~gptqmodel.weight_loader.Placement` from the public ``placement=`` forms.

    ``None``; a ``Placement``; one target (``"accel"``, ``"accel:auto"``,
    ``"accel:0"``, ``"cuda:1"``, ``"cpu>accel:0"``, ``torch.device``); or a
    mapping of module path -> target in the Placement language.
    """

    from ..weight_loader import Placement

    if placement is None or isinstance(placement, Placement):
        return placement
    if isinstance(placement, (str, torch.device)):
        return Placement.single(placement)
    if isinstance(placement, Mapping):
        return Placement(placement)
    raise TypeError(
        "`placement` must be a gptqmodel.weight_loader.Placement, a target string "
        f"('accel', 'accel:0', 'cpu>accel:0', ...) or a mapping of module path -> target; got {type(placement).__name__}."
    )


def placement_execution_devices(placement) -> Optional[List[torch.device]]:
    """Concrete execution devices of a placement; ``None`` for ``accel:auto``.

    A budget policy executes on its accelerator budgets (CPU when it names none).
    """

    from ..weight_loader import Target
    from ..weight_loader.placement import DISK

    devices: List[torch.device] = []
    for target in placement.rules.values():
        if target.is_auto:
            return None
        if target.is_budget:
            for label, _size in target.budgets:
                if label in ("cpu", DISK):
                    continue
                devices.append(Target.parse(label).execution)
            if not devices:
                devices.append(torch.device("cpu"))
            continue
        devices.append(target.execution)
    unique: List[torch.device] = []
    for device in devices:
        if device not in unique:
            unique.append(device)
    return unique


def normalize_device_placement(
    device,
    placement,
    default: Optional[SelectorDevice] = None,
    *,
    validate_families: bool = True,
    defer_policy: bool = False,
) -> SelectorDevice | tuple[SelectorDevice, ...]:
    """Normalize a public ``device`` / ``placement`` pair for kernel selection.

    An explicit ``device`` wins. ``accel:auto`` may land on any visible
    accelerator, so it selects like the full accelerator set (or, with
    ``defer_policy``, the family) -- the kernel must be valid wherever the
    policy binds (#5084). Offloaded targets select on their execution device.
    """

    if device is not None or placement is None:
        return _normalize_device_selection(
            device, None, default, validate_families=validate_families,
        )
    devices = placement_execution_devices(coerce_placement(placement))
    if devices is None:
        normalized = _all_accelerators_device(_current_accelerator(), defer_placement=defer_policy)
        if normalized == DEVICE.CUDA and IS_ROCM:
            normalized = DEVICE.ROCM
        return normalized
    return _normalize_device_selection(
        None,
        {str(index): str(target) for index, target in enumerate(devices)},
        default,
        validate_families=validate_families,
    )


def _normalize_device_selection(
    device: Optional[Union[str, int, torch.device, DEVICE]],
    device_map: Optional[Union[str, Dict]],
    default: Optional[SelectorDevice] = None,
    *,
    validate_families: bool = True,
    defer_keyword_placement: bool = False,
) -> SelectorDevice | tuple[SelectorDevice, ...]:
    """Normalize a ``device`` / device-map pair (the HF bridge's and the shared core).

    ``validate_families`` enforces the single compute-capability group that the
    inference kernel selection requires (#4632/#4705/#4734). A quantization load
    selects no inference kernel for its device pool, so its entry points pass
    ``False`` and a pool may span generations (#4875).

    ``defer_keyword_placement`` returns an Accelerate-style keyword map
    (``"auto"``/``"balanced"``/``"sequential"``) as the accelerator family
    instead of expanding it to every visible GPU. Callers that receive the map
    before ``max_memory`` is applied cannot know the placement, so they must
    not reject it; the family keeps each kernel valid on every visible device
    (#5084).
    """

    normalized_device: Optional[SelectorDevice] = default
    accelerator = _current_accelerator()
    if device is None:
        if device_map is not None:
            if isinstance(device_map, str):
                if _is_hf_device_map_keyword(device_map):
                    return _all_accelerators_device(
                        accelerator, defer_placement=defer_keyword_placement
                    )
                devices = (device_map,)
            else:
                # Preserve map order and concrete ordinals.  A set here would
                # make cuda:0/cuda:1 indistinguishable from each other.
                devices = tuple(device_map.values())
            normalized_devices = []
            for map_device in devices:
                if map_device is None:
                    continue
                if isinstance(map_device, str):
                    if _is_hf_device_map_keyword(map_device) or map_device == "auto":
                        return _all_accelerators_device(
                            accelerator, defer_placement=defer_keyword_placement
                        )
                    if _is_hf_offload_target(map_device):
                        continue
                candidate = _as_selector_device(map_device)
                if candidate not in normalized_devices:
                    normalized_devices.append(candidate)

            # CPU offload entries do not determine the accelerator kernel.  If
            # all entries are CPU, retain CPU as the target.
            accelerator_devices = [
                candidate for candidate in normalized_devices
                if _device_family(candidate) != DEVICE.CPU
            ]
            selected_devices = accelerator_devices or normalized_devices
            if selected_devices:
                if validate_families:
                    _validate_selector_device_families(selected_devices)
                normalized_device = (
                    selected_devices[0]
                    if len(selected_devices) == 1
                    else tuple(selected_devices)
                )
    else:
        if isinstance(device, int):
            # Public loader arguments use the historical active-accelerator
            # meaning for integers; only device-map values are CUDA ordinals.
            normalized_device = normalize_device(device)
        else:
            normalized = _selector_devices(device)
            assert normalized is not None
            if validate_families:
                _validate_selector_device_families(normalized)
            normalized_device = normalized[0] if len(normalized) == 1 else normalized

    # map fake cuda to actual rocm
    if normalized_device == DEVICE.CUDA and IS_ROCM:
        normalized_device = DEVICE.ROCM
    return normalized_device


def auto_select_device(
    device: Optional[SelectorDevices],
    backend: Optional[BACKEND],
) -> SelectorDevice | tuple[SelectorDevice, ...]:
    assert device is None or isinstance(device, (DEVICE, torch.device, str, int, tuple, list))
    assert backend is None or isinstance(backend, BACKEND)

    if device is None:
        # Backend-specific kernels should default to a compatible device class.
        if backend in (BACKEND.GPTQ_TORCH_FUSED, BACKEND.AWQ_TORCH_FUSED, BACKEND.TORCH_FUSED, BACKEND.TORCH_FUSED_AWQ):
            return DEVICE.XPU if HAS_XPU else DEVICE.CPU
        if backend in NATIVE_TTNN_BACKENDS:
            # The native TTNN backends open their own mesh. Probing XLA
            # availability here would initialize the PJRT plugin and claim every
            # Tenstorrent chip before TT-Metal can take ownership, so select the
            # family without touching the runtime.
            return DEVICE.XLA
        if HAS_CUDA:
            # HIP reuses torch's ``cuda`` namespace, so the default accelerator
            # on a ROCm host is the AMD family, not NVIDIA CUDA.  Keep the
            # family explicit: consumers that need a concrete torch device
            # resolve it through ``DEVICE.to_torch_device()``.
            device = DEVICE.ROCM if IS_ROCM else DEVICE.CUDA
        elif HAS_XPU:
            device = DEVICE.XPU
        elif HAS_NPU:
            device = DEVICE.NPU
        elif is_xla_available():
            device = DEVICE.XLA
        elif HAS_MPS:
            device = DEVICE.MPS
        else:
            device = DEVICE.CPU
    return device


def device_map_uses_cpu(device_map) -> bool:
    """Whether a placement map contains a CPU-resident entry.

    The HF bridge (`hf_select_quant_linear` / `hf_select_quant_linear_v2`) is
    called by Transformers and Optimum *before* the weights are dispatched, so
    it has to derive the CPU-offload contract from the map it is given. Without
    it AUTO picked `MarlinLinear` / `AwqMarlinLinear` for a map that offloads
    some layers to CPU, and those kernels need CUDA during `post_init` (#5022).

    An integer is a device ordinal, not a CPU placement; `"disk"` and other
    offload spellings are not CPU-resident either.
    """

    if not isinstance(device_map, dict):
        return False
    for value in device_map.values():
        if value is None or isinstance(value, int):
            continue
        try:
            if torch.device(value).type == "cpu":
                return True
        except (RuntimeError, ValueError):
            continue
    return False


def is_offload_placement(value) -> bool:
    """Whether one resolved device-map entry offloads its layer to CPU or disk.

    An integer is a device ordinal, not an offload. `"disk"` is the
    disk-offload spelling and is not CPU-resident, but it still leaves the layer
    without tensors during `post_init` (#5194).
    """

    if value is None or isinstance(value, int):
        return False
    if isinstance(value, str) and value.strip().lower() == "disk":
        return True
    try:
        return torch.device(value).type == "cpu"
    except (RuntimeError, ValueError):
        return False


def device_map_offloads_layers(device_map) -> bool:
    """Whether a placement map sends any layer to CPU *or* disk.

    `device_map_uses_cpu` answers the narrower "is a layer CPU-resident"
    question. Kernel selection needs the wider one: a disk-mapped layer has no
    tensors at all during `post_init`, so a kernel that needs resident CUDA
    tensors fails exactly like it does for a CPU-mapped layer (#5194).
    """

    if not isinstance(device_map, dict):
        return False
    return any(is_offload_placement(value) for value in device_map.values())


def auto_cpu_offload(backend, device_map) -> bool:
    """Whether AUTO must skip a kernel whose ``post_init`` needs resident CUDA.

    Only AUTO selection consults the ``KERNEL_FEATURE.CPU_OFFLOAD`` declaration: an
    explicit backend is the caller's choice, and
    ``_post_init_cpu_offloaded_marlin`` repacks a CPU-offloaded layer from an
    in-memory offload weights map (#5022).

    A disk-mapped layer counts as offloaded even though it is not CPU-resident:
    its tensors live in the offload map during `post_init`, so the same
    declaration decides whether the kernel can initialize at all (#5194).
    """

    if backend not in (None, BACKEND.AUTO, BACKEND.AUTO_TRAINABLE):
        return False
    return device_map_offloads_layers(device_map)


def _hf_default_activation_dtype(
        device: Optional[SelectorDevices],
        *,
        backend: Optional[BACKEND],
        pack: Optional[bool],
) -> Optional[torch.dtype]:
    """Resolve the model dtype that transformers/optimum do not pass.

    Both callers select one kernel class before any layer exists and omit
    ``dtype``. They call the bridge inside transformers' ``local_torch_dtype``
    window, which sets the process default dtype to the model dtype. Only CPU
    AUTO inference consumes it: an explicit backend is the caller's choice,
    and a packing call can run outside that window, where the settled default
    dtype is not the model dtype. Other devices keep their previous selection
    (#6169).

    Only the two half dtypes are forwarded. They are the ones whose CPU AUTO
    choice differs between the AVX512-BF16 kernel and the ATen int4pack kernel,
    and every CPU AUTO candidate set has a kernel for each. FP32 keeps its
    previous dtype-free ranking: ``TorchFusedLinear`` is the only CPU kernel
    that declares FP32, its availability is narrower than the half kernels',
    and on AVX512-BF16 hosts its FP32 path measured slower than the current
    fallback (#6169). A caller that changed the process default dtype for its
    own reasons (``float64``) also keeps the previous selection instead of
    failing every candidate's ``CONSTRAINTS.dtypes`` check.
    """

    if pack or backend not in (None, BACKEND.AUTO, BACKEND.AUTO_TRAINABLE):
        return None
    targets = _selector_devices(device) if device is not None else None
    if not targets or any(_device_family(target) != DEVICE.CPU for target in targets):
        return None
    # Read under the global-state writer: a concurrent construction window
    # temporarily sets this process-wide value (#5421).
    with model_global_state_lock():
        default_dtype = torch.get_default_dtype()
    if default_dtype not in (torch.float16, torch.bfloat16):
        return None
    return default_dtype


def _needs_shape_safe_gptq_kernel(
    *,
    kernel_cls: Type[BaseQuantLinear],
    group_size: int,
    in_features: Optional[int],
    quant_method: METHOD,
    backend: Optional[BACKEND],
) -> bool:
    """Whether an AUTO shape-blind GPTQ selection must use an auto-padding kernel.

    ``PackedGroupedQuantLinear.validate`` rejects a layer whose ``in_features``
    is not a multiple of ``group_size`` unless the kernel pads the partial
    group. That check only runs when ``in_features`` is supplied, so a
    shape-blind bridge call cannot tell whether the returned class can build
    every layer it replaces: ``MarlinLinear`` has the highest AUTO rank and its
    constructor raises for SmolLM2's hidden 576 with ``group_size=128``.

    Transformers/Optimum cannot supply the width, so refusing the whole
    checkpoint (the first shape-blind guard) also rejected every group-aligned
    model and broke plain-HF loading (#6326). Resolve the uncertainty the other
    way: keep the caller's explicit backend, but for an AUTO selection hand the
    caller a per-layer dispatcher that uses the portable Torch kernel (which
    pads a partial group) only for the widths that need it. That keeps the
    plain-HF path working for both group-aligned and partial-group checkpoints
    without downgrading every aligned layer (#6336).
    """

    if in_features is not None:
        return False
    if group_size in (None, -1):
        return False
    if quant_method != METHOD.GPTQ:
        return False
    if backend not in (None, BACKEND.AUTO):
        # An explicit backend is the caller's choice; its per-layer validate()
        # is the authority, and silently replacing it would be surprising.
        return False
    if not issubclass(kernel_cls, PackedGroupedQuantLinear):
        return False
    return KERNEL_FEATURE.AUTO_PADDING not in getattr(kernel_cls, "SUPPORTS", ())


class _ShapeAwareKernelMeta(type):
    """Make ``isinstance`` accept either concrete kernel a dispatcher builds.

    Optimum passes the bridge result to ``isinstance(module, quant_linear)``
    (to skip an already-replaced layer) and to ``get_layers`` (to collect the
    layers it created). The dispatcher builds instances of the AUTO kernel or
    of the auto-padding fallback, never of itself, so it answers for both.
    """

    def __instancecheck__(cls, instance):
        return isinstance(instance, cls._auto_kernel) or isinstance(
            instance, cls._padding_kernel
        )


def _shape_aware_gptq_kernel(
    *,
    auto_kernel: Type[BaseQuantLinear],
    padding_kernel: Type[BaseQuantLinear],
    group_size: int,
    bits: Optional[int] = None,
) -> Type[BaseQuantLinear]:
    """Return a per-layer dispatcher for a shape-blind grouped GPTQ selection.

    ``PackedGroupedQuantLinear.validate`` rejects a layer whose ``in_features``
    is not a multiple of ``group_size`` unless the kernel pads the partial
    group, but Transformers/Optimum select one class before any layer exists.
    Returning the AUTO kernel for every layer crashes a partial-group
    checkpoint (#6149); returning the portable auto-padding kernel for every
    layer silently downgrades every group-aligned layer (#6336: Marlin is
    1.3-2.5x faster than Torch for CUDA decode, and the Torch kernel also
    compiles each layer at load time).

    The dispatcher keeps the already-selected AUTO class and builds it for
    layers whose shape the kernel's declared contract accepts (a complete
    group plus any in/out divisibility or packed-alignment rule). A layer can
    use the pre-selected auto-padding fallback only if that kernel can represent
    its packed dimensions.
    The per-layer decision is a few modulo tests, so kernel selection still
    runs a constant number of times per checkpoint, not once per module.
    """

    group = None if group_size is None else int(group_size)

    class _ShapeAwareKernel(auto_kernel, metaclass=_ShapeAwareKernelMeta):
        _auto_kernel = auto_kernel
        _padding_kernel = padding_kernel
        _group_size = group
        _bits = bits

        def __new__(cls, *args, **kwargs):
            in_features = kwargs.get("in_features")
            out_features = kwargs.get("out_features")
            if in_features is None and len(args) > 4:
                # ``(bits, group_size, desc_act, sym, in_features, ...)``
                in_features = args[4]
            if out_features is None and len(args) > 5:
                out_features = args[5]
            return cls.kernel_for_width(in_features, out_features)(*args, **kwargs)

        @classmethod
        def _auto_kernel_shape_error(
            cls,
            in_features: int,
            out_features: Optional[int],
        ) -> Optional[str]:
            """Why the AUTO kernel cannot build this layer shape, or ``None``.

            ``PackedGroupedQuantLinear.validate`` enforces both the partial
            group rule and the declared in/out divisibility lists, but the
            shape-blind bridge selection cannot see a layer. Mirror those
            checks here so an AUTO kernel that passes model-wide validation
            (``out_features`` is unknown then) is not built for a layer whose
            real width it rejects. For example, the CPU AVX512 kernel requires
            ``out_features % 32 == 0``; without this check a model whose
            intermediate width is 1744 crashed during layer replacement
            instead of using the portable Torch kernel.
            """

            if (
                cls._group_size not in (None, -1, 0)
                and in_features % cls._group_size != 0
            ):
                return (
                    f"a partial group (in_features={in_features}, "
                    f"group_size={cls._group_size})"
                )
            for attr, dim, name in (
                ("in_features_divisible_by", in_features, "in_features"),
                ("out_features_divisible_by", out_features, "out_features"),
            ):
                if dim is None:
                    continue
                divisors = getattr(cls._auto_kernel.CONSTRAINTS, attr, None) or ()
                if any(dim % divisor != 0 for divisor in divisors):
                    return f"`{name}={dim}` (must be divisible by {list(divisors)})"
            if cls._bits is not None and issubclass(cls._auto_kernel, GPTQQuantLinear):
                alignment_error = cls._auto_kernel.packed_dimension_error(
                    bits=cls._bits,
                    in_features=in_features,
                    out_features=out_features,
                )
                if alignment_error is not None:
                    return alignment_error
            return None

        @classmethod
        def kernel_for_width(
            cls,
            in_features: Optional[int],
            out_features: Optional[int] = None,
        ) -> Type[BaseQuantLinear]:
            """Concrete kernel class for one layer width (no selection work).

            A missing input width uses the padding kernel because group
            completeness is unknown. Check packed alignment on every known
            dimension before returning the fallback. The constructor still
            validates dimensions that were unavailable here.
            """

            error = None
            if in_features is not None:
                error = cls._auto_kernel_shape_error(in_features, out_features)
                if error is None:
                    return cls._auto_kernel

            if cls._bits is not None and issubclass(cls._padding_kernel, GPTQQuantLinear):
                alignment_error = cls._padding_kernel.packed_dimension_error(
                    bits=cls._bits,
                    in_features=in_features,
                    out_features=out_features,
                )
                if alignment_error is not None:
                    raise NotImplementedError(f"{cls._padding_kernel}: {alignment_error}")

            if error is not None:
                log.info.once(
                    f"Kernel: `{cls._auto_kernel.__name__}` cannot build {error}; "
                    f"using `{cls._padding_kernel.__name__}` for that layer."
                )
            return cls._padding_kernel

    _ShapeAwareKernel.__name__ = f"ShapeAware{auto_kernel.__name__}"
    _ShapeAwareKernel.__qualname__ = _ShapeAwareKernel.__name__
    return _ShapeAwareKernel


def _shape_safe_gptq_selection(
    kernel_cls: Type[BaseQuantLinear],
    *,
    select_kwargs: Dict[str, any],
    group_size: int,
    in_features: Optional[int],
    quant_method: METHOD,
    backend: Optional[BACKEND],
    device_map,
    pack: Optional[bool],
    wrap_kernel=None,
) -> Type[BaseQuantLinear]:
    """Keep #6327's shape-safe fallback without downgrading aligned layers.

    Select the portable auto-padding kernel once per checkpoint, then hand the
    caller a dispatcher that uses it only for the layers the AUTO kernel
    cannot build: a partial group (#6336) or a width its declared in/out
    divisibility rule rejects.

    ``wrap_kernel`` is the bridge's construction-time compatibility wrapper
    (the legacy floor-width ``qzeros`` subclass, #6178). It runs before the
    dispatcher is built and is applied to both concrete kernels, so a wrapped
    layer keeps its wrapper whichever width branch builds it.
    """

    if wrap_kernel is not None:
        kernel_cls = wrap_kernel(kernel_cls)

    if not _needs_shape_safe_gptq_kernel(
        kernel_cls=kernel_cls,
        group_size=group_size,
        in_features=in_features,
        quant_method=quant_method,
        backend=backend,
    ):
        return kernel_cls

    padding_kwargs = dict(select_kwargs)
    padding_kwargs["cpu_offload"] = auto_cpu_offload(BACKEND.GPTQ_TORCH, device_map)
    padding_kernel = select_quant_linear(
        backend=BACKEND.GPTQ_TORCH,
        pack=pack,
        **padding_kwargs,
    )
    if padding_kernel is kernel_cls:
        return kernel_cls
    if wrap_kernel is not None:
        padding_kernel = wrap_kernel(padding_kernel)

    log.info(
        f"Kernel: shape-blind AUTO selection keeps `{kernel_cls.__name__}` for "
        f"layers it can build and uses `{padding_kernel.__name__}` for a partial "
        f"group or a rejected width (group_size={group_size}); the decision is "
        "per layer."
    )
    return _shape_aware_gptq_kernel(
        auto_kernel=kernel_cls,
        padding_kernel=padding_kernel,
        group_size=group_size,
        bits=select_kwargs.get("bits"),
    )


def _hf_legacy_qzeros_layout(meta) -> bool:
    """Whether a HF checkpoint predates the ceil-sized GPTQ ``qzeros`` layout.

    Saved checkpoints carry ``meta.quantizer``. GPT-QModel 5.x also kept the
    legacy ``v2``/``v2_alpha`` switches there. Only a positive legacy marker
    selects the compatibility path: a current checkpoint without producer
    metadata keeps its exact ``qzeros`` load and shape validation.
    """

    if not isinstance(meta, dict):
        return False
    if "v2" in meta or "v2_alpha" in meta:
        return True
    quantizers = meta.get("quantizer")
    if isinstance(quantizers, str):
        quantizers = [quantizers]
    if not quantizers:
        return False
    for entry in quantizers:
        if not isinstance(entry, str):
            continue
        producer, separator, version_text = entry.partition(":")
        if not separator or producer.strip().lower() != "gptqmodel":
            continue
        try:
            return Version(version_text.strip()) < Version(
                FIRST_VERSION_WITH_CEIL_QZEROS
            )
        except InvalidVersion:
            return True
    return False


def _hf_legacy_qzeros_quant_linear(
        cls: Type[BaseQuantLinear],
        *,
        sym: bool,
) -> Type[BaseQuantLinear]:
    """Return a package-owned subclass that defers symmetric ``qzeros``.

    Transformers' core loader compares the model buffer shape with the
    checkpoint tensor before any module hook runs, so a legacy floor-width
    ``qzeros`` cannot be padded there. A symmetric GPTQ zero point is a
    constant, so the bridge omits ``qzeros`` from the expected state dict
    during loading and regenerates it in ``hf_gptqmodel_post_init``. This
    accepts both the legacy and current widths without changing validation for
    asymmetric checkpoints.
    """

    key = (cls, bool(sym))
    with _HF_LEGACY_QZEROS_CLASSES_LOCK:
        cached = _HF_LEGACY_QZEROS_CLASSES.get(key)
        if cached is not None:
            return cached
        # ``verify_supports_params`` inspects ``cls.__dict__``; copy the
        # declared capability set so the generated subclass passes the same
        # kernel contract as its parent.
        namespace = {
            "TRAITS": cls.TRAITS,
            "CONSTRAINTS": cls.CONSTRAINTS,
        }
        namespace.update(
            {
                "__module__": cls.__module__,
                # Keep the parent's name: callers and tests identify kernels by
                # ``type(module).__name__``, and this is a construction-time
                # compatibility wrapper, not a new kernel.
                "__qualname__": cls.__qualname__,
                "_HF_LEGACY_QZEROS": True,
                "_HF_CHECKPOINT_SYM": bool(sym),
                "_HF_DEFER_SYM_QZEROS": bool(sym),
                # Never advertise the generated subclass as a second kernel for
                # the same backend/format; it is only a construction-time
                # wrapper around the selected parent class.
                "SUPPORTS": cls.SUPPORTS - {KERNEL_FEATURE.BACKEND_SELECTION},
            }
        )
        legacy_cls = type(cls.__name__, (cls,), namespace)
        _HF_LEGACY_QZEROS_CLASSES[key] = legacy_cls
        return legacy_cls


def _hf_pack_backend(
        backend: Optional[BACKEND],
        *,
        quant_method: METHOD,
        format: FORMAT,
        pack: Optional[bool],
        select_kwargs: Dict[str, any],
) -> Optional[BACKEND]:
    """Resolve the HF bridge's single ``backend`` for a packing call.

    Transformers and Optimum expose one ``backend`` field for both the packing
    call and the saved ``quantization_config``. Marlin and ExLlamaV2 are
    inference-only kernels: they consume already-packed tensors and have no
    pack API, so forwarding the request to ``pack=True`` failed only after the
    whole calibration had run (#6191). Pack with the method default instead,
    exactly as an explicit AUTO request does; the saved config keeps the
    requested backend, so a reload selects it for inference.

    The requested kernel is validated first without the pack gate. A contract
    the backend genuinely cannot serve (bits, group size, device, ...) still
    raises its clear error before calibration instead of packing a checkpoint
    that the saved backend cannot reload.
    """

    if not pack or backend in (None, BACKEND.AUTO, BACKEND.AUTO_TRAINABLE):
        return backend
    try:
        kernel = get_kernel_for_backend(backend, quant_method, format)
    except ValueError:
        # Unknown or ambiguous backend: let the packing selection report it.
        return backend
    if _supports_pack_api(kernel):
        return backend
    # Skip the pack gate so the explicit request's real contract mismatch is
    # reported rather than a generic "cannot pack" after calibration.
    select_quant_linear(backend=backend, pack=False, **select_kwargs)
    log.warning(
        "HF bridge: backend `%s` (`%s`) cannot pack quantized weights; "
        "packing with the method default backend instead. The saved "
        "quantization config keeps `%s` for inference.",
        backend,
        kernel.__name__,
        backend,
    )
    return BACKEND.AUTO


def signed_scale_backend(backend, device, *, load_bits=None, dtype=None):
    """Pack with Torch. Marlin is an explicit, W4 FP16 inference choice only."""
    family = selector_device_family(device)
    if family == DEVICE.CUDA and backend == BACKEND.MARLIN and load_bits == 4 and dtype == torch.float16:
        return BACKEND.MARLIN
    if family in (DEVICE.CPU, DEVICE.CUDA) and backend in (None, BACKEND.AUTO, BACKEND.GPTQ_TORCH):
        return BACKEND.GPTQ_TORCH
    raise ValueError(
        "Signed GPTQ scales require Torch CPU or NVIDIA CUDA. For W4 inference on CUDA, "
        "explicit Marlin with FP16 compute is also supported."
    )


def _hf_select(*, meta, pack, device_map, backend, **contract) -> Type[BaseQuantLinear]:
    """Shared body of both public HF selectors.

    ``contract`` holds the normalized ``select_quant_linear`` arguments:
    bits, group_size, desc_act, sym, device, format, quant_method,
    pack_dtype, dtype, in_features and out_features.
    """

    if isinstance(meta, Mapping) and meta.get("gptq_signed_scales"):
        raise ValueError("Signed GPTQ scales require GPTQModel.load.")
    method, sym = contract["quant_method"], contract["sym"]
    if contract["dtype"] is None:
        contract["dtype"] = _hf_default_activation_dtype(contract["device"], backend=backend, pack=pack)
    select_kwargs = {
        **contract,
        "allow_marlin": True,  # TODO: remove this after marlin padding is fixed
        "dynamic": None,
        "adapter": None,
        "cpu_offload": auto_cpu_offload(backend, device_map),
    }
    backend = _hf_pack_backend(
        backend,
        quant_method=method,
        format=contract["format"],
        pack=pack,
        select_kwargs=select_kwargs,
    )
    select_kwargs["cpu_offload"] = auto_cpu_offload(backend, device_map)
    kernel_cls = select_quant_linear(backend=backend, pack=pack, **select_kwargs)

    def wrap_kernel(cls):
        # Legacy floor-width ``qzeros`` is a load-only GPTQ concern (#6178).
        if method == METHOD.GPTQ and not pack and _hf_legacy_qzeros_layout(meta):
            # Symmetric checkpoints defer the redundant constant qzeros. An
            # asymmetric checkpoint needs the real tensor, so only mark it when
            # a producer marker identifies it as a saved checkpoint; the
            # constructor then rejects a legacy width it cannot recover.
            if sym or (isinstance(meta, dict) and meta.get("quantizer")):
                return _hf_legacy_qzeros_quant_linear(cls, sym=sym)
        return cls

    return _shape_safe_gptq_selection(
        kernel_cls,
        select_kwargs=select_kwargs,
        group_size=contract["group_size"],
        in_features=contract["in_features"],
        quant_method=method,
        backend=backend,
        device_map=device_map,
        pack=pack,
        wrap_kernel=wrap_kernel,
    )


# public/stable api exposed to transformer/optimum
def hf_select_quant_linear(
        bits: int,
        group_size: int,
        desc_act: bool,
        sym: bool,
        checkpoint_format: str,
        meta: Optional[Dict[str, any]] = None,
        pack: Optional[bool] = True,
        device_map: Optional[Union[str, dict]] = None,
        backend: Optional[Union[str, BACKEND]] = None,
        in_features: Optional[int] = None,
        out_features: Optional[int] = None,
) -> Type[BaseQuantLinear]:
    """Select the kernel class Transformers/Optimum instantiate per layer.

    ``in_features``/``out_features`` describe the layer being replaced and are
    validated by the kernel. Pass them whenever the caller knows the layer
    shape. Without ``in_features`` an AUTO selection that would return a
    grouped kernel whose ``in_features % group_size == 0`` contract cannot be
    checked (``MarlinLinear`` and other non-auto-padding kernels) returns a
    per-layer dispatcher: group-aligned layers keep that AUTO kernel and only
    a layer with a partial group, or a width the AUTO kernel's declared
    divisibility contract rejects, uses the portable auto-padding Torch kernel
    (#6336). A ``group_size`` of ``-1`` is per-channel and has no
    partial-group contract, so it keeps the normal AUTO selection.
    """

    # v1 is GPTQ-only: it always packs int32 words, never reads
    # ``meta["pack_dtype"]`` and takes no ``dtype``.
    backend = normalize_backend(backend, quant_method=METHOD.GPTQ)
    device = hf_normalize_device_device_map(None, device_map) if device_map is not None else DEVICE.CPU
    return _hf_select(
        bits=bits, group_size=group_size, desc_act=desc_act, sym=sym,
        format=FORMAT(checkpoint_format.lower()), quant_method=METHOD.GPTQ, pack_dtype=torch.int32, dtype=None,
        meta=meta, pack=pack, device=device, device_map=device_map, backend=backend,
        in_features=in_features, out_features=out_features,
    )


# public/stable api exposed to transformer/optimum
def hf_select_quant_linear_v2(
        bits: int,
        group_size: int,
        desc_act: bool,
        sym: bool,
        format: Union[str, FORMAT], # awq `version` should be pre-mapped to format
        quant_method: Union[str, METHOD], # awq llm-awq `version` should be pre-mapped to method
        zero_point: Optional[bool] = None, # awq only (True=asymmetric, False=symmetric)
        dtype: Optional[Union[str, torch.dtype]] = None,
        meta: Optional[Dict[str, any]] = None,
        pack: Optional[bool] = True,
        device_map: Optional[Union[str, dict]] = None,
        backend: Optional[Union[str, BACKEND]] = None,
        in_features: Optional[int] = None,
        out_features: Optional[int] = None,
) -> Type[BaseQuantLinear]:
    """Like :func:`hf_select_quant_linear`, for any quant method.

    Also takes the activation ``dtype``, the AWQ ``zero_point`` (overrides
    ``sym``) and ``meta["pack_dtype"]``; GEMV_FAST and llm-awq pack int16.
    """

    # convert hf string backend to backend.enum
    backend = normalize_backend(backend, quant_method=quant_method)

    def _normalize_dtype(value: Optional[Union[str, torch.dtype]], field: str) -> Optional[torch.dtype]:
        if value is None:
            return None
        if isinstance(value, torch.dtype):
            return value
        if isinstance(value, str):
            normalized = value.replace("torch.", "").lower()
            candidate = getattr(torch, normalized, None)
            if isinstance(candidate, torch.dtype):
                return candidate
        raise ValueError(f"Unsupported {field}: `{value}`")

    method = _normalize_quant_method(quant_method)
    if method == METHOD.QESC:
        method = METHOD.GPTQ
    fmt = _normalize_format(format)
    normalized_dtype = _normalize_dtype(dtype, "dtype")

    pack_dtype_override = None
    if meta is not None:
        pack_dtype_override = meta.get("pack_dtype", None)
    pack_dtype = (
        _normalize_dtype(pack_dtype_override, "pack_dtype")
        if pack_dtype_override is not None
        else _default_pack_dtype(method, fmt)
    )
    if fmt == FORMAT.LLM_AWQ:
        # llm-awq always stores int16 `qweight`, so a stale meta value must not
        # select a kernel that cannot read the layout.
        pack_dtype = torch.int16

    device = hf_normalize_device_device_map(None, device_map) if device_map is not None else DEVICE.CPU
    return _hf_select(
        bits=bits, group_size=group_size, desc_act=desc_act,
        sym=sym if zero_point is None else not bool(zero_point),
        format=fmt, quant_method=method, pack_dtype=pack_dtype, dtype=normalized_dtype,
        meta=meta, pack=pack, device=device, device_map=device_map, backend=backend,
        in_features=in_features, out_features=out_features,
    )


# auto select the correct/optimal QuantLinear class
def _auto_select_priority(cls: Type[BaseQuantLinear], fmt: FORMAT, dtype) -> int:
    """Effective AUTO rank for one candidate at the requested activation dtype.

    ``CONSTRAINTS.formats`` is a dtype-independent rank. A kernel may lower its
    own rank for a dtype whose path is a slow fallback. Test doubles that only
    declare ``CONSTRAINTS.formats`` keep working through the fallback.
    """

    resolver = getattr(cls, "auto_select_priority", None)
    if resolver is not None:
        return resolver(fmt, dtype)
    formats = getattr(getattr(cls, "CONSTRAINTS", None), "formats", None) or {}
    return formats.get(fmt, 0)


def _portable_fallback_candidates(
    quant_method: METHOD,
    fmt: FORMAT,
    families,
    dtype: Optional[torch.dtype] = None,
) -> List[Type[BaseQuantLinear]]:
    """Return declared explicit-only readers for one layout and target.

    Some checkpoint layouts have no AUTO-eligible kernel for a device family:
    the native kernel is CUDA-only and the portable reader is priority 0 so it
    cannot change AUTO order. When AUTO resolves nothing for those target
    families, the ``PORTABLE_FALLBACK`` kernel keeps loading and in-session
    inference possible instead of raising ``No valid quant linear`` (issues
    #4554 and #5109).

    ``families`` is the set of device families the target resolves to; a
    reader is eligible only when it declares every one of them, so a CPU-only
    reader never serves a ROCm placement.

    Candidates are sorted by their effective AUTO rank with a stable sort, so
    equal-ranked readers retain deterministic registry order.
    """

    candidates = []
    for cls in _registry_kernel_classes():
        # ``PORTABLE_CPU_FALLBACK`` is the pre-#5109 spelling, kept because the
        # GEMV reader still only serves CPU targets.
        if not ((KERNEL_TRAIT.PORTABLE_FALLBACK in getattr(cls, "TRAITS", ()))
                or getattr(cls, "PORTABLE_CPU_FALLBACK", False)):
            continue
        if not _declares_method(cls, quant_method):
            continue
        if not _declares_format(cls, fmt):
            continue
        devices = set(cls.CONSTRAINTS.devices or ())
        if DEVICE.ALL not in devices and not families.issubset(devices):
            continue
        candidates.append(cls)
    candidates.sort(
        key=lambda cls: _auto_select_priority(cls, fmt, dtype),
        reverse=True,
    )
    return candidates


def _portable_fallback(
    quant_method: METHOD,
    fmt: FORMAT,
    families,
) -> Optional[Type[BaseQuantLinear]]:
    """Return the highest-priority declared fallback reader, if any."""

    candidates = _portable_fallback_candidates(quant_method, fmt, families)
    return candidates[0] if candidates else None


def _dynamic_bits_supported(kernel: Type[BaseQuantLinear], bits: int, dynamic) -> bool:
    """Return whether ``kernel`` declares support for every dynamic width.

    Mirrors ``BaseQuantLinear._validate_dynamic_bits`` so callers can tell
    whether a per-module width is the only thing the kernel rejects.
    """

    if not dynamic:
        return True
    supported = getattr(getattr(kernel, "CONSTRAINTS", None), "bits", None) or []
    for pattern_dict in dynamic.values():
        width = (pattern_dict or {}).get("bits", bits)
        if len(supported) == 1:
            if width != bits:
                return False
        elif width not in supported:
            return False
    return True


def _default_pack_dtype(quant_method: METHOD, format: FORMAT) -> torch.dtype:
    """Return the default pack dtype for kernel selection.

    GEMV_FAST and llm-awq use int16 words. Tenstorrent block-float and
    plain MXFP4 use uint8 payloads. Keep int32 as the default elsewhere.
    """

    if quant_method == METHOD.AWQ and format in (FORMAT.GEMV_FAST, FORMAT.LLM_AWQ):
        return torch.int16
    if (quant_method, format) in (
        (METHOD.TT_BLOCKFLOAT, FORMAT.TT_BLOCKFLOAT),
        (METHOD.MACAQ, FORMAT.MXFP4),
    ):
        return torch.uint8
    return torch.int32


def select_quant_linear(
        bits,
        group_size: int,
        desc_act: bool,
        sym: bool,
        device: Optional[SelectorDevices],
        backend: BACKEND = BACKEND.AUTO,
        format: FORMAT = FORMAT.GPTQ,
        quant_method: METHOD = METHOD.GPTQ,
        pack: bool = False,
        allow_marlin: bool = True,  # TODO: remove this after marlin padding is fixed
        dynamic=None,
        pack_dtype: Optional[torch.dtype] = None,
        dtype: Optional[torch.dtype] = None,
        multi_select: bool = False, # return all valid kernels
        adapter: Optional[Adapter] = None,
        is_sharded: bool = False,
        cpu_offload: bool = False,
        in_features: Optional[int] = None,
        out_features: Optional[int] = None,
) -> Union[Type[BaseQuantLinear], List[Type[BaseQuantLinear]]]:
    if isinstance(format, str):
        format = FORMAT(format.lower())
    if isinstance(quant_method, str):
        quant_method = METHOD(quant_method.lower())
    if quant_method == METHOD.QESC:
        quant_method = METHOD.GPTQ
    if pack_dtype is None:
        pack_dtype = _default_pack_dtype(quant_method, format)
    backend = normalize_backend(backend, quant_method=quant_method)
    if device is not None:
        if isinstance(device, int):
            device = normalize_device(device)
        else:
            targets = _selector_devices(device)
            assert targets is not None
            _validate_selector_device_families(targets)
            device = targets[0] if len(targets) == 1 else targets

    if quant_method == METHOD.FITQ:
        # FITQ rates are code types, not an integer bit grid: t2p5/t3p5 are
        # 2.5/3.5 bits per weight. Validate the code type and keep the exact
        # rate for the kernel contract instead of rounding it away.
        from ..quantization.config import fitq_code_name

        fitq_code_name(bits)
        concrete_bits = float(bits)
    else:
        concrete_bits = _normalize_quant_bits(bits, format_value=format)
    bits = concrete_bits if quant_method == METHOD.FTQ else quant_bits_width(concrete_bits)
    gguf_qtype = None
    if quant_method == METHOD.GGUF:
        # A GGUF bit width is ambiguous: 4 bits can be Q4_0, Q4_K or IQ4_NL.
        # Resolve the concrete ggml layout so a candidate that only implements
        # a subset of them is rejected during selection, not in its constructor.
        from ..nn_modules.qlinear.gguf import gguf_tensor_qtype

        gguf_qtype = gguf_tensor_qtype(concrete_bits)

    supported_formats = get_backend_to_method_format_mapping().get(quant_method)
    if supported_formats is None:
        raise ValueError(f"Unsupported quantization method: `{quant_method}`")
    if format not in supported_formats:
        raise ValueError(f"Unsupported format: `{format}` for quantization method `{quant_method}`")

    backend = BACKEND.AUTO if backend is None else backend

    trainable = backend == BACKEND.AUTO_TRAINABLE
    marlin_backends = {BACKEND.MARLIN}
    if not allow_marlin and backend in marlin_backends:
        raise ValueError("Marlin kernel selection was disabled by allow_marlin=False.")

    selector_targets = _selector_devices(device) if device is not None else None
    selector_families = (
        {_device_family(target) for target in selector_targets}
        if selector_targets is not None
        else set()
    )

    # HF/optimum load GPTQ/AWQ checkpoints with BACKEND.AUTO, and PEFT or the
    # Trainer may switch the model to training mode afterwards. Prefer a
    # trainable CPU kernel when AUTO has one so a newly added inference-only
    # CPU kernel cannot silently regress fine-tuning again (see #3408). CPU
    # GPTQ/AWQ trainable kernels are also the fast path, so this costs no
    # inference speed. Other methods keep their priority order: GGUF prefers
    # the faster inference-only C++ kernel, and accelerator AUTO selection must
    # stay on Marlin/ExLlama-class kernels.
    prefer_trainable_auto = (
        backend == BACKEND.AUTO
        and not pack
        and quant_method in (METHOD.GPTQ, METHOD.AWQ)
        and selector_families == {DEVICE.CPU}
    )
    auto_inference_only_fallback = None
    # The kernel contract every candidate is validated against.
    contract = {
        "bits": bits,
        "group_size": group_size,
        "desc_act": desc_act,
        "sym": sym,
        "pack_dtype": pack_dtype,
        "dtype": dtype,
        "dynamic": dynamic,
        "trainable": trainable,
        "adapter": adapter,
        "in_features": in_features,
        "out_features": out_features,
    }

    def supports_sharded_load(cls) -> bool:
        return KERNEL_FEATURE.SHARDED_LOAD in cls.SUPPORTS

    def validate_candidate(cls, **kwargs):
        if gguf_qtype is not None and not cls.supports_gguf_qtype(concrete_bits):
            supported = getattr(getattr(cls, "CONSTRAINTS", None), "gguf_qtypes", ())
            return False, NotImplementedError(
                f"{cls.__name__} cannot construct the GGUF `{gguf_qtype}` layout "
                f"(supported: {sorted(supported)}). Select a kernel that supports "
                "this GGUF qtype."
            )
        # A kernel selected for a multi-GPU model must be valid on every target
        # ordinal.  Validate each exact target so device-sensitive kernels query
        # the correct capability rather than the process's current device.
        if cpu_offload:
            # A device map with CPU entries runs `post_init` on the
            # CPU-resident layers; the offload hook only moves them to the execution
            # device for `forward`. A kernel that needs CUDA during
            # `post_init` (Marlin, ExLlamaV2, ...) would load and then fail, so
            # reject it here. The declaration is separate from
            # `CONSTRAINTS.devices`: a CUDA-only forward can still have a
            # CPU-safe `post_init`.
            device_support = getattr(getattr(cls, "CONSTRAINTS", None), "devices", [])
            if (
                DEVICE.ALL not in device_support
                and DEVICE.CPU not in device_support
                and KERNEL_FEATURE.CPU_OFFLOAD not in getattr(cls, "SUPPORTS", ())
            ):
                return False, NotImplementedError(
                    f"{cls} cannot run `post_init` on a CPU-offloaded layer; "
                    "select a portable `*Torch` backend or a kernel that "
                    "declares `KERNEL_FEATURE.CPU_OFFLOAD`."
                )
        if selector_targets is None:
            return validate_quant_linear(cls, **kwargs, device=None)
        last_result = (True, None)
        for target in selector_targets:
            last_result = validate_quant_linear(cls, **kwargs, device=target)
            if not last_result[0]:
                return last_result
        return last_result

    validated_qlinears = []
    # Handle the case where backend is AUTO.
    if backend in [BACKEND.AUTO, BACKEND.AUTO_TRAINABLE]:
        allow_quant_linears = list(get_auto_backend_kernel_mapping()[quant_method].get(format, {}).items())
        if not allow_quant_linears:
            raise ValueError(f"No auto-select kernels found for `{quant_method}` with format `{format}`.")
        # Re-rank for the requested activation dtype: a kernel whose dtype path
        # is a slow fallback (for example ExLlamaV2 reconstructs a dense weight
        # for BF16) must not outrank a native kernel. The sort is stable, so
        # equal ranks keep the declared order.
        allow_quant_linears.sort(
            key=lambda item: _auto_select_priority(item[1], format, dtype),
            reverse=True,
        )

        last_err = None
        global message_logged
        # For multi-select (used by make_quant/create_quant_layer) we test each kernel
        # against the union of resolved quant contracts (base + dynamic). This lets
        # mixed-bitwidth models pick different kernels per layer, e.g. a 4-bit-only
        # kernel for 4-bit dynamic layers while the base bits is 3. For single-select
        # we keep the original base contract with the full dynamic map so callers
        # asking for one representative kernel get a model-wide-compatible answer.
        if multi_select:
            layer_contracts = list(_iter_dynamic_contracts(dynamic, bits, group_size, desc_act, sym, pack_dtype, format))
        for k, cls in allow_quant_linears:
            if not allow_marlin and marlin_backends.intersection(
                get_kernel_backends(cls, quant_method) if getattr(cls.CONSTRAINTS, "backends", ()) else ()
            ):
                if os.environ.get("DEBUG"):
                    log.info(f"skip {k} because Marlin selection is disabled")
                continue
            if (
                DEVICE.ALL not in cls.CONSTRAINTS.devices
                and selector_families
                and not selector_families.intersection(set(cls.CONSTRAINTS.devices))
            ):
                if os.environ.get("DEBUG"):
                    log.info(f"skip {k} for unsupported device `{device}`")
                continue
            if is_sharded and not supports_sharded_load(cls):
                if os.environ.get("DEBUG"):
                    log.info(f"skip {k} because sharded checkpoints are not supported")
                continue

            validated = False
            contract_err = None
            if multi_select:
                for layer_contract in layer_contracts:
                    validated, contract_err = validate_candidate(
                        cls, **{**contract, **layer_contract, "dynamic": None}
                    )
                    if validated:
                        break
            else:
                validated, contract_err = validate_candidate(cls, **contract)
            if not validated:
                last_err = contract_err
                if os.environ.get("DEBUG"):
                    log.info(f"skip {k} for {str(contract_err)}")
                continue

            if prefer_trainable_auto and KERNEL_FEATURE.TRAINING not in getattr(cls, "SUPPORTS", ()):
                # Keep the first inference-only candidate as a last resort but
                # keep scanning for a kernel that supports training.
                if auto_inference_only_fallback is None:
                    auto_inference_only_fallback = cls
                if not multi_select:
                    if os.environ.get("DEBUG"):
                        log.info(f"skip {k} because AUTO prefers a trainable CPU kernel")
                    continue

            if not pack or _supports_pack_api(cls):
                log.info(f"{'Packing ' if pack else ''}Kernel: Auto-selection: adding candidate `{cls.__name__}`")
                validated_qlinears.append(cls)
                if not multi_select:
                    log.info(f"Kernel: selected -> `{cls.__name__}`.")
                    return cls

        if prefer_trainable_auto and multi_select:
            # Preserve the validated priority order but surface trainable
            # kernels first so per-module loaders pick one that can be
            # fine-tuned.
            validated_qlinears.sort(
                key=lambda cls: KERNEL_FEATURE.TRAINING not in getattr(cls, "SUPPORTS", ())
            )

        if len(validated_qlinears) == 0:
            if auto_inference_only_fallback is not None:
                log.info(
                    "Kernel: AUTO found no trainable CPU kernel; selected "
                    f"inference-only `{auto_inference_only_fallback.__name__}`. "
                    "Reload with a trainable backend before fine-tuning."
                )
                return auto_inference_only_fallback
            portable_candidates = (
                _portable_fallback_candidates(
                    quant_method,
                    format,
                    selector_families,
                    dtype=dtype,
                )
                if selector_families
                else []
            )
            portable_failures = []
            for portable in portable_candidates:
                portable_ok, portable_err = validate_candidate(portable, **contract)
                if portable_ok:
                    log.info(
                        f"Kernel: AUTO has no kernel for `{format}` on `{sorted(f.value for f in selector_families)}`; "
                        f"selected portable fallback `{portable.__name__}`."
                    )
                    return [portable] if multi_select else portable
                portable_failures.append((portable, portable_err))
            if portable_failures:
                details = []
                for portable, portable_err in portable_failures:
                    if portable_err is None:
                        details.append(f"{portable.__name__} rejected validation")
                    else:
                        details.append(
                            f"{portable.__name__} raised {type(portable_err).__name__}: {portable_err}"
                        )
                families = ", ".join(sorted(family.value for family in selector_families))
                portable_error = ValueError(
                    f"No portable fallback passed validation for `{format}` on `[{families}]`. "
                    f"Checked: {'; '.join(details)}."
                )
                last_portable_err = portable_failures[-1][1]
                if last_portable_err is None:
                    raise portable_error
                raise portable_error from last_portable_err
            if last_err:
                raise last_err
            raise ValueError("No valid quant linear")

        return validated_qlinears

    # TODO check AWQ format supports BACKEND

    # Handle the case where backend is not AUTO.
    qlinear = get_kernel_for_backend(backend, quant_method, format)

    if is_sharded and not supports_sharded_load(qlinear):
        raise ValueError(f"Selected backend `{backend}` with kernel `{qlinear.__name__}` does not support sharded checkpoints.")

    # AWQ resolves the pack kernel per module
    # (`AWQProcessor._resolve_qlinear_kernel`): a module whose `dynamic` width
    # the native CUDA GEMM kernel cannot unpack is packed with the portable
    # `AwqTorchLinear` instead. The model-wide candidate is only the default for
    # the modules that do match it, so it must be validated against the global
    # width and not against a per-module width it will never pack (#5408).
    # GEMV/GEMV_FAST have no such per-module width fallback and stay gated.
    gate_dynamic = dynamic
    if (
        pack
        and quant_method == METHOD.AWQ
        and format == FORMAT.GEMM
        and not _dynamic_bits_supported(qlinear, bits, dynamic)
    ):
        gate_dynamic = None

    validate, err = validate_candidate(qlinear, **{**contract, "dynamic": gate_dynamic})

    log.info(f"{'Packing ' if pack else ''}Kernel: selected: `{qlinear.__name__}`")
    if not validate:
        raise ValueError(err)

    if pack:
        if not _supports_pack_api(qlinear):
            raise ValueError(
                f"Selected backend `{backend}` with kernel `{qlinear.__name__}` cannot pack quantized weights for format `{format}`."
            )

    if multi_select:
        return [qlinear]
    return qlinear


# ``from gptqmodel.utils.importer import *`` used to export every public module
# global (there was no ``__all__``). Keep that surface, plus the two names that
# now resolve through ``__getattr__``.
__all__ = sorted(
    {name for name in globals() if not name.startswith("_")} | set(_LAZY_EXPORTS)
)
