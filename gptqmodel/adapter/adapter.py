# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

import numbers
import os
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Dict, Hashable, Iterable, List, Optional, Tuple, Union

import pcre
import torch

from gptqmodel.utils.safe import safetensors_load_file

from ..utils.logger import setup_logger
from ..utils.torch import dynamo_is_compiling
from .peft import LoraConfig
from .remote import resolve_checkpoint_adapter_path, resolve_path, validate_remote_pin
from .targeting import module_matches_targets_with_aliases, module_name_candidates


log = setup_logger()
LORA_MERGED_WEIGHT_PATHS = [None, ""]
HF_ADAPTER_FILE_NAME = "adapter_model.safetensors"
HF_ADAPTER_CONFIG_FILE_NAME = "adapter_config.json"
HF_ADAPTER_WEIGHT_KEY_PREFIX = "base_model.model."
# The narrowest activation dtype a model can hand ``Lora.apply()``. The fold
# must survive the cast to it, not only the adapter's storage dtype (#5501).
LORA_FOLD_COMPUTE_DTYPE = torch.float16


def _cast_projection_preserving_range(tensor: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
    """Cast ``tensor`` to ``target_dtype`` unless a value overflows or flushes."""

    if tensor.dtype == target_dtype or tensor.is_meta:
        return tensor
    casted = tensor.to(dtype=target_dtype)
    overflowed = torch.isfinite(tensor) & ~torch.isfinite(casted)
    flushed = (casted == 0) & (tensor != 0)
    return tensor if bool((overflowed | flushed).any()) else casted


def _autocast_disabled(device_type: str):
    """Disable ambient autocast for the adapter's chosen compute dtype.

    Like the quantized kernels, the adapter chooses its own precision for
    the forward, including when a projection needs wider arithmetic.
    """

    try:
        active = torch.is_autocast_enabled(device_type)
    except TypeError:  # torch < 2.4 takes no device argument
        active = torch.is_autocast_enabled()
    if not active:
        return nullcontext()
    return torch.autocast(device_type=device_type, enabled=False)


def _local_adapter_generation(path) -> Optional[Tuple]:
    """Return a cheap signature of a local adapter's files.

    An unpinned local adapter is cached by path, but the files can be rewritten
    in place (re-exporting to the same directory). Stat the two artifact files
    so an overwrite starts a new cache entry instead of serving the previous
    tensors (#5423).
    """

    try:
        path = os.fspath(path)
    except TypeError:
        return None
    if not isinstance(path, str) or not os.path.isdir(path):
        return None
    generation = []
    for filename in (HF_ADAPTER_CONFIG_FILE_NAME, HF_ADAPTER_FILE_NAME):
        try:
            stat = os.stat(os.path.join(path, filename))
        except OSError:
            generation.append((filename, None, None, None))
        else:
            generation.append((filename, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size))
    return tuple(generation)


def _rank_pattern_matches(pattern: str, weight_key: str, *, ignore_case: bool = False) -> bool:
    """Return whether one `rank_pattern` key selects `weight_key`.

    This is PEFT's exact rule (``peft.utils.other.get_pattern_key``):
    ``pcre.match(rf"(.*\\.)?({pattern})$", weight_key)``. A bare suffix therefore
    has to start after a dot, so ``q_proj`` matches ``...self_attn.q_proj`` but
    ``1.self_attn.q_proj`` does not match layer 11. The pattern is matched
    exactly as written. Canonical module names are case-sensitive (MPT's
    `Wqkv`, Baichuan's `W_pack`) and regex escapes such as `\\S`, `\\D`, and
    `\\W` are meaningful, so the pattern text is never rewritten.

    `ignore_case` is the explicit legacy-export fallback. It folds only the
    regex engine's case flag; the pattern itself is passed through unchanged,
    so escapes keep their meaning.
    """

    flags = pcre.IGNORECASE if ignore_case else 0
    return pcre.compile(rf"(.*\.)?({pattern})$", flags).match(weight_key) is not None


def _pattern_override_candidates(patterns: Dict[str, object], weight_key: str) -> List[Tuple[str, object]]:
    """List ``(pattern, value)`` in PEFT's precedence order for ``weight_key``.

    Exact, case-sensitive matches come first, in declaration order, because
    that is the order PEFT itself applies. The legacy case-insensitive fallback
    runs only when no pattern matched exactly: trying it per pattern let an
    earlier lowercase rule capture a later rule's canonical mixed-case module
    (`alpha_pattern={"proj": 8, "Proj": 2}` applied 8 to `block.Proj`, #5422).

    The fallback keeps its old reach: it applies only when the pattern or the
    module name is written in lowercase, which is what a legacy GPT-QModel
    export produces. A canonical pattern is never case-folded onto a canonical
    name.
    """

    exact: List[str] = []
    folded: List[str] = []
    for pattern in patterns:
        if _rank_pattern_matches(pattern, weight_key):
            exact.append(pattern)
        elif pattern == pattern.lower() or weight_key == weight_key.lower():
            if _rank_pattern_matches(pattern, weight_key, ignore_case=True):
                folded.append(pattern)
    return [(pattern, patterns[pattern]) for pattern in exact + folded]


# PEFT layouts whose tensors the LoRA forward cannot consume. A checkpoint that
# carries them but no `lora_A`/`lora_B` would attach nothing and run as the bare
# model, so they are rejected by name too (the config `peft_type` check is the
# primary guard; this catches a config that lies or predates the field).
_UNSUPPORTED_PEFT_TENSOR_MARKERS = (
    (".ia3_l", "IA3"),
    (".hada_", "LoHa"),
    (".lokr_", "LoKr"),
    (".oft_blocks", "OFT"),
    (".boft_blocks", "BOFT"),
    (".vera_lambda_", "VeRA"),
    (".lora_E", "AdaLoRA"),
)


def _reject_unsupported_adapter_tensors(weights: Dict[str, torch.Tensor]) -> None:
    """Fail closed on adapter tensors this runtime cannot apply.

    The LoRA path consumes only `lora_A` / `lora_B`. A checkpoint that also
    carries DoRA magnitude vectors, `trainable_token_indices` deltas, trained
    biases, or `modules_to_save` parameters would have those tensors dropped, so
    the adapter would load and run as a different (plain LoRA) model. Rejecting
    them keeps the load honest instead of silently wrong.
    """

    for key in weights:
        for marker, feature in _UNSUPPORTED_PEFT_TENSOR_MARKERS:
            if marker in key:
                raise ValueError(
                    f"Adapter: {feature} adapter tensors are not supported (`{key}`); "
                    "only LoRA `lora_A`/`lora_B` can be loaded"
                )
        if ".lora_embedding_" in key:
            # PEFT writes `lora_embedding_A`/`lora_embedding_B` for
            # `target_modules=["embed_tokens"]`. The runtime attaches only
            # `lora_A`/`lora_B` to linear layers, so the embedding delta used to
            # be dropped and the model ran as the bare checkpoint (#5508).
            raise ValueError(
                "Adapter: LoRA on an embedding layer is not supported "
                f"(`{key}`); PEFT stores those tensors as `lora_embedding_A`/"
                "`lora_embedding_B`, which this runtime cannot apply. Fold the "
                "embedding delta into the base weights, or drop `embed_tokens` "
                "from the adapter targets."
            )
        if ".lora_magnitude_vector" in key:
            raise ValueError(f"Adapter: DoRA is not supported (`lora_magnitude_vector` tensor found: `{key}`)")
        if ".modules_to_save." in key:
            raise ValueError(f"Adapter: `modules_to_save` is not supported (`{key}`)")
        if ".trainable_tokens_delta" in key:
            raise ValueError(
                "Adapter: `trainable_token_indices` is not supported "
                f"(`trainable_tokens_delta` tensor found: `{key}`); "
                "load a plain LoRA adapter or fold the trained token deltas into the base model"
            )
        if key.endswith(".bias"):
            raise ValueError(f"Adapter: adapter bias tensors are not supported (`{key}`)")


def _module_key_matches(weight_name: str, module_key: str) -> bool:
    """Whether ``weight_name`` names the tensor for ``module_key``.

    A tensor key may carry a PEFT prefix (``base_model.model.``), so matching
    the whole key or a dotted suffix is required. A bare ``endswith`` also
    matches sibling modules whose names merely share a suffix (``q_proj`` vs
    ``zq_proj``), which silently bound the wrong projection (#7882).
    """

    return weight_name == module_key or weight_name.endswith(f".{module_key}")


class AdapterCache:
    """Caches loaded adapter configs and tensors by source path."""

    cache: Dict[Hashable, Dict[str, Union[LoraConfig, Dict[str, torch.Tensor]]]] = {}

    @classmethod
    def get(cls, path: Hashable) -> Optional[Tuple[LoraConfig, Dict[str, torch.Tensor]]]:
        """Returns cached adapter config and weights for a path, if present."""

        data = cls.cache.get(path)
        if not data:
            return None
        else:
            return data["config"], data["weights"]

    @classmethod
    def reset(cls):
        """Clears the global adapter cache."""

        log.info("Adapter Cache: Resetting cache")
        cls.cache = {}

    @classmethod
    def add(cls, path: Hashable, config: LoraConfig, weights: Dict[str, torch.Tensor]):
        """Stores adapter config and weight tensors under the source path.

        The cached ``weights`` mapping is the immutable source of truth. A load
        records what it consumed in a separate ``consumed`` set instead of
        deleting entries, because one model load may legitimately consume only a
        subset of the adapter's target modules.
        """

        cls.cache[path] = {"config": config, "weights": weights, "consumed": set()}

    @classmethod
    def consume(cls, path: Hashable, keys: Iterable[str]) -> bool:
        """Record ``keys`` as consumed and report whether the entry is now spent.

        Consumption is recorded, never applied to the cached tensors: a second
        model load of the same adapter must still see every module. The entry is
        released once every cached weight has been consumed by some load.
        """

        data = cls.cache.get(path)
        if not data:
            return False
        consumed = data.setdefault("consumed", set())
        consumed.update(keys)
        return len(consumed) >= len(data.get("weights") or {})

    @classmethod
    def remove(cls, key):
        """Drops cached adapter state for a cache key if it exists."""

        cls.cache.pop(key, None)


class Adapter:
    """Base interface for runtime adapters applied on top of quantized layers."""

    def __init__(self, rank: int = None, path: str = None):
        """Initializes adapter identity and optional source location."""

        self.rank = (
            rank  # rank may be zero, when loading, and rank will be re-populated by loading saved LoraConfig file
        )
        if isinstance(path, os.PathLike):
            path = os.fspath(path)
        self.path = path.strip() if isinstance(path, str) else path
        self._gptqmodel_remote_revision: Optional[str] = None
        self._gptqmodel_remote_sha256: Optional[str] = None
        self._gptqmodel_checkpoint_source: Optional[Tuple[str, str]] = None

    def validate_path(self, local=False):
        """Validates that the configured adapter path matches the expected source type."""

        if not self.path or not isinstance(self.path, str):
            raise ValueError("Adapter: `path` str is required.")

        # path should not be a file but a directory
        if self.path.endswith(".safetensors"):
            raise ValueError(
                f"Adapter: `path` must be a directory path or repo depending if you are saving (directory path) or loading (repo): actual = `{self.path}`"
            )

        if local:
            if self.path.startswith("http"):
                raise ValueError(
                    f"Adapter: `path` str in this context must be a local os path: actual = `{self.path}`."
                )

    # override me
    def apply(self, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        """Applies the adapter contribution to a layer output tensor."""

        pass

    # override me
    def post_init(
        self,
        weight_key: str,
        device: torch.device,
        dtype: Optional[torch.dtype] = None,
        **kwargs,
    ):
        """Loads or finalizes adapter tensors for a specific weight key.

        ``dtype`` is the activation dtype the module will run in. When the bind
        site knows it (a dense ``nn.Linear`` does), the adapter is aligned to it
        once, here, instead of on the first forward (contracts/kernel/
        forward-dtype.md K1/K2).
        """

        pass

    # override me
    def align_forward_dtype(self, dtype: Optional[torch.dtype]) -> None:
        """Aligns adapter tensors to the activation dtype before the first forward.

        A bind site that knows the module dtype calls this through
        ``post_init(dtype=...)``. A quantized linear only learns its activation
        dtype from the model, so ``BaseQModel.optimize`` calls it before tracing
        the compiled first forward (contracts/kernel/forward-dtype.md K1/K2).
        """

        pass

    def targets_module(self, module_name: str) -> bool:
        """Whether this adapter applies to ``module_name``.

        The base adapter has no target metadata, so it keeps the historical
        attach-to-every-module behavior. Subclasses with a PEFT config override
        this to honour ``target_modules`` / ``exclude_modules``.
        """

        return True

    def has_weights(self, module_name: str) -> bool:
        """Whether the adapter source carries A and B tensors for ``module_name``.

        The base adapter has no tensor metadata; subclasses that can inspect
        their source override this. Target matching alone is not enough when a
        PEFT export only contains the layers it transformed.
        """

        return True

    # override me
    def optimize(self):
        """Applies optional backend-specific optimizations after loading."""

        pass

    # override me
    @classmethod
    def name(cls) -> List[str]:
        """Returns the serialized adapter type name."""

        pass

    # override me
    @classmethod
    def parameter_keys(cls) -> [str]:  # name of tensors/parameters in attribute key name
        """Lists tensor attribute names expected on the adapter instance."""

        pass


@dataclass
class Lora(Adapter):
    """LoRA adapter implementation backed by A/B projection matrices."""

    def __init__(self, rank: int, path: str = None, lora_A: torch.Tensor = None, lora_B: torch.Tensor = None):
        """Initializes the adapter with optional preloaded LoRA matrices."""

        super().__init__(rank, path)

        self.lora_A = lora_A
        self.lora_B = lora_B
        self.lora_scale = 1.0
        # Whether ``lora_scale`` was multiplied into ``lora_B`` at load time.
        # ``apply()`` multiplies the product when it was not.
        self._lora_scale_folded = True
        #: Activation dtype fixed at bind time (`None` until the first forward).
        self._forward_dtype: Optional[torch.dtype] = None
        # Locked projection dtypes; may stay wider than ``_forward_dtype`` when
        # narrowing would overflow or flush a finite nonzero entry.
        self._lora_a_dtype: Optional[torch.dtype] = None
        self._lora_b_dtype: Optional[torch.dtype] = None
        self._lora_config: Optional[LoraConfig] = None

    @classmethod
    def name(cls) -> str:
        """Returns the canonical adapter type used in serialized configs."""

        return "lora"

    @classmethod
    def parameter_keys(cls) -> List[str]:
        """Lists the tensor attributes that store the LoRA projection weights."""

        return ["lora_A", "lora_B"]

    def optimize(self, backend: str = "inductor", mode: str = None, fullgraph: bool = False):
        """Reserved hook for compiling the adapter path when enabled.

        The per-call dtype cast that made this unsafe is gone (see
        ``_align_forward_dtype``), but compiling here is not wired up yet:
        ``TorchLinear.post_init`` calls ``optimize()`` for every module, so
        flipping this on would compile one adapter per layer at load time. That
        is a measured decision, not part of the dtype-contract fix.
        """

        pass

    def apply(self, x: torch.Tensor, out: torch.Tensor, *, coefficient: float = 1.0) -> torch.Tensor:
        """Add one LoRA update, scaling only the update after PEFT scaling."""

        if x.is_meta:
            # Shells can run before the adapter weights are bound. For bound
            # adapters, use temporary metadata tensors without changing the weights.
            if self.lora_A is None or self.lora_B is None:
                return out
            lora_a = self.lora_A.to(x)
            lora_b = self.lora_B.to(x)
            autocast = nullcontext()
            compute_dtype = x.dtype
        else:
            self._align_forward_dtype(x)
            lora_a = self.lora_A
            lora_b = self.lora_B
            autocast = _autocast_disabled(x.device.type)
            compute_dtype = torch.promote_types(
                torch.promote_types(x.dtype, lora_a.dtype),
                torch.promote_types(lora_b.dtype, out.dtype),
            )
            if compute_dtype in (torch.float16, torch.bfloat16):
                compute_dtype = torch.float32

        with autocast:
            # A wide GEMM output keeps both projections away from FP16
            # overflow without expanding the first GEMM's input operands.
            if (
                x.is_cuda
                and x.ndim == 2
                and x.dtype == lora_a.dtype
                and x.dtype in (torch.float16, torch.bfloat16)
                and compute_dtype == torch.float32
                and not (torch.is_grad_enabled() and (x.requires_grad or lora_a.requires_grad))
            ):
                projection = torch.mm(x, lora_a, out_dtype=torch.float32)
            else:
                projection = x.to(compute_dtype) @ lora_a.to(compute_dtype)

            wide_b = lora_b.to(compute_dtype)
            if (
                not x.is_meta
                and self._lora_scale_folded
                and coefficient == 1.0
                and out.dtype == compute_dtype
                and projection.ndim == wide_b.ndim == 2
                and out.ndim != 0
                and out.shape[-1] == wide_b.shape[-1]
                and out.numel() == projection.shape[0] * wide_b.shape[-1]
            ):
                # The base uses the same flattened row order as the input.
                # Accumulate directly into a new result to avoid a full-size delta.
                return torch.addmm(out.reshape(projection.shape[0], wide_b.shape[-1]), projection, wide_b).reshape(
                    out.shape
                )

            update = projection @ wide_b
            if not self._lora_scale_folded:
                # Preserve the PEFT order when folding the scale into B would
                # overflow or flush a value in the stored adapter dtype (#5426).
                if x.is_meta:
                    update = update * self.lora_scale
                else:
                    update.mul_(self.lora_scale)
            if coefficient != 1.0:
                if x.is_meta:
                    update = update * coefficient
                else:
                    update.mul_(coefficient)

        # Align the flattened adapter update with the base output. TorchLinear
        # flattens the activation but restores the output rank before LoRA, so
        # a vector input yields ``out`` of rank 1 and a singleton outer batch
        # yields a rank-4 ``out`` while the update is rank 2 (#7832). Reshape
        # whenever the two carry the same number of values; kernels that never
        # flatten x already produce matching shapes and are left untouched.
        original_shape = None
        if out.shape != update.shape and out.numel() == update.numel():
            original_shape = out.shape
            out = out.reshape(-1, out.shape[-1])
        if torch.broadcast_shapes(out.shape, update.shape) != out.shape:
            raise RuntimeError("LoRA update would expand the base output shape")
        result_dtype = torch.promote_types(x.dtype, out.dtype)
        if not x.is_meta and update.shape == out.shape:
            # `update` is a fresh tensor owned by this call, so it can absorb
            # the base output in place. This removes the full-size temporary
            # that `out + update` used to allocate before the dtype cast.
            update.add_(out)
            result = update.to(result_dtype)
        else:
            result = out + update
            if not x.is_meta:
                result = result.to(result_dtype)
        return result.view(original_shape) if original_shape is not None else result

    def _set_forward_dtype_lock(self, dtype: torch.dtype) -> None:
        self._lora_a_dtype = self.lora_A.dtype
        self._lora_b_dtype = self.lora_B.dtype
        self._forward_dtype = dtype

    def _align_projections_and_lock(self, dtype: torch.dtype) -> None:
        self.lora_A = _cast_projection_preserving_range(self.lora_A, dtype)
        self.lora_B = _cast_projection_preserving_range(self.lora_B, dtype)
        self._set_forward_dtype_lock(dtype)

    def _align_forward_dtype(self, x: torch.Tensor) -> None:
        """Move the adapter with its module; align the dtype at most once.

        Device moves are allowed by the contract. Dtype changes are not: the
        first forward fixes the activation dtype, and a later call in another
        dtype raises instead of re-casting the projections
        (``contracts/kernel/forward-dtype.md``, K1/K2).
        """

        if x.device != self.lora_A.device:
            self.lora_A = self.lora_A.to(device=x.device)
            self.lora_B = self.lora_B.to(device=x.device)

        # Check the lock before the projection dtype: a manual `.half()` on the
        # projections is a post-forward dtype change too, and comparing against
        # `lora_A.dtype` would let it through.
        if self._forward_dtype is not None:
            if (
                x.dtype == self._forward_dtype
                and self.lora_A.dtype == self._lora_a_dtype
                and self.lora_B.dtype == self._lora_b_dtype
            ):
                return
            raise RuntimeError(
                f"Adapter: LoRA projections are locked to `{self._forward_dtype}` after the "
                f"first forward, but the activation is `{x.dtype}` and the projections are "
                f"`[{self.lora_A.dtype}, {self.lora_B.dtype}]`. Cast the model and its adapter "
                "before the first forward instead of switching dtype later "
                "(contracts/kernel/forward-dtype.md, K1/K2)."
            )

        if x.dtype == self.lora_A.dtype and x.dtype == self.lora_B.dtype:
            # `dynamo_is_compiling()` is per-thread: another thread's compile
            # session must not stop this eager forward from recording the lock
            # (#5427, the same helper ForwardDtypeLockMixin uses).
            if not dynamo_is_compiling():
                self._set_forward_dtype_lock(x.dtype)
            return

        if dynamo_is_compiling():
            raise RuntimeError(
                f"Adapter: cannot align LoRA projections to `{x.dtype}` while tracing. Cast "
                "the adapter to the activation dtype before compiling."
            )

        self._align_projections_and_lock(x.dtype)

    def align_forward_dtype(self, dtype: Optional[torch.dtype]) -> None:
        """Align and lock the projections before the first forward.

        A quantized linear has no activation dtype at bind time, so its adapter
        normally aligns on the first eager forward. ``optimize()`` traces that
        first forward, where the cast is refused (#6109), so the model dtype is
        applied here instead - still before any forward, which keeps K1/K2.
        Repeated calls with the locked dtype are no-ops; a different dtype after
        the lock raises instead of re-casting.
        """

        if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
            return
        if self.lora_A is None or self.lora_B is None:
            return

        if self._forward_dtype is not None:
            if (
                dtype == self._forward_dtype
                and self.lora_A.dtype == self._lora_a_dtype
                and self.lora_B.dtype == self._lora_b_dtype
            ):
                return
            raise RuntimeError(
                f"Adapter: LoRA projections are locked to `{self._forward_dtype}` after the "
                f"first forward, but the requested activation dtype is `{dtype}` and the "
                f"projections are `[{self.lora_A.dtype}, {self.lora_B.dtype}]`. Cast the "
                "model and its adapter before the first forward instead of switching dtype "
                "later (contracts/kernel/forward-dtype.md, K1/K2)."
            )

        self._align_projections_and_lock(dtype)

    def _resolve_source(self) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        """Resolve the adapter source path and its explicit remote pin."""

        if self._gptqmodel_checkpoint_source is not None:
            checkpoint_path, manifest_path = self._gptqmodel_checkpoint_source
            self.path = resolve_checkpoint_adapter_path(manifest_path, checkpoint_path)

        remote_revision = getattr(self, "_gptqmodel_remote_revision", None)
        remote_sha256 = getattr(self, "_gptqmodel_remote_sha256", None)
        validate_remote_pin(remote_revision, remote_sha256)
        if remote_revision is None and isinstance(self.path, str) and os.path.isdir(self.path):
            self.path = os.path.abspath(self.path)
        return self.path, remote_revision, remote_sha256

    def _adapter_cache_key(self, path, remote_revision, remote_sha256):
        """Build the cache key, adding a local artifact generation when unpinned.

        Pinned remote sources are immutable, and a non-local path has no files to
        stat, so those keep the historical three-part key.
        """

        if remote_revision is None and remote_sha256 is None:
            generation = _local_adapter_generation(path)
            if generation is not None:
                return (path, None, None, generation)
        return (path, remote_revision, remote_sha256)

    def _load_adapter(self) -> Tuple[LoraConfig, Dict[str, torch.Tensor]]:
        """Load and cache the adapter config and weights for this source."""

        path, remote_revision, remote_sha256 = self._resolve_source()
        cache_key = self._adapter_cache_key(path, remote_revision, remote_sha256)
        lora_cache = AdapterCache.get(cache_key)
        if lora_cache is None:
            # get lora config
            lora_cfg = LoraConfig.load(
                src=path,
                filename=HF_ADAPTER_CONFIG_FILE_NAME,
                allow_remote=remote_revision is not None,
                revision=remote_revision,
            )
            lora_cfg.gptqmodel_path = path  # hack: save this

            if not isinstance(lora_cfg, LoraConfig):
                raise ValueError(f"Adapter: Expected `LoraConfig` in `{path}`, actual = `{lora_cfg}`")

            lora_path = resolve_path(
                path,
                HF_ADAPTER_FILE_NAME,
                allow_remote=remote_revision is not None,
                revision=remote_revision,
                expected_sha256=remote_sha256,
            )

            # save to adapter cache
            AdapterCache.add(cache_key, lora_cfg, safetensors_load_file(lora_path))

            lora_cache = AdapterCache.get(cache_key)
            assert lora_cache is not None

        lora_cfg, lora_weights = lora_cache
        _reject_unsupported_adapter_tensors(lora_weights)
        self._lora_config = lora_cfg
        return lora_cfg, lora_weights

    def adapter_config(self) -> Optional[LoraConfig]:
        """Return the PEFT config for this adapter, if it has one on disk.

        ``None`` covers adapters whose weights are merged into the model
        (EoRA) and output directories that have not been saved yet. Those keep
        the historical attach-to-every-module behavior.
        """

        if self._lora_config is not None:
            return self._lora_config
        if self.path in LORA_MERGED_WEIGHT_PATHS:
            return None
        path, remote_revision, _ = self._resolve_source()
        if not path or path in LORA_MERGED_WEIGHT_PATHS:
            return None
        if remote_revision is None:
            # A local EoRA output directory (or any adapter that has not been
            # saved yet) has no target list. Do not turn that into a hard error
            # while merely deciding which modules may attach the adapter.
            if not os.path.isdir(path):
                return None
            if not os.path.isfile(os.path.join(path, HF_ADAPTER_CONFIG_FILE_NAME)):
                return None
        lora_cfg, _ = self._load_adapter()
        return lora_cfg

    def targets_module(self, module_name: str) -> bool:
        """Whether this adapter's ``target_modules`` selects ``module_name``."""

        if self.lora_A is not None and self.lora_B is not None:
            # Preloaded merged A/B tensors carry no target list.
            return True
        lora_cfg = self.adapter_config()
        if lora_cfg is None:
            return True
        if module_matches_targets_with_aliases(
            module_name,
            lora_cfg.target_modules,
            lora_cfg.exclude_modules,
        ):
            return True
        # Legacy EoRA exports wrote the target list and tensor keys in lowercase
        # (`wqkv` for `Wqkv`). `has_weights` already accepts that spelling, but
        # this target check is evaluated first and rejected the module. Accept
        # the lowercase spelling only when the adapter's tensor pair confirms
        # it, so canonical PEFT files keep case-sensitive targeting (#5418).
        lowered = module_name.lower()
        if lowered == module_name:
            return False
        if not module_matches_targets_with_aliases(
            lowered,
            lora_cfg.target_modules,
            lora_cfg.exclude_modules,
        ):
            return False
        return self.has_weights(module_name)

    def has_weights(self, module_name: str) -> bool:
        """Whether the adapter source has both A and B tensors for a module."""

        if self.lora_A is not None and self.lora_B is not None:
            return True
        if self.adapter_config() is None:
            return True
        _, lora_weights = self._load_adapter()
        keys = []
        for name in module_name_candidates(module_name):
            for key in (name, name.lower()):
                if key not in keys:
                    keys.append(key)
        for key in keys:
            found_a = any(_module_key_matches(name, f"{key}.lora_A.weight") for name in lora_weights)
            found_b = any(_module_key_matches(name, f"{key}.lora_B.weight") for name in lora_weights)
            if found_a and found_b:
                return True
        return False

    def post_init(
        self,
        weight_key: str,
        device: torch.device,
        lora_A: torch.Tensor = None,
        lora_B: torch.Tensor = None,
        *,
        dtype: Optional[torch.dtype] = None,
    ):
        """Loads, caches, and materializes LoRA tensors for the target module.

        ``dtype`` is the module's activation dtype when the bind site knows it.
        The stored projection dtypes are selected and locked here when known.
        The forward uses wider arithmetic if a projection cannot fit.
        """

        # self.register_buffer("lora_A", lora_A)
        # self.register_buffer("lora_B", lora_B)

        # we need since lora A/B weights may be merged into model tensors and not separate
        if lora_A is not None and lora_B is not None:
            self.lora_A, self.lora_B = lora_A, lora_B
            if dtype is not None:
                self._align_projections_and_lock(dtype)
            return

        lora_cfg, lora_weights = self._load_adapter()
        cache_key = self._adapter_cache_key(
            self.path,
            getattr(self, "_gptqmodel_remote_revision", None),
            getattr(self, "_gptqmodel_remote_sha256", None),
        )
        if self.rank is None:
            self.rank = lora_cfg.r
        elif self.rank != lora_cfg.r:
            raise ValueError(
                f"Adapter: `rank` must match `LoraConfig.r`, expected `{self.rank}`, actual = `{lora_cfg.r}`"
            )

        def _extract_lora(module_key: str):
            suffix_a = f"{module_key}.lora_A.weight"
            suffix_b = f"{module_key}.lora_B.weight"
            found_a = found_b = None
            found_keys = []
            for k, v in lora_weights.items():
                if _module_key_matches(k, suffix_a):
                    found_a = v.T
                    found_keys.append(k)
                elif _module_key_matches(k, suffix_b):
                    found_b = torch.clone(v.T, memory_format=torch.contiguous_format)
                    found_keys.append(k)
            return found_a, found_b, found_keys

        # HF/PEFT safetensors keys are case-sensitive: MPT's `Wqkv` and
        # Baichuan's `W_pack` must match the module name exactly. A native
        # decoder registers the canonical `q`/`v` slot. GPT-QModel's own EoRA
        # export uses those run-time names, but an adapter trained against a
        # Transformers-named model stores `q_proj`/`v_proj`, so try every
        # spelling of this module before giving up (#7845).
        lookup_keys = []
        for name in module_name_candidates(weight_key):
            for key in (name, name.lower()):
                if key not in lookup_keys:
                    lookup_keys.append(key)
        lora_A = lora_B = pop_keys = None
        for lookup_key in lookup_keys:
            candidate_a, candidate_b, candidate_keys = _extract_lora(lookup_key)
            if candidate_a is not None and candidate_b is not None:
                lora_A, lora_B, pop_keys = candidate_a, candidate_b, candidate_keys
                weight_key = lookup_key
                break

        if pop_keys:
            # Record consumption instead of deleting the cached tensors. One
            # model load may legitimately use only a subset of the adapter's
            # target modules, and deleting the rest made the next load of the
            # same adapter fail because those keys were already gone.
            if AdapterCache.consume(cache_key, pop_keys):
                AdapterCache.remove(cache_key)
                log.info("Adapter: Consumed all Lora weights")

        else:
            log.warn(f"Adapter: Lora weights not found for `{weight_key}`")

        assert lora_A is not None and lora_B is not None, (
            f"Adapter: `lora_A` and `lora_B` must both be present in the weights: actual = `{lora_A}` and `{lora_B}`"
        )

        # check for rank override from base config
        self.dynamic_rank_override(lora_cfg=lora_cfg, weight_key=weight_key)
        alpha = self.dynamic_alpha_override(lora_cfg=lora_cfg, weight_key=weight_key)

        # # since loder cache is singleton, we need to reset to None to ci loop tests can pass
        # if len(lora_weights) == 0:
        #     adapter_load_cache = None

        # print(f"Adapter: {self.name()}, loaded lora_A shape: {lora_A.shape}")
        # print(f"Adapter: {self.name()}, loaded lora_B shape: {lora_B.shape}")
        if lora_A.dtype not in [torch.float16, torch.bfloat16] or lora_B.dtype not in [torch.float16, torch.bfloat16]:
            log.warn.once(
                f"Adapter: `lora_A` and `lora_B` tensors should be of dtype = [torch.float16, torch.bfloat16]: actual = `[{lora_A.dtype}, {lora_B.dtype}]`."
            )

        # Try the requested dtype directly to avoid rounding through FP32.
        # Without a hint, FP64 storage may still narrow to FP32 without
        # locking the activation dtype before the first forward.
        if dtype is not None:
            lora_A = _cast_projection_preserving_range(lora_A, dtype)
            lora_B = _cast_projection_preserving_range(lora_B, dtype)
        if dtype != torch.float64:
            if lora_A.dtype == torch.float64:
                lora_A = _cast_projection_preserving_range(lora_A, torch.float32)
            if lora_B.dtype == torch.float64:
                lora_B = _cast_projection_preserving_range(lora_B, torch.float32)
        self.lora_A = lora_A.to(device=device)
        self.lora_B = lora_B.to(device=device)
        if dtype is not None:
            self._set_forward_dtype_lock(dtype)
        else:
            self._forward_dtype = None
            self._lora_a_dtype = None
            self._lora_b_dtype = None
        if self.rank <= 0:
            raise ValueError(f"Adapter: LoRA rank must be positive, actual = `{self.rank}`.")
        if alpha <= 0:
            raise ValueError(f"Adapter: LoRA alpha must be positive, actual = `{alpha}`.")
        self.lora_scale = (
            float(alpha) / float(self.rank) ** 0.5 if lora_cfg.use_rslora else float(alpha) / float(self.rank)
        )
        # `lora_B` is already a private contiguous clone from the immutable
        # adapter cache. Fold the scale once here so every forward uses the
        # PEFT effective scale without adding another multiply, unless the fold
        # would not survive `lora_B`'s storage dtype (#5426).
        self._lora_scale_folded = self._fold_scale_into_b(dtype)

        # print(f"Adapter: lora_A {lora_A.shape}: `{lora_B}`")
        # print(f"Adapter: lora_B {lora_B.shape}: `{lora_B}`")

    def _fold_scale_into_b(self, compute_dtype: Optional[torch.dtype] = None) -> bool:
        """Fold ``lora_scale`` into ``lora_B`` only when that is lossless enough.

        The fold saves one multiply per forward, but it runs in the adapter's
        storage dtype. PEFT multiplies the low-rank product by ``alpha / rank``
        after both projections, so a large ``B`` (or a large scale) can overflow
        FP16 to ``inf`` even though the scaled product with a small activation
        is finite (#5426). Folding can also flush a nonzero element to zero.

        The fold must survive the dtype the module actually runs in. When the
        bind site knows it, ``compute_dtype`` is that dtype; while the
        projections are already stored in it (the normal path now), the check is
        exact. Without a known dtype the conservative
        :data:`LORA_FOLD_COMPUTE_DTYPE` bound is kept, because a value finite
        there is finite in the wider FP32/BF16 activation dtypes a model may
        pick on its first forward (#5426, #5501).

        Returns ``True`` when the scale was folded into ``lora_B``, ``False``
        when ``apply()`` must multiply the product instead.
        """

        scale = float(self.lora_scale)
        if self.lora_B is None or scale == 1.0:
            return True
        with torch.no_grad():
            folded = self.lora_B * scale
            if not bool(torch.isfinite(folded).all()):
                return False
            if bool(((folded == 0) & (self.lora_B != 0)).any()):
                return False
            validation_dtype = compute_dtype or LORA_FOLD_COMPUTE_DTYPE
            if self.lora_B.dtype != validation_dtype:
                # Keep the conservative fold bound when storage is wider.
                narrowed = folded.to(validation_dtype)
                if not bool(torch.isfinite(narrowed).all()):
                    return False
                if bool(((narrowed == 0) & (self.lora_B != 0)).any()):
                    return False
            self.lora_B.mul_(scale)
        return True

    def dynamic_rank_override(self, lora_cfg: LoraConfig, weight_key: str) -> bool:
        """Overrides the adapter rank when the config defines a matching rank pattern."""

        assert lora_cfg.rank_pattern is not None and weight_key is not None
        if lora_cfg.rank_pattern:
            for k, v in lora_cfg.rank_pattern.items():
                assert isinstance(k, str) and isinstance(v, int)
                assert v > 0  # check for invalid rank range
            # Exact case-sensitive matches first, then the legacy fallback; see
            # `_pattern_override_candidates` (#5422).
            for pattern, override in _pattern_override_candidates(lora_cfg.rank_pattern, weight_key):
                self.rank = override
                log.info(
                    f"Adapter: Base Lora `rank` = `{self.rank}` has been overridden by `{pattern}` due to dynamic `LoraConfig.rank_pattern` control."
                )
                return True

        return False

    def dynamic_alpha_override(self, lora_cfg: LoraConfig, weight_key: str) -> float:
        """Resolves the PEFT alpha for this module from `alpha_pattern` or the base config."""

        base_alpha = lora_cfg.lora_alpha
        alpha = base_alpha
        if lora_cfg.alpha_pattern:
            for pattern, override in lora_cfg.alpha_pattern.items():
                # PEFT accepts float alphas in `alpha_pattern`; JSON has no
                # integer type, so `4.0` is a valid export. Reject only values
                # that cannot be a positive scale.
                if not isinstance(pattern, str):
                    raise ValueError(f"Adapter: `alpha_pattern` key must be a string, actual = `{pattern}`.")
                if not isinstance(override, numbers.Real) or float(override) <= 0:
                    raise ValueError(
                        f"Adapter: `alpha_pattern[{pattern!r}]` must be a positive real, actual = `{override}`."
                    )
            # Exact case-sensitive matches first, then the legacy fallback; see
            # `_pattern_override_candidates` (#5422).
            for pattern, override in _pattern_override_candidates(lora_cfg.alpha_pattern, weight_key):
                alpha = float(override)
                log.info(
                    f"Adapter: Base Lora `alpha` = `{base_alpha}` has been overridden by "
                    f"`{pattern}` due to dynamic `LoraConfig.alpha_pattern` control."
                )
                break

        return alpha

    def to_dict(self):
        """Serializes the minimal adapter descriptor used by GPT-QModel."""

        return {
            "name": self.name(),
            "path": self._gptqmodel_checkpoint_source[1] if self._gptqmodel_checkpoint_source else self.path,
            "rank": self.rank,
        }


ADAPTER_MAPPING = {Lora.name(): Lora}


# accept both Adapter cls instance or Dict()
def normalize_adapter(adapter: Union[Dict, Adapter]):
    """Normalizes serialized adapter metadata into a concrete adapter instance."""

    if adapter is None:
        return None

    if isinstance(adapter, Adapter):
        return adapter

    if not isinstance(adapter, Dict):
        raise ValueError("Adapter: Invalid adapter config: `adapter`.")

    # Callers may reuse serialized adapter payloads across retries.
    adapter = dict(adapter)
    adapter_type = adapter.pop("name", None)
    if adapter_type is None:
        raise ValueError(f"Adapter: Invalid adapter class `{adapter_type}`: expected = `{ADAPTER_MAPPING}`.")

    adapterCls = ADAPTER_MAPPING.get(adapter_type)
    if adapterCls is None:
        raise ValueError(
            f"Adapter: Compatible adapters include `{ADAPTER_MAPPING.keys()}`: actual `{(adapter_type)}`."
        )

    # Serialized manifests are data-only: never allow non-tensor adapter weights.
    for tensor_key in adapterCls.parameter_keys() or []:
        if adapter.get(tensor_key) is not None and not isinstance(adapter[tensor_key], torch.Tensor):
            raise ValueError(f"Adapter: Invalid adapter config: `{adapter}`.")

    try:
        adapterInstance = adapterCls(**adapter)
    except Exception:
        raise ValueError(f"Adapter: Invalid adapter config: `{adapter}`.")

    return adapterInstance
