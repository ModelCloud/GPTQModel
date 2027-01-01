# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned model base for every port.

This replaces the framework model base as the class ports inherit. It owns the
construction/initialization contract: config storage, ``post_init`` weight
initialization, tied-weight resolution, embedding accessors, device/dtype
introspection and the loss dispatch. Checkpoint load/save live in
``runtime.checkpoint_io``, the package-owned boundary module.
"""

from __future__ import annotations

import inspect
import sys
from itertools import cycle
from typing import Callable

import pcre
import torch
from torch import nn

from gptqmodel.capabilities import ATTN

from ..rope_parameters import ROPE_INIT_FUNCTIONS
from .attention import ALL_ATTN_FUNCTIONS, attn_backend_name, resolve_attention
from .generation import CompileConfig, GenerationConfig
from .loss import LOSS_MAPPING
from .output_capturing import _CAN_RECORD_REGISTRY


def _initialize(tensor: torch.Tensor, op, *args, **kwargs) -> None:
    """Apply ``op`` to ``tensor`` unless the checkpoint already filled it."""
    if getattr(tensor, "_is_hf_initialized", False):
        return
    with torch.no_grad():
        op(tensor, *args, **kwargs)


class _ParallelPlanMixin:
    """Package-owned parallel-plan storage for the model base.

    Ports declare ``_tp_plan`` / ``_ep_plan`` / ``_pp_plan`` / ``_fsdp_plan``
    (or config ``base_model_*_plan`` fields); ``post_init`` collects them onto
    the instance so a distributed loader can consume them. Applying the plans
    stays with the loader boundary.
    """

    _device_mesh = None
    _is_distributed_loading_by_transformers = False
    _mesh_manager = None
    _tp_plan = None
    _ep_plan = None
    _pp_plan = None
    _fsdp_plan = None
    _tp_size = None
    _fsdp_size = None

    @property
    def is_distributed_loading_by_transformers(self) -> bool:
        return self._is_distributed_loading_by_transformers

    def init_parallel_plans(self) -> None:
        model_cls = type(self)
        self._tp_plan = dict(getattr(model_cls, "_tp_plan", None) or {})
        self._ep_plan = dict(getattr(model_cls, "_ep_plan", None) or {})
        self._pp_plan = dict(getattr(model_cls, "_pp_plan", None) or {})
        self._fsdp_plan = dict(getattr(model_cls, "_fsdp_plan", None) or {})

        if self.base_model is self:
            self._pp_plan.update(self.config.base_model_pp_plan or {})
            self._tp_plan.update(self.config.base_model_tp_plan or {})
            self._ep_plan.update(self.config.base_model_ep_plan or {})
            self._fsdp_plan.update(self.config.base_model_fsdp_plan or {})
            if self._tp_plan and isinstance(getattr(self, "embed_tokens", None), nn.Embedding):
                self._tp_plan = {"embed_tokens": "embedding_rowwise", **self._tp_plan}

        for name, module in self.named_children():
            if plan := getattr(module, "_ep_plan", None):
                self._ep_plan.update({f"{name}.{k}": v for k, v in plan.copy().items()})
            if plan := getattr(module, "_tp_plan", None):
                self._tp_plan.update({f"{name}.{k}": v for k, v in plan.copy().items()})
            if plan := getattr(module, "_pp_plan", None):
                self._pp_plan.update({f"{name}.{k}": v for k, v in plan.copy().items()})
            if plan := getattr(module, "_fsdp_plan", None):
                self._fsdp_plan.update({f"{name}.{k}": v for k, v in plan.copy().items()})

    @property
    def tp_plan(self) -> dict[str, str]:
        return self._tp_plan

    @tp_plan.setter
    def tp_plan(self, plan: dict[str, str] | None):
        self._tp_plan = {} if plan is None else plan

    @property
    def ep_plan(self) -> dict[str, str]:
        return self._ep_plan

    @ep_plan.setter
    def ep_plan(self, plan: dict[str, str] | None):
        self._ep_plan = {} if plan is None else plan

    @property
    def fsdp_plan(self) -> dict[str, str]:
        return self._fsdp_plan

    @fsdp_plan.setter
    def fsdp_plan(self, plan: dict[str, str] | None):
        self._fsdp_plan = {} if plan is None else plan

    @property
    def pp_plan(self) -> dict[str, tuple[str, str]]:
        return self._pp_plan

    @pp_plan.setter
    def pp_plan(self, plan: dict[str, tuple[str, str]] | None):
        self._pp_plan = {} if plan is None else plan


class ModelBase(_ParallelPlanMixin, nn.Module):
    """Minimal package-owned model base used by all ports."""

    config_class = None
    base_model_prefix = "model"
    main_input_name = "input_ids"
    input_modalities = "text"
    _input_embed_layer = "token_embedding"
    _INPUT_EMBEDDING_LEGACY_NAMES = ("embeddings",)
    generation_config_class = GenerationConfig
    _supports_sdpa = False
    _supports_flash_attn = False
    _supports_flex_attn = False
    _supports_attention_backend = False
    _is_stateful = False
    supports_gradient_checkpointing = False
    _can_record_outputs = {}
    _no_split_modules = None
    _skip_keys_device_placement = None
    _keep_in_fp32_modules = None
    _keep_in_fp32_modules_strict = None
    _tied_weights_keys = None
    _keys_to_ignore_on_load_missing = None
    _keys_to_ignore_on_load_unexpected = None
    _keys_to_ignore_on_save = None

    def __init__(self, config, *inputs, **kwargs):
        nn.Module.__init__(self)
        self.config = config
        self.name_or_path = getattr(config, "name_or_path", "")
        self.kernel_config = None
        self.warnings_issued = {}

        requested_attn = config.resolved_attn
        attn = self._check_and_adjust_attn_implementation(requested_attn, is_init_check=True)
        if attn != requested_attn:
            # Composite configs apply scalar writes recursively. Let each child resolve its own backend.
            if config.sub_configs:
                config.bind_attention(attn)
            else:
                config.resolved_attn = attn
        if config._experts_implementation is None:
            config._experts_implementation_internal = (
                "grouped_mm" if self._can_set_experts_implementation() else "eager"
            )

        candidates = [name for name in LOSS_MAPPING if name in type(self).__name__]
        self.loss_type = max(candidates, key=len) if candidates else None
        if self.can_generate():
            try:
                self.generation_config = self.generation_config_class.from_model_config(config)
            except NotImplementedError:
                self.generation_config = self.generation_config_class()
        _CAN_RECORD_REGISTRY[self] = self._can_record_outputs

    @classmethod
    def can_generate(cls) -> bool:
        """Detect inherited generation capabilities independently of the model name."""
        return callable(getattr(cls, "generate", None)) or callable(getattr(cls, "prepare_inputs_for_generation", None))

    @classmethod
    def is_remote_code(cls) -> bool:
        return False

    @classmethod
    def is_custom_code(cls) -> bool:
        return True

    @classmethod
    def _can_set_experts_implementation(cls) -> bool:
        """Mirror the framework 5.26 source heuristic for dynamic expert dispatch."""
        cached = getattr(cls, "_can_set_experts_implementation_cached_value", None)
        if isinstance(cached, bool):
            return cached
        class_module = sys.modules.get(cls.__module__)
        if class_module is None:
            return False
        try:
            code = inspect.getsource(class_module)
        except (OSError, TypeError):
            return False
        can_set = "@use_experts_implementation" in code
        cls._can_set_experts_implementation_cached_value = can_set
        return can_set

    @classmethod
    def _can_set_attn_implementation(cls) -> bool:
        cached = getattr(cls, "_can_set_attn_implementation_cached_value", None)
        return cached if isinstance(cached, bool) else True

    def get_experts_implementation(self) -> dict[str, str | None]:
        implementations = {"": self.config._experts_implementation}
        for key in self.config.sub_configs:
            subconfig = getattr(self.config, key, None)
            if subconfig is not None:
                implementations[key] = subconfig._experts_implementation
        return implementations

    def set_experts_implementation(self, experts_implementation: str | dict) -> None:
        self.config._experts_implementation = experts_implementation

    def get_attn_implementation(self) -> dict[str, str | None]:
        implementations = {"": self.config.resolved_attn}
        for key in self.config.sub_configs:
            subconfig = getattr(self.config, key, None)
            if subconfig is not None:
                implementations[key] = subconfig.resolved_attn
        return implementations

    def _apply_local_attn_implementation(self, implementation: str) -> None:
        """Update any layers that cache their own attention backend outside ``self.config``."""

    def _attn_implementation_owners(
        self,
    ) -> tuple[
        dict[str, tuple[list[ModelBase], list[object]]],
        dict[int, list[tuple[str, ModelBase]]],
        dict[int, list[tuple[str, object]]],
    ]:
        """Map component paths and sub-config keys to live owners and configs."""
        named_models: dict[str, ModelBase] = {}
        config_to_models: dict[int, list[tuple[str, ModelBase]]] = {}
        owner_map: dict[str, tuple[list[ModelBase], list[object]]] = {}
        for path, module in self.named_modules():
            if not isinstance(module, ModelBase):
                continue
            named_models[path] = module
            config_to_models.setdefault(id(module.config), []).append((path, module))
            owner_map[path] = ([module], [module.config])

        derived_subconfigs: dict[int, list[tuple[str, object]]] = {}
        subconfig_to_derived: dict[int, tuple[list[ModelBase], list[object]]] = {}
        seen_derived_links: set[tuple[int, int]] = set()
        for mod_path, mod in named_models.items():
            for key in mod.config.sub_configs:
                subconfig = getattr(mod.config, key, None)
                if subconfig is None or id(subconfig) in config_to_models:
                    continue
                child_path = f"{mod_path}.{key}" if mod_path else key
                derived = named_models.get(child_path)
                if derived is None and mod.base_model is not mod and mod.base_model_prefix:
                    prefixed = (
                        f"{mod_path}.{mod.base_model_prefix}.{key}"
                        if mod_path
                        else f"{mod.base_model_prefix}.{key}"
                    )
                    derived = named_models.get(prefixed)
                if derived is not None:
                    link = (id(derived.config), id(subconfig))
                    if link not in seen_derived_links:
                        seen_derived_links.add(link)
                        derived_subconfigs.setdefault(id(derived.config), []).append((key, subconfig))
                    owners_list, configs_list = subconfig_to_derived.setdefault(
                        id(subconfig), ([], [subconfig])
                    )
                    if all(owner is not derived for owner in owners_list):
                        owners_list.append(derived)
                    if all(cfg is not derived.config for cfg in configs_list):
                        configs_list.insert(len(configs_list) - 1, derived.config)

        for key in self.config.sub_configs:
            subconfig = getattr(self.config, key, None)
            if subconfig is None:
                continue
            direct = config_to_models.get(id(subconfig))
            if direct:
                owner_map[key] = ([mod for _, mod in direct], [subconfig])
                continue
            derived_entry = subconfig_to_derived.get(id(subconfig))
            if derived_entry is not None:
                owner_map[key] = (list(derived_entry[0]), list(derived_entry[1]))
            else:
                owner_map[key] = ([self], [subconfig])
        return owner_map, config_to_models, derived_subconfigs

    def _sync_derived_subconfig_attn(self) -> None:
        """Keep detached sub-configs aligned with derived child models after construction."""
        if not self.config.sub_configs:
            return
        _, config_to_models, derived_subconfigs = self._attn_implementation_owners()
        for derived_cfg_id, pairs in derived_subconfigs.items():
            owners = config_to_models.get(derived_cfg_id)
            if not owners:
                continue
            effective = owners[0][1].config.resolved_attn
            for _, subconfig in pairs:
                subconfig.bind_attention(effective)

    @staticmethod
    def _validate_component_attn(
        owner: ModelBase, path: str, value: str | None, *, allow_all_kernels: bool
    ) -> str:
        try:
            return owner._check_and_adjust_attn_implementation(
                value, is_init_check=False, allow_all_kernels=allow_all_kernels
            )
        except ValueError as err:
            label = path or "root"
            raise ValueError(f"{err} (component {label!r})") from err

    @staticmethod
    def _record_attn_config(
        planned: dict[int, tuple[str, object, str]],
        cfg: object,
        path: str,
        resolved: str,
    ) -> None:
        cfg_id = id(cfg)
        existing = planned.get(cfg_id)
        if existing is not None and existing[2] != resolved:
            prev_path, _, prev_resolved = existing
            prev_label = prev_path or "root"
            label = path or "root"
            raise ValueError(
                f"Conflicting attention implementations for shared config at "
                f"{prev_label!r} ({prev_resolved!r}) and {label!r} ({resolved!r})."
            )
        planned[cfg_id] = (path, cfg, resolved)

    def _plan_attn_entry(
        self,
        planned_configs: dict[int, tuple[str, object, str]],
        path: str,
        owners: list[ModelBase],
        configs: list[object],
        value: str | None,
        *,
        allow_all_kernels: bool,
    ) -> None:
        if isinstance(value, ATTN):
            value = None if value is ATTN.AUTO else value.value
        resolved_values = [
            self._validate_component_attn(
                owner, path, value, allow_all_kernels=allow_all_kernels
            )
            for owner in owners
        ]
        resolved = resolved_values[0]
        if any(item != resolved for item in resolved_values[1:]):
            label = path or "root"
            raise ValueError(
                f"Conflicting resolved attention implementations for shared component "
                f"{label!r}: {resolved_values!r}."
            )
        for cfg in configs:
            self._record_attn_config(planned_configs, cfg, path, resolved)

    def _collect_attn_requests(
        self,
        attn_implementation: str | dict | None,
        *,
        allow_all_kernels: bool,
        prefix: str,
        planned_configs: dict[int, tuple[str, object, str]],
        owner_map: dict[str, tuple[list[ModelBase], list[object]]] | None = None,
    ) -> None:
        if owner_map is None:
            owner_map, _, _ = self._attn_implementation_owners()
        if not isinstance(attn_implementation, dict):
            for rel_path, (owners, configs) in owner_map.items():
                full_path = f"{prefix}.{rel_path}" if prefix and rel_path else (prefix or rel_path)
                self._plan_attn_entry(
                    planned_configs,
                    full_path,
                    owners,
                    configs,
                    attn_implementation,
                    allow_all_kernels=allow_all_kernels,
                )
            return

        for key, value in attn_implementation.items():
            if not isinstance(key, str):
                raise ValueError(
                    f"Attention implementation component keys must be strings, got {key!r}."
                )
            full_path = f"{prefix}.{key}" if prefix and key else (prefix or key)
            if key not in owner_map:
                raise ValueError(
                    f"Unknown attention implementation component path {full_path!r}."
                )
            owners, configs = owner_map[key]
            if len(owners) == 1 and owners[0] is not self:
                if isinstance(value, dict) and not value:
                    continue
                owners[0]._collect_attn_requests(
                    value,
                    allow_all_kernels=allow_all_kernels,
                    prefix=full_path,
                    planned_configs=planned_configs,
                )
                continue
            if isinstance(value, dict):
                seen_dicts: set[int] = set()
                while isinstance(value, dict) and set(value.keys()) == {""}:
                    if id(value) in seen_dicts:
                        label = full_path or "root"
                        raise ValueError(
                            f"Cyclic attention implementation mapping for component {label!r}."
                        )
                    seen_dicts.add(id(value))
                    value = value[""]
                if isinstance(value, dict):
                    if not value:
                        continue
                    label = full_path or "root"
                    raise ValueError(
                        f"Nested component mapping is unsupported for path {label!r}: "
                        f"{sorted(value.keys(), key=repr)!r}."
                    )
            self._plan_attn_entry(
                planned_configs,
                full_path,
                owners,
                configs,
                value,
                allow_all_kernels=allow_all_kernels,
            )

    def set_attn_implementation(
        self, attn_implementation: ATTN | str | dict | None, allow_all_kernels: bool = False
    ) -> None:
        """Switch the attention backend on this model and its nested submodels.

        A scalar targets every registered component and resolves ``None`` per
        owner. A mapping targets named component paths or sub-config keys (with
        ``""`` targeting the root) while preserving omitted settings. All paths
        are validated and checked for shared-config conflicts before any config
        or layer backend is mutated.
        """
        owner_map, config_to_models, derived_subconfigs = self._attn_implementation_owners()
        planned_configs: dict[int, tuple[str, object, str]] = {}
        self._collect_attn_requests(
            attn_implementation,
            allow_all_kernels=allow_all_kernels,
            prefix="",
            planned_configs=planned_configs,
            owner_map=owner_map,
        )
        for cfg_id, (req_path, _, resolved) in list(planned_configs.items()):
            for sub_key, subconfig in derived_subconfigs.get(cfg_id, ()):
                self._record_attn_config(planned_configs, subconfig, req_path or sub_key, resolved)

        planned_modules: dict[int, tuple[ModelBase, str]] = {}
        for cfg_id, (req_path, _, resolved) in planned_configs.items():
            for mod_path, module in config_to_models.get(cfg_id, ()):
                checked = self._validate_component_attn(
                    module, mod_path, resolved, allow_all_kernels=allow_all_kernels
                )
                if checked != resolved:
                    req_label = req_path or "root"
                    mod_label = mod_path or "root"
                    raise ValueError(
                        f"Conflicting attention implementations for shared config at "
                        f"{req_label!r} ({resolved!r}) and {mod_label!r} ({checked!r})."
                    )
                planned_modules[id(module)] = (module, resolved)

        # Resolve every callable before publishing any part of the switch.
        bindings = [(cfg, resolve_attention(name)) for _, cfg, name in planned_configs.values()]
        for cfg, plan in bindings:
            cfg.attention_plan = plan
        for module, resolved in planned_modules.values():
            module._apply_local_attn_implementation(resolved)

    def get_encoder(self, modality: str | None = None):
        names = {
            "image": ("vision_tower", "visual", "vision_model", "vision_encoder", "image_tower"),
            "video": ("vision_tower", "visual", "vision_model", "vision_encoder", "image_tower"),
            "audio": ("audio_tower", "audio_encoder", "speech_encoder"),
            None: ("text_encoder", "encoder"),
        }[modality]
        for name in names:
            if hasattr(self, name):
                return getattr(self, name)
        if self.base_model is not self:
            return self.base_model.get_encoder(modality=modality)
        return self

    def get_decoder(self):
        for name in ("language_model", "text_model", "decoder", "text_decoder"):
            if hasattr(self, name):
                return getattr(self, name)
        if self.base_model is not self:
            return self.base_model.get_decoder()
        return self

    def _check_and_adjust_attn_implementation(
        self, attn_implementation, is_init_check: bool = False, allow_all_kernels: bool = False
    ) -> str:
        if attn_implementation is None:
            return "sdpa" if self._supports_sdpa else "eager"
        if not isinstance(attn_implementation, str):
            raise ValueError(f"Unknown attention implementation {attn_implementation!r}.")

        backend = attn_backend_name(attn_implementation)
        if backend != "eager" and (backend not in ALL_ATTN_FUNCTIONS or backend.startswith("paged|")):
            raise ValueError(f"Unknown attention implementation {attn_implementation!r}.")

        if backend.startswith("flash_attention_") and not self._supports_flash_attn:
            version = backend.removeprefix("flash_attention_")
            raise ValueError(
                f"{self.__class__.__name__} does not support Flash Attention {version}. "
                'Use `attn=EagerAttn()` or `attn=SDPAttn()`.'
            )
        if backend == "flex_attention" and not self._supports_flex_attn:
            raise ValueError(
                f"{self.__class__.__name__} does not support flex_attention. "
                'Use `attn=EagerAttn()` or `attn=SDPAttn()`.'
            )
        if backend == "sdpa" and not self._supports_sdpa:
            raise ValueError(
                f"{self.__class__.__name__} does not support scaled_dot_product_attention (sdpa). "
                'Use `attn=EagerAttn()`.'
            )

        return attn_implementation

    def resize_token_embeddings(self, *args, **kwargs):
        from .checkpoint_io import resize_token_embeddings

        return resize_token_embeddings(self, *args, **kwargs)

    def _default_compile_config(self) -> CompileConfig:
        """Build the default ``CompileConfig`` for ``get_compiled_call``.

        Inductor + ``reduce-overhead`` (the ``CompileConfig`` defaults) target
        CUDA. ``torch_tpu`` registers a ``"tpu"`` TorchDynamo backend and
        Neuron registers a ``"neuron"`` backend; route those devices through
        their backend with static shapes.
        """
        if self.device.type in ("tpu", "neuron"):
            return CompileConfig(backend=self.device.type, dynamic=False, mode="default")
        return CompileConfig()

    def get_compiled_call(self, compile_config: CompileConfig | None) -> Callable:
        """Return a ``torch.compile``'d ``__call__`` for the given config."""
        if "llama4" in self.config.model_type:
            return self.__call__
        compile_config = compile_config or self._default_compile_config()
        generation_config = getattr(self, "generation_config", None)
        default_config = getattr(generation_config, "compile_config", None) or self._default_compile_config()
        if (
            not hasattr(self, "_compiled_call")
            or getattr(self, "_last_compile_config", default_config) != compile_config
        ):
            self._last_compile_config = compile_config
            self._compiled_call = torch.compile(self.__call__, **compile_config.to_dict())
        return self._compiled_call

    def activation_checkpointing_enable(
        self, activation_checkpointing_kwargs=None, every_n_layers: int = 1, offload: bool = False
    ) -> None:
        from gptqmodel.utils.checkpointing import enable_activation_checkpointing

        enable_activation_checkpointing(
            self,
            activation_checkpointing_kwargs=activation_checkpointing_kwargs,
            every_n_layers=every_n_layers,
            offload=offload,
        )

    def activation_checkpointing_disable(self) -> None:
        from gptqmodel.utils.checkpointing import disable_activation_checkpointing

        disable_activation_checkpointing(self)

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None, **kwargs) -> None:
        self.activation_checkpointing_enable(
            activation_checkpointing_kwargs=gradient_checkpointing_kwargs, **kwargs
        )

    def gradient_checkpointing_disable(self) -> None:
        self.activation_checkpointing_disable()

    def enable_input_require_grads(self) -> None:
        from gptqmodel.utils.checkpointing import enable_input_require_grads

        enable_input_require_grads(self)

    def disable_input_require_grads(self) -> None:
        from gptqmodel.utils.checkpointing import disable_input_require_grads

        disable_input_require_grads(self)

    @property
    def is_activation_checkpointing(self) -> bool:
        return any(
            hasattr(module, "gradient_checkpointing") and module.gradient_checkpointing
            for module in self.modules()
        )

    @property
    def is_gradient_checkpointing(self) -> bool:
        return self.is_activation_checkpointing

    def post_init(self) -> None:
        """Collect per-model load metadata, then initialize and tie weights."""
        # Mirrors the framework base: publish each model's tensor/expert/FSDP
        # plans onto the top-most model before checkpoint loading. Without this,
        # `from_pretrained(tp_plan=...)` sees a `None` plan.
        self.init_parallel_plans()
        self._sync_derived_subconfig_attn()
        self.all_tied_weights_keys = self.get_expanded_tied_weights_keys(all_submodels=False)
        self._keep_in_fp32_modules = set(self._keep_in_fp32_modules or ())
        self._keep_in_fp32_modules_strict = set(self._keep_in_fp32_modules_strict or ())
        self._no_split_modules = set(self._no_split_modules or ())
        self._skip_keys_device_placement = set(self._skip_keys_device_placement or ())
        self._keys_to_ignore_on_load_unexpected = set(self._keys_to_ignore_on_load_unexpected or ())
        self._keys_to_ignore_on_load_missing = set(self._keys_to_ignore_on_load_missing or ())
        self._keys_to_ignore_on_save = set(self._keys_to_ignore_on_save or ())

        for name, module in self.named_children():
            if tied := getattr(module, "all_tied_weights_keys", None):
                self.all_tied_weights_keys.update({f"{name}.{k}": f"{name}.{v}" for k, v in tied.items()})
            if keep_fp32 := getattr(module, "_keep_in_fp32_modules", None):
                self._keep_in_fp32_modules.update(keep_fp32)
            if keep_fp32_strict := getattr(module, "_keep_in_fp32_modules_strict", None):
                self._keep_in_fp32_modules_strict.update(keep_fp32_strict)
            if no_split := getattr(module, "_no_split_modules", None):
                self._no_split_modules.update(no_split)
            if skip_keys := getattr(module, "_skip_keys_device_placement", None):
                self._skip_keys_device_placement.update(skip_keys)
            if ignore_unexpected := getattr(module, "_keys_to_ignore_on_load_unexpected", None):
                self._keys_to_ignore_on_load_unexpected.update(ignore_unexpected)
            if ignore_missing := getattr(module, "_keys_to_ignore_on_load_missing", None):
                self._keys_to_ignore_on_load_missing.update(ignore_missing)
            if ignore_save := getattr(module, "_keys_to_ignore_on_save", None):
                self._keys_to_ignore_on_save.update({f"{name}.{k}" for k in ignore_save})

        self.init_weights()

    def init_weights(self) -> None:
        """Initialize untrained modules, then tie shared parameters."""
        context_device = torch.tensor([]).device
        default_device = torch.get_default_device()
        construction_device = (
            default_device if context_device == default_device and default_device.type != "cpu" else context_device
        )
        if construction_device.type != "meta":
            self.initialize_weights()
        self.tie_weights(recompute_mapping=False)

    @torch.no_grad()
    def initialize_weights(self) -> None:
        """Dispatch each module's initializer, including nested model bases."""
        self._apply_initializers(self)

    def _apply_initializers(self, module: nn.Module) -> None:
        owner = module if isinstance(module, ModelBase) else self
        for child in module.children():
            owner._apply_initializers(child)
        owner._initialize_weights(module)

    def _init_target_tensors(self, module: nn.Module) -> list[torch.Tensor]:
        """Collect destination parameters and buffers owned by ``module``'s initializer."""
        targets: list[torch.Tensor] = list(module.parameters(recurse=False))
        targets.extend(buffer for buffer in module.buffers(recurse=False) if buffer is not None)
        for attr_path in getattr(module, "_init_target_attrs", ()):
            target = module
            for part in attr_path.split("."):
                target = getattr(target, part, None)
                if target is None:
                    break
            if isinstance(target, torch.Tensor):
                targets.append(target)
            elif isinstance(target, nn.Module):
                targets.extend(target.parameters(recurse=False))
                targets.extend(buffer for buffer in target.buffers(recurse=False) if buffer is not None)
        return targets

    def _initialize_weights(self, module: nn.Module, is_custom_code: bool = True) -> None:
        if getattr(module, "_is_hf_initialized", False):
            return
        targets = self._init_target_tensors(module)
        if is_custom_code and targets and all(
            getattr(tensor, "_is_hf_initialized", False) for tensor in targets
        ):
            module._is_hf_initialized = True
            return
        self._init_weights(module)
        module._is_hf_initialized = True

    def _init_weights(self, module: nn.Module) -> None:
        """Generic initializer for the standard module types."""
        # Mirror the framework's precedence exactly: a present-but-zero
        # ``initializer_range`` falls back to 0.02 rather than staying zero.
        if hasattr(self.config, "initializer_range"):
            std = self.config.initializer_range or 0.02
        elif hasattr(self.config, "init_std"):
            std = self.config.init_std
        elif hasattr(self.config, "initializer_factor"):
            std = self.config.initializer_factor
        else:
            std = getattr(self.config.get_text_config(), "initializer_range", 0.02)

        if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.ConvTranspose1d, nn.ConvTranspose2d)):
            if module.weight is not None:
                _initialize(module.weight, nn.init.normal_, mean=0.0, std=std)
            if module.bias is not None:
                _initialize(module.bias, nn.init.zeros_)
        elif isinstance(module, nn.LSTM):
            for name, param in module.named_parameters():
                if "weight" in name:
                    _initialize(param, nn.init.xavier_uniform_)
                elif "bias" in name:
                    _initialize(param, nn.init.constant_, 0.0)
        elif isinstance(module, nn.Embedding):
            _initialize(module.weight, nn.init.normal_, mean=0.0, std=std)
            if module.padding_idx is not None and not getattr(module.weight, "_is_hf_initialized", False):
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()
        elif isinstance(module, nn.MultiheadAttention):
            if module._qkv_same_embed_dim:
                _initialize(module.in_proj_weight, nn.init.xavier_uniform_)
            else:
                _initialize(module.q_proj_weight, nn.init.xavier_uniform_)
                _initialize(module.k_proj_weight, nn.init.xavier_uniform_)
                _initialize(module.v_proj_weight, nn.init.xavier_uniform_)
            if module.in_proj_bias is not None:
                _initialize(module.in_proj_bias, nn.init.constant_, 0.0)
            if module.out_proj.bias is not None:
                _initialize(module.out_proj.bias, nn.init.constant_, 0.0)
            if module.bias_k is not None:
                _initialize(module.bias_k, nn.init.xavier_normal_)
            if module.bias_v is not None:
                _initialize(module.bias_v, nn.init.xavier_normal_)
        elif (
            isinstance(module, (nn.GroupNorm, nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))
            or "LayerNorm" in type(module).__name__
            or "RMSNorm" in type(module).__name__
        ):
            if getattr(module, "weight", None) is not None:
                _initialize(module.weight, nn.init.ones_)
            if getattr(module, "bias", None) is not None:
                _initialize(module.bias, nn.init.zeros_)
            if getattr(module, "running_mean", None) is not None:
                _initialize(module.running_mean, nn.init.zeros_)
                _initialize(module.running_var, nn.init.ones_)
                _initialize(module.num_batches_tracked, nn.init.zeros_)
        elif (
            "RotaryEmbedding" in type(module).__name__
            and hasattr(module, "rope_type")
            and hasattr(module, "inv_freq")
            and hasattr(module, "original_inv_freq")
        ):
            rope_fn = {
                "axial": getattr(module, "compute_axial_rope_parameters", None),
                "ntk_alpha": getattr(module, "compute_ntk_alpha_rope_parameters", None),
                "default": getattr(module, "compute_default_rope_parameters", None),
                **ROPE_INIT_FUNCTIONS,
            }[module.rope_type]
            buffer_value, _ = rope_fn(module.config)
            _initialize(module.inv_freq, torch.Tensor.copy_, buffer_value)
            _initialize(module.original_inv_freq, torch.Tensor.copy_, buffer_value)

    def get_expanded_tied_weights_keys(self, all_submodels: bool = False) -> dict:
        if all_submodels:
            expanded = {}
            for prefix, submodule in self.named_modules(remove_duplicate=False):
                if isinstance(submodule, ModelBase):
                    keys = submodule.get_expanded_tied_weights_keys(all_submodels=False)
                    if prefix:
                        keys = {f"{prefix}.{k}": f"{prefix}.{v}" for k, v in keys.items()}
                    expanded.update(keys)
            return expanded

        tied_mapping = self._tied_weights_keys
        if not getattr(self.config, "tie_word_embeddings", False) or tied_mapping is None:
            return {}
        common_case = all(
            name.endswith(("weight", "bias")) and name.replace(".", "").replace("_", "").isalnum()
            for name in tied_mapping.keys() | tied_mapping.values()
        )
        if common_case:
            return tied_mapping.copy()

        expanded = {}
        names = {name for name, _ in self.named_parameters(remove_duplicate=False)} | {
            name for name, _ in self.named_buffers(remove_duplicate=False)
        }
        for target, source in tied_mapping.items():
            source_pattern = pcre.escape(source) if source.replace(".", "").replace("_", "").isalnum() else source
            target_pattern = pcre.escape(target) if target.replace(".", "").replace("_", "").isalnum() else target
            sources = sorted(filter(pcre.compile(source_pattern).match, names))
            targets = sorted(filter(pcre.compile(target_pattern).match, names))
            if not sources or not targets or len(targets) % len(sources) != 0:
                raise ValueError(f"Invalid tie_weights_keys mapping {source}:{target}")
            for target_name, source_name in zip(targets, cycle(sources)):
                expanded[target_name] = expanded.get(source_name, source_name)
        return expanded

    def tie_weights(self, missing_keys: set[str] | None = None, recompute_mapping: bool = True) -> None:
        tied_keys = (
            self.get_expanded_tied_weights_keys(all_submodels=True)
            if recompute_mapping
            else self.all_tied_weights_keys
        )
        tied_keys = list(tied_keys.items())
        for index, (target_name, source_name) in enumerate(tied_keys):
            remove_from_missing = True
            if missing_keys is not None:
                source_is_there = source_name not in missing_keys
                target_is_there = target_name not in missing_keys
                if source_is_there and target_is_there:
                    source_param = self.get_parameter_or_buffer(source_name)
                    target_param = self.get_parameter_or_buffer(target_name)
                    if source_param.device.type == "meta" and target_param.device.type == "meta":
                        continue
                    if not torch.equal(source_param, target_param):
                        self.all_tied_weights_keys.pop(target_name, None)
                        continue
                elif not source_is_there and target_is_there:
                    target_name, source_name = source_name, target_name
                elif not source_is_there and not target_is_there:
                    for backup_target, backup_source in tied_keys[index + 1 :]:
                        if backup_source == source_name and backup_target not in missing_keys:
                            source_name = backup_target
                            break
                    else:
                        remove_from_missing = False

            source_param = self.get_parameter_or_buffer(source_name)
            parent_name, _, name = target_name.rpartition(".")
            parent = self.get_submodule(parent_name) if parent_name else self
            setattr(parent, name, source_param)
            self._adjust_bias(parent, source_param)
            if missing_keys is not None and remove_from_missing:
                missing_keys.discard(target_name)

    @staticmethod
    def _adjust_bias(output_embeddings: nn.Module, input_embeddings: nn.Module) -> None:
        bias = getattr(output_embeddings, "bias", None)
        if bias is not None and hasattr(output_embeddings, "weight"):
            weight_shape = output_embeddings.weight.shape
            output_embeddings.bias.data = nn.functional.pad(
                bias.data, (0, weight_shape[0] - bias.shape[0]), "constant", 0
            )
        if hasattr(output_embeddings, "out_features") and hasattr(input_embeddings, "num_embeddings"):
            output_embeddings.out_features = input_embeddings.num_embeddings

    def get_parameter_or_buffer(self, name: str):
        module_name, _, attr = name.rpartition(".")
        module = self.get_submodule(module_name) if module_name else self
        if attr in module._parameters:
            return module._parameters[attr]
        if attr in module._buffers:
            return module._buffers[attr]
        raise AttributeError(f"{type(self).__name__} has no parameter or buffer {name!r}")

    @property
    def base_model(self) -> nn.Module:
        return getattr(self, self.base_model_prefix, self)

    @property
    def device(self) -> torch.device:
        return next(param.device for param in self.parameters())

    @property
    def dtype(self) -> torch.dtype:
        if (plan := getattr(self, "dtypes", None)) is not None:
            return plan.compute
        return next(param.dtype for param in self.parameters() if param.is_floating_point())

    @property
    def loss_function(self):
        loss_type = getattr(self, "loss_type", None)
        if loss_type is None or loss_type not in LOSS_MAPPING:
            loss_type = "ForCausalLM"
        return LOSS_MAPPING[loss_type]

    @staticmethod
    def _is_input_embedding_leaf(module) -> bool:
        """Whether a legacy ``embeddings`` attribute is a token table, not a container.

        Composite encoders store position and token tables under ``embeddings``;
        a direct ``nn.Embedding`` or a quantized replacement is a leaf module.
        """

        if not isinstance(module, nn.Module):
            return False
        if isinstance(module, nn.Embedding):
            return True
        if any(True for _ in module.children()):
            return False
        return any(True for _ in module.parameters()) or any(True for _ in module.buffers())

    def _legacy_input_embedding_slot(self):
        candidates = [self]
        for attribute in ("model", "language_model", "base_model"):
            owner = getattr(self, attribute, None)
            if isinstance(owner, nn.Module) and owner is not self:
                candidates.append(owner)
        for owner in candidates:
            for name in self._INPUT_EMBEDDING_LEGACY_NAMES:
                if self._is_input_embedding_leaf(getattr(owner, name, None)):
                    return owner, name
        return None

    def get_input_embeddings(self) -> nn.Module:
        name = self._input_embed_layer
        if (embedding := getattr(self, name, None)) is not None:
            return embedding
        if (embeddings := getattr(self, "embeddings", None)) is not None and hasattr(embeddings, name):
            return getattr(embeddings, name)
        if (model := getattr(self, "model", None)) is not None and hasattr(model, name):
            return getattr(model, name)
        if (
            (language_model := getattr(self, "language_model", None)) is not None
            and language_model is not self
            and hasattr(language_model, "get_input_embeddings")
        ):
            return language_model.get_input_embeddings()
        if (
            (base_model := getattr(self, "base_model", None)) is not None
            and base_model is not self
            and hasattr(base_model, "get_input_embeddings")
        ):
            return base_model.get_input_embeddings()
        if (slot := self._legacy_input_embedding_slot()) is not None:
            owner, name = slot
            return getattr(owner, name)
        raise NotImplementedError(f"{type(self).__name__} does not expose input embeddings")

    def set_input_embeddings(self, value: nn.Module) -> None:
        name = self._input_embed_layer
        if hasattr(self, name):
            setattr(self, name, value)
        elif (embeddings := getattr(self, "embeddings", None)) is not None and hasattr(embeddings, name):
            setattr(embeddings, name, value)
        elif (model := getattr(self, "model", None)) is not None and hasattr(model, name):
            setattr(model, name, value)
        elif (
            (language_model := getattr(self, "language_model", None)) is not None
            and language_model is not self
            and hasattr(language_model, "set_input_embeddings")
        ):
            language_model.set_input_embeddings(value)
        elif (
            (base_model := getattr(self, "base_model", None)) is not None
            and base_model is not self
            and hasattr(base_model, "set_input_embeddings")
        ):
            base_model.set_input_embeddings(value)
        elif (slot := self._legacy_input_embedding_slot()) is not None:
            owner, name = slot
            setattr(owner, name, value)
        else:
            raise NotImplementedError(f"{type(self).__name__} does not expose input embeddings")

    def get_output_embeddings(self):
        if not hasattr(self, "lm_head"):
            return None
        try:
            self.get_input_embeddings()
        except NotImplementedError:
            return None
        return self.lm_head

    def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
        if getattr(self, "lm_head", None) is not None:
            self.lm_head = new_embeddings

    def _get_dtype_plan(self, dtype):
        from .checkpoint_io import _get_dtype_plan

        return _get_dtype_plan(self, dtype)

    @classmethod
    def build(cls, config, **kwargs):
        from .checkpoint_io import build

        return build(cls, config, **kwargs)

    @classmethod
    def load(cls, src, *args, **kwargs):
        from .checkpoint_io import load

        return load(cls, src, *args, **kwargs)

    def save(self, dst, *args, **kwargs):
        from .checkpoint_io import save

        return save(self, dst, *args, **kwargs)

    @staticmethod
    def _normalize_checkpoint_state_dict(state_dict):
        """Resolve checkpoint aliases that depend on which source keys are present."""
        return state_dict

    def _load_checkpoint_weights(self, state_dict, checkpoint_files, load_config):
        from .checkpoint_io import load_checkpoint_weights

        return load_checkpoint_weights(self, state_dict, checkpoint_files, load_config)
