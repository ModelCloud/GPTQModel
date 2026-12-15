# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned model base for every port.

This replaces the framework model base as the class ports inherit. It owns the
construction/initialization contract: config storage, ``post_init`` weight
initialization, tied-weight resolution, embedding accessors, device/dtype
introspection and the loss dispatch. Checkpoint load/save stay behind
``runtime._framework_io`` at the boundary; that module is the only remaining
place the framework model loader is referenced.
"""

from __future__ import annotations

import warnings
from collections import deque
from itertools import cycle

import pcre
import torch
from torch import nn
from transformers.distributed.mixin import DistributedMixin
from transformers.integrations.peft import PeftAdapterMixin
from transformers.utils import DUMMY_INPUTS, PushToHubMixin

from ..rope_parameters import ROPE_INIT_FUNCTIONS
from .attention import ALL_ATTENTION_FUNCTIONS
from .compiler import is_tracing
from .generation import GenerationConfig
from .generic import is_flash_attention_requested
from .import_utils import is_torch_flex_attn_available
from .logging import get_logger
from .loss import LOSS_MAPPING
from .moe import ALL_EXPERTS_FUNCTIONS
from .output_capturing import _CAN_RECORD_REGISTRY


logger = get_logger(__name__)


def _set_config_impl(config, name: str, value) -> None:
    internal = f"{name}_internal"
    if hasattr(config, internal):
        setattr(config, internal, value)
    else:
        setattr(config, name, value)


def _initialize(tensor: torch.Tensor, op, *args, **kwargs) -> None:
    """Apply ``op`` to ``tensor`` unless the checkpoint already filled it."""
    if getattr(tensor, "_is_hf_initialized", False):
        return
    with torch.no_grad():
        op(tensor, *args, **kwargs)


class PreTrainedModel(nn.Module, PushToHubMixin, PeftAdapterMixin, DistributedMixin):
    """Minimal package-owned model base used by all ports."""

    config_class = None
    base_model_prefix = "model"
    main_input_name = "input_ids"
    input_modalities = "text"
    model_tags = None
    _auto_class = None
    _input_embed_layer = "token_embedding"
    generation_config_class = GenerationConfig
    _supports_sdpa = False
    _supports_flash_attn = False
    _supports_flex_attn = False
    _supports_attention_backend = False
    _supports_context_parallel = True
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

        adjusted_attention = self._check_and_adjust_attn_implementation(
            config._attn_implementation, is_init_check=True
        )
        _set_config_impl(config, "_attn_implementation", adjusted_attention)
        if config._experts_implementation is None:
            config._experts_implementation = "eager"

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
        """Whether the class exposes the generation mixin."""
        if "GenerationMixin" in str(cls.__bases__):
            return True
        for base in cls.__bases__:
            if not hasattr(base, "can_generate"):
                continue
            if "PreTrainedModel" not in str(base) and base.can_generate():
                return True
        return hasattr(cls, "prepare_inputs_for_generation")

    @classmethod
    def is_remote_code(cls) -> bool:
        return False

    @classmethod
    def is_custom_code(cls) -> bool:
        return True

    @classmethod
    def _can_set_experts_implementation(cls) -> bool:
        cached = getattr(cls, "_can_set_experts_implementation_cached_value", None)
        return cached if isinstance(cached, bool) else True

    @classmethod
    def _can_set_attn_implementation(cls) -> bool:
        cached = getattr(cls, "_can_set_attn_implementation_cached_value", None)
        return cached if isinstance(cached, bool) else True

    def get_experts_implementation(self) -> dict[str, str | None]:
        implementations = {"": self.config._experts_implementation}
        for key in getattr(self.config, "sub_configs", ()) or ():
            subconfig = getattr(self.config, key, None)
            if subconfig is not None:
                implementations[key] = subconfig._experts_implementation
        return implementations

    def set_experts_implementation(self, experts_implementation: str | dict) -> None:
        requested = (
            experts_implementation.get("", self.config._experts_implementation)
            if isinstance(experts_implementation, dict)
            else experts_implementation
        )
        if requested != self.config._experts_implementation:
            requested = self._check_and_adjust_experts_implementation(requested)
            if self._can_set_experts_implementation():
                _set_config_impl(self.config, "_experts_implementation", requested)

        handled = {id(self.config)}
        for module in self.modules():
            if module is self or not isinstance(module, PreTrainedModel):
                continue
            config = module.config
            if id(config) in handled:
                continue
            handled.add(id(config))
            if not module._can_set_experts_implementation():
                continue
            sub_requested = requested
            if isinstance(experts_implementation, dict):
                for key in getattr(self.config, "sub_configs", ()) or ():
                    if getattr(self.config, key, None) is config:
                        sub_requested = experts_implementation.get(key, config._experts_implementation)
                        break
            adjusted = module._check_and_adjust_experts_implementation(sub_requested)
            _set_config_impl(config, "_experts_implementation", adjusted)

        for key in getattr(self.config, "sub_configs", ()) or ():
            subconfig = getattr(self.config, key, None)
            if subconfig is None or id(subconfig) in handled:
                continue
            handled.add(id(subconfig))
            sub_requested = requested
            if isinstance(experts_implementation, dict):
                sub_requested = experts_implementation.get(key, subconfig._experts_implementation)
            if sub_requested == subconfig._experts_implementation:
                continue
            adjusted = self._check_and_adjust_experts_implementation(sub_requested)
            _set_config_impl(subconfig, "_experts_implementation", adjusted)

    def get_correct_experts_implementation(self, requested_experts: str | None) -> str:
        applicable = "grouped_mm" if requested_experts is None else requested_experts
        valid = ["eager", *sorted(ALL_EXPERTS_FUNCTIONS.valid_keys())]
        if applicable not in valid:
            choices = ", ".join(f'`experts_implementation="{name}"`' for name in valid)
            raise ValueError(
                f'Specified `experts_implementation="{applicable}"` is not supported. '
                f"The only possible arguments are {choices}."
            )
        if applicable == "grouped_mm":
            try:
                self._grouped_mm_can_dispatch()
            except (ValueError, ImportError):
                if requested_experts == "grouped_mm":
                    raise
                applicable = "eager"
        return applicable

    def _check_and_adjust_experts_implementation(self, experts_implementation: str | None) -> str:
        return self.get_correct_experts_implementation(experts_implementation)

    def _grouped_mm_can_dispatch(self) -> bool:
        if not self._can_set_experts_implementation():
            raise ValueError(f"{self.__class__.__name__} does not support setting experts implementation.")
        return True

    def get_attn_implementation(self) -> dict[str, str | None]:
        implementations = {"": self.config._attn_implementation}
        for key in getattr(self.config, "sub_configs", ()) or ():
            subconfig = getattr(self.config, key, None)
            if subconfig is not None:
                implementations[key] = subconfig._attn_implementation
        return implementations

    def get_correct_attn_implementation(self, requested_attention: str | None, is_init_check: bool = False) -> str:
        applicable = "sdpa" if requested_attention is None else requested_attention
        valid = {"eager", *ALL_ATTENTION_FUNCTIONS.keys()}
        if applicable not in valid:
            message = (
                f'Specified `attn_implementation="{applicable}"` is not supported. The only possible arguments are '
                '`attn_implementation="eager"`, `"paged|eager"`'
            )
            if self._supports_flash_attn:
                message += ", " + ", ".join(
                    f'`"attn_implementation=flash_attention_{version}"`' for version in (2, 3, 4)
                )
            if self._supports_sdpa:
                message += ', `"attn_implementation=sdpa"`'
            if self._supports_flex_attn:
                message += ', `"attn_implementation=flex_attention"`'
            raise ValueError(message + ".")
        if is_flash_attention_requested(requested_attention_implementation=applicable):
            match = pcre.compile(r"^flash_attention_(\d)$").match(applicable)
            if match is not None:
                self._flash_attn_can_dispatch(
                    flash_attn_version=int(match.group(1)), is_init_check=is_init_check
                )
        elif "flex_attention" in applicable:
            self._flex_attn_can_dispatch(is_init_check)
        elif "sdpa" in applicable:
            try:
                self._sdpa_can_dispatch(is_init_check)
            except (ValueError, ImportError):
                if requested_attention is not None and "sdpa" in requested_attention:
                    raise
                applicable = "eager"
        return applicable

    def _sdpa_can_dispatch(self, is_init_check: bool = False) -> bool:
        if not self._supports_sdpa:
            raise ValueError(
                f"{self.__class__.__name__} does not support an attention implementation through "
                "torch.nn.functional.scaled_dot_product_attention yet."
            )
        return True

    def _flex_attn_can_dispatch(self, is_init_check: bool = False) -> bool:
        if not self._supports_flex_attn:
            raise ValueError(
                f"{self.__class__.__name__} does not support an attention implementation through "
                "torch's flex_attention."
            )
        if not is_torch_flex_attn_available():
            raise ImportError("PyTorch Flex Attention is not supported on TPU.")
        return True

    def _flash_attn_can_dispatch(self, flash_attn_version: int, is_init_check: bool = False) -> bool:
        from ._framework_io import flash_attn_can_dispatch

        return flash_attn_can_dispatch(self, flash_attn_version, is_init_check=is_init_check)

    def _flash_attn_import_error(self, *args, **kwargs):
        from ._framework_io import flash_attn_import_error

        return flash_attn_import_error(self, *args, **kwargs)

    def set_attn_implementation(self, attn_implementation: str | dict, allow_all_kernels: bool = False) -> None:
        """Switch the attention backend on this model and its nested submodels.

        Mirrors the framework contract: a string applies to every submodel, a
        dict may target the top level with ``""`` and registered sub-configs by
        name. The backend is read from each config on every forward, so updating
        the configs is enough for the vendored layers to pick it up.
        """
        requested = (
            attn_implementation.get("", self.config._attn_implementation)
            if isinstance(attn_implementation, dict)
            else attn_implementation
        )
        if requested != self.config._attn_implementation:
            if not self._can_set_attn_implementation():
                logger.warning(
                    f"{self.__class__.__name__} does not support setting its attention implementation dynamically"
                )
            else:
                requested = self._check_and_adjust_attn_implementation(
                    requested, is_init_check=False, allow_all_kernels=allow_all_kernels
                )
                _set_config_impl(self.config, "_attn_implementation", requested)

        subconfig_implementations = {}
        top_implementation = attn_implementation if isinstance(attn_implementation, dict) else requested
        pending = deque([(self.config, None, top_implementation)])
        while pending:
            config, prefix, implementation = pending.popleft()
            for subconfig_key in getattr(config, "sub_configs", ()) or ():
                subconfig = getattr(config, subconfig_key, None)
                if subconfig is None:
                    continue
                sub_key = subconfig_key if prefix is None else f"{prefix}.{subconfig_key}"
                sub_implementation = implementation
                if isinstance(implementation, dict):
                    sub_implementation = implementation.get(subconfig_key, subconfig._attn_implementation)
                own_implementation = sub_implementation
                if isinstance(sub_implementation, dict):
                    own_implementation = sub_implementation.get("", subconfig._attn_implementation)
                subconfig_implementations[id(subconfig)] = (subconfig, sub_key, own_implementation)
                pending.append((subconfig, sub_key, sub_implementation))

        handled = {id(self.config)}
        for module in self.modules():
            if module is self or not isinstance(module, PreTrainedModel):
                continue
            config = module.config
            if id(config) in handled:
                continue
            handled.add(id(config))
            if not module._can_set_attn_implementation():
                logger.warning(
                    f"{module.__class__.__name__} does not support setting its attention implementation dynamically"
                )
                continue
            _, _, sub_implementation = subconfig_implementations.get(
                id(config), (None, None, requested)
            )
            adjusted = module._check_and_adjust_attn_implementation(
                sub_implementation, is_init_check=False, allow_all_kernels=allow_all_kernels
            )
            _set_config_impl(config, "_attn_implementation", adjusted)

        for subconfig_id, (subconfig, sub_key, sub_implementation) in subconfig_implementations.items():
            if subconfig_id in handled or sub_implementation == subconfig._attn_implementation:
                continue
            if sub_implementation not in {"eager", *ALL_ATTENTION_FUNCTIONS.keys()}:
                raise ValueError(
                    f'Specified `attn_implementation="{sub_implementation}"` is not supported for {sub_key}. '
                    'The only possible arguments are "eager" '
                    f"or one of the following: {list(ALL_ATTENTION_FUNCTIONS.valid_keys())}"
                )
            _set_config_impl(subconfig, "_attn_implementation", sub_implementation)
            logger.warning(
                f"Set the attention implementation for sub-config `{sub_key}` to `{sub_implementation}` without an "
                "associated sub-model; the model may not honor it."
            )

    def get_encoder(self, modality: str | None = None):
        names = {
            "image": ("vision_tower", "visual", "vision_model", "vision_encoder", "image_tower"),
            "video": ("vision_tower", "visual", "vision_model", "vision_encoder", "image_tower"),
            "audio": ("audio_tower", "audio_encoder", "speech_encoder"),
            None: ("text_encoder", "encoder"),
        }
        if modality not in names:
            raise ValueError(f'Unnrecognized modality, has to be "image", "video" or "audio" but found {modality}')
        for name in names[modality]:
            if hasattr(self, name):
                return getattr(self, name)
        if self.base_model is not self:
            if hasattr(self.base_model, "get_encoder"):
                base_encoder = self.base_model.get_encoder(modality=modality)
                if base_encoder != self.base_model:
                    return base_encoder
        return self

    def set_encoder(self, encoder, modality: str | None = None):
        names = {
            "image": ("vision_tower", "visual", "vision_model", "vision_encoder", "image_tower"),
            "video": ("vision_tower", "visual", "vision_model", "vision_encoder", "image_tower"),
            "audio": ("audio_tower", "audio_encoder"),
            None: ("text_encoder", "encoder"),
        }
        if modality not in names:
            raise ValueError(f'Unnrecognized modality, has to be "image", "video" or "audio" but found {modality}')
        for name in names[modality]:
            if hasattr(self, name):
                setattr(self, name, encoder)
                return
        if self.base_model is not self:
            if hasattr(self.base_model, "set_encoder"):
                self.base_model.set_encoder(encoder, modality=modality)
            else:
                self.model = encoder

    def get_decoder(self):
        for name in ("language_model", "text_model", "decoder", "text_decoder"):
            if hasattr(self, name):
                return getattr(self, name)
        if self.base_model is not self:
            return self.base_model.get_decoder()
        return self

    def set_decoder(self, decoder):
        for name in ("language_model", "text_model", "decoder", "text_decoder"):
            if hasattr(self, name):
                setattr(self, name, decoder)
                return
        if self.base_model is not self:
            if hasattr(self.base_model, "set_decoder"):
                self.base_model.set_decoder(decoder)
            else:
                self.model = decoder

    def _check_and_adjust_attn_implementation(
        self, attn_implementation, is_init_check: bool = False, allow_all_kernels: bool = False
    ) -> str:
        if (
            attn_implementation is not None
            and attn_implementation.startswith("paged|")
            and attn_implementation != "paged|eager"
        ):
            warnings.warn(
                "The `paged|` prefix is no longer needed, except for `paged|eager`.",
                FutureWarning,
                stacklevel=2,
            )
            attn_implementation = attn_implementation.removeprefix("paged|")
        return self.get_correct_attn_implementation(attn_implementation, is_init_check)

    def resize_token_embeddings(self, *args, **kwargs):
        from ._framework_io import resize_token_embeddings

        return resize_token_embeddings(self, *args, **kwargs)

    def get_compiled_call(self, compile_config):
        """Return a ``torch.compile``'d ``__call__`` for the given config."""
        if compile_config == getattr(self, "_last_compile_config", None) and hasattr(self, "_compiled_call"):
            return self._compiled_call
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

    @classmethod
    def is_backend_compatible(cls) -> bool:
        return cls._supports_attention_backend

    @classmethod
    def get_init_context(
        cls, dtype, is_quantized, _is_ds_init_called, allow_all_kernels, config=None
    ):
        from ._framework_io import get_init_context

        return get_init_context(cls, dtype, is_quantized, _is_ds_init_called, allow_all_kernels, config)

    @classmethod
    def register_for_auto_class(cls, auto_class="AutoModel"):
        raise NotImplementedError(
            "GPT-QModel ports are loaded through GPTQModel or their package-owned LocalModelLoader; "
            "they cannot be registered with Transformers Auto classes."
        )

    @property
    def can_record_outputs(self):
        return self._can_record_outputs or {}

    @property
    def dummy_inputs(self) -> dict[str, torch.Tensor]:
        return {"input_ids": torch.tensor(DUMMY_INPUTS)}

    @property
    def fsdp_size(self):
        return getattr(self, "_fsdp_size", None)

    @property
    def tp_size(self):
        return getattr(self, "_tp_size", None)

    @property
    def supports_tp_plan(self) -> bool:
        if getattr(self, "_tp_plan", None):
            return True
        if getattr(self.base_model, "_tp_plan", None):
            return True
        return bool(getattr(self.config, "base_model_tp_plan", None))

    @property
    def supports_pp_plan(self) -> bool:
        if getattr(self, "_pp_plan", None):
            return True
        if getattr(self.base_model, "_pp_plan", None):
            return True
        return bool(getattr(self.config, "base_model_pp_plan", None))

    @property
    def supports_context_parallel(self) -> bool:
        if not self._supports_context_parallel:
            return False
        config = self.config.get_text_config() if hasattr(self.config, "get_text_config") else self.config
        layer_types = getattr(config, "layer_types", None)
        if layer_types is not None:
            return all(layer_type == "full_attention" for layer_type in layer_types)
        return getattr(config, "sliding_window", None) is None

    @property
    def kernels_mode(self):
        return getattr(self, "_kernels_mode", None)

    @kernels_mode.setter
    def kernels_mode(self, value) -> None:
        if value is None:
            self.reset_kernels()
        else:
            self.set_use_kernels(True, mode=value)

    @property
    def use_kernels(self) -> bool:
        return getattr(self, "_use_kernels", False)

    @use_kernels.setter
    def use_kernels(self, value: bool) -> None:
        if bool(value) == getattr(self, "_use_kernels", False):
            return
        if value:
            self.set_use_kernels(True)
        else:
            self.reset_kernels()

    def reset_kernels(self) -> bool:
        previous = bool(getattr(self, "_use_kernels", False))
        self._use_kernels = False
        self._kernels_mode = None
        return previous

    def set_use_kernels(self, use_kernels, kernel_config=None, mode=None, device_map=None) -> None:
        if use_kernels:
            raise NotImplementedError(
                "GPT-QModel ports do not support Transformers hub kernelization; "
                "select a GPT-QModel backend instead."
            )
        self._use_kernels = False
        self._kernels_mode = None

    def add_model_tags(self, tags: list[str] | str) -> None:
        if isinstance(tags, str):
            tags = [tags]
        if self.model_tags is None:
            self.model_tags = []
        for tag in tags:
            if tag not in self.model_tags:
                self.model_tags.append(tag)

    def push_to_hub(
        self,
        repo_id: str,
        *,
        commit_message: str | None = None,
        commit_description: str | None = None,
        private: bool | None = None,
        token: bool | str | None = None,
        revision: str | None = None,
        create_pr: bool = False,
        max_shard_size: int | str | None = "50GB",
        tags: list[str] | None = None,
    ) -> str:
        model_tags = list(self.model_tags) if self.model_tags is not None else []
        if tags is not None:
            for tag in [tags] if isinstance(tags, str) else tags:
                if tag not in model_tags:
                    model_tags.append(tag)
        return PushToHubMixin.push_to_hub(
            self,
            repo_id,
            commit_message=commit_message,
            commit_description=commit_description,
            private=private,
            token=token,
            revision=revision,
            create_pr=create_pr,
            max_shard_size=max_shard_size,
            tags=model_tags or None,
        )

    def get_memory_footprint(self, return_buffers: bool = True) -> int:
        memory = sum(param.nelement() * param.element_size() for param in self.parameters())
        if return_buffers:
            memory += sum(buffer.nelement() * buffer.element_size() for buffer in self.buffers())
        return memory

    def num_parameters(self, only_trainable: bool = False, exclude_embeddings: bool = False) -> int:
        embedding_param_names = set()
        if exclude_embeddings:
            embedding_param_names = {
                f"{name}.weight" for name, module in self.named_modules() if isinstance(module, nn.Embedding)
            }
        is_loaded_in_4bit = getattr(self, "is_loaded_in_4bit", False)
        if is_loaded_in_4bit:
            import bitsandbytes as bnb
        total = 0
        for name, param in self.named_parameters():
            if name in embedding_param_names:
                continue
            if param.requires_grad or not only_trainable:
                if is_loaded_in_4bit and isinstance(param, bnb.nn.Params4bit):
                    if hasattr(param, "element_size"):
                        num_bytes = param.element_size()
                    elif hasattr(param, "quant_storage"):
                        num_bytes = param.quant_storage.itemsize
                    else:
                        num_bytes = 1
                    total += param.numel() * 2 * num_bytes
                else:
                    total += param.numel()
        return total

    def named_non_persistent_buffers(self, recurse: bool = True, remove_duplicate: bool = True):
        for name, tensor in self.named_buffers(recurse=recurse, remove_duplicate=remove_duplicate):
            parent_name, _, buffer_name = name.rpartition(".")
            parent = self.get_submodule(parent_name) if parent_name else self
            if buffer_name in parent._non_persistent_buffers_set:
                yield name, tensor

    def retrieve_modules_from_names(self, names, add_prefix: bool = False, remove_prefix: bool = False):
        module_keys = {".".join(key.split(".")[:-1]) for key in names}
        module_keys = module_keys.union(
            {".".join(key.split(".")[:-2]) for key in names if len(key) > 0 and key[-1].isdigit()}
        )
        retrieved = []
        for name, module in self.named_modules():
            if remove_prefix:
                name = name.removeprefix(f"{self.base_model_prefix}.")
            elif add_prefix:
                name = ".".join([self.base_model_prefix, name]) if name else self.base_model_prefix
            if name in module_keys:
                retrieved.append(module)
        return retrieved

    def mark_tied_weights_as_initialized(self, loading_info) -> None:
        tied_keys = getattr(self, "all_tied_weights_keys", {}) or {}
        for tied_param in tied_keys:
            param = self.get_parameter_or_buffer(tied_param)
            setattr(param, "_is_hf_initialized", True)
        if self.is_custom_code():
            loading_info.missing_keys = {
                key
                for key in loading_info.missing_keys
                if key in tied_keys
                or not getattr(self.get_parameter_or_buffer(key), "_is_hf_initialized", False)
            }

    def warn_if_padding_and_no_attention_mask(self, input_ids, attention_mask) -> None:
        if is_tracing(input_ids):
            return
        if attention_mask is not None or getattr(self.config, "pad_token_id", None) is None:
            return
        if self.config.pad_token_id in input_ids[:, [-1, 0]]:
            warn_string = (
                "We strongly recommend passing in an `attention_mask` since your input_ids may be padded. See "
                "https://huggingface.co/docs/transformers/troubleshooting"
                "#incorrect-output-when-padding-tokens-arent-masked."
            )
            sep_token_id = getattr(self.config, "sep_token_id", None)
            if (
                (getattr(self.config, "bos_token_id", None) is not None
                 and self.config.bos_token_id == self.config.pad_token_id)
                or (getattr(self.config, "eos_token_id", None) is not None
                    and self.config.eos_token_id == self.config.pad_token_id)
                or (sep_token_id is not None and sep_token_id == self.config.pad_token_id)
            ):
                warn_string += (
                    f"\nYou may ignore this warning if your `pad_token_id` ({self.config.pad_token_id}) is identical "
                    f"to the `bos_token_id` ({getattr(self.config, 'bos_token_id', None)}), "
                    f"`eos_token_id` ({getattr(self.config, 'eos_token_id', None)}), or the `sep_token_id` "
                    f"({sep_token_id}), and your input is not padded."
                )
            logger.warning_once(warn_string)

    def get_position_embeddings(self):
        raise NotImplementedError(
            f"`get_position_embeddings` is not implemented for {self.__class__}. "
            "Override it in the model class to expose position embeddings."
        )

    def resize_position_embeddings(self, new_num_position_embeddings: int):
        raise NotImplementedError(
            f"`resize_position_embeddings` is not implemented for {self.__class__}. "
            "Override it in the model class to resize position embeddings."
        )

    def dequantize(self, dtype=None):
        hf_quantizer = getattr(self, "hf_quantizer", None)
        if hf_quantizer is None:
            raise ValueError("You need to first quantize your model in order to dequantize it")
        return hf_quantizer.dequantize(self, dtype=dtype)

    def post_init(self) -> None:
        """Collect per-model load metadata, then initialize and tie weights."""
        # Mirrors the framework base: publish each model's tensor/expert/FSDP
        # plans onto the top-most model before checkpoint loading. Without this,
        # `from_pretrained(tp_plan=...)` sees a `None` plan.
        self.init_parallel_plans()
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

    def _apply_initializers(self, model: "PreTrainedModel") -> None:
        for child in model.children():
            if isinstance(child, PreTrainedModel):
                self._apply_initializers(child)
            else:
                self._apply_initializers_to_subtree(child, model._initialize_weights)
        model._initialize_weights(model)

    @staticmethod
    def _apply_initializers_to_subtree(module: nn.Module, initialize) -> None:
        for child in module.children():
            PreTrainedModel._apply_initializers_to_subtree(child, initialize)
        initialize(module)

    def _initialize_weights(self, module: nn.Module, is_custom_code: bool = True) -> None:
        if getattr(module, "_is_hf_initialized", False):
            return
        if is_custom_code and all(
            getattr(param, "_is_hf_initialized", False) for param in module.parameters(recurse=False)
        ) and all(
            getattr(buffer, "_is_hf_initialized", False)
            for buffer in module.buffers(recurse=False)
            if buffer is not None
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
            module._reset_parameters()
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
        elif "RotaryEmbedding" in type(module).__name__ and hasattr(module, "original_inv_freq"):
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
                if isinstance(submodule, PreTrainedModel):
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
        return next(param.dtype for param in self.parameters() if param.is_floating_point())

    @property
    def loss_function(self):
        loss_type = getattr(self, "loss_type", None)
        if loss_type is None or loss_type not in LOSS_MAPPING:
            loss_type = "ForCausalLM"
        return LOSS_MAPPING[loss_type]

    def get_input_embeddings(self) -> nn.Module:
        name = self._input_embed_layer
        if (embedding := getattr(self, name, None)) is not None:
            return embedding
        if (embeddings := getattr(self, "embeddings", None)) is not None and hasattr(embeddings, name):
            return getattr(embeddings, name)
        if (model := getattr(self, "model", None)) is not None and hasattr(model, name):
            return getattr(model, name)
        if (language_model := getattr(self, "language_model", None)) is not None and language_model is not self:
            return language_model.get_input_embeddings()
        if (base_model := getattr(self, "base_model", None)) is not None and base_model is not self:
            return base_model.get_input_embeddings()
        raise NotImplementedError(f"{type(self).__name__} does not expose input embeddings")

    def set_input_embeddings(self, value: nn.Module) -> None:
        name = self._input_embed_layer
        if hasattr(self, name):
            setattr(self, name, value)
        elif (embeddings := getattr(self, "embeddings", None)) is not None and hasattr(embeddings, name):
            setattr(embeddings, name, value)
        elif (model := getattr(self, "model", None)) is not None and hasattr(model, name):
            setattr(model, name, value)
        elif (language_model := getattr(self, "language_model", None)) is not None and language_model is not self:
            language_model.set_input_embeddings(value)
        elif (base_model := getattr(self, "base_model", None)) is not None and base_model is not self:
            base_model.set_input_embeddings(value)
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

    @classmethod
    def _from_config(cls, config, **kwargs):
        from ._framework_io import from_config

        return from_config(cls, config, **kwargs)

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        from ._framework_io import from_pretrained

        return from_pretrained(cls, *args, **kwargs)

    def save_pretrained(self, *args, **kwargs):
        from ._framework_io import save_pretrained

        return save_pretrained(self, *args, **kwargs)

    @staticmethod
    def _load_pretrained_model(model, state_dict, checkpoint_files, load_config, expected_keys=None):
        from ._framework_io import load_pretrained_model

        return load_pretrained_model(model, state_dict, checkpoint_files, load_config, expected_keys)
