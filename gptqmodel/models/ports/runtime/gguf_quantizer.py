# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned GGUF checkpoint loading for the port model base.

The dense GGUF path reads the file through :mod:`gptqmodel.utils.internal_gguf`,
maps each GGUF tensor name onto the port model's canonical parameter name, and
dequantizes it to a dense tensor before the normal checkpoint engine loads it.

Architectures covered by the package tensor name map (``bloom``, ``falcon``,
``gemma2``, ``gemma3``, ``gpt2``, ``llama``, ``mistral``, ``phi3``, ``qwen2``,
``qwen3``, ``stablelm``, ``starcoder2``) load here. Other GGUF architectures,
including the packed ``qwen35``, ``qwen35moe`` and ``lfm2`` integrations,
delegate to the framework quantizer through a lazy fallback.
"""

from __future__ import annotations

import torch

from gptqmodel_torch.gguf_metadata import GGUFMetadataError, read_gguf_metadata


_PACKAGE_ARCHITECTURES = frozenset(
    {
        "bloom",
        "falcon",
        "gemma2",
        "gemma3",
        "gpt2",
        "llama",
        "mistral",
        "phi3",
        "qwen2",
        "qwen3",
        "stablelm",
        "starcoder2",
    }
)
_QK_PERMUTED_ARCHITECTURES = frozenset({"llama", "mistral"})
_GPT2_TRANSPOSED_WEIGHTS = (
    ".attn_qkv.weight",
    ".attn_output.weight",
    ".ffn_up.weight",
    ".ffn_down.weight",
)


class GgufConfig:
    """Loading options for a GGUF checkpoint."""

    def __init__(self, gguf_file: str | None = None, dequantize: bool = False, **kwargs):
        self.quant_method = "gguf"
        self.gguf_file = gguf_file
        self.dequantize = bool(dequantize)

    def to_dict(self):
        return {
            "quant_method": self.quant_method,
            "gguf_file": self.gguf_file,
            "dequantize": self.dequantize,
        }


class GgufQuantizer:
    """Load a GGUF checkpoint into a port model as dense tensors."""

    requires_calibration = False

    def __init__(self, quantization_config: GgufConfig, *, architecture: str):
        self.quantization_config = quantization_config
        self.pre_quantized = True
        # No packed GGUF modules are installed for the dense path.
        self.supported = False
        self.architecture = architecture

    def read_header(self, gguf_file: str):
        return None

    def get_new_dtype(self, converter, param, dtype):
        return dtype if param.is_floating_point() else None

    def param_needs_quantization(self, model, param_name: str, **kwargs) -> bool:
        return False

    def update_weight_conversions(self, weight_conversions, model):
        return weight_conversions

    def preprocess_model(self, model, dtype=None, **kwargs):
        model.is_quantized = True
        model.quantization_method = self.quantization_config.quant_method
        return model

    def get_state_dict(self, checkpoint_file: str, model):
        return load_gguf_state_dict(checkpoint_file, model, self.architecture)

    @property
    def is_trainable(self) -> bool:
        return False

    @property
    def is_compileable(self) -> bool:
        return True

    def is_serializable(self, safe_serialization=None) -> bool:
        return False


def _read_architecture(gguf_path: str) -> str:
    try:
        fields, _ = read_gguf_metadata(gguf_path, wanted_fields=("general.architecture",))
    except (OSError, GGUFMetadataError) as exc:
        raise ValueError(f"Invalid GGUF checkpoint {gguf_path!r}: {exc}") from exc
    architecture = fields.get("general.architecture")
    if not isinstance(architecture, str):
        raise ValueError(f"GGUF checkpoint {gguf_path!r} has no `general.architecture`.")
    return architecture


def _model_layer_count(model) -> int:
    text_config = model.config.get_text_config()
    for attribute in ("layers_hidden", "num_hidden_layers"):
        value = getattr(text_config, attribute, None)
        if value is not None:
            return int(value)
    raise ValueError("GGUF loading requires a model config with a layer count.")


def _model_config(model):
    config = model.config
    get_text_config = getattr(config, "get_text_config", None)
    return get_text_config() if get_text_config is not None else config


def _reverse_permute_qk(weights: torch.Tensor, n_head: int, n_kv_head: int, *, is_q: bool) -> torch.Tensor:
    head_count = n_head if is_q else n_kv_head
    dim = weights.shape[0] // head_count // 2
    reshaped = weights.reshape(head_count, dim, 2, *weights.shape[1:])
    return reshaped.transpose(1, 2).reshape(weights.shape)


def _reverse_reshape_bloom_qkv(weights: torch.Tensor, n_head: int, n_embed: int) -> torch.Tensor:
    if weights.ndim == 2:
        q, k, v = weights.chunk(3, dim=0)
        head_dim = n_embed // n_head
        q = q.reshape(n_head, head_dim, n_embed)
        k = k.reshape(n_head, head_dim, n_embed)
        v = v.reshape(n_head, head_dim, n_embed)
        return torch.stack((q, k, v), dim=1).reshape(weights.shape)
    q, k, v = weights.chunk(3, dim=0)
    head_dim = n_embed // n_head
    q = q.reshape(n_head, head_dim)
    k = k.reshape(n_head, head_dim)
    v = v.reshape(n_head, head_dim)
    return torch.stack((q, k, v), dim=1).reshape(weights.shape)


def _process_gguf_tensor(tensor: torch.Tensor, name: str, architecture: str, model) -> torch.Tensor:
    if architecture in _QK_PERMUTED_ARCHITECTURES and (".attn_q." in name or ".attn_k." in name):
        config = _model_config(model)
        num_heads = getattr(config, "num_attention_heads", None)
        num_kv_heads = getattr(config, "num_key_value_heads", None)
        if num_heads is None:
            num_heads = getattr(config, "attention_heads", None)
        if num_kv_heads is None:
            num_kv_heads = getattr(config, "key_value_heads", None)
        if num_kv_heads is None:
            num_kv_heads = num_heads
        if num_heads is not None and num_kv_heads is not None:
            tensor = _reverse_permute_qk(tensor, int(num_heads), int(num_kv_heads), is_q=".attn_q." in name)
    elif architecture in {"gemma2", "gemma3"} and "norm.weight" in name:
        tensor = tensor - 1
    elif architecture == "gpt2" and name.endswith(_GPT2_TRANSPOSED_WEIGHTS):
        tensor = tensor.transpose(-1, -2).contiguous()
    elif architecture == "bloom" and ".attn_qkv." in name:
        config = _model_config(model)
        num_heads = getattr(config, "attention_heads", None)
        if num_heads is None:
            num_heads = getattr(config, "num_attention_heads", None)
        if num_heads is not None:
            tensor = _reverse_reshape_bloom_qkv(tensor, int(num_heads), int(config.hidden_size)).contiguous()
    return tensor


def _gguf_tensor_key_mapping(model, architecture: str) -> dict[str, str]:
    """Map each GGUF tensor name onto the model's runtime parameter name."""

    from ....utils import internal_gguf

    name_map = internal_gguf.get_tensor_name_map(architecture, _model_layer_count(model))
    mapping: dict[str, str] = {}
    unmapped: list[str] = []
    for name in model.state_dict():
        if not name.endswith((".weight", ".bias")):
            continue
        base, extension = name.rsplit(".", 1)
        gguf_name = name_map.get_name(base)
        if gguf_name is None:
            unmapped.append(name)
            continue
        mapping[gguf_name + "." + extension] = name
    if not mapping:
        raise NotImplementedError(
            f"GGUF architecture `{architecture}` has no package-owned tensor name map."
        )
    if unmapped:
        raise NotImplementedError(
            f"GGUF architecture `{architecture}` cannot map model parameters: "
            + ", ".join(sorted(unmapped)[:5])
        )
    return mapping


def load_gguf_state_dict(gguf_path: str, model, architecture: str | None = None) -> dict[str, torch.Tensor]:
    """Read a GGUF file into dense tensors keyed by the model's parameter names."""

    from ....utils import internal_gguf

    if architecture is None:
        architecture = _read_architecture(gguf_path)
    mapping = _gguf_tensor_key_mapping(model, architecture)
    reader = internal_gguf.GGUFReader(gguf_path)
    state_dict: dict[str, torch.Tensor] = {}
    for tensor in reader.tensors:
        target = mapping.get(tensor.name)
        if target is None:
            continue
        weights = internal_gguf.dequantize_to_torch(
            tensor.data,
            tensor.tensor_type,
            dtype=torch.float32,
        )
        state_dict[target] = _process_gguf_tensor(weights, tensor.name, architecture, model)
    if not state_dict:
        raise RuntimeError(f"GGUF checkpoint {gguf_path!r} did not match any model parameter.")
    return state_dict


def _resolve_gguf_config(config, gguf_file: str) -> GgufConfig:
    quantization_from_config = getattr(config, "quantization_config", None)
    if quantization_from_config is None:
        return GgufConfig(gguf_file=gguf_file)
    if isinstance(quantization_from_config, dict):
        quant_method = quantization_from_config.get("quant_method")
        dequantize = bool(quantization_from_config.get("dequantize", False))
        configured_file = quantization_from_config.get("gguf_file")
    else:
        quant_method = getattr(quantization_from_config, "quant_method", None)
        dequantize = bool(getattr(quantization_from_config, "dequantize", False))
        configured_file = getattr(quantization_from_config, "gguf_file", None)
    if getattr(quant_method, "value", quant_method) != "gguf":
        raise ValueError(
            "You cannot combine Quantization and loading a model from a GGUF file, try again by making sure "
            "you did not pass a `quantization_config`."
        )
    return GgufConfig(gguf_file=configured_file or gguf_file, dequantize=dequantize)


def _framework_gguf_quantizer(config, gguf_file: str, weights_only: bool):
    """Fallback for GGUF architectures whose packed loader is still framework-owned."""

    from transformers.quantizers import AutoHfQuantizer
    from transformers.quantizers.quantizer_gguf import GgufConfig as FrameworkGgufConfig

    quantization_config = FrameworkGgufConfig(gguf_file=gguf_file)
    quantization_from_config = getattr(config, "quantization_config", None)
    pre_quantized = quantization_from_config is not None and AutoHfQuantizer.supports_quant_method(
        quantization_from_config
    )
    if pre_quantized:
        config.quantization_config = AutoHfQuantizer.merge_quantization_configs(
            quantization_from_config, quantization_config
        )
    else:
        config.quantization_config = quantization_config
    hf_quantizer = AutoHfQuantizer.from_config(config.quantization_config, pre_quantized=pre_quantized)
    quant_method = hf_quantizer.quantization_config.quant_method
    if getattr(quant_method, "value", quant_method) != "gguf":
        raise ValueError(
            "You cannot combine Quantization and loading a model from a GGUF file, try again by making sure "
            "you did not pass a `quantization_config`."
        )
    hf_quantizer.validate_environment(device_map=None, weights_only=weights_only)
    hf_quantizer.update_device_map(None)
    config = hf_quantizer.update_attn_implementation(config)
    return hf_quantizer, config


def get_gguf_quantizer(config, gguf_file: str, gguf_path: str, weights_only: bool):
    """Return ``(quantizer, config)`` for a GGUF checkpoint load."""

    architecture = _read_architecture(gguf_path)
    if architecture not in _PACKAGE_ARCHITECTURES:
        return _framework_gguf_quantizer(config, gguf_file, weights_only)

    quantization_config = _resolve_gguf_config(config, gguf_file)
    config.quantization_config = quantization_config
    return GgufQuantizer(quantization_config, architecture=architecture), config


__all__ = [
    "GgufConfig",
    "GgufQuantizer",
    "get_gguf_quantizer",
    "load_gguf_state_dict",
]
