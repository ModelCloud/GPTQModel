# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned GGUF checkpoint loading for the port model base.

The package GGUF path reads the file through :mod:`gptqmodel.utils.internal_gguf`,
maps each GGUF tensor name onto the port model's canonical parameter name,
undoes llama.cpp's value and layout transforms, and dequantizes the tensors
before the normal checkpoint engine loads them.

The package owns the quantizer interface, config, tensor-name map and
dequantization for every supported architecture; there is no framework
quantizer fallback.
"""

from __future__ import annotations

import torch

from gptqmodel_torch.gguf_metadata import GGUFMetadataError, read_gguf_metadata


_QK_PERMUTED_ARCHITECTURES = frozenset({"llama", "mistral", "deci"})
_ARCHITECTURE_ALIASES = {
    "qwen2moe": "qwen2_moe",
    "qwen3moe": "qwen3_moe",
    "gpt-oss": "gpt_oss",
    "minimax-m2": "minimax_m2",
    "qwen35": "qwen3_5",
    "qwen35moe": "qwen3_5_moe",
}
_SUPPORTED_ARCHITECTURES = frozenset(
    {
        "bloom",
        "deci",
        "falcon",
        "gemma2",
        "gemma3",
        "gpt2",
        "gpt_oss",
        "lfm2",
        "llama",
        "mamba",
        "minimax_m2",
        "mistral",
        "nemotron",
        "phi3",
        "qwen2",
        "qwen2_moe",
        "qwen3",
        "qwen3_5",
        "qwen3_5_moe",
        "qwen3_moe",
        "stablelm",
        "starcoder2",
    }
)
_GPT2_TRANSPOSED_WEIGHTS = (
    ".attn_qkv.weight",
    ".attn_output.weight",
    ".ffn_up.weight",
    ".ffn_down.weight",
)
_QWEN35_PARTS = frozenset(
    {
        "qwen35_a_log",
        "qwen35_per_head",
        "qwen35_per_value",
        "qwen35_qkv",
        "qwen35_conv",
        "qwen35_out",
        "qwen35_qkv_from_fused",
        "qwen35_z_from_fused",
        "qwen35_beta_from_fused",
        "qwen35_alpha_from_fused",
    }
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
    return _ARCHITECTURE_ALIASES.get(architecture, architecture)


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


def _gguf_layer_index(name: str):
    parts = name.split(".")
    if len(parts) > 1 and parts[0] == "blk" and parts[1].isdigit():
        return int(parts[1])
    return None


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


def _qwen35_geometry(model):
    config = _model_config(model)
    num_key_heads = int(config.linear_num_key_heads)
    num_value_heads = int(config.linear_num_value_heads)
    return (
        num_key_heads,
        num_value_heads // num_key_heads,
        int(config.linear_key_head_dim),
        int(config.linear_value_head_dim),
        num_value_heads,
    )


def _tiled_to_grouped_permutation(num_key_heads: int, heads_per_key: int, head_dim: int = 1) -> torch.Tensor:
    total = num_key_heads * heads_per_key * head_dim
    indices = torch.arange(total, device="cpu")
    tiled_from_grouped = indices.reshape(num_key_heads, heads_per_key, head_dim).transpose(0, 1).reshape(-1)
    return torch.argsort(tiled_from_grouped, stable=True)


def _tiled_to_grouped_rows(
    tensor: torch.Tensor,
    num_key_heads: int,
    heads_per_key: int,
    *,
    head_dim: int = 1,
    offset: int = 0,
) -> torch.Tensor:
    permutation = _tiled_to_grouped_permutation(num_key_heads, heads_per_key, head_dim).to(tensor.device)
    if offset:
        return torch.cat((tensor[:offset], tensor[offset:].index_select(0, permutation)), dim=0)
    return tensor.index_select(0, permutation)


def _tiled_to_grouped_columns(
    tensor: torch.Tensor,
    num_key_heads: int,
    heads_per_key: int,
    *,
    head_dim: int = 1,
) -> torch.Tensor:
    permutation = _tiled_to_grouped_permutation(num_key_heads, heads_per_key, head_dim).to(tensor.device)
    return tensor.index_select(1, permutation)


def _process_qwen35_tensor(tensor: torch.Tensor, part: str, model) -> torch.Tensor:
    num_key_heads, heads_per_key, key_head_dim, value_head_dim, num_value_heads = _qwen35_geometry(model)
    qk_rows = 2 * key_head_dim * num_key_heads
    value_dim = value_head_dim * num_value_heads
    if part == "qwen35_a_log":
        return _tiled_to_grouped_rows(torch.log(-tensor), num_key_heads, heads_per_key)
    if part == "qwen35_per_head":
        return _tiled_to_grouped_rows(tensor, num_key_heads, heads_per_key)
    if part == "qwen35_per_value":
        return _tiled_to_grouped_rows(tensor, num_key_heads, heads_per_key, head_dim=value_head_dim)
    if part == "qwen35_qkv":
        return _tiled_to_grouped_rows(
            tensor, num_key_heads, heads_per_key, head_dim=value_head_dim, offset=qk_rows
        )
    if part == "qwen35_conv":
        reordered = _tiled_to_grouped_rows(
            tensor, num_key_heads, heads_per_key, head_dim=value_head_dim, offset=qk_rows
        )
        return reordered.unsqueeze(1)
    if part == "qwen35_out":
        return _tiled_to_grouped_columns(
            tensor, num_key_heads, heads_per_key, head_dim=value_head_dim
        )
    if part == "qwen35_qkv_from_fused":
        return _tiled_to_grouped_rows(
            tensor[: qk_rows + value_dim],
            num_key_heads,
            heads_per_key,
            head_dim=value_head_dim,
            offset=qk_rows,
        )
    if part == "qwen35_z_from_fused":
        return _tiled_to_grouped_rows(
            tensor[qk_rows + value_dim :], num_key_heads, heads_per_key, head_dim=value_head_dim
        )
    if part == "qwen35_beta_from_fused":
        return _tiled_to_grouped_rows(tensor[:num_value_heads], num_key_heads, heads_per_key)
    if part == "qwen35_alpha_from_fused":
        return _tiled_to_grouped_rows(tensor[num_value_heads:], num_key_heads, heads_per_key)
    return tensor


def _process_gguf_tensor(
    tensor: torch.Tensor,
    name: str,
    hf_name: str,
    part: str | None,
    architecture: str,
    model,
) -> torch.Tensor:
    if architecture in _QK_PERMUTED_ARCHITECTURES and (".attn_q." in name or ".attn_k." in name):
        config = _model_config(model)
        num_heads = getattr(config, "num_attention_heads", None)
        num_kv_heads = getattr(config, "num_key_value_heads", None)
        if num_heads is None:
            num_heads = getattr(config, "attention_heads", None)
        if num_kv_heads is None:
            num_kv_heads = getattr(config, "key_value_heads", None)
        if architecture == "deci" and ".attn_k." in name:
            per_layer = getattr(config, "num_key_value_heads_per_layer", None)
            if isinstance(per_layer, (list, tuple)):
                layer_index = _gguf_layer_index(name)
                if layer_index is not None and layer_index < len(per_layer):
                    num_kv_heads = per_layer[layer_index]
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

    if part == "subtract_one":
        tensor = tensor - 1
    elif part == "unsqueeze1":
        tensor = tensor.unsqueeze(1)
    elif part == "log_negate":
        tensor = torch.log(-tensor)
    elif part == "expand0":
        tensor = tensor.unsqueeze(0)
    elif part == "gpt_oss_down":
        tensor = tensor.transpose(-1, -2).contiguous()
    elif part == "gpt_oss_fused_gate_up":
        half = tensor.shape[1] // 2
        gate = tensor[:, :half].transpose(-1, -2)
        up = tensor[:, half:].transpose(-1, -2)
        tensor = torch.stack((gate, up), dim=-1).flatten(-2).contiguous()
    elif part in _QWEN35_PARTS:
        tensor = _process_qwen35_tensor(tensor, part, model)
    return tensor


def _combine_pieces(pieces: list[torch.Tensor], parts: list[str | None]) -> torch.Tensor:
    if len(pieces) == 1:
        return pieces[0]
    if parts == ["moe_gate", "moe_up"]:
        return torch.cat(pieces, dim=1)
    if parts == ["gpt_oss_gate", "gpt_oss_up"]:
        gate = pieces[0].transpose(-1, -2)
        up = pieces[1].transpose(-1, -2)
        return torch.stack((gate, up), dim=-1).flatten(-2)
    if parts == ["gpt_oss_gate_bias", "gpt_oss_up_bias"]:
        return torch.stack((pieces[0], pieces[1]), dim=-1).flatten(-2)
    raise ValueError(f"Unsupported GGUF source combination: {parts}")


def load_gguf_state_dict(gguf_path: str, model, architecture: str | None = None) -> dict[str, torch.Tensor]:
    """Read a GGUF file into dense tensors keyed by the model's parameter names."""

    from ....utils import internal_gguf

    if architecture is None:
        architecture = _read_architecture(gguf_path)
    name_map = internal_gguf.get_tensor_name_map(architecture, _model_layer_count(model))
    reader = internal_gguf.GGUFReader(gguf_path)
    gguf_tensors = {tensor.name: tensor for tensor in reader.tensors}
    dequantized: dict[str, torch.Tensor] = {}

    def dequantize(name: str) -> torch.Tensor:
        tensor = dequantized.get(name)
        if tensor is None:
            source = gguf_tensors[name]
            tensor = internal_gguf.dequantize_to_torch(
                source.data,
                source.tensor_type,
                dtype=torch.float32,
            )
            dequantized[name] = tensor
        return tensor

    state_dict: dict[str, torch.Tensor] = {}
    unmapped: list[str] = []
    for hf_name in model.state_dict():
        variants = name_map.get_source_variants(hf_name)
        if not variants:
            if hf_name.endswith((".weight", ".bias")):
                unmapped.append(hf_name)
            continue
        chosen = None
        for variant in variants:
            if all(gguf_name in gguf_tensors for gguf_name, _ in variant):
                chosen = variant
                break
        if chosen is None:
            continue
        pieces = []
        parts = []
        for gguf_name, part in chosen:
            tensor = dequantize(gguf_name)
            pieces.append(_process_gguf_tensor(tensor, gguf_name, hf_name, part, architecture, model))
            parts.append(part)
        state_dict[hf_name] = _combine_pieces(pieces, parts)
    if unmapped:
        raise NotImplementedError(
            f"GGUF architecture `{architecture}` cannot map model parameters: "
            + ", ".join(sorted(unmapped)[:5])
        )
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


def get_gguf_quantizer(config, gguf_file: str, gguf_path: str, weights_only: bool):
    """Return ``(quantizer, config)`` for a GGUF checkpoint load."""

    architecture = _read_architecture(gguf_path)
    if architecture not in _SUPPORTED_ARCHITECTURES:
        supported = ", ".join(sorted(_SUPPORTED_ARCHITECTURES))
        raise NotImplementedError(
            f"GGUF architecture `{architecture}` is not supported by the package GGUF loader. "
            f"Supported architectures: {supported}."
        )
    quantization_config = _resolve_gguf_config(config, gguf_file)
    config.quantization_config = quantization_config
    return GgufQuantizer(quantization_config, architecture=architecture), config


__all__ = [
    "GgufConfig",
    "GgufQuantizer",
    "get_gguf_quantizer",
    "load_gguf_state_dict",
]
