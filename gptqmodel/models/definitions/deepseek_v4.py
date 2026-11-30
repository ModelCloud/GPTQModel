# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

import copy
import os
from pathlib import Path
from types import MethodType
from typing import Any, Optional

import torch
import torch.nn.functional as F
from torch import nn

from ..local import LocalModelLoader
from .deepseek_v3 import DeepSeekV3QModel


MTP_CAPTURE_INPUT_IDS = "_gptqmodel_mtp_input_ids"
MTP_CAPTURE_ATTENTION_MASK = "_gptqmodel_mtp_attention_mask"
MTP_CAPTURE_DECODE_MASK = "_gptqmodel_mtp_decode_mask"


def _fp32_topk_router_forward(self, hidden_states: torch.Tensor):
    """Match V4's serving router without changing the stored BF16 weights."""

    flat = hidden_states.reshape(-1, self.hidden_dim)
    logits = F.linear(flat.float(), self.weight.float())
    scores = self.score_fn(logits)
    indices = torch.topk(
        scores + self.e_score_correction_bias.float(),
        self.top_k,
        dim=-1,
        sorted=False,
    ).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
    return logits, weights * self.routed_scaling_factor, indices


def _fp32_hash_router_forward(
    self, hidden_states: torch.Tensor, input_ids: torch.Tensor
):
    """Keep hash-selected routes while calculating their weights in FP32."""

    flat = hidden_states.reshape(-1, self.hidden_dim)
    logits = F.linear(flat.float(), self.weight.float())
    scores = self.score_fn(logits)
    indices = self.tid2eid[input_ids.reshape(-1)].long()
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
    return logits, weights * self.routed_scaling_factor, indices


def patch_deepseek_v4_router_precision(model) -> int:
    """Use FP32 router math during calibration/replay and return patch count.

    The checkpoint weights remain BF16. Stock Transformers returns BF16 logits
    for BF16 inputs and weights; near top-k boundaries this changes selected
    experts relative to the native V4 serving kernel. Explicit FP32 math keeps
    the source representation untouched and matches natural serving routes.
    """

    patched = 0
    for name, module in model.named_modules():
        if not name.endswith(".mlp.gate"):
            continue
        if getattr(module, "_gptqmodel_v4_fp32_router", False):
            patched += 1
            continue
        if hasattr(module, "e_score_correction_bias"):
            forward = _fp32_topk_router_forward
        elif hasattr(module, "tid2eid"):
            forward = _fp32_hash_router_forward
        else:
            continue
        module.forward = MethodType(forward, module)
        module._gptqmodel_v4_fp32_router = True
        patched += 1
    return patched


def _compressor_projection_forward(self, input: torch.Tensor) -> torch.Tensor:
    if self.weight.dtype == torch.float32 and input.dtype == torch.float16:
        return nn.Linear.forward(self, input.float()).to(input.dtype)
    return nn.Linear.forward(self, input)


def _patch_deepseek_v4_compressor_projections(model) -> None:
    # Transformers 5.23 pins these dense weights to FP32 when loading FP16.
    # Its compressor still supplies FP16 activations and expects FP16 KV.
    projections = (
        "self_attn.compressor.kv_proj",
        "self_attn.compressor.gate_proj",
        "self_attn.compressor.indexer.kv_proj",
        "self_attn.compressor.indexer.gate_proj",
        "self_attn.compressor.indexer.scorer.weights_proj",
    )
    for name, module in model.named_modules():
        if (
            type(module) is nn.Linear
            and name.endswith(projections)
            and getattr(module.forward, "__func__", None) is nn.Linear.forward
        ):
            module.forward = MethodType(_compressor_projection_forward, module)


def patch_deepseek_v4_checkpoint_precision(model) -> dict[str, int]:
    """Preserve every V4 checkpoint tensor intentionally stored in FP32.

    Transformers constructs these modules under the model-wide BF16 dtype.
    Lazy checkpoint materialization then follows the shell dtype, so leaving
    the shell untouched silently rounds native FP32 control tensors before the
    first calibration forward.  Change only their destination storage dtype;
    ordinary projections, norms, embeddings, and expert weights stay BF16 or
    in their native packed source format.
    """

    from ..ports.native.deepseek_v4.modeling_deepseek_v4 import (
        DeepseekV4Attention,
        DeepseekV4CSACompressor,
        DeepseekV4HCACompressor,
        DeepseekV4HyperConnection,
        DeepseekV4HyperHead,
        DeepseekV4Indexer,
        DeepseekV4TopKRouter,
    )

    counts = {
        "hyper_connections": 0,
        "hyper_heads": 0,
        "attention_sinks": 0,
        "compressor_position_biases": 0,
        "router_correction_biases": 0,
    }

    def fp32_parameter(module: nn.Module, name: str) -> None:
        parameter = getattr(module, name)
        if not isinstance(parameter, nn.Parameter):
            raise RuntimeError(
                f"DeepSeek V4 source-precision tensor {type(module).__name__}.{name} "
                "is not a parameter"
            )
        setattr(
            module,
            name,
            nn.Parameter(
                parameter.detach().to(dtype=torch.float32),
                requires_grad=parameter.requires_grad,
            ),
        )

    for module in model.modules():
        if isinstance(module, DeepseekV4HyperConnection):
            for name in ("fn", "base", "scale"):
                fp32_parameter(module, name)
            counts["hyper_connections"] += 1
        elif isinstance(module, DeepseekV4HyperHead):
            for name in ("hc_fn", "hc_base", "hc_scale"):
                fp32_parameter(module, name)
            counts["hyper_heads"] += 1

        if isinstance(module, DeepseekV4Attention):
            fp32_parameter(module, "sinks")
            counts["attention_sinks"] += 1
        if isinstance(
            module,
            (DeepseekV4HCACompressor, DeepseekV4CSACompressor, DeepseekV4Indexer),
        ):
            fp32_parameter(module, "position_bias")
            counts["compressor_position_biases"] += 1
        if isinstance(module, DeepseekV4TopKRouter):
            bias = getattr(module, "e_score_correction_bias", None)
            if not isinstance(bias, torch.Tensor):
                raise RuntimeError("DeepSeek V4 learned router lacks correction bias")
            module.register_buffer(
                "e_score_correction_bias",
                bias.detach().to(dtype=torch.float32),
                persistent=True,
            )
            counts["router_correction_biases"] += 1
    return counts


class DeepSeekV4QModel(DeepSeekV3QModel):
    # Its fold declarations reproduce the tracker exactly (the V3 parent's differ).
    awq_groups_from_tree_order = False

    # V3 owns a package config/model bridge for Kimi-K2. V4 loads the vendored
    # Transformers 5.23 port and must not inherit the V3 local loader.
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )
    require_trust_remote_code = False

    dynamic_expert_index = "n_routed_experts"
    zero_route_recovery = True
    rotary_embedding = "model.rotary_emb"

    # The indexer has two overlapping conversion rules: the generic one swaps
    # `indexer.compressor` with `compressor.indexer`, the leaf one renames
    # `wq_b` to `q_b_proj`. Neither alone, nor both in either order, yields
    # the checkpoint spelling `indexer.compressor.wq_b`, so CheckpointSource tries
    # the composed form too, as the eager Transformers loader does.
    lazy_checkpoint_aliases = ((r"\.compressor\.indexer\.q_b_proj\.", ".indexer.compressor.wq_b."),)

    # Transformers intentionally ignores the integrated dSpark/MTP checkpoint
    # namespace. Preserve it byte-for-byte until a quantizer explicitly
    # replaces those tensors; silently dropping it produces an incomplete V4
    # artifact even when normal target-layer quantization succeeds.
    out_of_model_tensors = {
        "prefixes": ["mtp", "vision", "aligner"],
        "suffixes": [".ffn.gate.bias_vl"],
        "tensors": [
            "image_start",
            "image_end",
            "image_newline",
            "image_pad",
            "layers.0.ffn.gate.bias",
            "layers.1.ffn.gate.bias",
            "layers.2.ffn.gate.bias",
        ],
    }
    router_compute_dtype = torch.float32
    module_tree = [
        "model",
        "layers",
        "#",
        {
            "attn_hc:!": ("input_norm:!",),
            "input_layernorm": ("input_layernorm:!",),
            # `sinks` is a direct parameter on the attention container.
            "self_attn:!": (
                "q_a_norm:!",
                "q_a_proj:0:q",
                "q_b_norm:!",
                # q_b_proj reads q_a, and o_b_proj reads the attention output;
                # neither is the direct input of the next scaling consumer.
                "q_b_proj:1:q:in=q_a:nosrc",
                # o_a_proj reads the attention output, not the normed input,
                # but its per-group input width can equal hidden_size
                # (V4-Flash: 64 * 512 / 8 == 4096), so it must not receive
                # the input_layernorm scale.
                "o_a_proj:!:noconsumer",
                "o_b_proj:2:o:nosrc",
                "kv_norm:!",
                "kv_proj:0:k:v",
                "compressor:!",
                "compressor.kv_norm:!",
                "compressor.kv_proj:!",
                "compressor.gate_proj:!",
                "compressor.indexer:!",
                "compressor.indexer.kv_norm:!",
                "compressor.indexer.kv_proj:!",
                # Reads the q latent; q_lora_rank may equal hidden_size too.
                "compressor.indexer.q_b_proj:!:noconsumer",
                "compressor.indexer.gate_proj:!",
                "compressor.indexer.scorer.weights_proj:!",
            ),
            "ffn_hc:!": ("input_norm:!",),
            "post_attention_layernorm": ("post_attention_layernorm:!",),
            "mlp:moe": {
                "gate": ("gate:!", "e_score_correction_bias:!", "tid2eid:!"),
                "experts": {
                    "#": ("gate_proj:0", "up_proj:0", "down_proj:1"),
                },
                "shared_experts": ("gate_proj:0", "up_proj:0", "down_proj:1"),
            },
        },
    ]

    def exllamav3_checkpoint_module_candidates(
        self,
        runtime_prefix: str,
    ) -> tuple[str, ...]:
        """Resolve packed runtime experts to exact V4 checkpoint prefixes."""

        projection_alias = {
            "gate_proj": "w1",
            "up_proj": "w3",
            "down_proj": "w2",
        }
        parts = runtime_prefix.split(".")
        if (
            len(parts) == 7
            and parts[:2] == ["model", "layers"]
            and parts[2].isdigit()
            and parts[3:5] == ["mlp", "experts"]
            and parts[5].isdigit()
            and parts[6] in projection_alias
        ):
            checkpoint_prefix = (
                f"layers.{parts[2]}.ffn.experts.{parts[5]}."
                f"{projection_alias[parts[6]]}"
            )
        else:
            raise RuntimeError(
                f"DeepSeek V4 EXL3 module has an invalid runtime prefix {runtime_prefix!r}"
            )
        return runtime_prefix, checkpoint_prefix

    def configure_base_replay_store(
        self,
        root: str | os.PathLike[str],
        *,
        provenance: dict[str, Any],
    ) -> None:
        """Enable one-batch durable checkpoints for base-layer final replay."""

        if not isinstance(provenance, dict) or not provenance:
            raise ValueError("base replay storage requires immutable provenance")
        self._base_replay_store_root = os.fspath(Path(root).expanduser().resolve())
        self._base_replay_store_provenance = copy.deepcopy(provenance)

    def create_quantization_layer_output_writer(
        self,
        *,
        layer_index: int,
        expected_batches: int,
        progress_stage: str | None,
        apply_moe_config: bool,
    ):
        """Persist every authoritative base replay batch before proceeding."""

        if apply_moe_config or progress_stage != "Forward replay":
            return None
        root = getattr(self, "_base_replay_store_root", None)
        provenance = getattr(self, "_base_replay_store_provenance", None)
        if not isinstance(root, str) or not isinstance(provenance, dict):
            return None
        from ...looper.input_cache import DiskBackedLayerOutputWriter

        return DiskBackedLayerOutputWriter(
            root,
            layer_index=layer_index,
            expected_batches=expected_batches,
            provenance={
                **copy.deepcopy(provenance),
                "layer_index": int(layer_index),
                "replay_contract": "deepseek-v4-base-post-quant-bf16-v1",
            },
            shard_batches=1,
        )

    def prepare_input_capture_layer(
        self,
        layer: nn.Module,
        *,
        module_path: str | None,
        device: torch.device,
    ) -> nn.Module:
        """Keep target layer zero lazy until its pre-hook captures the input.

        The input-capture hook aborts before the first decoder layer reads any
        parameters. Materializing the complete layer here is therefore both
        unnecessary and invalid for packed FP4 checkpoints: the generic lazy
        loader sees the packed half-width expert tensors before the per-leaf
        auto decoder can reconstruct them.
        """

        del module_path, device
        if layer is not self.model.model.layers[0]:
            raise RuntimeError(
                "DeepSeek V4 target input capture was not attached to layer zero"
            )
        return layer

    def pre_quantize(
        self,
        module: nn.Module,
        module_path: Optional[str] = None,
    ) -> nn.Module:
        """Keep each packed target layer lazy for per-leaf materialization.

        Subset planning materializes checkpoint-backed leaves through their
        forward or quant-source role. Eagerly materializing the containing
        layer first bypasses that decoder-aware boundary and tries to reshape
        packed FP4 expert weights into dense shell parameters.

        That boundary only exists for the packed-floatx/EXL3 decoder. The
        ordinary GPTQ/AWQ/RTN subset loop prepares just the current subset, so
        an eagerly skipped layer still holds META projections when the whole
        layer is rehomed for its first forward ("Tensor on device meta").
        Materialize target layers eagerly for every other method.
        """

        layers = getattr(getattr(self.model, "model", None), "layers", ())
        if any(module is layer for layer in layers) and self._keeps_packed_target_layer_lazy():
            return module
        return super().pre_quantize(module, module_path=module_path)

    def _keeps_packed_target_layer_lazy(self) -> bool:
        """Whether this run uses the decoder-aware packed-floatx layer boundary."""

        quantize_config = getattr(self, "quantize_config", None)
        if quantize_config is None:
            # Direct ModuleLooper callers and unit harnesses keep the packed
            # boundary; they opt in to the decoder by setting a config.
            return True

        for attr in ("method", "format"):
            value = getattr(quantize_config, attr, None)
            name = str(getattr(value, "value", value)).lower()
            if name == "exl3":
                return True

        active_decoder = getattr(self, "_active_auto_module_decoder_config", None)
        if callable(active_decoder):
            try:
                if active_decoder() is not None:
                    return True
            except Exception:
                return True
        return False

    def after_model_load(self, model, load_quantized_model=False):
        precision = patch_deepseek_v4_checkpoint_precision(model)
        _patch_deepseek_v4_compressor_projections(model)
        expected_layers = int(getattr(model.config, "num_hidden_layers", 0))
        if expected_layers <= 0:
            raise RuntimeError(
                "DeepSeek V4 source-precision patch has no target layers"
            )
        layer_types = tuple(getattr(model.config, "layer_types", ()) or ())
        if len(layer_types) != expected_layers:
            raise RuntimeError(
                "DeepSeek V4 attention-layer precision contract mismatch: "
                f"layer_types={len(layer_types)} expected={expected_layers}"
            )
        unsupported_layer_types = sorted(
            set(layer_types)
            - {
                "sliding_attention",
                "compressed_sparse_attention",
                "heavily_compressed_attention",
            }
        )
        if unsupported_layer_types:
            raise RuntimeError(
                "DeepSeek V4 source-precision patch does not recognize attention "
                f"types {unsupported_layer_types}"
            )
        expected_compressor_biases = sum(
            2 if layer_type == "compressed_sparse_attention" else 1
            for layer_type in layer_types
            if layer_type != "sliding_attention"
        )
        mlp_layer_types = tuple(getattr(model.config, "mlp_layer_types", ()) or ())
        if len(mlp_layer_types) != expected_layers:
            raise RuntimeError(
                "DeepSeek V4 MLP-layer precision contract mismatch: "
                f"mlp_layer_types={len(mlp_layer_types)} expected={expected_layers}"
            )
        unsupported_mlp_types = sorted(set(mlp_layer_types) - {"hash_moe", "moe"})
        if unsupported_mlp_types:
            raise RuntimeError(
                "DeepSeek V4 source-precision patch does not recognize MLP types "
                f"{unsupported_mlp_types}"
            )
        expected_router_biases = sum(
            layer_type == "moe" for layer_type in mlp_layer_types
        )
        if precision["hyper_connections"] != 2 * expected_layers:
            raise RuntimeError(
                "DeepSeek V4 FP32 Hyper-Connection coverage mismatch: "
                f"patched={precision['hyper_connections']} expected={2 * expected_layers}"
            )
        if precision["hyper_heads"] != 1:
            raise RuntimeError(
                "DeepSeek V4 FP32 target HC-head coverage mismatch: "
                f"patched={precision['hyper_heads']} expected=1"
            )
        if precision["attention_sinks"] != expected_layers:
            raise RuntimeError(
                "DeepSeek V4 FP32 attention-sink coverage mismatch: "
                f"patched={precision['attention_sinks']} expected={expected_layers}"
            )
        if precision["compressor_position_biases"] != expected_compressor_biases:
            raise RuntimeError(
                "DeepSeek V4 FP32 compressor/indexer position-bias coverage mismatch: "
                f"patched={precision['compressor_position_biases']} "
                f"expected={expected_compressor_biases}"
            )
        if precision["router_correction_biases"] != expected_router_biases:
            raise RuntimeError(
                "DeepSeek V4 FP32 router correction-bias coverage mismatch: "
                f"patched={precision['router_correction_biases']} "
                f"expected={expected_router_biases}"
            )
        patched = patch_deepseek_v4_router_precision(model)
        if patched != expected_layers:
            raise RuntimeError(
                "DeepSeek V4 FP32 router coverage mismatch: "
                f"patched={patched} expected={expected_layers}"
            )
        return model

    def begin_input_capture_example(
        self,
        example: dict,
        batch_device: torch.device,
    ) -> None:
        metadata = {}
        for source_name, capture_name in (
            ("input_ids", MTP_CAPTURE_INPUT_IDS),
            ("attention_mask", MTP_CAPTURE_ATTENTION_MASK),
        ):
            value = example.get(source_name)
            if isinstance(value, torch.Tensor):
                metadata[capture_name] = value.detach().to(device=batch_device)
        labels = example.get("labels")
        input_ids = example.get("input_ids")
        attention_mask = example.get("attention_mask")
        if labels is not None and (
            not isinstance(labels, torch.Tensor)
            or not isinstance(input_ids, torch.Tensor)
            or tuple(labels.shape) != tuple(input_ids.shape)
        ):
            raise ValueError(
                "DeepSeek V4 calibration labels must match rank-2 input_ids"
            )
        effective_labels = labels if labels is not None else input_ids
        if (
            isinstance(effective_labels, torch.Tensor)
            and isinstance(input_ids, torch.Tensor)
            and tuple(effective_labels.shape) == tuple(input_ids.shape)
        ):
            valid = (
                attention_mask.to(dtype=torch.bool)
                if isinstance(attention_mask, torch.Tensor)
                and tuple(attention_mask.shape) == tuple(input_ids.shape)
                else torch.ones_like(input_ids, dtype=torch.bool)
            )
            decode_mask = torch.zeros_like(input_ids, dtype=torch.bool)
            decode_mask[:, :-1] = (
                (effective_labels[:, 1:] != -100) & valid[:, :-1] & valid[:, 1:]
            )
            metadata[MTP_CAPTURE_DECODE_MASK] = decode_mask.detach().to(
                device=batch_device
            )
        self._mtp_input_capture_metadata = metadata
        super().begin_input_capture_example(example=example, batch_device=batch_device)

    def end_input_capture_example(self) -> None:
        self._mtp_input_capture_metadata = None
        super().end_input_capture_example()

    def capture_first_layer_input_kwargs(
        self,
        args: tuple,
        kwargs: dict,
        batch_device: torch.device,
        layer_input_kwargs: dict,
    ) -> dict:
        result = super().capture_first_layer_input_kwargs(
            args=args,
            kwargs=kwargs,
            batch_device=batch_device,
            layer_input_kwargs=layer_input_kwargs,
        )
        metadata = getattr(self, "_mtp_input_capture_metadata", None) or {}
        result.update(
            {
                name: value.detach().to(device=batch_device)
                for name, value in metadata.items()
            }
        )
        return result

    def prepare_layer_replay_kwargs(
        self,
        layer: nn.Module,
        layer_input: list[torch.Tensor],
        additional_inputs: dict,
        target_device: torch.device,
    ) -> dict:
        result = super().prepare_layer_replay_kwargs(
            layer=layer,
            layer_input=layer_input,
            additional_inputs=additional_inputs,
            target_device=target_device,
        )
        result.pop(MTP_CAPTURE_INPUT_IDS, None)
        result.pop(MTP_CAPTURE_ATTENTION_MASK, None)
        result.pop(MTP_CAPTURE_DECODE_MASK, None)
        return result


__all__ = [
    "MTP_CAPTURE_ATTENTION_MASK",
    "MTP_CAPTURE_DECODE_MASK",
    "MTP_CAPTURE_INPUT_IDS",
    "DeepSeekV4QModel",
    "patch_deepseek_v4_router_precision",
    "patch_deepseek_v4_checkpoint_precision",
]
