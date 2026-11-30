# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

import copy
import os
from contextlib import contextmanager
from numbers import Integral
from pathlib import Path
from types import MethodType
from typing import Any, Optional

import torch
import torch.nn.functional as F
from torch import nn

from ...utils.exl3_router_candidates import (
    ZERO_ROUTE_RECOVERY_MODE_IDENTITY,
    ZERO_ROUTE_RECOVERY_MODE_MIXED,
    ZERO_ROUTE_RECOVERY_MODE_ROUTER_NEAR,
    has_learned_router_recovery,
    learned_router_ranked_choices,
    zero_route_recovery_recipe,
)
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
    rotary_embedding = "model.rotary_emb"

    # The indexer has two overlapping conversion rules: the generic one swaps
    # `indexer.compressor` with `compressor.indexer`, the leaf one renames
    # `wq_b` to `q_b_proj`. Neither alone, nor both in either order, yields
    # the checkpoint spelling `indexer.compressor.wq_b`, so LazyTurtle tries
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

    def zero_route_recovery_context(
        self,
        *,
        looper,
        processor,
        layer_module: nn.Module,
        subset: dict[str, Any],
        task_names: tuple[str, ...],
    ):
        """Use the shared V4 learned-router recovery for target layers."""

        return DeepSeekV4MTPQuantizationModel.zero_route_recovery_context(
            self,
            looper=looper,
            processor=processor,
            layer_module=layer_module,
            subset=subset,
            task_names=task_names,
        )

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


class DeepSeekV4MTPQuantizationModel(DeepSeekV4QModel):
    """Host of the shared learned-router zero-route recovery context.

    Not a model definition. ``DeepSeekV4QModel``, ``Dots3NoteQModel``,
    ``GlmMoeDsaQModel`` and ``Glm5NextQModel`` call
    ``zero_route_recovery_context`` as an unbound method.
    """

    @contextmanager
    def zero_route_recovery_context(
        self,
        *,
        looper,
        processor,
        layer_module: nn.Module,
        subset: dict[str, Any],
        task_names: tuple[str, ...],
    ):
        """Top up under-covered experts from router-near same-selection rows."""

        ledger_provenance = getattr(processor, "_ledger_provenance", None)
        provenance = ledger_provenance() if callable(ledger_provenance) else None
        family_join = (
            provenance.get("family_join") if isinstance(provenance, dict) else None
        )
        recovery_recipe = zero_route_recovery_recipe(family_join)
        candidate_rank_min = recovery_recipe["candidate_rank_min"]
        candidate_rank_max = recovery_recipe["candidate_rank_max"]
        target_sample_count = recovery_recipe["target_sample_count"]
        router_top_k = candidate_rank_min - 1

        block_resolver = getattr(
            self,
            "zero_route_recovery_block_identity",
            None,
        )
        if callable(block_resolver):
            block_namespace, block_index, prefix = block_resolver(layer_module)
            if block_namespace not in {"base", "mtp"}:
                raise RuntimeError("route recovery resolved an invalid replay mode")
            if not isinstance(block_index, int) or block_index < 0:
                raise RuntimeError("route recovery resolved an invalid block index")
            if not isinstance(prefix, str) or not prefix:
                raise RuntimeError("route recovery resolved an invalid module prefix")
        else:
            mtp_blocks = tuple(getattr(self.model, "mtp", ()) or ())
            target_blocks = tuple(
                getattr(getattr(self.model, "model", None), "layers", ()) or ()
            )
            if layer_module in mtp_blocks:
                block_namespace = "mtp"
                block_index = mtp_blocks.index(layer_module)
                prefix = f"mtp.{block_index}.mlp.experts."
            elif layer_module in target_blocks:
                block_namespace = "base"
                block_index = target_blocks.index(layer_module)
                prefix = f"model.layers.{block_index}.mlp.experts."
            else:
                raise RuntimeError(
                    "DeepSeek V4 route recovery requires one canonical target "
                    "or MTP block"
                )
        router = getattr(getattr(layer_module, "mlp", None), "gate", None)
        if not has_learned_router_recovery(router):
            raise RuntimeError(
                "DeepSeek V4 route recovery requires a learned top-k router"
            )
        targets: dict[int, set[str]] = {}
        allowed = {"gate_proj", "up_proj", "down_proj"}
        for task_name in task_names:
            named_module = subset.get(task_name)
            full_name = getattr(named_module, "full_name", None)
            if not isinstance(full_name, str) or not full_name.startswith(prefix):
                raise RuntimeError(
                    "DeepSeek V4 zero-route recovery received an alien module"
                )
            remainder = full_name[len(prefix) :].split(".")
            if (
                len(remainder) != 2
                or not remainder[0].isdigit()
                or remainder[1] not in allowed
            ):
                raise RuntimeError(
                    f"DeepSeek V4 zero-route module is malformed: `{full_name}`"
                )
            targets.setdefault(int(remainder[0]), set()).add(remainder[1])
        if not targets:
            raise RuntimeError("DeepSeek V4 zero-route recovery has no targets")

        natural_counts: dict[int, int] = {}
        task_names_by_expert: dict[int, list[str]] = {}
        for task_name in task_names:
            named_module = subset[task_name]
            full_name = named_module.full_name
            expert_index = int(full_name[len(prefix) :].split(".", 1)[0])
            task = processor.tasks.get(task_name)
            route_evidence = (
                task.get("route_evidence") if isinstance(task, dict) else None
            )
            natural_count = (
                route_evidence.get("expert_route_count")
                if isinstance(route_evidence, dict)
                else None
            )
            if (
                isinstance(natural_count, bool)
                or not isinstance(natural_count, int)
                or not 0 <= natural_count < target_sample_count
            ):
                raise RuntimeError(
                    f"DeepSeek V4 recovery target has invalid natural count: `{full_name}`"
                )
            previous = natural_counts.setdefault(expert_index, natural_count)
            if previous != natural_count:
                raise RuntimeError(
                    "DeepSeek V4 recovery projection siblings disagree on natural rows"
                )
            task_names_by_expert.setdefault(expert_index, []).append(task_name)

        needed_by_expert = {
            expert: target_sample_count - natural_count
            for expert, natural_count in natural_counts.items()
        }
        candidate_rows: dict[int, dict[int, list[torch.Tensor]]] = {
            expert: {
                rank: []
                for rank in range(
                    candidate_rank_min,
                    candidate_rank_max + 1,
                )
            }
            for expert in targets
        }
        candidate_gaps: dict[int, dict[int, list[torch.Tensor]]] = {
            expert: {rank: [] for rank in ranks}
            for expert, ranks in candidate_rows.items()
        }
        retained_by_rank: dict[int, dict[int, int]] = {
            expert: dict.fromkeys(ranks, 0)
            for expert, ranks in candidate_rows.items()
        }
        observed_by_expert = dict.fromkeys(targets, 0)
        pending_ffn_input: torch.Tensor | None = None
        pending_keep_mask: torch.Tensor | None = None

        def set_pending_router_input(ffn_input: torch.Tensor) -> None:
            nonlocal pending_ffn_input, pending_keep_mask
            if pending_ffn_input is not None:
                raise RuntimeError("DeepSeek V4 recovery router input was not consumed")
            expert_input = ffn_input.reshape(-1, ffn_input.shape[-1])
            # Router rows include the BOS sinks, so align with padding only.
            from ...looper.loop_processor import active_padding_mask

            keep_mask = active_padding_mask(processor)
            if keep_mask is not None:
                keep_mask = keep_mask.reshape(-1).to(
                    device=expert_input.device,
                    dtype=torch.bool,
                )
                if keep_mask.numel() != expert_input.shape[0]:
                    raise RuntimeError(
                        "DeepSeek V4 recovery mask does not align with router rows"
                    )
            pending_ffn_input = expert_input
            pending_keep_mask = keep_mask

        def prepare_router_candidates(
            replay_block_index: int,
            block: nn.Module,
            ffn_input: torch.Tensor,
            proposal_token_ids: torch.Tensor,
        ) -> None:
            if replay_block_index != block_index or block is not layer_module:
                raise RuntimeError(
                    "DeepSeek V4 zero-route recovery replayed the wrong block"
                )
            expert_input = ffn_input.reshape(-1, ffn_input.shape[-1])
            if expert_input.shape[0] != proposal_token_ids.numel():
                raise RuntimeError(
                    "DeepSeek V4 recovery FFN rows do not align with proposal rows"
                )
            set_pending_router_input(ffn_input)

        def prepare_target_router_candidates(_module, inputs) -> None:
            if not inputs or not isinstance(inputs[0], torch.Tensor):
                raise RuntimeError(
                    "DeepSeek V4 recovery learned router has no tensor input"
                )
            set_pending_router_input(inputs[0])

        def capture_router_candidates(_module, _inputs, output) -> None:
            nonlocal pending_ffn_input, pending_keep_mask
            expert_input = pending_ffn_input
            keep_mask = pending_keep_mask
            pending_ffn_input = None
            pending_keep_mask = None
            if expert_input is None:
                raise RuntimeError(
                    "DeepSeek V4 recovery router ran without its FFN input"
                )
            if not isinstance(output, (tuple, list)) or len(output) != 3:
                raise RuntimeError("DeepSeek V4 recovery requires router triplets")
            logits = output[0]
            router = layer_module.mlp.gate
            if (
                not isinstance(logits, torch.Tensor)
                or logits.ndim != 2
                or logits.shape[0] != expert_input.shape[0]
                or int(getattr(router, "top_k", 0)) != router_top_k
                or logits.shape[1] < candidate_rank_max
            ):
                raise RuntimeError("DeepSeek V4 recovery router geometry is invalid")
            if keep_mask is not None:
                expert_input = expert_input[keep_mask]
                logits = logits[keep_mask]
            selected_indices = output[2]
            if not isinstance(selected_indices, torch.Tensor):
                raise RuntimeError("DeepSeek V4 recovery router indices are invalid")
            if keep_mask is not None:
                selected_indices = selected_indices[keep_mask]
            ranked_scores, ranked_indices = learned_router_ranked_choices(
                router,
                logits,
                rank_max=candidate_rank_max,
                selected_indices=selected_indices,
            )
            boundary = ranked_scores[:, router_top_k - 1]
            for expert_index in sorted(targets):
                needed = needed_by_expert[expert_index]
                candidate_indices = torch.nonzero(
                    ranked_indices[:, router_top_k:candidate_rank_max] == expert_index,
                    as_tuple=False,
                )
                observed_by_expert[expert_index] += int(candidate_indices.shape[0])
                for rank_offset in range(candidate_rank_max - router_top_k):
                    rank = rank_offset + candidate_rank_min
                    remaining = needed - retained_by_rank[expert_index][rank]
                    if remaining <= 0:
                        continue
                    row_indices = candidate_indices[
                        candidate_indices[:, 1] == rank_offset, 0
                    ][:remaining]
                    if row_indices.numel() == 0:
                        continue
                    candidate_rows[expert_index][rank].append(
                        expert_input.index_select(0, row_indices).detach().clone()
                    )
                    candidate_gaps[expert_index][rank].append(
                        (
                            boundary.index_select(0, row_indices)
                            - ranked_scores[row_indices, rank - 1]
                        )
                        .detach()
                        .float()
                        .cpu()
                    )
                    retained_by_rank[expert_index][rank] += int(row_indices.numel())
            del ranked_scores, ranked_indices, boundary

        def finish_router_candidates() -> None:
            if pending_ffn_input is not None or pending_keep_mask is not None:
                raise RuntimeError(
                    "DeepSeek V4 recovery ended with a pending router input"
                )
            experts = layer_module.mlp.experts
            for expert_index in sorted(targets):
                needed = needed_by_expert[expert_index]
                selected_rows: list[torch.Tensor] = []
                selected_gaps: list[torch.Tensor] = []
                selected_histogram = {
                    str(rank): 0
                    for rank in range(
                        candidate_rank_min,
                        candidate_rank_max + 1,
                    )
                }
                remaining = needed
                for rank in range(
                    candidate_rank_min,
                    candidate_rank_max + 1,
                ):
                    if remaining <= 0:
                        break
                    if not candidate_rows[expert_index][rank]:
                        continue
                    rank_rows = torch.cat(candidate_rows[expert_index][rank], dim=0)[
                        :remaining
                    ]
                    rank_gaps = torch.cat(candidate_gaps[expert_index][rank], dim=0)[
                        :remaining
                    ]
                    selected_rows.append(rank_rows)
                    selected_gaps.append(rank_gaps)
                    count = int(rank_rows.shape[0])
                    selected_histogram[str(rank)] = count
                    remaining -= count

                pure_identity_recovery = False
                identity_residual_count = 0
                if remaining > 0:
                    if (
                        natural_counts[expert_index] == 0
                        and observed_by_expert[expert_index] == 0
                    ):
                        pure_identity_recovery = True
                        identity_residual_count = remaining
                    else:
                        identity_residual_count = remaining
                    remaining = 0

                if pure_identity_recovery:
                    initialized_states: set[int] = set()
                    for task_name in task_names_by_expert[expert_index]:
                        task = processor.tasks.get(task_name)
                        capture = (
                            task.get("capture") if isinstance(task, dict) else None
                        )
                        state_id = id(getattr(capture, "_hessian_state", capture))
                        if state_id in initialized_states:
                            continue
                        initialized_states.add(state_id)
                        columns = getattr(capture, "columns", None)
                        partials = getattr(capture, "_device_hessian_partials", None)
                        sample_counts = getattr(capture, "_device_sample_counts", None)
                        if (
                            isinstance(columns, bool)
                            or not isinstance(columns, Integral)
                            or columns <= 0
                            or getattr(capture, "nsamples", None) != 0
                            or not isinstance(partials, dict)
                            or partials
                            or not isinstance(sample_counts, dict)
                            or sample_counts
                        ):
                            raise RuntimeError(
                                "DeepSeek V4 identity recovery found a nonempty capture"
                            )
                        columns = int(columns)
                        target_device = getattr(
                            capture, "hessian_accumulator_device", None
                        ) or getattr(capture, "_final_hessian_device_hint", None)
                        if target_device is None:
                            raise RuntimeError(
                                "DeepSeek V4 identity recovery has no Hessian owner"
                            )
                        target_device = torch.device(target_device)
                        capture.H = torch.eye(
                            columns,
                            dtype=torch.float32,
                            device=target_device,
                        ).mul_(2.0)
                        capture.nsamples = target_sample_count
                        capture._hessian_dirty = False
                        capture._final_hessian_device_hint = target_device
                    gap_summary = None
                    selected_candidate_count = 0
                    router_augmented_count = 0
                    identity_count = target_sample_count
                    recovery_mode = ZERO_ROUTE_RECOVERY_MODE_IDENTITY
                else:
                    selected_candidate_count = needed - identity_residual_count
                    expert_input = (
                        torch.cat(selected_rows, dim=0) if selected_rows else None
                    )
                    if (
                        expert_input is not None
                        and expert_input.shape[0] != selected_candidate_count
                    ):
                        raise RuntimeError(
                            "DeepSeek V4 recovery selected the wrong row count"
                        )
                    expert = experts[expert_index]
                    projections = targets[expert_index]
                    if expert_input is not None:
                        expert_parameter = next(expert.parameters(), None)
                        if (
                            expert_parameter is not None
                            and expert_input.device != expert_parameter.device
                        ):
                            expert_input = expert_input.to(
                                device=expert_parameter.device
                            )
                        if "down_proj" in projections:
                            gate = expert.gate_proj(expert_input)
                            up = expert.up_proj(expert_input)
                            limit = getattr(
                                expert,
                                "limit",
                                getattr(layer_module.mlp, "limit", None),
                            )
                            if limit is not None:
                                gate = gate.clamp(max=float(limit))
                                up = up.clamp(min=-float(limit), max=float(limit))
                            act_fn = getattr(
                                expert,
                                "act_fn",
                                getattr(layer_module.mlp, "act_fn", F.silu),
                            )
                            intermediate = act_fn(gate) * up
                            expert.down_proj(intermediate)
                            del gate, up, intermediate
                        else:
                            if "gate_proj" in projections:
                                expert.gate_proj(expert_input)
                            if "up_proj" in projections:
                                expert.up_proj(expert_input)
                    if identity_residual_count:
                        adjusted_states: set[int] = set()
                        for task_name in task_names_by_expert[expert_index]:
                            task = processor.tasks.get(task_name)
                            capture = (
                                task.get("capture") if isinstance(task, dict) else None
                            )
                            state_id = id(getattr(capture, "_hessian_state", capture))
                            if state_id in adjusted_states:
                                continue
                            adjusted_states.add(state_id)
                            columns = getattr(capture, "columns", None)
                            partials = getattr(
                                capture, "_device_hessian_partials", None
                            )
                            sample_counts = getattr(
                                capture, "_device_sample_counts", None
                            )
                            nsamples = getattr(capture, "nsamples", None)
                            if (
                                isinstance(columns, bool)
                                or not isinstance(columns, Integral)
                                or columns <= 0
                                or isinstance(nsamples, bool)
                                or not isinstance(nsamples, int)
                                or nsamples
                                != natural_counts[expert_index]
                                + selected_candidate_count
                                or not isinstance(partials, dict)
                                or not partials
                                or not isinstance(sample_counts, dict)
                                or set(sample_counts) != set(partials)
                                or sum(sample_counts.values()) != nsamples
                                or getattr(capture, "H", None) is not None
                                or not getattr(capture, "_hessian_dirty", False)
                            ):
                                partial_sample_total = (
                                    sum(sample_counts.values())
                                    if isinstance(sample_counts, dict)
                                    and all(
                                        isinstance(value, int)
                                        and not isinstance(value, bool)
                                        for value in sample_counts.values()
                                    )
                                    else None
                                )
                                raise RuntimeError(
                                    "DeepSeek V4 identity residual found an "
                                    "invalid empirical capture: "
                                    f"task={task_name!r} columns={columns!r} "
                                    f"nsamples={nsamples!r} "
                                    f"expected_nsamples="
                                    f"{natural_counts[expert_index] + selected_candidate_count} "
                                    f"partial_devices="
                                    f"{[str(value) for value in partials] if isinstance(partials, dict) else None!r} "
                                    f"sample_counts="
                                    f"{sample_counts if isinstance(sample_counts, dict) else None!r} "
                                    f"partial_sample_total={partial_sample_total!r} "
                                    f"hessian_materialized="
                                    f"{getattr(capture, 'H', None) is not None} "
                                    f"hessian_dirty="
                                    f"{getattr(capture, '_hessian_dirty', None)!r}"
                                )
                            columns = int(columns)
                            partial_device = sorted(
                                partials,
                                key=lambda value: (
                                    value.type,
                                    -1 if value.index is None else value.index,
                                ),
                            )[0]
                            partial = partials[partial_device]
                            if partial.dtype != torch.float32 or tuple(
                                partial.shape
                            ) != (columns, columns):
                                raise RuntimeError(
                                    "DeepSeek V4 identity residual found an "
                                    "invalid raw Hessian"
                                )
                            partial.diagonal().add_(float(identity_residual_count))
                            sample_counts[partial_device] += identity_residual_count
                            capture.nsamples += identity_residual_count
                    if selected_gaps:
                        gap_values = torch.cat(selected_gaps, dim=0).double()
                        gap_summary = {
                            "min": float(gap_values.min().item()),
                            "mean": float(gap_values.mean().item()),
                            "max": float(gap_values.max().item()),
                        }
                    else:
                        gap_summary = None
                    router_augmented_count = selected_candidate_count
                    identity_count = identity_residual_count
                    recovery_mode = (
                        ZERO_ROUTE_RECOVERY_MODE_MIXED
                        if identity_residual_count
                        else ZERO_ROUTE_RECOVERY_MODE_ROUTER_NEAR
                    )
                summary = {
                    "recovery_mode": recovery_mode,
                    "router_augmented_sample_count": router_augmented_count,
                    "identity_calibration_count": identity_count,
                    "candidate_rows_observed": observed_by_expert[expert_index],
                    "candidate_rows_selected": selected_candidate_count,
                    "candidate_rank_histogram": selected_histogram,
                    "candidate_score_gap": gap_summary,
                }
                for task_name in task_names_by_expert[expert_index]:
                    task = processor.tasks.get(task_name)
                    if not isinstance(task, dict):
                        raise RuntimeError("DeepSeek V4 recovery lost a processor task")
                    task["zero_route_recovery_capture"] = copy.deepcopy(summary)
                if not pure_identity_recovery and expert_input is not None:
                    del expert_input

        @contextmanager
        def suppress_direct_recovery_early_stop():
            """Keep capture hooks active without aborting direct expert calls.

            The subset's final ``HookedLinear`` carries ``forward_hook_last``
            so the ordinary model forward can stop once every requested hook
            has fired.  Recovery invokes those projections directly after the
            natural forward has already ended.  If the final subset module is
            under-covered, its otherwise-intentional ``StopForward`` would
            escape the recovery context after capturing the row.  Temporarily
            suppress only the early-stop flag; the hooks themselves must stay
            installed to accumulate the recovery Hessian.
            """

            restored: list[tuple[nn.Module, bool]] = []
            try:
                experts = layer_module.mlp.experts
                for expert_index in sorted(targets):
                    expert = experts[expert_index]
                    for projection in sorted(allowed):
                        projection_module = getattr(expert, projection)
                        if not hasattr(projection_module, "forward_hook_last"):
                            continue
                        enabled = projection_module.forward_hook_last
                        if not isinstance(enabled, bool):
                            raise RuntimeError(
                                "DeepSeek V4 recovery found an invalid "
                                "projection early-stop flag"
                            )
                        restored.append((projection_module, enabled))
                        projection_module.forward_hook_last = False
                yield
            finally:
                for projection_module, enabled in restored:
                    projection_module.forward_hook_last = enabled

        capture_spool = getattr(processor, "_active_capture_batch_spool", None)
        spool_recovery = capture_spool is not None
        if spool_recovery:
            expected_phase = (
                "down"
                if {projection for values in targets.values() for projection in values}
                == {"down_proj"}
                else "gate-up"
            )
            if capture_spool.phase != expected_phase:
                raise RuntimeError(
                    "DeepSeek V4 recovery spool belongs to another projection phase"
                )
            expected_batches = int(capture_spool.key["expected_batches"])
            if capture_spool.committed_indices != frozenset(range(expected_batches)):
                raise RuntimeError(
                    "DeepSeek V4 recovery requires every natural capture batch"
                )
            candidate_width = candidate_rank_max - candidate_rank_min + 1
            for batch_index in range(expected_batches):
                tensors, _metadata = capture_spool.load(batch_index)
                expert_input = tensors.get("router_input")
                candidate_indices = tensors.get("candidate_indices")
                candidate_score_gaps = tensors.get("candidate_score_gaps")
                if (
                    not isinstance(expert_input, torch.Tensor)
                    or not isinstance(candidate_indices, torch.Tensor)
                    or not isinstance(candidate_score_gaps, torch.Tensor)
                    or expert_input.ndim != 2
                    or candidate_indices.shape
                    != (expert_input.shape[0], candidate_width)
                    or candidate_score_gaps.shape != candidate_indices.shape
                ):
                    raise RuntimeError(
                        "routed MoE recovery batch lacks the configured "
                        f"rank-{candidate_rank_min}--{candidate_rank_max} evidence"
                    )
                candidate_indices = candidate_indices.to(torch.int64)
                for expert_index in sorted(targets):
                    matches = candidate_indices.eq(expert_index)
                    observed_by_expert[expert_index] += int(matches.sum().item())
                    for rank_offset in range(candidate_width):
                        rank = candidate_rank_min + rank_offset
                        remaining = (
                            needed_by_expert[expert_index]
                            - retained_by_rank[expert_index][rank]
                        )
                        if remaining <= 0:
                            continue
                        row_indices = torch.nonzero(
                            matches[:, rank_offset], as_tuple=False
                        )[:, 0][:remaining]
                        if row_indices.numel() == 0:
                            continue
                        candidate_rows[expert_index][rank].append(
                            expert_input.index_select(0, row_indices).clone()
                        )
                        candidate_gaps[expert_index][rank].append(
                            candidate_score_gaps[row_indices, rank_offset]
                            .float()
                            .clone()
                        )
                        retained_by_rank[expert_index][rank] += int(row_indices.numel())
                del tensors

            try:
                yield False
                with suppress_direct_recovery_early_stop():
                    finish_router_candidates()
            finally:
                pass
            return

        @contextmanager
        def pause_normal_mlp_capture():
            looper._set_processor_hooks_paused(processor, True)
            try:
                yield
            finally:
                looper._set_processor_hooks_paused(processor, False)

        force_attr = "_gptqmodel_mtp_zero_route_force"
        pause_attr = "_gptqmodel_mtp_normal_mlp_capture_context"
        force_installed = False
        pause_installed = False
        router_pre_handle = None
        base_hooks_paused = False
        uses_router_hooks = block_namespace == "base" or bool(
            getattr(self, "zero_route_recovery_uses_router_hooks", False)
        )
        if not uses_router_hooks:
            if hasattr(layer_module, force_attr) or hasattr(layer_module, pause_attr):
                raise RuntimeError(
                    "DeepSeek V4 zero-route recovery context is already active"
                )
            setattr(layer_module, force_attr, prepare_router_candidates)
            setattr(layer_module, pause_attr, pause_normal_mlp_capture)
            force_installed = True
            pause_installed = True
        else:
            router_pre_handle = router.register_forward_pre_hook(
                prepare_target_router_candidates
            )
        router_handle = layer_module.mlp.gate.register_forward_hook(
            capture_router_candidates
        )
        try:
            if uses_router_hooks:
                looper._set_processor_hooks_paused(processor, True)
                base_hooks_paused = True
            yield
            if base_hooks_paused:
                looper._set_processor_hooks_paused(processor, False)
                base_hooks_paused = False
            router_handle.remove()
            router_handle = None
            if router_pre_handle is not None:
                router_pre_handle.remove()
                router_pre_handle = None
            with suppress_direct_recovery_early_stop():
                finish_router_candidates()
        finally:
            if base_hooks_paused:
                looper._set_processor_hooks_paused(processor, False)
            if router_handle is not None:
                router_handle.remove()
            if router_pre_handle is not None:
                router_pre_handle.remove()
            if pause_installed:
                delattr(layer_module, pause_attr)
            if force_installed:
                delattr(layer_module, force_attr)


__all__ = [
    "MTP_CAPTURE_ATTENTION_MASK",
    "MTP_CAPTURE_DECODE_MASK",
    "MTP_CAPTURE_INPUT_IDS",
    "DeepSeekV4MTPQuantizationModel",
    "DeepSeekV4QModel",
    "patch_deepseek_v4_router_precision",
    "patch_deepseek_v4_checkpoint_precision",
]
