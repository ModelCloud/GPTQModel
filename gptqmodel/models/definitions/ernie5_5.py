# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""ERNIE 5.5 Flash definition with projection-level GPTQ."""

from os import fspath

import torch

from ...quantization.config import METHOD, QuantizeConfig
from ...utils.backend import BACKEND, PROFILE, normalize_backend
from ...utils.hf import (
    INTERNAL_CHECKPOINT_SELECTION_KWARG,
    get_config_selection_kwargs,
    load_hf_tokenizer,
    normalize_torch_dtype_kwarg,
)
from ...utils.model import MODALITY
from .._const import DEFAULT_MAX_SHARD_SIZE
from ..base import BaseQModel
from ..local import LocalModelLoader


class Ernie5_5QModel(BaseQModel):
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.ernie5_5.configuration.Ernie5_5Config",
        model_class="gptqmodel.models.ports.ernie5_5.modeling.Ernie5_5ForCausalLM",
        tokenizer_class="gptqmodel.models.ports.runtime.TokenizersBackend",
        config_architectures=("Ernie5_5_MoeForCausalLM",),
    )
    require_trust_remote_code = False
    modality = [MODALITY.TEXT]
    layer_modules_strict = False
    lm_head = "lm_head"
    pre_lm_head_norm_module = "final_layernorm"
    dynamic_expert_index = "n_routed_experts"
    out_of_model_tensors = {"prefixes": ["mtp"]}

    module_tree = [
        "layers",
        "#",
        {
            "input_layernorm:!": (),
            "post_attention_layernorm:!": (),
            "attn_hc:!": (),
            "ffn_hc:!": (),
            "self_attn:!": {
                "": (
                    "wq_a",
                    "q_norm:!",
                    "wq_b",
                    "wkv",
                    "wkv_a",
                    "wkv_b",
                    "kv_norm:!",
                    "wo_a",
                    "wo_b",
                    "gate:!",
                    "vha_u:!",
                    "vha_v:!",
                    "attn_sink:!",
                ),
                "compressor:!": ("wkv:!", "wgate:!", "ape:!", "norm:!"),
                "indexer:!": ("wq_b:!", "weights_proj:!", "wk:!", "k_norm:!"),
            },
            "mlp:moe": {
                "": ("gate", "up", "down", "fc1_latent_proj", "fc2_latent_proj"),
                "router:!": ("weight:!", "weight_1:!", "e_score_correction_bias:!", "routed_scaling_factor:!"),
                "experts": {"#": ("gate", "up", "down")},
                "shared_experts": ("gate", "up", "down"),
                "latent_norm:!": (),
            },
        },
    ]

    @classmethod
    def from_pretrained(cls, pretrained_model_id_or_path, quantize_config=None, profile=PROFILE.AUTO, **kwargs):
        if quantize_config is not None and quantize_config.method != METHOD.GPTQ:
            raise ValueError("ERNIE 5.5 projection quantization uses GPTQ only")
        if profile != PROFILE.AUTO:
            raise ValueError("ERNIE 5.5 Flash supports the default load profile")
        loaded = cls.from_quantized(pretrained_model_id_or_path, **kwargs)
        if quantize_config is not None:
            if loaded.quantized:
                raise ValueError("ERNIE 5.5 projection quantization requires a published source checkpoint")
            loaded.quantize_config = quantize_config
        return loaded

    @classmethod
    def from_quantized(
        cls,
        model_id_or_path,
        placement=None,
        device=None,
        backend=BACKEND.AUTO,
        adapter=None,
        trust_remote_code=False,
        fuse=False,
        module_tree=None,
        kernel=None,
        p2p=None,
        runtime=None,
        **kwargs,
    ):
        from ..loader import _reject_accelerate_placement_kwargs, resolve_accel_device

        _reject_accelerate_placement_kwargs("Ernie5_5QModel.from_quantized", kwargs)
        device = resolve_accel_device(device)
        checkpoint_selection = kwargs.pop(INTERNAL_CHECKPOINT_SELECTION_KWARG, None)
        if adapter is not None or any(kwargs.pop(name, None) for name in (
            "allow_remote_adapter", "adapter_revision", "adapter_sha256",
        )):
            raise ValueError("ERNIE 5.5 Flash does not support adapters")
        if fuse:
            raise ValueError("ERNIE 5.5 Flash has no fused executor")
        backend = normalize_backend(backend)
        if backend == BACKEND.GPTQ_TORCH:
            backend = BACKEND.TORCH
        if module_tree is not None or backend not in (BACKEND.AUTO, BACKEND.TORCH):
            raise ValueError("ERNIE 5.5 Flash uses its built-in module tree and the auto or torch backend")
        if p2p is not None or runtime is not None or kernel is not None:
            raise ValueError("ERNIE 5.5 Flash supports only its default runtime settings")

        from ..ports.ernie5_5.checkpoint import load_checkpoint

        model_id_or_path = fspath(model_id_or_path)
        tokenizer_trust = kwargs.pop("tokenizer_trust_remote_code", trust_remote_code)
        kwargs.pop("code_revision", None)
        normalize_torch_dtype_kwarg(kwargs, api_name="Ernie5_5QModel.from_quantized")
        dtype = kwargs.pop("dtype", "auto")
        explicit_tokenizer = kwargs.pop("tokenizer", None)
        selection = get_config_selection_kwargs(kwargs)
        unsupported = set(kwargs) - selection.keys()
        if unsupported:
            raise TypeError(f"Unsupported ERNIE 5.5 Flash load arguments: {', '.join(sorted(unsupported))}")
        if checkpoint_selection is not None:
            selection = checkpoint_selection.hub_kwargs
        model, local_path, selection = load_checkpoint(
            model_id_or_path, selection=selection, dtype=dtype, device=device, placement=placement,
            backend=backend, loader=cls.loader, kernel=kernel,
        )
        if explicit_tokenizer is not None:
            tokenizer = load_hf_tokenizer(
                explicit_tokenizer, model_config=model.config, trust_remote_code=tokenizer_trust,
            )
        else:
            tokenizer = load_hf_tokenizer(
                model_id_or_path, model_config=model.config, trust_remote_code=tokenizer_trust, **selection,
            )
        quantized = bool(model.config.gptqmodel_ernie_projections)
        quantize_config = QuantizeConfig.from_quant_config(model.config.quantization_config) if quantized else None
        return cls(
            model, quantized=quantized, quantize_config=quantize_config, tokenizer=tokenizer, model_local_path=local_path,
        ).eval()

    @torch.compiler.disable
    def quantize(self, calibration=None, *, projections=None):
        from ..ports.ernie5_5.gptq import quantize_projections

        with self.model.calibration():
            return quantize_projections(self, calibration, projections)

    def save(
        self, save_dir, safetensors_metadata=None, max_shard_size=DEFAULT_MAX_SHARD_SIZE,
        meta_quantizer=None, eora_path=None, split_by=None,
    ):
        from ..ports.ernie5_5.writer import save_checkpoint

        if eora_path is not None or split_by is not None:
            raise ValueError("ERNIE 5 checkpoint save uses a single indexed model with all its components")
        return save_checkpoint(
            self, save_dir, safetensors_metadata=safetensors_metadata,
            max_shard_size=max_shard_size, meta_quantizer=meta_quantizer,
        )

    def save_quantized(self, save_dir, **kwargs):
        if not self.quantized:
            raise ValueError("Call quantize() before saving an ERNIE 5.5 quantized checkpoint")
        return self.save(save_dir, **kwargs)

    save_pretrained = save
