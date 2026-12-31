# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks


class Raon1MiniQModel(BaseQModel):
    """KRAFTON Raon-1 mini hybrid RDA/MLA model with routed MoE layers."""
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA


    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.raon1_mini.configuration_raon1_mini.Raon1MiniConfig",
        model_class="gptqmodel.models.ports.raon1_mini.modeling_raon1_mini.Raon1MiniForCausalLM",
        tokenizer_class="gptqmodel.models.ports.raon1_mini.tokenization_raon1_mini.Raon1MiniTokenizer",
    )
    dynamic_expert_index = "num_experts"
    pre_lm_head_norm_module = "model.norm"
    layer_modules_strict = False
    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()

    # RDA and MLA layers have different projection names. Raon-mHC control
    # modules are intentionally left in full precision.
    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn_raon_mhc": ("self_attn_raon_mhc:!", "res:!"),
            "self_attn": (
                "q:0",
                "k:0",
                "v:0",
                "q_a_proj:0",
                "q_b_proj:0",
                "kv_a_proj_with_mqa:0",
                "kv_b_proj:0",
                "g_proj:0",
                "b_proj:0",
                "rda_w_proj:0",
                "f_a_proj:0",
                "f_b_proj:0",
                "out:1",
                "q_a_layernorm:!",
                "kv_a_layernorm:!",
                "o_norm:!",
                "q_conv1d:!",
                "k_conv1d:!",
                "v_conv1d:!",
                "A_log:!",
                "dt_bias:!",
            ),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp_raon_mhc": ("mlp_raon_mhc:!", "res:!"),
            "mlp": {
                "": ("gate:0", "up:0", "down:1"),
            },
            "moe:moe": {
                "router": ("router:!", "e_score_correction_bias:!"),
                "experts": {
                    "#": ("gate:0", "up:0", "down:1"),
                },
                "shared_experts": ("gate:0", "up:0", "down:1"),
            },
        },
    ]

    def awq_fold_declarations(self, layer):
        # Only the two decoder norms are fold sources. SiTU-GLU bounds `up`
        # with tanh, so `up -> down` is not neutral, and `out` reads
        # the gated o_norm (RDA) or gated attention context (MLA), not `v`.
        sources = ("input_layernorm", "post_attn_layernorm")
        return [fold for fold in super().awq_fold_declarations(layer) if fold.source in sources]

    def awq_module_replay_inputs(self, module, x, module_kwargs):
        x, module_kwargs = super().awq_module_replay_inputs(module, x, module_kwargs)
        # RDA/MLA take the decoder's `cache` and `layer_idx` positionally; the
        # layer capture records neither. Replay runs without a cache.
        for index, layer in enumerate(self.model.model.layers):
            if module is getattr(layer, "self_attn", None):
                return x, {**module_kwargs, "cache": None, "layer_idx": index}
        return x, module_kwargs

    def pre_quantize(self, module, module_path: str | None = None):
        # The released checkpoint stores routed experts as MXFP8 blocks. The
        # looper quantizes one layer at a time, so expand only this layer's
        # experts to dense weights before the normal W4 path sees them. The
        # checkpoint remains the lazy source for every other layer.
        module = super().pre_quantize(module, module_path=module_path)
        if self.model.config.raon_mxfp8_config:
            self._materialize_mxfp8_experts(module)
        return module

    @staticmethod
    def _materialize_mxfp8_experts(module) -> None:
        import torch
        from torch import nn

        from ..ports.raon1_mini.modeling_raon1_mini import (
            Raon1MiniRoutedLinear,
            dequantize_mxfp8,
        )

        dense_dtype = next(
            (
                parameter.dtype
                for parameter in module.parameters()
                if parameter.is_floating_point() and parameter.dtype != torch.float8_e4m3fn
            ),
            torch.bfloat16,
        )
        for name, child in list(module.named_modules()):
            if not isinstance(child, Raon1MiniRoutedLinear):
                continue
            if child.weight.dtype != torch.float8_e4m3fn:
                continue
            if child.weight.is_meta:
                raise RuntimeError(
                    f"Raon MXFP8 expert `{name}` was not materialized before quantization."
                )
            parent = module
            parts = name.split(".")
            for part in parts[:-1]:
                parent = getattr(parent, part)
            dense = nn.Linear(
                child.in_features,
                child.out_features,
                bias=child.bias is not None,
                device=child.weight.device,
                dtype=dense_dtype,
            )
            with torch.no_grad():
                dense.weight.copy_(dequantize_mxfp8(child.weight, child.weight_scale_inv, dense_dtype))
                if child.bias is not None:
                    dense.bias.copy_(child.bias.to(dense_dtype))
            setattr(parent, parts[-1], dense)

    def prepare_layer_replay_kwargs(self, layer, layer_input, additional_inputs, target_device):
        # Let the base hook consume the captured per-layer-type mask/rotary state
        # before Raon's cache-specific kwargs are applied.
        additional_inputs = super().prepare_layer_replay_kwargs(layer, layer_input, additional_inputs, target_device)
        # Raon decoder layers take `cache`, not the Transformers `use_cache` flag.
        additional_inputs.pop("use_cache", None)
        additional_inputs.setdefault("cache", None)
        return additional_inputs


__all__ = ["Raon1MiniQModel"]
