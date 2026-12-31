# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader


class _NativeLoader(LocalModelLoader):
    def __get__(self, instance, owner):
        # Puzzle and Omni own different architectures and their own migration.
        return self if owner is NemotronHQModel else BaseQModel.loader


class _LegacySiblingPolicy:
    def __get__(self, instance, owner):
        return owner is not NemotronHQModel


class _NativeExtraTensors:
    def __get__(self, instance, owner):
        return {"prefixes": ["mtp"]} if owner is NemotronHQModel else None


# Decoder-layer declaration for the Nemotron-H mixer family.
#
# The language backbone of the multimodal Nemotron Omni variant is the same
# Nemotron-H decoder, mounted under a different decoder prefix. Both
# definitions must publish the identical layer inventory: a change that only
# reaches one of them leaves every routed expert, shared expert, router and SSM
# convolution of the other in the source dtype with no error (issue #4355).
NEMOTRON_H_LAYER_MODULES = {
    "norm": ("norm:!",),
    # NemotronH's MLP is `down(act(up(x)))` with no gate, and
    # the default activation is `relu2`. `relu(x)^2` is not positively
    # homogeneous, so `up`'s output is not `down`'s input
    # scale source (fold error 2.2e-2).
    # `out_proj` consumes the SSM output produced from `in_proj`, so it must be
    # a later subset. A layer has one mixer type, so sharing index 3 with the
    # dense MLP gate/up (which never coexist with `out_proj`) is free.
    "mixer": ("q:0", "k:0", "v:0", "out:1", "in_proj:2", "out_proj:3", "gate:3", "up:3:nosrc", "down:4"),
    # The SSM conv is checkpoint-owned but is not a quantizable Linear.
    "mixer.conv1d": ("conv1d:!",),
    # Routed top-k router keeps its checkpoint dtype.
    "mixer.router": ("router:!",),
    # Shared experts are dense Linears; declare them so they do not stay
    # in the source dtype just because the MoE root is nested. They read the
    # block input norm, and their own `up` is not a fold source: the
    # expert MLP is `down(relu2(up(x)))`, the same non-homogeneous
    # activation that makes the dense `mixer.up` unsafe.
    "mixer.shared_experts": ("up:0:nosrc", "down:1"),
    # Latent-MoE layouts (`moe_latent_size` set) own a low-rank pair around the
    # routed experts. The native forward is `experts(fc1_latent_proj(x))`
    # followed by `fc2_latent_proj`, so the declarations must keep that order
    # for sequential quantization. Distinct group ids avoid merging these
    # blocks into the Mamba/attention groups above.
    "mixer.fc1_latent_proj:5": ("fc1_latent_proj:0",),
    # Routed experts are the same `relu2` MLP, so `up` is not a source
    # here either.
    "mixer.experts:moe": {
        "#": ("up:0:nosrc", "down:1"),
    },
    "mixer.fc2_latent_proj:6": ("fc2_latent_proj:0",),
}


class NemotronHQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    loader = _NativeLoader(
        config_class="gptqmodel.models.ports.nemotron_h.NemotronHConfig",
        model_class="gptqmodel.models.ports.nemotron_h.NemotronHForCausalLM",
    )
    require_trust_remote_code = _LegacySiblingPolicy()
    require_monkeypatch = False
    out_of_model_tensors = _NativeExtraTensors()
    layer_modules_strict = False
    # Routed-expert cardinality lives on `n_routed_experts` (not `num_experts`).
    dynamic_expert_index = "n_routed_experts"
    pre_lm_head_norm_module = "model.final_layernorm"

    # Transformers 5.22 renamed the native tree root ``backbone`` -> ``model``
    # through the ``nemotron_h`` checkpoint conversion mapping. The definition
    # must describe the runtime tree, so it uses ``model`` directly.
    module_tree = [
        "model",
        "layers",
        "#",
        NEMOTRON_H_LAYER_MODULES,
    ]

    def _build_layer_type_attn_mask(
        self, text_config, layer_type, hidden_states, raw_attention_mask, position_ids
    ):
        # Nemotron-H's dense and MoE mixers never consume an attention mask.
        # Marking them mask-independent lets replay reach their projections
        # without synthesizing a mask they would ignore.
        if layer_type in {"mlp", "moe"}:
            return None
        return super()._build_layer_type_attn_mask(
            text_config, layer_type, hidden_states, raw_attention_mask, position_ids
        )

    @classmethod
    def _resolve_effective_module_tree(cls, model, quantize_config, detector=None):
        tree = super()._resolve_effective_module_tree(model, quantize_config, detector=detector)
        if cls is NemotronHQModel and getattr(getattr(model, "config", None), "model_type", None) == "nemotron_h":
            # The SSM state parameters are not modules, so they must not close the
            # attention q/k/v subset. Appended to `mixer` they became its last
            # entry; `_try_update_last_module` cannot resolve a Parameter, so
            # the next projection (`out`) fell back to the block norm and
            # `_merge_shared_source_nodes` folded q/k/v and `out` into one
            # group. `out` reads the attention output, not the norm, and that
            # group changed the layer output by 8.1e-02. Declared as their own
            # trailing subsets they keep their `:!` ownership without taking
            # part in the projection ordering.
            tree[-1]["mixer"] = tuple(
                name for name in tree[-1]["mixer"]
                if name not in {"A_log:!", "D:!", "dt_bias:!"}
            )
            for name in ("A_log", "D", "dt_bias"):
                tree[-1][f"mixer.{name}"] = (f"{name}:!",)
            tree[-1]["mixer.norm"] = ("norm:!",)
        return tree

    def awq_get_modules_for_scaling(self, module, input_feat, module_kwargs):
        if type(self) is NemotronHQModel:
            # Only the MoE mixer is fold-free. Its norm feeds the shared expert
            # and every routed expert, while the latent projections interpose a
            # second input width; a single affine fold cannot compensate both
            # branches. Measured on the native tiny layout: a shared-expert-only
            # fold changed the layer output by 2.445e-02, and with
            # `moe_latent_size` the emitted groups mix 32-wide and 16-wide
            # consumers (and fold a down into an unrelated latent
            # projection). Mamba, full-attention and dense-MLP layers use the
            # generic planner unchanged.
            from ..ports.native.nemotron_h.modeling_nemotron_h import NemotronHMoE

            if isinstance(getattr(module, "mixer", None), NemotronHMoE):
                return []
        return super().awq_get_modules_for_scaling(module, input_feat, module_kwargs)

