# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel.quantization.config import METHOD
from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key

from ..base import BaseQModel
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks


_INDEXER_PROJECTIONS = {"wq_b": "q", "wk": "k"}


def _indexer_key_for_load(name: str) -> str:
    parent, indexer, suffix = name.partition("indexer.")
    if not indexer or (parent and not parent.endswith(".")):
        return name
    projection, dot, tail = suffix.partition(".")
    return f"{parent}{indexer}{_INDEXER_PROJECTIONS.get(projection, projection)}{dot}{tail}"


def _ignored_layer_patterns(model) -> tuple[str, ...]:
    quantization = getattr(model.config, "quantization_config", None)
    if quantization is None:
        return ()
    if isinstance(quantization, dict):
        raw = quantization.get("ignored_layers") or ()
    else:
        raw = quantization.ignored_layers
    patterns = []
    for entry in raw:
        key = str(entry).strip().rstrip(".")
        if key.endswith(".weight"):
            key = key[: -len(".weight")]
        elif key.endswith(".bias"):
            key = key[: -len(".bias")]
        patterns.append(canonicalize_checkpoint_key(_indexer_key_for_load(key)))
    return tuple(patterns)


def _matches_ignored_pattern(module_name: str, pattern: str) -> bool:
    return (
        module_name == pattern
        or module_name.endswith(f".{pattern}")
        or f".{pattern}." in module_name
    )


class GigaChat4QModel(BaseQModel):
    """GPT-QModel definition for GigaChat 4 hybrid MLA/DSA/GDN MoE."""

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.gigachat4.GigaChat4Config",
        model_class="gptqmodel.models.ports.gigachat4.GigaChat4ForCausalLM",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
        checkpoint_key_for_load=_indexer_key_for_load,
    )
    checkpoint_key_for_load = staticmethod(_indexer_key_for_load)
    lazy_checkpoint_aliases = tuple(
        (rf"\.indexer\.{runtime}\.", f".indexer.{released}.")
        for released, runtime in _INDEXER_PROJECTIONS.items()
    )
    fusable = None

    layer_modules_strict = False
    dynamic_expert_index = "n_routed_experts"
    pre_lm_head_norm_module = "model.norm"
    rotary_embedding = "model.rotary_emb"
    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()

    @property
    def out_of_model_tensors(self):
        config = self.model.config
        count = config.num_nextn_predict_layers
        if not count:
            return None
        start = config.layers_hidden
        return {
            "prefixes": [
                f"model.layers.{index}" for index in range(start, start + count)
            ]
        }

    def awq_fold_declarations(self, layer):
        # Gated norms are input-dependent, MLA crosses normalization and output
        # gating boundaries, GDN crosses convolution/recurrent state, and the
        # released checkpoint stores ignored layers in a mixed FP8 layout.
        # Keep the policy explicitly plain; every supported linear still
        # quantizes without a norm fold.
        return []

    @classmethod
    def simple_layer_modules(
        cls,
        model_config,
        quantize_config,
        is_awq_quantize: bool = False,
        include_capture_only: bool = False,
    ):
        modules = super().simple_layer_modules(
            model_config,
            quantize_config,
            is_awq_quantize=is_awq_quantize,
            include_capture_only=include_capture_only,
        )
        if (
            quantize_config is not None
            and quantize_config.method == METHOD.FP8
        ):
            # The released FP8 checkpoint stores the indexer query projection as FP8,
            # although it is deliberately outside the GPTQ/AWQ candidate plan.
            modules = [*modules, ["self_attn.indexer.q"]]
        return modules

    @classmethod
    def should_quantize_module(
        cls,
        model,
        module_name: str,
        module,
        quantize_config,
    ) -> bool:
        if (
            quantize_config is not None
            and quantize_config.method == METHOD.FP8
        ):
            for pattern in _ignored_layer_patterns(model):
                if _matches_ignored_pattern(module_name, pattern):
                    return False
        return super().should_quantize_module(
            model, module_name, module, quantize_config
        )

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": (
                "input_layernorm:!",
                "gate_up_projection:!",
                "gate_down_projection:!",
            ),
            "post_attention_layernorm": (
                "post_attention_layernorm:!",
                "gate_up_projection:!",
                "gate_down_projection:!",
            ),
            "post_self_attn_layernorm": (
                "post_self_attn_layernorm:!",
                "gate_up_projection:!",
                "gate_down_projection:!",
            ),
            "post_feedforward_layernorm": (
                "post_feedforward_layernorm:!",
                "gate_up_projection:!",
                "gate_down_projection:!",
            ),
            "self_attn": (
                "q_a_layernorm:!",
                "q_a_layernorm.gate_up_projection:!",
                "q_a_layernorm.gate_down_projection:!",
                "kv_a_layernorm:!",
                "kv_a_layernorm.gate_up_projection:!",
                "kv_a_layernorm.gate_down_projection:!",
                # DSA indexer weights are never GPTQ/AWQ candidates. The
                # released FP8 load path selects only indexer.q separately.
                "indexer.k_norm:!",
                "indexer.weights_proj:!",
                "indexer.k:!",
                "indexer.q:!",
                "q:0",
                "q_a_proj:0",
                "q_b_proj:1",
                "kv_a_proj_with_mqa:0",
                "kv_b_proj:1",
                "gate:!",
                "in_proj_qkvz:0",
                "in_proj_ba:!",
                "conv1d:!",
                "A_log:!",
                "dt_bias:!",
                "norm:!",
                "out:2",
            ),
            "mlp:moe": {
                "": ("gate:0", "up:0", "down:1"),
                "router": ("router:!", "e_score_correction_bias:!"),
                "experts": {
                    "#": ("gate:0", "up:0", "down:1"),
                },
                "shared_experts": ("gate:0", "up:0", "down:1"),
                "shared_expert_sigmoid:!": (),
            },
        },
    ]


__all__ = ["GigaChat4QModel"]
