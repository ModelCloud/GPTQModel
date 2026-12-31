# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel import capabilities as caps

from ..fusable import FusableConfig
from ..local import LocalModelLoader
from .qwen3 import Qwen3QModel
from .qwen3_5 import Qwen3_5QModel


class Qwen3_5TextQModel(Qwen3QModel):
    """
    Text-only Qwen 3.5 shells use the standard causal LM loader and keep their
    decoder stack directly under `model.layers`.
    """
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH


    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )
    fusable = FusableConfig("qwen3_5_text").merge(Qwen3_5QModel.fusable)


    shared_input_verified_model_types = frozenset({"qwen3_5_text"})

    layer_modules_strict = False

    pre_lm_head_norm_module = "model.norm"

    rotary_embedding = "model.rotary_emb"

    # Preserve auxiliary MTP/draft-head tensors when present.
    # Dense text-only Qwen3.5/Qwen3.6 models can ship mtp.* tensors in
    # auxiliary safetensors files.
    out_of_model_tensors = {"prefixes": ["mtp"]}

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("q_norm:!", "q:0:in=x", "k_norm:!", "k:0:in=x", "v:0:in=x", "out:1"),
            "linear_attn": (
                "norm:!",
                "conv1d:!",
                "in_proj_qkv:0:in=x",
                "in_proj_z:1:in=x",
                "in_proj_b:!:1",
                "in_proj_a:!:1",
                "out_proj:2",
            ),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp": ("gate:0:in=x", "up:0:in=x", "down:1"),
        },
    ]
