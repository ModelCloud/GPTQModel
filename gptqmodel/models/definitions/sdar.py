# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""SDAR block-diffusion language model definition."""

import torch

from gptqmodel import capabilities as caps

from ...utils.attn_mask import position_ids_from_mask
from ..base import BaseQModel
from ..local import LocalModelLoader


def checkpoint_key_for_load(name: str) -> str:
    prefix = "model.norm."
    if name.startswith(prefix):
        return "model.final_layernorm." + name[len(prefix):]
    return name


def checkpoint_key_for_save(name: str) -> str:
    return name


class SDARQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.sdar.SDARConfig",
        model_class="gptqmodel.models.ports.sdar.SDARForCausalLM",
        tokenizer_class="gptqmodel.models.ports.qwen.tokenization_qwen2.Qwen2Tokenizer",
        checkpoint_key_for_load=checkpoint_key_for_load,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key_for_load)
    checkpoint_key_for_save = staticmethod(checkpoint_key_for_save)

    pre_lm_head_norm_module = "model.final_layernorm"
    # Projection fusion for the block-diffusion mask has not been qualified.
    fusable = None

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!:norm",),
            "self_attn": (
                "q_norm:!:norm",
                "k_norm:!:norm",
                "q:0:q:in=x",
                "k:0:k:in=x",
                "v:0:v:in=x",
                "out:1:o",
            ),
            "post_attn_layernorm": ("post_attn_layernorm:!:norm",),
            "mlp": ("gate:0:gate:in=x", "up:0:up:in=x", "down:1:down"),
        },
    ]

    def awq_fold_declarations(self, layer):
        # Block visibility couples channels inside and across blocks; no fold
        # has been qualified, so plain quantization is the supported policy.
        return []

    @staticmethod
    def _block_visibility(attention_mask: torch.Tensor, block_size: int = 8) -> torch.Tensor:
        keep = attention_mask != 0
        blocks = (keep.long().cumsum(dim=-1) - 1) // block_size
        visible = blocks[:, :, None] >= blocks[:, None, :]
        return (visible & keep[:, None, :]).unsqueeze(1)

    def run_input_capture(self, example, use_cache: bool, data_device):
        example = dict(example)
        mask = example.get("attention_mask")
        if mask is None:
            input_ids = example.get("input_ids")
            if torch.is_tensor(input_ids):
                mask = torch.ones_like(input_ids, dtype=torch.bool)
                if mask.ndim == 1:
                    mask = mask.unsqueeze(0)
        if torch.is_tensor(mask) and mask.ndim == 2:
            if "position_ids" not in example:
                example["position_ids"] = position_ids_from_mask(mask != 0)
            example["attention_mask"] = self._block_visibility(mask)
        return super().run_input_capture(example, use_cache, data_device)
