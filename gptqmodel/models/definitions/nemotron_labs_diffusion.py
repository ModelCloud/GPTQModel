# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import inspect

import torch

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader


class NemotronLabsDiffusionQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.DIFFUSION})
    SUPPORTS = caps.SDPA

    require_trust_remote_code = False
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.nemotron_labs_diffusion.NemotronLabsDiffusionConfig",
        model_class="gptqmodel.models.ports.nemotron_labs_diffusion.NemotronLabsDiffusionModel",
    )

    lm_head = "diffusion_head"
    pre_lm_head_norm_module = "encoder.norm"

    awq_scale_optimize_shape_dependent_modules = ["self_attn.out"]

    # The tri-mode decoder is checkpoint-owned under encoder.layers.
    module_tree = [
        "encoder",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("q:0", "k:0", "v:0", "out:1"),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp": ("gate:0", "up:0", "down:1"),
        },
    ]

    def awq_module_replay_inputs(self, module, x, module_kwargs):
        """Rebuild the Llama-4 query scale for the packed replay rows.

        ``Ministral3Model.forward`` derives ``scale_position_ids`` from the
        calibration batch's positions and passes it to every decoder layer.
        The first-layer capture therefore stores the last batch's tensor, but
        AWQ packs rows from several documents into one replay tensor and
        replays it against a different row count: ``get_llama_4_attn_scale``
        then either broadcasts the wrong per-position scale or raises
        ``RuntimeError`` on the shape mismatch. Recompute it from the packed
        positions, exactly as the model would for those rows.
        """

        x, module_kwargs = super().awq_module_replay_inputs(module, x, module_kwargs)
        try:
            parameters = inspect.signature(module.forward).parameters
        except (TypeError, ValueError):
            return x, module_kwargs
        if "scale_position_ids" not in parameters:
            return x, module_kwargs

        if x.dim() >= 3:
            seq_len = int(x.shape[-2])
        elif x.dim() == 2:
            seq_len = int(x.shape[0])
        else:
            return x, module_kwargs

        # `Ministral3Attn.forward` takes `**kwargs`, so `_sanitize_kwargs`
        # keeps the packed `position_ids`; `_token_row_replay_kwargs` rebuilds
        # them from the retained rows' documents. AWQ calibration always runs
        # with `is_training=False`, so `block_training` is False and the scale
        # follows those token positions.
        position_ids = module_kwargs.get("position_ids")
        if (
            torch.is_tensor(position_ids)
            and position_ids.ndim in (1, 2)
            and int(position_ids.shape[-1]) == seq_len
        ):
            scale_position_ids = (
                position_ids.reshape(1, -1)
                if position_ids.ndim == 1
                else position_ids
            )
        else:
            scale_position_ids = torch.arange(
                seq_len, device=x.device, dtype=torch.long
            ).unsqueeze(0)

        module_kwargs = dict(module_kwargs)
        module_kwargs["scale_position_ids"] = scale_position_ids.to(
            device=x.device, dtype=torch.long
        )
        return x, module_kwargs
