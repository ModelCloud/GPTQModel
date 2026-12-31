# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium


from collections.abc import Mapping

from gptqmodel import capabilities as caps

from ..base import AWQFoldDeclaration, BaseQModel
from ..local import LocalModelLoader


class Phi4MMGPTQ(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL, caps.TRAIT.VISION, caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.phi4.configuration_phi4.Phi4MMConfig",
        model_class="gptqmodel.models.ports.phi4.modeling_phi4.Phi4MMForCausalLM",
        processor_class="gptqmodel.models.ports.phi4.processing_phi4.Phi4MMProcessor",
        tokenizer_class="gptqmodel.models.ports.phi4.tokenization_phi4.Phi4MMTokenizerLoader",
    )
    # The package-owned port replaces Microsoft's remote code: the legacy
    # `speech_conformer_encoder` imported `backoff` and the remote sample code
    # pulled `optimum`, but nothing on this path imports either package now.
    # The port's optional torchvision/scipy imports are reported by
    # `LocalModelLoader` with the `gptqmodel[media]`/`gptqmodel[audio]`
    # install hint, so there is no load-time package version to check here.
    require_pkgs = []
    require_load_processor = True
    pre_lm_head_norm_module = "model.norm"

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": {
                "fused_qkv": {
                    "base_layer": ("base_layer",),
                    "lora_A": ("vision:!", "speech:!"),
                    "lora_B": ("vision:!", "speech:!"),
                },
                "out": {
                    "base_layer": ("base_layer",),
                    "lora_A": ("vision:!", "speech:!"),
                    "lora_B": ("vision:!", "speech:!"),
                },
            },
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp": {
                "gate_up_proj": {
                    "base_layer": ("base_layer",),
                    "lora_A": ("vision:!", "speech:!"),
                    "lora_B": ("vision:!", "speech:!"),
                },
                "down": {
                    "base_layer": ("base_layer",),
                    "lora_A": ("vision:!", "speech:!"),
                    "lora_B": ("vision:!", "speech:!"),
                },
            },
        },
    ]

    # Every projection is a `ModalityLinear`: `base_layer(x)` plus, in vision or
    # speech mode, `lora_B(lora_A(x))`. A norm fold into `base_layer` is exact
    # only when both `lora_A` adapters, which read the same `x`, are
    # compensated. The adapters never run in the AWQ replay of `self_attn`/`mlp`
    # (it runs outside the decoder layer's mode context), so the base projection
    # is scored and the adapters are still folded (`partial_replay`). A fold
    # into a projection output would also have to scale its `lora_B` rows; the
    # role rules emit none here.
    awq_folds = (
        AWQFoldDeclaration(
            "input_layernorm",
            "self_attn.fused_qkv.base_layer",
            consumers=("self_attn.fused_qkv.lora_A.vision", "self_attn.fused_qkv.lora_A.speech"),
            partial_replay=True,
        ),
        AWQFoldDeclaration(
            "post_attn_layernorm",
            "mlp.gate_up_proj.base_layer",
            consumers=("mlp.gate_up_proj.lora_A.vision", "mlp.gate_up_proj.lora_A.speech"),
            partial_replay=True,
        ),
    )

    def prepare_dataset(self, calibration_dataset, batch_size=1, **kwargs):
        from ._vlm_calibration import finalize_conversation_batches, pop_conversation_calibration_options

        rows = [calibration_dataset] if isinstance(calibration_dataset, Mapping) else list(calibration_dataset)
        if not any(
            isinstance(row, Mapping)
            and any(key in row for key in ("input_image_embeds", "input_audio_embeds", "input_mode"))
            for row in rows
        ):
            return super().prepare_dataset(rows, batch_size=batch_size, **kwargs)
        if batch_size != 1:
            raise ValueError("phi4mm prepared media rows are already batches; use batch_size=1")
        if not all(isinstance(row, Mapping) and "input_ids" in row for row in rows):
            raise ValueError("phi4mm media calibration requires processor-produced input batches")
        sort, min_length = pop_conversation_calibration_options(kwargs, label="phi4mm")
        return finalize_conversation_batches(
            [dict(row) for row in rows], sort=sort, min_length=min_length, label="phi4mm"
        )


__all__ = ["Phi4MMGPTQ"]
