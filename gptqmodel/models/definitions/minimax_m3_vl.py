# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from gptqmodel import capabilities as caps
from gptqmodel.models.ports.runtime import ProcessorMixin

from ...utils.calibration import batched_conversations
from ...utils.image import extract_vision_info, fetch_image
from ...utils.model import MODALITY
from ..base import BaseQModel
from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks
from ._vlm_calibration import prepare_vlm_calibration_dataset


if TYPE_CHECKING:
    from PIL import Image


class MiniMaxM3VLGPTQ(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA | caps.FLASH

    awq_groups_from_tree_order = True

    fusable = FusableConfig("minimax_m3_vl").merge(LlamaFusableConfig(), profiles=("qkv",))

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForImageTextToText",
        processor_class="gptqmodel.models.ports.native.auto.NativeProcessor",
    )

    # The language tower consumes image embeddings at inference time, so the
    # calibration stream must include image-conditioned activations as well.
    modality = [MODALITY.TEXT, MODALITY.IMAGE_TO_TEXT]

    require_load_processor = True
    support_batch_quantize = False

    pre_lm_head_norm_module = "model.language_model.norm"
    rotary_embedding = "model.language_model.rotary_emb"

    # MiniMax-M3 starts with dense MLP layers, then switches to sparse MoE.
    layer_modules_strict = False
    dynamic_expert_index = "num_local_experts"

    # Defuser splits MiniMax-M3 packed expert tensors into gate/up/down modules.
    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()

    module_tree = [
        "model",
        "language_model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": (
                "q:0",
                "q_norm:0:!",
                "k:0",
                "k_norm:0:!",
                "v:0",
                "indexer.q:0",
                "indexer.q_norm:0:!",
                "indexer.k:0",
                "indexer.k_norm:0:!",
                "out:1",
            ),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp:moe": {
                # Dense fallback used by early decoder blocks.
                "": ("gate_up_proj:0", "down:1"),
                "router": ("router:!", "e_score_correction_bias:!"),
                "shared_experts": ("gate_up_proj:0", "down:1"),
                "experts": {
                    "#": ("gate:0", "up:0", "down:1"),
                },
            },
        },
    ]

    @staticmethod
    def process_vision_info(
        conversations,
    ) -> Optional[list[Image.Image]]:
        image_inputs = []
        for vision_info in extract_vision_info(conversations):
            if "image" in vision_info or "image_url" in vision_info:
                image_inputs.append(fetch_image(vision_info))
            else:
                raise ValueError(
                    "MiniMax-M3 VL calibration supports image content only."
                )
        return image_inputs or None

    def load_processor(self) -> ProcessorMixin:
        # The checkpoint advertises a remote `processing_minimax.MiniMaxVLProcessor`
        # that requires trust_remote_code; enabling that globally also swaps in a
        # remote config class that cannot rebuild the model. Build the equivalent
        # vendored processor from the local image/tokenizer/video components instead.
        from ..ports.native.minimax_m3_vl.image_processing_minimax_m3_vl import (
            MiniMaxM3VLImageProcessor,
        )
        from ..ports.native.minimax_m3_vl.processing_minimax_m3_vl import (
            MiniMaxM3VLProcessor,
        )
        from ..ports.native.minimax_m3_vl.video_processing_minimax_m3_vl import (
            MiniMaxM3VLVideoProcessor,
        )

        tokenizer = getattr(self, "tokenizer", None)
        tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
        if tokenizer is None:
            from ...utils.loading import load_tokenizer

            tokenizer = load_tokenizer(
                self.model_local_path,
                model_config=getattr(getattr(self, "model", None), "config", None),
                trust_remote_code=False,
            )
        return MiniMaxM3VLProcessor(
            image_processor=MiniMaxM3VLImageProcessor.load(
                self.model_local_path
            ),
            tokenizer=tokenizer,
            video_processor=MiniMaxM3VLVideoProcessor.load(
                self.model_local_path
            ),
        )

    def _prepare_calibration_batches(self, conversations, batch_size):
        processor = self.__dict__.get("processor") or self.load_processor()
        tokenizer = getattr(processor, "tokenizer", None)
        if tokenizer is None or not hasattr(tokenizer, "apply_chat_template"):
            raise RuntimeError(
                "MiniMax-M3 VL processor does not expose a chat-template tokenizer."
            )

        calib_data = []
        for batch_index, batch in enumerate(
            batched_conversations(
                conversations,
                batch_size,
                process_func=self.preprocess_dataset,
            )
        ):
            try:
                text = tokenizer.apply_chat_template(
                    batch, tokenize=False, add_generation_prompt=True
                )
                image_inputs = self.process_vision_info(batch)
                inputs = processor(
                    text=text,
                    images=image_inputs,
                    padding=True,
                    return_tensors="pt",
                )
            except Exception as exc:
                raise ValueError(
                    f"MiniMax-M3 VL calibration preparation failed for batch {batch_index}: {exc}"
                ) from exc

            if "input_ids" not in inputs:
                raise ValueError(
                    f"MiniMax-M3 VL processor output for batch {batch_index} is missing input_ids."
                )
            if image_inputs is not None:
                missing = [
                    name
                    for name in ("pixel_values", "image_grid_thw")
                    if inputs.get(name) is None
                ]
                if missing:
                    raise ValueError(
                        f"MiniMax-M3 VL processor output for batch {batch_index} "
                        f"is missing required field(s): {', '.join(missing)}."
                    )
            calib_data.append(inputs)

        return calib_data

    def prepare_dataset(self, calibration_dataset, batch_size: int = 1, **kwargs):
        return prepare_vlm_calibration_dataset(
            self,
            calibration_dataset,
            batch_size=batch_size,
            options=kwargs,
            prepare_conversations=lambda rows: self._prepare_calibration_batches(rows, batch_size),
        )


__all__ = ["MiniMaxM3VLGPTQ"]
