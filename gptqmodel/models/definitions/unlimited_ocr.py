# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from typing import Any, Dict

import torch

from gptqmodel import capabilities as caps

from ...utils.calibration import batched
from ...utils.image import fetch_image
from ...utils.model import MODALITY, get_module
from ...utils.torch import as_torch_device
from .._const import CPU
from ..base import BaseQModel
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks
from ._vlm_calibration import prepare_vlm_calibration_dataset


class UnlimitedOCRQModel(BaseQModel):
    """Native Transformers 5 Unlimited-OCR conditional generation and conversion."""
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA


    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.unlimited_ocr.UnlimitedOcrConfigLoader",
        model_class="gptqmodel.models.ports.unlimited_ocr.UnlimitedOcrForConditionalGeneration",
        processor_class="gptqmodel.models.ports.unlimited_ocr.UnlimitedOcrProcessor",
        tokenizer_class="gptqmodel.models.ports.unlimited_ocr.UnlimitedOcrTokenizer",
    )
    modules_with_direct_meta_tensors = ["model"]
    # Legacy checkpoints use the pre-canonical vision-model spelling while
    # canonical checkpoints use the vision-tower spelling. Preserve either
    # unused tensor byte-for-byte across export.
    out_of_model_tensors = {
        "tensors": [
            "model.vision_model.embeddings.patch_embedding.weight",
            "model.vision_tower.vision_encoder.embeddings.patch_embedding.weight",
        ],
    }
    require_trust_remote_code = False
    require_load_processor = True
    support_batch_quantize = False
    modality = [MODALITY.TEXT, MODALITY.IMAGE_TO_TEXT]
    layer_modules_strict = False
    dynamic_expert_index = "n_routed_experts"
    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()
    pre_lm_head_norm_module = "model.language_model.norm"
    rotary_embedding = "model.language_model.rotary_emb"
    _direct_parameter_names = ("image_newline", "view_separator")
    _base_module_names = (
        "model.vision_tower", "model.multi_modal_projector",
        "model.language_model.token_embedding", "model.language_model.norm",
        "model.language_model.rotary_emb",
    )

    module_tree = [
        "model", "language_model", "layers", "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("q:0", "k:0", "v:0", "out:1"),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp:moe": {
                "": ("gate:0", "up:0", "down:1"),
                "router": ("router:!",),
                "shared_experts": ("gate:0", "up:0", "down:1"),
                "experts": {"#": ("gate:0", "up:0", "down:1")},
            },
        },
    ]

    @classmethod
    def resolve_checkpoint_map(cls, target_model=None):
        from ..ports.unlimited_ocr.checkpoint import checkpoint_mapping

        return checkpoint_mapping()

    @staticmethod
    def checkpoint_key_for_load(name):
        from ..ports.unlimited_ocr.checkpoint import packed_checkpoint_key

        return packed_checkpoint_key(name)

    @staticmethod
    def checkpoint_key_for_save(name):
        return name

    @classmethod
    def get_base_modules(cls, model):
        return [name for name in cls._base_module_names if get_module(model, name) is not None]

    def calibration_device_module_paths(self):
        return tuple(self.get_base_modules(self.model))

    def pre_quantize_generate_hook_start(self):
        super().pre_quantize_generate_hook_start()
        self._move_direct_parameters(self.quantize_config.placement.device)
        self._restore_vision_position_ids(self.model.model)

    @staticmethod
    def _restore_vision_position_ids(core_model):
        embeddings = core_model.vision_tower.vision_encoder.embeddings
        embeddings.position_ids = torch.arange(
            embeddings.num_positions, device=embeddings.position_embedding.weight.device,
        ).expand((1, -1))

    def _move_direct_parameters(self, device) -> None:
        device = as_torch_device(device)
        core_model = self.model.model
        for name in self._direct_parameter_names:
            parameter = getattr(core_model, name)
            if parameter.device != device:
                setattr(core_model, name, torch.nn.Parameter(
                    parameter.to(device=device), requires_grad=parameter.requires_grad,
                ))

    def pre_quantize_generate_hook_end(self):
        self._move_direct_parameters(CPU)
        super().pre_quantize_generate_hook_end()

    def _prepare_image_sample(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        image = fetch_image({"image": sample["image"]}).convert("RGB")
        prompt = sample.get("text") or "<image>\nFree OCR."
        if prompt.count("<image>") != 1:
            raise ValueError("Unlimited-OCR calibration samples must contain exactly one <image> token.")
        if self.processor is None:
            raise ValueError("Unlimited-OCR calibration requires its native processor.")
        return dict(self.processor(images=image, text=prompt, return_tensors="pt"))

    def _prepare_calibration_batches(self, conversations):
        return [self._prepare_image_sample(batch[0]) for batch in batched(
            conversations, 1, process_func=self.preprocess_dataset,
        )]

    def prepare_dataset(self, calibration_dataset, batch_size: int = 1, **kwargs):
        return prepare_vlm_calibration_dataset(
            self,
            calibration_dataset,
            batch_size=batch_size,
            options=kwargs,
            prepare_conversations=self._prepare_calibration_batches,
            accept_processor_rows=True,
        )

    def move_input_capture_example(self, example, data_device):
        example = super().move_input_capture_example(example, data_device)
        parameter = next(self.model.model.vision_tower.parameters())
        for name in ("pixel_values", "pixel_values_local"):
            if name in example:
                example[name] = example[name].to(device=parameter.device, dtype=parameter.dtype)
        return example


__all__ = ["UnlimitedOCRQModel"]
