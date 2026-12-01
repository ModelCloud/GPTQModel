# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Optional

from PIL import Image
from torch import nn
from transformers import ProcessorMixin

from ...utils.calibration import batched_conversations
from ...utils.image import extract_vision_info, fetch_image
from ...utils.model import MODALITY
from ..local import LocalModelLoader
from ._vlm_calibration import prepare_vlm_calibration_dataset
from .nemotron_h import NEMOTRON_H_LAYER_MODULES, NemotronHQModel


class NemotronOmniQModel(NemotronHQModel):
    """GPTQ wrapper for Nemotron Omni models that embed a Nemotron-H language backbone."""

    # Kept on the tree tracker: the MoE group's `mixer` search feature (which
    # lets the processor split a starved routed expert, #4675) has no
    # declaration form; the declared feature would be
    # `mixer.shared_experts.up_proj` and the unrouted-expert target set differs.
    awq_groups_from_tree_order = True

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.nemotron_omni.configuration.NemotronOmniConfig",
        model_class="gptqmodel.models.ports.nemotron_omni.modeling.NemotronH_Omni_Reasoning_V3",
        processor_class="gptqmodel.models.ports.nemotron_omni.processing.NemotronOmniProcessor",
        tokenizer_class="gptqmodel.models.ports.nemotron_omni.processing.NemotronOmniTokenizer",
    )
    require_trust_remote_code = False
    require_monkeypatch = False
    fusable = None
    defuser_module_paths = ("language_model",)
    out_of_model_tensors = {"prefixes": ["vision_model.radio_model.input_conditioner",
                                        "sound_encoder.encoder.feature_extractor"]}

    # The language backbone is calibrated on activations that already contain
    # the vision tower's embeddings, so text-only calibration is not
    # representative of inference.
    modality = [MODALITY.TEXT, MODALITY.IMAGE_TO_TEXT]

    require_load_processor = True

    # Calibrate one multimodal conversation at a time.
    support_batch_quantize = False

    pre_lm_head_norm_module = "language_model.model.norm_f"

    # The embedded language backbone is the Nemotron-H decoder, so the layer
    # inventory must be the one `NemotronHQModel` declares. Reusing it keeps
    # routed experts, shared experts, the top-k router and the SSM convolution
    # declared here too; a local copy previously dropped all of them and left
    # most of the checkpoint in BF16 with no error (issue #4355).
    module_tree = [
        "language_model",
        "model",
        "layers",
        "#",
        NEMOTRON_H_LAYER_MODULES,
    ]

    @classmethod
    def resolve_hf_conversion_map_reversed(cls, target_model=None):
        from ..ports.nemotron_omni.checkpoint import reversed_mapping

        return reversed_mapping()

    @classmethod
    def get_base_modules(cls, model):
        base_modules = super().get_base_modules(model)
        for name, _ in model.named_children():
            if name != "language_model":
                base_modules.append(name)
        return base_modules

    @staticmethod
    def _has_multimodal_inputs(kwargs) -> bool:
        return any(
            kwargs.get(name) is not None
            for name in ("pixel_values", "pixel_values_videos", "input_features", "input_features_mask")
        )

    def calibration_device_module_paths(self):
        return (
            *(
                name
                for name in ("vision_model", "multi_modal_projector", "audio_tower", "embed_audio")
                if getattr(self.model, name, None) is not None
            ),
            "language_model.model.norm_f",
        )

    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)

    @staticmethod
    def process_vision_info(conversations) -> Optional[list[Image.Image]]:
        image_inputs = []
        for vision_info in extract_vision_info(conversations):
            if "image" in vision_info or "image_url" in vision_info:
                image_inputs.append(fetch_image(vision_info))
            else:
                raise ValueError(
                    "Nemotron Omni calibration supports image content only."
                )
        return image_inputs or None

    def load_processor(self) -> ProcessorMixin:
        return self.loader.load_processor(
            self.model_local_path, config=self.model.config, tokenizer=self.tokenizer.tokenizer,
        )

    def _prepare_calibration_batches(self, conversations, batch_size):
        processor = self.__dict__.get("processor") or self.load_processor()
        calib_data = []
        for batch_index, batch in enumerate(
            batched_conversations(
                conversations,
                batch_size,
                process_func=self.preprocess_dataset,
            )
        ):
            try:
                text = processor.apply_chat_template(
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
                    f"Nemotron Omni calibration preparation failed for batch {batch_index}: {exc}"
                ) from exc

            if "input_ids" not in inputs:
                raise ValueError(
                    f"Nemotron Omni processor output for batch {batch_index} is missing input_ids."
                )
            if image_inputs is not None:
                missing = [
                    name
                    for name in ("pixel_values", "image_grid_hw")
                    if inputs.get(name) is None
                ]
                if missing:
                    raise ValueError(
                        f"Nemotron Omni processor output for batch {batch_index} "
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

    def run_input_capture(self, example, use_cache: bool, data_device):
        return self.model(**example, use_cache=use_cache)

    @classmethod
    def awq_input_feature_aggregation(cls, module_name):
        # `norm -> in_proj` replays the whole Mamba mixer, whose chunked scan
        # carries state along the sequence; packed token rows from different
        # samples are not a sequence. Keep that one feature sequence-shaped.
        if module_name == "mixer.in_proj":
            return None
        return super().awq_input_feature_aggregation(module_name)

    def awq_get_modules_for_scaling(self, module, input_feat, module_kwargs):
        """Generic planner, corrected for the MoE input group.

        Mamba, attention and dense-MLP layers use the generic groups unchanged.
        On a MoE layer the norm feeds the router, the shared expert and the
        routed experts (through `fc1_latent_proj` when `moe_latent_size` is set).
        """

        nodes = super().awq_get_modules_for_scaling(module, input_feat, module_kwargs)
        mixer = getattr(module, "mixer", None)
        experts = getattr(mixer, "experts", None)
        if experts is None:
            return nodes
        routed = {id(child) for child in experts.modules()}
        fc1 = getattr(mixer, "fc1_latent_proj", None)
        latent = isinstance(fc1, nn.Linear)
        kept = []
        for node in nodes:
            layers = list(node.get("layers") or [])
            if latent and any(layer is fc1 or layer is mixer.fc2_latent_proj for layer in layers):
                # Tree order hands `fc1_latent_proj` the shared expert's
                # `down_proj` and `fc2_latent_proj` the last routed `down_proj`;
                # neither produces their input.
                continue
            if node.get("prev_op") is getattr(module, "norm", None):
                node = dict(node)
                if latent:
                    # Routed experts read `fc1_latent_proj(norm(x))`, so the norm
                    # folds into the shared expert and `fc1_latent_proj` instead.
                    node["layers"] = [layer for layer in layers if id(layer) not in routed] + [fc1]
                    node["module2inspect"] = mixer
                    node.pop("_awq_search_layers", None)
                    node.pop("_awq_allow_outside_fold", None)
                    consumers = list(node.get("_scale_consumers") or [])
                    if "mixer.gate" not in consumers:
                        consumers.append("mixer.gate")
                    node["_scale_consumers"] = consumers
                elif any(id(layer) in routed for layer in layers):
                    # The nested `mixer.experts` root is not captured, so the
                    # search reads the shared expert's input, which is the MoE
                    # block input. Name it as such: native top-k may leave an
                    # expert unrouted on that sample, and the processor then
                    # scores the executed members and folds the rest (#4675).
                    node["_input_feature_name"] = "mixer"
            kept.append(node)
        return kept

    @classmethod
    def _resolve_effective_module_tree(cls, model, quantize_config, detector=None):
        tree = super()._resolve_effective_module_tree(model, quantize_config, detector=detector)
        # The SSM parameters belong to the `in_proj` (index 2) stage. Untagged they
        # joined the attention q/k/v stage, and that stage's last entry, absent on
        # an attention layer, hid `v_proj` as the `o_proj` source, so the planner
        # merged `o_proj` into the input-norm group.
        tree[-1]["mixer"] = tuple(dict.fromkeys((*tree[-1]["mixer"], "A_log:2:!", "D:2:!", "dt_bias:2:!")))
        tree[-1]["mixer.norm"] = ("norm:!",)
        return tree
