# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from types import SimpleNamespace

from gptqmodel import capabilities as caps
from gptqmodel_torch.apertus_keys import vision_checkpoint_key

from ...utils.looper_helpers import normalize_device_like
from ...utils.model import MODALITY, move_to
from ...utils.offload import offload_to_disk
from .._const import CPU
from ..base import BaseQModel
from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader


class ApertusQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    awq_groups_from_tree_order = True

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )

    fusable = FusableConfig("apertus").merge(LlamaFusableConfig(), profiles=("qkv",))

    # q/k/v share the post-norm hidden state. Apertus' MLP has no gate projection,
    # so there is no gate/up pair to tag. Verified against a real (tiny, CPU)
    # forward in tests/module_tree/test_shared_input_cpu_forward.py.
    shared_input_verified_model_types = frozenset({"apertus"})

    pre_lm_head_norm_module = "model.norm"

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": (
                "q:0:in=x", "k:0:in=x", "v:0:in=x",
                "q_norm:!", "k_norm:!", "out:1",
            ),
            "feedforward_layernorm": ("feedforward_layernorm:!",),
            # The MLP activation (xIELU by default) is not positively
            # homogeneous, so ``up`` cannot be an AWQ scale source for
            # ``down``.
            "mlp": ("up:0:nosrc", "act_fn:!", "down:1"),
        }
    ]


class Apertus1p5TextQModel(ApertusQModel):
    """Apertus 1.5 text backbone, including extended/pruned vocabulary layouts."""
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    fusable = None  # No qualified executor for this definition.
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.apertus.configuration_apertus1p5.Apertus1p5TextConfig",
        model_class="gptqmodel.models.ports.apertus.modeling_apertus1p5.Apertus1p5TextForCausalLM",
    )


class Apertus1p5QModel(BaseQModel):
    """Apertus 1.5 multimodal wrapper with an Apertus language backbone."""
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH


    awq_groups_from_tree_order = True

    # The released checkpoint stores the vision tokenizer encoder with the
    # EMU3.5/U-ViT layout (`encoder.down.{stage}.block.{i}.resnet_child`,
    # `encoder.down.{stage}.attn.{i}`, `encoder.down.{stage}.downsample`), while
    # the port exposes the equivalent `encoder.stages.{stage}.layers.{i}.resnet`,
    # `...layers.{i}.self_attn` and `...stages.{stage}.downsample` modules. The
    # extra `resnet` hop and the `stages`/`layers` <-> `down`/`block` renames
    # cannot be inferred, so every encoder stage tensor resolved to no
    # checkpoint source and CheckpointSource silently left it on `meta`; the first
    # `resnet.input_layernorm` then failed with "Tensor on device meta is not on the
    # expected device" during input capture. Declare the 1:1 map explicitly.
    CHECKPOINT_MAP = (
        SimpleNamespace(
            source_patterns=[
                r"^model\.vision_tokenizer\.encoder\.stages\.(\d+)\.layers\.(\d+)\.resnet\.(.+)$"
            ],
            target_patterns=[r"^model.vision_tokenizer.encoder.down.\1.block.\2.\3"],
            operations=[],
        ),
        SimpleNamespace(
            source_patterns=[
                r"^model\.vision_tokenizer\.encoder\.stages\.(\d+)\.layers\.(\d+)\.self_attn\.(.+)$"
            ],
            target_patterns=[r"^model.vision_tokenizer.encoder.down.\1.attn.\2.\3"],
            operations=[],
        ),
        SimpleNamespace(
            source_patterns=[
                r"^model\.vision_tokenizer\.encoder\.mid\.self_attn\.(.+)$"
            ],
            target_patterns=[r"^model.vision_tokenizer.encoder.mid.attn_1.\1"],
            operations=[],
        ),
        SimpleNamespace(
            source_patterns=[
                r"^model\.vision_tokenizer\.encoder\.stages\.(\d+)\.downsample\.(.+)$"
            ],
            target_patterns=[r"^model.vision_tokenizer.encoder.down.\1.downsample.\2"],
            operations=[],
        ),
    )

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.apertus.configuration_apertus1p5.Apertus1p5Config",
        model_class="gptqmodel.models.ports.apertus.modeling_apertus1p5.Apertus1p5ForConditionalGeneration",
        checkpoint_key_for_load=vision_checkpoint_key,
        processor_class="gptqmodel.models.ports.apertus.processing_apertus1p5.Apertus1p5Processor",
    )
    require_load_processor = True
    conversation_calibration = True
    chat_template_kwargs = {"add_generation_prompt": False, "processor_kwargs": {"padding": True}}
    modality = [MODALITY.TEXT, MODALITY.IMAGE_TO_TEXT]

    pre_lm_head_norm_module = "model.language_model.norm"
    rotary_embedding = "model.language_model.rotary_emb"

    module_tree = [
        "model",
        "language_model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": (
                "q:0:in=x",
                "k:0:in=x",
                "v:0:in=x",
                "q_norm:!",
                "k_norm:!",
                "out:1",
            ),
            "feedforward_layernorm": ("feedforward_layernorm:!",),
            "mlp": ("up:0:nosrc", "act_fn:!", "down:1"),
        },
    ]

    def _materialize_module(self, parent, name: str, module_path: str):
        target_device = normalize_device_like(self.quantize_config.device) or CPU
        setattr(
            parent,
            name,
            self.shell_module_materialize(
                getattr(parent, name),
                target_device,
                module_path=module_path,
            ),
        )

    def pre_quantize_generate_hook_start(self):
        core_model = self.model.model
        language_model = core_model.language_model
        modules = (
            (language_model, "token_embedding", "model.language_model.token_embedding"),
            (language_model, "norm", "model.language_model.norm"),
            (language_model, "rotary_emb", "model.language_model.rotary_emb"),
            (core_model, "vision_tokenizer", "model.vision_tokenizer"),
            (core_model, "audio_tokenizer", "model.audio_tokenizer"),
        )
        for parent, name, module_path in modules:
            self._materialize_module(parent, name, module_path)

    def pre_quantize_generate_hook_end(self):
        core_model = self.model.model
        language_model = core_model.language_model
        modules = (
            (language_model, "token_embedding"),
            (language_model, "norm"),
            (language_model, "rotary_emb"),
            (core_model, "vision_tokenizer"),
            (core_model, "audio_tokenizer"),
        )

        if self.quantize_config.offload_to_disk:
            for parent, name in modules:
                offload_to_disk(
                    model=parent,
                    module=getattr(parent, name),
                    disk_path=self.quantize_config.offload_to_disk_path,
                )
            return

        for parent, name in modules:
            setattr(parent, name, move_to(getattr(parent, name), device=CPU))

    def load_processor(self):
        return type(self).loader.load_processor(
            self.model_local_path,
            config=self.model.config,
            tokenizer=getattr(self.tokenizer, "tokenizer", self.tokenizer),
        )


__all__ = ["Apertus1p5QModel", "Apertus1p5TextQModel", "ApertusQModel"]
