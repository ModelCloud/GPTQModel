# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.chinese_clip.checkpoint import text_checkpoint_key
from ..ports.clap.checkpoint import audio_checkpoint_key, checkpoint_key
from .chinese_clip import ChineseCLIPTextQModel
from .swin import SwinQModel


class ClapQModel(SwinQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.EAGER

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.clap.configuration.ClapConfig",
        model_class="gptqmodel.models.ports.clap.modeling.ClapModel",
        processor_class="gptqmodel.models.ports.clap.processing.ClapProcessor",
        tokenizer_class="gptqmodel.models.ports.clap.processing.RobertaTokenizer",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    require_load_tokenizer = True
    modality = []
    calibration_device_modules = ("batch_norm", *SwinQModel.calibration_device_modules)
    lm_head = "audio_projection.linear2"

    def run_input_capture(self, example, use_cache, data_device):
        return self.model.get_audio_features(example["input_features"], example.get("is_longer"))


class ClapAudioQModel(ClapQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.EAGER

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.clap.configuration.ClapAudioConfig",
        model_class="gptqmodel.models.ports.clap.modeling.ClapAudioModel",
        processor_class="gptqmodel.models.ports.clap.processing.ClapFeatureExtractor",
        checkpoint_key_for_load=audio_checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(audio_checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    require_load_tokenizer = False
    lm_head = None

    def run_input_capture(self, example, use_cache, data_device):
        return self.model(example["input_features"], example.get("is_longer"))


class ClapAudioProjectionQModel(ClapAudioQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.EAGER

    loader = replace(
        ClapAudioQModel.loader,
        model_class="gptqmodel.models.ports.clap.modeling.ClapAudioModelWithProjection",
    )
    lm_head = "audio_projection.linear2"


class ClapTextQModel(ChineseCLIPTextQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.EAGER

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.clap.configuration.ClapTextConfig",
        model_class="gptqmodel.models.ports.clap.modeling.ClapTextModel",
        tokenizer_class=ClapQModel.loader.tokenizer_class,
        checkpoint_key_for_load=text_checkpoint_key,
    )


class ClapTextProjectionQModel(ClapTextQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.EAGER

    loader = replace(
        ClapTextQModel.loader,
        model_class="gptqmodel.models.ports.clap.modeling.ClapTextModelWithProjection",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    calibration_device_modules = ("text_model.embeddings",)
    lm_head = "text_projection.linear2"
    module_tree = ["text_model", *ClapTextQModel.module_tree]

    def get_input_embeddings(self):
        return self.model.text_model.embeddings.token_embedding
