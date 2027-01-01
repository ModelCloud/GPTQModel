# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the SeamlessM4T v2 text decoder from speech and target text."""

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.seamless_m4t_v2.checkpoint import checkpoint_key, checkpoint_key_for_lazy_load
from .seamless_m4t import SeamlessM4TQModel


class SeamlessM4Tv2QModel(SeamlessM4TQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.seamless_m4t_v2.configuration.SeamlessM4Tv2Config",
        model_class="gptqmodel.models.ports.seamless_m4t_v2.modeling.SeamlessM4Tv2ForSpeechToText",
        processor_class="gptqmodel.models.ports.seamless_m4t_v2.processing.SeamlessM4Tv2Processor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_lazy_load

    def after_model_load(self, model, load_quantized_model=False):
        model = super().after_model_load(model, load_quantized_model=load_quantized_model)
        if self.model_local_path and model.generation_config.origin.model_defaults:
            model.configure_generation(None, self.model_local_path, download_kwargs={"local_files_only": True})
        return model
