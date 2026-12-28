# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ...local import DecoderCheckpointLoader, LocalModelLoader
from .audio import OmniASRAudioModel
from .configuration import OmniASRAudioConfig, OmniASRConfig, OmniASRCTCConfig
from .modeling import OmniASRCTCModel, OmniASRForConditionalGeneration, OmniASRForCTC, OmniASRModel
from .processing import OmniASRCTCProcessor, OmniASRFeatureExtractor, OmniASRProcessor


omniasr_ctc_loader = DecoderCheckpointLoader(
    config_class="gptqmodel.models.ports.omniasr.OmniASRCTCConfig",
    model_class="gptqmodel.models.ports.omniasr.OmniASRForCTC",
    processor_class="gptqmodel.models.ports.omniasr.OmniASRCTCProcessor",
    tokenizer_class="gptqmodel.models.ports.native.parakeet.tokenization_parakeet.ParakeetTokenizer",
)
omniasr_audio_loader = LocalModelLoader(
    config_class="gptqmodel.models.ports.omniasr.OmniASRAudioConfig",
    model_class="gptqmodel.models.ports.omniasr.OmniASRAudioModel",
)
__all__ = [
    "OmniASRAudioConfig", "OmniASRAudioModel", "OmniASRConfig", "OmniASRCTCConfig", "OmniASRCTCModel",
    "OmniASRForCTC", "OmniASRForConditionalGeneration", "OmniASRModel", "OmniASRCTCProcessor",
    "OmniASRFeatureExtractor", "OmniASRProcessor", "omniasr_ctc_loader", "omniasr_audio_loader",
]
