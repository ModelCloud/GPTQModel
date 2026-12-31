# SPDX-License-Identifier: Apache-2.0
from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from .qwen3 import Qwen3QModel


class MossTranscribeDiarizeQModel(Qwen3QModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.moss_transcribe_diarize.MossTranscribeDiarizeConfig",
        model_class="gptqmodel.models.ports.moss_transcribe_diarize.MossTranscribeDiarizeForConditionalGeneration",
        processor_class="gptqmodel.models.ports.moss_transcribe_diarize.processing.MossTranscribeDiarizeProcessor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
    )
    require_load_processor = True
    conversation_calibration = True
    accept_processor_calibration_rows = True
    chat_template_kwargs = {"padding": True}
    module_tree = ["model", "language_model", *Qwen3QModel.module_tree[1:]]
    rotary_embedding = "model.language_model.rotary_emb"
    pre_lm_head_norm_module = "model.language_model.norm"
    calibration_device_modules = (
        "model.language_model.token_embedding", "model.language_model.rotary_emb",
        "model.audio_tower", "model.multi_modal_projector",
    )
    lazy_checkpoint_aliases = (
        (r"^model\.audio_tower\.(.+)$", r"model.whisper_encoder.\1"),
        (r"^model\.multi_modal_projector\.linear_1\.(.+)$", r"model.vq_adaptor.layers.0.\1"),
        (r"^model\.multi_modal_projector\.linear_2\.(.+)$", r"model.vq_adaptor.layers.2.\1"),
        (r"^model\.multi_modal_projector\.norm\.(.+)$", r"model.vq_adaptor.layers.3.\1"),
    )
