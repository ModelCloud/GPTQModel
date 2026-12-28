# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..native.auto import _image_processor_by_name
from ..native.qwen2_5_vl.processing_qwen2_5_vl import Qwen2_5_VLProcessor
from ..native.qwen2_vl.video_processing_qwen2_vl import Qwen2VLVideoProcessor


class LlavaOnevision15Processor(Qwen2_5_VLProcessor):
    @classmethod
    def _resolve_subprocessors(cls, path, processor_dict, *, backend=None, **kwargs):
        from ....utils.hf import load_hf_tokenizer
        from .configuration import LlavaOnevision15Config

        kwargs.pop("trust_remote_code", None)
        config = kwargs.pop("config", None) or LlavaOnevision15Config.load(path, **cls._component_options(kwargs))
        image_class = _image_processor_by_name("Qwen2VLImageProcessor", backend)
        image = image_class.load(path, **cls._component_options(kwargs))
        # The framework also recognizes the original combined preprocessor_config.json.
        video = Qwen2VLVideoProcessor.load(path, **cls._component_options(kwargs))
        tokenizer = kwargs.pop("tokenizer", None) or load_hf_tokenizer(
            str(path), model_config=config, trust_remote_code=False, **kwargs
        )
        processor_dict.update(image_processor=image, tokenizer=tokenizer, video_processor=video)
        return processor_dict, kwargs
