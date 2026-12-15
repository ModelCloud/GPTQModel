# SPDX-License-Identifier: Apache-2.0
from transformers.feature_extraction_utils import BatchFeature
from transformers.processing_utils import ProcessorMixin

from ..native.auto import NativeTokenizer
from ..native.clip.image_processing_clip import CLIPImageProcessor


class GitProcessor(ProcessorMixin):
    def __init__(self, image_processor, tokenizer, chat_template=None, **kwargs):
        super().__init__(image_processor, tokenizer, chat_template=chat_template, **kwargs)

    @classmethod
    def _resolve_subprocessors(cls, pretrained_model_name_or_path, processor_dict, **kwargs):
        from gptqmodel_torch.tokenization import Tokenicer

        tokenizer = kwargs.pop("tokenizer", None)
        config = kwargs.get("config")
        if tokenizer is None:
            tokenizer = NativeTokenizer.from_pretrained(pretrained_model_name_or_path, **kwargs)
            tokenizer = Tokenicer.load(tokenizer, model_config=config, trust_remote_code=False).tokenizer
        processor_dict.update(
            image_processor=CLIPImageProcessor.from_pretrained(pretrained_model_name_or_path, **kwargs),
            tokenizer=tokenizer,
        )
        return processor_dict, kwargs

    def __call__(self, images=None, text=None, **kwargs):
        if text is None and images is None:
            raise ValueError("Supply images or text for GIT")
        options = self._merge_kwargs(self.valid_processor_kwargs, tokenizer_init_kwargs=self.tokenizer.init_kwargs,
                                     **kwargs)
        inputs = {}
        if text is not None:
            options["text_kwargs"]["return_token_type_ids"] = False
            inputs.update(self.tokenizer(text, **options["text_kwargs"]))
        if images is not None:
            inputs.update(self.image_processor(images, **options["images_kwargs"]))
        return BatchFeature(inputs)
