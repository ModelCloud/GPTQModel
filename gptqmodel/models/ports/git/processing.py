# SPDX-License-Identifier: Apache-2.0
from ..native.auto import NativeTokenizer, _image_processor_by_name
from ..runtime import BatchFeature, ProcessorMixin


class GitProcessor(ProcessorMixin):
    def __init__(self, image_processor, tokenizer, chat_template=None, **kwargs):
        super().__init__(image_processor, tokenizer, chat_template=chat_template, **kwargs)

    @classmethod
    def _resolve_subprocessors(cls, src, processor_dict, *, backend=None, **kwargs):
        from gptqmodel_torch.tokenization import Tokenicer

        tokenizer = kwargs.pop("tokenizer", None)
        config = kwargs.get("config")
        if tokenizer is None:
            tokenizer = NativeTokenizer.load(src, **cls._component_options(kwargs))
            tokenizer = Tokenicer.load(tokenizer, model_config=config, trust_remote_code=False).tokenizer
        image_class = _image_processor_by_name("CLIPImageProcessor", backend)
        processor_dict.update(
            image_processor=image_class.load(src, **cls._component_options(kwargs)),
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
