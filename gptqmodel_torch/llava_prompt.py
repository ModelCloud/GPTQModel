# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Assemble a rendered LLaVA prompt with its local serialized fast tokenizer and CLIP images."""

import torch

from .checkpoint_inspection import read_config
from .checkpoint_metadata import checkpoint_config, source_file
from .clip_image import ClipImagePreprocessor
from .llava_config import llava_image_token_count, llava_image_token_id, llava_vision_config


class LlavaPromptProcessor:
    """Encode one rendered prompt. Images follow placeholder order and share an output geometry."""

    @classmethod
    def from_checkpoint(cls, directory):
        """Load local LLaVA processor settings and a Rust Tokenizers backend."""
        from tokenizers import Tokenizer
        from tokenizers.models import BPE

        model = read_config(directory)
        processor = checkpoint_config(directory, "processor_config.json")
        if model.model_type != "llava" or processor.get("processor_class") != "LlavaProcessor":
            raise ValueError("Expected a LLaVA checkpoint with serialized LlavaProcessor settings")
        metadata = checkpoint_config(directory, "tokenizer_config.json")
        tokenizer = Tokenizer.from_file(str(source_file(directory, "tokenizer.json")))
        tokenizer.no_padding()
        tokenizer.no_truncation()
        kind = metadata.get("tokenizer_class")
        if kind == "LlamaTokenizer":
            # Released LLaVA 1.5 stores the complete byte-fallback backend, including its BOS template.
            compatible = (
                isinstance(tokenizer.model, BPE)
                and tokenizer.model.byte_fallback
                and metadata.get("legacy") is False
                and metadata.get("add_bos_token") is True
                and metadata.get("add_eos_token") is False
                and metadata.get("add_prefix_space") is None
                and not metadata.get("sp_model_kwargs")
            )
        else:
            compatible = kind in {"PreTrainedTokenizerFast", "TokenizersBackend"}
        if not compatible or metadata.get("split_special_tokens"):
            raise ValueError("Expected a generic serialized fast tokenizer or a supported LLaVA 1.5 LlamaTokenizer")
        if "add_bos_token" in metadata or "add_eos_token" in metadata:
            plain = tokenizer.encode("a", add_special_tokens=False).ids
            bos = [tokenizer.token_to_id(metadata.get("bos_token", ""))] if metadata.get("add_bos_token") else []
            eos = [tokenizer.token_to_id(metadata.get("eos_token", ""))] if metadata.get("add_eos_token") else []
            if tokenizer.encode("a").ids != bos + plain + eos:
                raise ValueError("Serialized tokenizer postprocessor disagrees with checkpoint BOS/EOS settings")
        return cls(
            tokenizer, ClipImagePreprocessor._from_processor_config(directory, processor), model.config, processor
        )

    def __init__(self, tokenizer, images, config, processor):
        self.tokenizer = tokenizer
        self.images = images
        self.marker = processor.get("image_token", "<image>")
        self.marker_id = llava_image_token_id(config)
        if not isinstance(self.marker, str) or not self.marker or tokenizer.token_to_id(self.marker) != self.marker_id:
            raise ValueError("The serialized tokenizer and LLaVA checkpoint must agree on the image token")
        self.patch_size = processor.get("patch_size")
        self.strategy = processor.get("vision_feature_select_strategy")
        self.additional = processor.get("num_additional_image_tokens", 0)
        if (
            type(self.patch_size) is not int
            or self.patch_size <= 0
            or self.patch_size != llava_vision_config(config)["patch_size"]
            or self.strategy not in {"default", "full"}
            or self.strategy != config.get("vision_feature_select_strategy", "default")
            or type(self.additional) is not int
            or self.additional != 1
        ):
            raise ValueError("LLaVA requires matching CLIP patch size, feature selection, and one CLS token")

    def __call__(self, text, images=None, *, add_special_tokens=True):
        """Return model-ready input_ids, attention_mask and optional pixel_values for one prompt."""
        if not isinstance(text, str):
            raise TypeError("Expected one rendered LLaVA prompt string")
        result = {}
        markers = text.count(self.marker)
        slots = 0
        if images is not None:
            pixels = self.images(images)
            if pixels.shape[0] != markers:
                raise ValueError("Supply one image per image placeholder, in prompt order")
            slots = llava_image_token_count(*pixels.shape[-2:], self.patch_size, self.additional, self.strategy)
            text = text.replace(self.marker, self.marker * slots)
            result["pixel_values"] = pixels
        elif markers:
            raise ValueError("Supply one image per image placeholder, in prompt order")
        encoding = self.tokenizer.encode(text, add_special_tokens=add_special_tokens)
        if encoding.ids.count(self.marker_id) != markers * slots:
            raise ValueError("The serialized tokenizer must encode each image placeholder as one token")
        result["input_ids"] = torch.tensor([encoding.ids], dtype=torch.long)
        result["attention_mask"] = torch.tensor([encoding.attention_mask], dtype=torch.long)
        return result
