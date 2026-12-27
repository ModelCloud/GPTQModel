# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Vendored Transformers generative task; the package path also binds the legacy alias."""

import json
from pathlib import Path

from gptqmodel_torch.tokenization.owned_serialized import TokenizersBackend as UnlimitedOcrTokenizer

from ..native.unlimited_ocr.configuration_unlimited_ocr import UnlimitedOcrConfig
from ..native.unlimited_ocr.modeling_unlimited_ocr import (
    UnlimitedOcrForConditionalGeneration as NativeUnlimitedOcrForConditionalGeneration,
)
from ..native.unlimited_ocr.processing_unlimited_ocr import UnlimitedOcrProcessor as NativeUnlimitedOcrProcessor
from ..runtime import ConfigBase


class UnlimitedOcrConfigLoader:
    """Canonicalize only the published legacy alias before native conversion lookup."""

    @classmethod
    def load(cls, model_id_or_path, **kwargs):
        payload, kwargs = ConfigBase.get_config_dict(model_id_or_path, **kwargs)
        if payload.get("model_type") not in {"unlimited_ocr", "unlimited-ocr"}:
            raise ValueError("Unlimited-OCR requires unlimited_ocr or unlimited-ocr model_type")
        payload["model_type"] = "unlimited_ocr"
        return UnlimitedOcrConfig.from_dict(payload, **kwargs)


class UnlimitedOcrProcessor:
    """Bind exact native media components without checkpoint processor discovery."""

    @classmethod
    def load(cls, model_id_or_path, *, config, tokenizer, **kwargs):
        # The image processor imports torchvision. Import it only when a
        # processor is requested, keeping config/model imports dependency-light.
        from ..native.unlimited_ocr.image_processing_unlimited_ocr import UnlimitedOcrImageProcessor

        image_processor = None
        directory = Path(model_id_or_path) / (kwargs.get("subfolder") or "")
        if directory.is_dir() and not (directory / "preprocessor_config.json").is_file():
            # The released checkpoint ships the legacy `processor_config.json`
            # (no `preprocessor_config.json`), which the Transformers image
            # processor loader cannot discover. Build the native image processor
            # from the settings it does contain.
            legacy_path = directory / "processor_config.json"
            if legacy_path.is_file():
                settings = json.loads(legacy_path.read_text(encoding="utf-8"))
                if (
                    isinstance(settings, dict)
                    and "image_processor" not in settings
                    and settings.keys() & {"candidate_resolutions", "image_mean", "image_std", "normalize"}
                ):
                    image_kwargs = {key: settings[key] for key in ("image_mean", "image_std") if key in settings}
                    if "normalize" in settings:
                        image_kwargs["do_normalize"] = bool(settings["normalize"])
                    resolutions = settings.get("candidate_resolutions")
                    if resolutions:
                        height, width = resolutions[0]
                        image_kwargs["size"] = {"height": int(height), "width": int(width)}
                    image_processor = UnlimitedOcrImageProcessor(**image_kwargs)
        if image_processor is None:
            image_processor = UnlimitedOcrImageProcessor.load(model_id_or_path, **kwargs)

        return NativeUnlimitedOcrProcessor(
            image_processor=image_processor,
            tokenizer=tokenizer, patch_size=config.vision_config.sam_config.patch_size,
            downsample_ratio=4,
        )


class UnlimitedOcrForConditionalGeneration:
    """Loader boundary only; successful construction returns the vendored class."""

    @staticmethod
    def _validate_attention(config, kwargs):
        text = config.text_config
        implementation = kwargs.get("attn_implementation", config._attn_implementation)
        if isinstance(implementation, dict):
            implementation = implementation.get("text_config", implementation.get("", None))
        if implementation is None:
            implementation = text._attn_implementation
        if implementation == "eager" and text.key_value_heads not in (1, text.attention_heads):
            raise ValueError(
                "Transformers 5 Unlimited-OCR eager attention does not repeat grouped KV heads; "
                "use attn_implementation='sdpa' for GQA. Released MHA and MQA are unaffected."
            )

    @classmethod
    def build(cls, config, **kwargs):
        cls._validate_attention(config, kwargs)
        return NativeUnlimitedOcrForConditionalGeneration.build(config, **kwargs)

    @classmethod
    def load(cls, model_id_or_path, **kwargs):
        if kwargs.get("config") is None:
            kwargs["config"] = UnlimitedOcrConfigLoader.load(model_id_or_path)
        cls._validate_attention(kwargs["config"], kwargs)
        return NativeUnlimitedOcrForConditionalGeneration.load(model_id_or_path, **kwargs)


__all__ = ["UnlimitedOcrConfigLoader", "UnlimitedOcrForConditionalGeneration", "UnlimitedOcrProcessor", "UnlimitedOcrTokenizer"]
