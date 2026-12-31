# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""``Quantize``: one call from a dense model to a saved quantized checkpoint."""

from __future__ import annotations

import copy
import difflib
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Union

from ..quantization.config import BaseQuantizeConfig, CalibrationConfig
from ..quantization.recipe import KEEP, RecipeMix, as_recipe, describe_recipe


#: Options of ``model.quantize()`` that ``Run`` passes on. ``projections`` exists
#: only for DeepSeek V4.1.
_RUN_OPTIONS = frozenset({
    "tokenizer", "backend", "embed", "checkpoint", "measure_error", "projections",
})


@dataclass(frozen=True)
class ModelArtifact:
    """A saved checkpoint. It can be passed wherever a path is accepted."""

    path: str

    def __fspath__(self) -> str:
        return self.path

    def load(self, **options):
        """Load the checkpoint; ``options`` are those of ``GPTQModel.load``."""

        from .auto import GPTQModel

        return GPTQModel.load(self.path, **options)


@dataclass(frozen=True)
class QuantizationRun:
    """A finished run: the quantized ``model`` and the per-module ``log``."""

    model: Any
    log: Dict[str, List[Dict[str, str]]]

    def save(self, dst: Union[str, os.PathLike], **options) -> ModelArtifact:
        """Save the checkpoint; ``options`` are those of ``model.save``."""

        self.model.save(dst, **options)
        return ModelArtifact(os.fspath(dst))


class Quantize:
    """Describe a quantization job; ``Run`` executes it.

    ::

        Quantize("gptq:int4", model="Qwen/Qwen3-0.6B", data=texts).Run().save("out")

    ``recipe`` is a string, a method config or a :class:`RecipeMix`. ``data`` is
    calibration data, or a ``CalibrationConfig`` to change how it is prepared;
    weight-only recipes need none. ``load`` options, such as ``placement``, ``dtypes``
    and ``backend``, go to ``GPTQModel.load``. Nothing is read before ``Run``.
    """

    def __init__(
        self,
        recipe: Union[str, BaseQuantizeConfig, RecipeMix] = "gptq:int4",
        *,
        model: Union[str, os.PathLike],
        data: Any = None,
        **load,
    ):
        if not isinstance(model, (str, os.PathLike)):
            raise TypeError(
                "Quantize: `model` is a model name or path. For a loaded model, call `model.quantize(...)`."
            )
        if {"quant", "quantize_config", "quantize", "quantization"}.intersection(load):
            raise TypeError("Quantize: the first argument is the recipe; omit quantization=.")
        if isinstance(data, (str, bytes)):
            raise TypeError("Quantize: `data` is a list of texts or samples, not one string.")
        self.recipe = recipe if isinstance(recipe, RecipeMix) else as_recipe(recipe, "Quantize: the recipe")
        if self.recipe is KEEP:
            raise ValueError("Quantize: KEEP is for parts of a RecipeMix; there is nothing to quantize.")
        self.model = model
        self.data = data
        self.load = load

    def Compile(self) -> BaseQuantizeConfig:
        """Return the config the job runs with, without loading the model."""

        config = self.recipe.lower() if isinstance(self.recipe, RecipeMix) else copy.deepcopy(self.recipe)
        moequant = getattr(config, "moequant", None)
        generated = moequant is not None and getattr(moequant, "ebss", None) is not None
        if self.data is None and config.requires_calibration_dataset() and not generated:
            raise ValueError(
                f"Quantize: {type(config).__name__} needs calibration data; pass `data=` with "
                "a few hundred representative texts, or use a weight-only recipe such as 'rtn:int4'."
            )
        return config

    def explain(self) -> str:
        """Return what will be quantized and how, one line per target."""

        rows = self.recipe.describe() if isinstance(self.recipe, RecipeMix) else [
            ("(everything)", describe_recipe(self.recipe))
        ]
        width = max(len(target) for target, _ in rows)
        return "\n".join(f"{target:<{width}}  {recipe}" for target, recipe in rows)

    def Run(self, **options) -> QuantizationRun:
        """Load the model, quantize it and return the run.

        ``options`` are those of ``model.quantize``, such as ``checkpoint``.
        """

        unknown = sorted(set(options) - _RUN_OPTIONS)
        if unknown:
            close = difflib.get_close_matches(unknown[0], sorted(_RUN_OPTIONS), n=1)
            raise TypeError(
                f"Quantize.Run: unexpected option `{unknown[0]}`"
                + (f" (did you mean `{close[0]}`?)" if close else "")
                + ". Load options such as `placement` belong to `Quantize(...)`."
            )
        config = self.Compile()
        data = self.data
        if data is not None and not isinstance(data, CalibrationConfig):
            data = CalibrationConfig(dataset=data)

        from .auto import GPTQModel

        model = GPTQModel.load(self.model, quantization=config, **self.load)
        if isinstance(self.recipe, RecipeMix):
            # A rule that matches nothing would otherwise be ignored in silence.
            self.recipe.check(name for name, _ in model.model.named_modules())
        return QuantizationRun(model, model.quantize(data, **options))


__all__ = ["ModelArtifact", "QuantizationRun", "Quantize"]
