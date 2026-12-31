# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Project the config factory's contracts without constructing recipes or scratch directories."""

from dataclasses import dataclass
from enum import Enum

from ..capabilities import Capabilities
from .config import (
    FORMAT,
    METHOD,
    METHOD_SUPPORTED_BITS,
    QUANT_METHOD_FORMAT_MAPPING,
    BaseQuantizeConfig,
    _resolve_quantize_config_class,
)


class METHOD_TRAIT(str, Enum):
    WEIGHT_ONLY = "weight_only"
    LOAD_ONLY = "load_only"


class METHOD_FEATURE(str, Enum):
    QUANTIZE = "quantize"
    EXPORT = "export"


@dataclass(frozen=True)
class MethodConstraints:
    formats: tuple[FORMAT, ...]
    bits: tuple[int | float, ...]


@dataclass(frozen=True)
class MethodCapabilities(Capabilities[METHOD_TRAIT, METHOD_FEATURE]):
    recipe: type[BaseQuantizeConfig]
    constraints: MethodConstraints


def method_capabilities(method: METHOD | str | BaseQuantizeConfig) -> MethodCapabilities:
    """Accept a concrete recipe for variants sharing an identifier, including RTN."""
    if isinstance(method, BaseQuantizeConfig):
        recipe = type(method)
        formats = method.supported_export_formats()
        bits = method.supported_bit_widths()
    else:
        method = METHOD(method)
        recipe = _resolve_quantize_config_class({"method": method})
        if recipe._METHOD != method:
            raise ValueError(f"No configuration registered for {method}")
        formats = recipe._EXPORT_FORMATS or QUANT_METHOD_FORMAT_MAPPING[method]
        bits = METHOD_SUPPORTED_BITS.get(method, ())
    traits = set()
    if recipe._WEIGHT_ONLY_LIFECYCLE:
        traits.add(METHOD_TRAIT.WEIGHT_ONLY)
    if recipe._LOAD_ONLY:
        traits.add(METHOD_TRAIT.LOAD_ONLY)
    return MethodCapabilities(
        frozenset(traits), frozenset() if recipe._LOAD_ONLY else frozenset(METHOD_FEATURE),
        recipe, MethodConstraints(tuple(formats), tuple(bits)),
    )
