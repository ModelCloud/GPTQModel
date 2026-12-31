# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Immutable architecture declarations. No weights, device probes or port imports."""

from dataclasses import dataclass
from enum import Enum
from typing import Generic, TypeVar


class TRAIT(str, Enum):
    TEXT = "text"
    ENCODER_DECODER = "encoder_decoder"
    DIFFUSION = "diffusion"
    MOE = "moe"
    DENSE = "dense"
    CAUSAL = "causal"
    ROPE = "rope"
    SSM = "ssm"
    VISION = "vision"
    VIDEO = "video"
    AUDIO = "audio"
    MLA = "mla"


class ATTN(str, Enum):
    AUTO = "auto"
    EAGER = "eager"
    SDPA = "sdpa"
    FLASH2 = "flash_attention_2"
    FLASH3 = "flash_attention_3"
    FLASH4 = "flash_attention_4"
    FLEX = "flex_attention"


class FEATURE(str, Enum):
    ATTN_EAGER = ATTN.EAGER.value
    ATTN_SDPA = ATTN.SDPA.value
    ATTN_FLASH2 = ATTN.FLASH2.value
    ATTN_FLASH3 = ATTN.FLASH3.value
    ATTN_FLASH4 = ATTN.FLASH4.value
    ATTN_FLEX = ATTN.FLEX.value
    ROTATION = "rotation"
    OST = "ost"
    OMNI = "omni"


EAGER = frozenset({FEATURE.ATTN_EAGER})
SDPA = EAGER | {FEATURE.ATTN_SDPA}
FLEX = EAGER | {FEATURE.ATTN_FLEX}
SDPA_FLEX = SDPA | FLEX
FLASH = frozenset({FEATURE.ATTN_FLASH2, FEATURE.ATTN_FLASH3, FEATURE.ATTN_FLASH4})
FLASH2 = frozenset({FEATURE.ATTN_FLASH2})
TRANSFORMS = frozenset({FEATURE.ROTATION, FEATURE.OST, FEATURE.OMNI})


MODEL_TRAIT = TRAIT
MODEL_FEATURE = FEATURE
T = TypeVar("T", bound=Enum)
F = TypeVar("F", bound=Enum)


@dataclass(frozen=True)
class Capabilities(Generic[T, F]):
    traits: frozenset[T]
    supports: frozenset[F]

    def has_trait(self, trait: T) -> bool:
        return trait in self.traits

    def supports_feature(self, feature: F) -> bool:
        return feature in self.supports


@dataclass(frozen=True)
class ModelCapabilities(Capabilities[TRAIT, FEATURE]):
    attention_known: bool = True

    @property
    def attention(self) -> frozenset[ATTN]:
        return frozenset(ATTN(f.value) for f in self.supports if f.name.startswith("ATTN_"))

    def permits(self, backend: ATTN) -> bool:
        return backend is ATTN.AUTO or not self.attention_known or backend in self.attention

    def validate(self, model_type: str, backend: ATTN) -> None:
        if self.permits(backend):
            return
        choices = ", ".join(sorted(a.value for a in self.attention)) or "none"
        raise ValueError(f"{model_type} does not support {backend.value}. Declared attention backends: {choices}")


def capabilities_for(definition: type, model_type: str) -> ModelCapabilities:
    # Resolve only explicit declarations. Shared module trees do not imply
    # identical attention or norm semantics, even for aliases of one class.
    attrs = vars(definition)
    features = attrs.get("SUPPORTS", frozenset())
    features = attrs.get("SUPPORTS_BY_TYPE", {}).get(model_type, features)
    return ModelCapabilities(
        attrs.get("TRAITS", frozenset()),
        features,
        "SUPPORTS" in attrs,
    )


def transform_types(feature: FEATURE, declarations: dict[str, frozenset[FEATURE]]) -> frozenset[str]:
    """Compatibility view for existing exact-type transform gates."""
    return frozenset(name for name, features in declarations.items() if feature in features)
