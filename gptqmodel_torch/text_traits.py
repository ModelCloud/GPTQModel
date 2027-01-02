# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Independent continuous decoding requirements owned by each concrete head."""

from dataclasses import dataclass
from enum import Enum, auto


class StateLayout(Enum):
    PAGED = auto()
    REQUEST_CACHE = auto()
    RECURRENT_MEMS = auto()
    TENSOR_LIST = auto()
    LAYER_TUPLES = auto()


@dataclass(frozen=True, slots=True, kw_only=True)
class TextTraits:
    state: StateLayout = StateLayout.PAGED
    state_slots: int = 0
    full_prefill: bool = False
    replay_prefix: bool = False
    independent_prefix_replay: bool = False
    query_only_mask: bool = False
    scheduler_mask: bool = False
    prompt_length: int = 0
    separate_prefix: bool = False
    track_ntk_alpha: bool = False
    paged_prompt_chunks: bool = False
    device_paged_decode: bool = False

    def __post_init__(self):
        if not isinstance(self.state, StateLayout):
            raise TypeError("Expected a StateLayout")
        if self.scheduler_mask and self.query_only_mask:
            raise ValueError("scheduler_mask and query_only_mask require incompatible mask layouts")
        needs_slots = self.state in {StateLayout.TENSOR_LIST, StateLayout.LAYER_TUPLES}
        if self.state_slots < 0 or bool(self.state_slots) != needs_slots:
            raise ValueError("Declare positive state_slots only for tensor lists or per-layer tuples")
        if self.track_ntk_alpha and (self.prompt_length or self.replay_prefix):
            raise ValueError("NTK state requires direct paged cache access")
        if self.independent_prefix_replay and not self.replay_prefix:
            raise ValueError("Independent prefix replay requires prefix replay")
        if self.prompt_length < 0 or (self.separate_prefix and not self.prompt_length):
            raise ValueError("Invalid learned prefix length")
        if self.replay_prefix and (self.device_paged_decode or self.paged_prompt_chunks or self.prompt_length):
            raise ValueError("Prefix replay cannot consume paged state")
        if self.full_prefill and self.paged_prompt_chunks:
            raise ValueError("Full prefill cannot be chunked")
        if self.state is not StateLayout.PAGED and (
            self.prompt_length or self.track_ntk_alpha or self.replay_prefix or self.device_paged_decode
            or self.paged_prompt_chunks
        ):
            raise ValueError("Incompatible decoder state requirements")


PAGED_TEXT = TextTraits()


def text_traits(model) -> TextTraits | None:
    # Derived heads must qualify their own output and cache ABI.
    if "text_traits" not in vars(type(model)) and "text_traits" not in getattr(model, "__dict__", {}):
        return None
    traits = model.text_traits
    if traits is not None and not isinstance(traits, TextTraits):
        raise TypeError("text_traits must be a TextTraits declaration")
    return traits
