# SPDX-License-Identifier: MIT
"""Read-only output alias for the checkpoint-native InternLM2 decoder."""

from gptqmodel_torch.execution_traits import TOKEN_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..internlm2.modeling_internlm2 import InternLM2ForCausalLM


class InternVLInternLM2ForCausalLM(InternLM2ForCausalLM):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    @property
    def lm_head(self):
        # A property adds no module registration and preserves output.* keys.
        return self.output
