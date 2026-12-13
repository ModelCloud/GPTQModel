# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Single modeling bridge to the framework model base class.

Modeling code imports ``PreTrainedModel`` from here, never from
``transformers.modeling_utils``. This is the only modeling-facing import of
the framework base, which keeps the remaining dependency visible and makes
replacing it with a package-owned base a one-file change. The Accelerate
isolation shim (``gptqmodel/_accelerate_isolation.py``) is not modeling code
and deliberately imports the framework module it rebinds.
"""

import os
from abc import abstractmethod

import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as _framework_attention
from transformers.modeling_utils import PreTrainedModel


def get_framework_attention_interface(name, default):
    """Resolve the backend validated by the framework model base."""
    return _framework_attention.get_interface(name, default)

class PreTrainedAudioTokenizerBase(PreTrainedModel):
    """Audio-tokenizer model base: encode raw audio and decode its codes."""

    @abstractmethod
    def encode(self, input_values: torch.Tensor, *args, **kwargs):
        """Encode raw audio into codebooks or continuous latents."""

    @abstractmethod
    def decode(self, audio_codes: torch.Tensor, *args, **kwargs):
        """Decode codebooks or latents back to raw audio."""


def load_checkpoint(checkpoint_file, map_location="cpu", weights_only=True):
    """Read one checkpoint shard for pre-load validation.

    Safetensors shards go through the validated package reader; legacy pickle
    shards use ``torch.load`` with the caller's ``weights_only`` policy.
    """
    path = os.fspath(checkpoint_file)
    if path.endswith(".safetensors"):
        from gptqmodel.weight_loader import load_state_dict

        return load_state_dict(path, device=map_location)
    return torch.load(path, map_location=map_location, weights_only=weights_only)


__all__ = ["PreTrainedAudioTokenizerBase", "PreTrainedModel", "load_checkpoint"]
