# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned model base and checkpoint reader for every port.

``PreTrainedModel`` is defined in :mod:`model_base`; the framework loader and
saver live only in :mod:`_framework_io` at the checkpoint boundary. The
Accelerate isolation shim (``gptqmodel/_accelerate_isolation.py``) is not
modeling code and deliberately imports the framework module it rebinds.
"""

import os
from abc import abstractmethod

import torch

from .model_base import PreTrainedModel


def get_framework_attention_interface(name, default):
    """Resolve the backend validated by the framework model base."""
    from ._framework_io import get_framework_attention_interface as resolve

    return resolve(name, default)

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
