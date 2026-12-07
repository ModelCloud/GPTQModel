# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
"""Torch primitives shared by GPT-QModel quantizers and inference backends."""


def load_llama_checkpoint(directory, *, device="cpu", dtype=None):
    """Load a local 4-bit AWQ GEMM Llama checkpoint for token-ID inference.

    Floating-point tensors default to the checkpoint embedding dtype. Packed
    words remain int32. Accepts single-file and indexed safetensors checkpoints.
    """
    from .llama_loader import load_checkpoint

    return load_checkpoint(directory, device=device, dtype=dtype, required_family="llama")


def load_checkpoint(directory, *, device="cpu", dtype=None):
    """Load a supported local 4-bit AWQ GEMM or GPTQ safetensors checkpoint."""
    from .llama_loader import load_checkpoint as load

    return load(directory, device=device, dtype=dtype)



def supported_model_types():
    """Return the registered standalone decoder model types."""
    from .llama import supported_model_types as model_types

    return model_types()
