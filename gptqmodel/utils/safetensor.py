# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

import os

import torch

from ..utils.model import get_module, set_module
from ..weight_loader import (
    find_tied_parameters,
    safe_open,  # targeted mmaps, never a whole shard
)


# debug print all safetensor files in a directory and print its properties
def inspect_safetensors(directory):
    for filename in os.listdir(directory):
        if filename.endswith(".safetensors"):
            file_path = os.path.join(directory, filename)
            print(f"Safetensor File: {filename}")

            with safe_open(file_path, framework="pt", device="cpu") as f:
                for key in f.keys():
                    tensor = f.get_tensor(key)
                    print(f"  Key: {key}")
                    print(f"    Shape: {tensor.shape}")
                    print(f"    Dtype: {tensor.dtype}")
            print("-" * 40)


# Safetensors is unable to save tied weights, so we untie them here. Reference: https://github.com/huggingface/safetensors/issues/202
def untie_weights(model):
    tied_params = find_tied_parameters(model)

    for weight_group in tied_params:
        for param_name in weight_group:
            if isinstance(get_module(model, param_name, strict=True), torch.nn.Parameter):
                set_module(
                    model,
                    param_name,
                    torch.nn.Parameter(get_module(model, param_name, strict=True).clone()),
                )
            else:
                set_module(
                    model,
                    param_name,
                    get_module(model, param_name, strict=True).clone(),
                )
