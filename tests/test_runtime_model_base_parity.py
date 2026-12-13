# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The package model base initializes modules exactly like the framework base.

``runtime/model_base.py`` replaced ``transformers.modeling_utils.PreTrainedModel``
as the class every port inherits, so its generic ``_init_weights`` must stay
bit-identical to the framework rule it replaced. Divergence here silently
changes every random-initialized parameter in the tree.
"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers.modeling_utils import PreTrainedModel as FrameworkModel

from gptqmodel.models.ports.runtime.model_base import PreTrainedModel as PackageModel


class _RmsNorm(nn.Module):
    """A norm whose class name, not its base class, selects the initializer."""

    def __init__(self, width):
        super().__init__()
        # ``RmsNorm`` does not match the initializer's ``RMSNorm`` check, so
        # both implementations leave this parameter untouched. Start from a
        # deterministic value instead of uninitialized memory.
        self.weight = nn.Parameter(torch.zeros(width))


def _config(**kwargs):
    return SimpleNamespace(get_text_config=lambda: SimpleNamespace(), **kwargs)


def _modules(width=8):
    return {
        "linear": nn.Linear(width, width),
        "conv1d": nn.Conv1d(width, width, 3),
        "embedding": nn.Embedding(16, width, padding_idx=0),
        "layer_norm": nn.LayerNorm(width),
        "rms_norm": _RmsNorm(width),
        "batch_norm": nn.BatchNorm1d(width),
        "multihead": nn.MultiheadAttention(width, 2, batch_first=True),
        "lstm": nn.LSTM(width, width, batch_first=True),
    }


CONFIGS = {
    "initializer_range": _config(initializer_range=0.02),
    "initializer_range_zero": _config(initializer_range=0.0),
    "init_std": _config(init_std=0.05),
    "initializer_factor": _config(initializer_factor=0.11),
    "text_config_fallback": _config(),
}


@pytest.mark.parametrize("config_name", sorted(CONFIGS))
@pytest.mark.parametrize(
    "module_name", ["linear", "conv1d", "embedding", "layer_norm", "rms_norm", "batch_norm", "lstm"]
)
def test_init_weights_matches_framework(config_name, module_name):
    config = CONFIGS[config_name]
    if config_name == "text_config_fallback":
        config = _config()
        config.get_text_config = lambda: SimpleNamespace(initializer_range=0.03)

    reference_module = _modules()[module_name]
    candidate_module = _modules()[module_name]

    torch.manual_seed(1234)
    FrameworkModel._init_weights(SimpleNamespace(config=config), reference_module)
    torch.manual_seed(1234)
    PackageModel._init_weights(SimpleNamespace(config=config), candidate_module)

    reference = reference_module.state_dict()
    candidate = candidate_module.state_dict()
    assert reference.keys() == candidate.keys()
    for name, tensor in reference.items():
        torch.testing.assert_close(candidate[name], tensor, rtol=0, atol=0, msg=f"{module_name}.{name}")


def test_multihead_attention_resets_identically():
    torch.manual_seed(7)
    reference = nn.MultiheadAttention(8, 2, batch_first=True)
    torch.manual_seed(7)
    candidate = nn.MultiheadAttention(8, 2, batch_first=True)
    config = _config(initializer_range=0.02)

    torch.manual_seed(7)
    FrameworkModel._init_weights(SimpleNamespace(config=config), reference)
    torch.manual_seed(7)
    PackageModel._init_weights(SimpleNamespace(config=config), candidate)

    for name, tensor in reference.state_dict().items():
        torch.testing.assert_close(candidate.state_dict()[name], tensor, rtol=0, atol=0, msg=name)
