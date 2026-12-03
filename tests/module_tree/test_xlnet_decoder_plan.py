# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import torch

from gptqmodel.models.definitions.xlnet_decoder import XLNetDecoderQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.xlnet_decoder import XLNetConfig


def test_xlnet_projects_attention_with_raw_tensors_and_quantizes_only_linear_ffn():
    config = XLNetConfig(d_model=32, n_head=4, n_layer=2, d_inner=64, vocab_size=48, attn_type="uni")
    with torch.device("meta"):
        model = XLNetDecoderQModel.loader.from_config(config)
    layer = model.transformer.layer[0]
    assert {p.ndim for p in layer.rel_attn.parameters(recurse=False)} == {2, 3}
    linears = {k for k, m in layer.named_modules() if isinstance(m, torch.nn.Linear)}
    assert linears == {"ff.layer_1", "ff.layer_2"}
    assert linears == {
        k for group in XLNetDecoderQModel.simple_layer_modules(config, SimpleNamespace(dynamic=None)) for k in group
    }
    assert not ModulePlan.from_tree(XLNetDecoderQModel.module_tree).find("rel_attn").quantize
