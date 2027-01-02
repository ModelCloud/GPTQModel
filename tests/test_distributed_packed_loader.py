# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from gptqmodel.distributed.packed_loader import _packed_projection, _policy
from gptqmodel.quantization.config import FORMAT
from gptqmodel.weight_loader.session import CheckpointSession


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("fmt,word", [(FORMAT.GPTQ, 0x77777777), (FORMAT.GPTQ_V2, -2004318072)])
def test_load_only_local_gptq_words(tmp_path, axis, fmt, word):
    torch.manual_seed(77)
    words = torch.randint(0, 2**31 - 1, (64, 256), dtype=torch.int32)
    scales = torch.rand(4, 256, dtype=torch.float16)
    save_file({"q.qweight": words, "q.scales": scales,
               "q.qzeros": torch.full((4, 32), word, dtype=torch.int32),
               "q.g_idx": torch.arange(512, dtype=torch.int32) // 128}, tmp_path / "model.safetensors")
    context = SimpleNamespace(device=torch.device("cpu"), tp_group=None)
    checkpoint = CheckpointSession(tmp_path)
    shard = SimpleNamespace(axis=axis, rank=1, size=2)
    shell = nn.Linear(256 if axis else 512, 256 if axis else 128, bias=False, device="meta")
    layer = _packed_projection(checkpoint, "q", shell, shard, fmt, 128, context)
    assert layer.qweight.untyped_storage().nbytes() == words.nbytes // 2
    assert torch.equal(layer.qweight, words.chunk(2, dim=1-axis)[1])
    assert torch.equal(layer.scales, scales.chunk(2, dim=1-axis)[1])
    assert torch.equal(layer.g_idx, torch.arange(shell.in_features) // 128)
    assert torch.all(layer.qzeros == -2004318072)
    assert layer.bias is None
    assert layer.qzero_format() == 2
    wrong = FORMAT.GPTQ if fmt == FORMAT.GPTQ_V2 else FORMAT.GPTQ_V2
    with pytest.raises(ValueError, match="zero points"):
        _packed_projection(checkpoint, "q", shell, shard, wrong, 128, context)


def test_refuse_ambiguous_gptq_conventions():
    meta = {"checkpoint_format": "gptq", "quant_method": "gptq", "bits": 4, "sym": True,
                "pack_dtype": "int32", "group_size": 128, "desc_act": False}
    for change in ({"checkpoint_format": None}, {"sym": False}, {"format": "gptq_v2"}, {"desc_act": True}):
        with pytest.raises(ValueError):
            _policy(SimpleNamespace(quantization_config=meta | change))
