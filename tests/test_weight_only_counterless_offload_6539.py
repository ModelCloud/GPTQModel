# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Weight-only quantize with the default disk offload must finalize every module (#6539).

The lazy checkpoint source materializes a layer under ``inference_mode``; the
weight-only looper then returns each quantized module to CPU with ``.data =``
assignments, which leaves its parameters with ``is_inference() == False`` but no
version counter (#4572). Every consumer that takes a view of those tensors then
raised ``Inference tensors do not track version counter``: the AWQ packer
(``weight.t()``) for ``RTNConfig(format=GEMM)`` and the file-backed writer for
biased linears with the default GPTQ export.
"""

from __future__ import annotations

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import WordLevelTrainer
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from gptqmodel import BACKEND, DtypeConfig, GPTQModel, PlacementConfig
from gptqmodel.quantization import FORMAT, RTNConfig


CUDA = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda:0"] if CUDA else [])


def _save_tiny_biased_llama(directory) -> None:
    tokenizer = Tokenizer(WordLevel(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.train_from_iterator(
        ["the quick brown fox jumps over the lazy dog"],
        WordLevelTrainer(special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]"]),
    )
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, bos_token="[BOS]", eos_token="[EOS]", unk_token="[UNK]", pad_token="[PAD]"
    ).save_pretrained(directory)
    config = LlamaConfig(
        vocab_size=64,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=64,
        attention_bias=True,  # biased linears: the file-backed writer consumer
        tie_word_embeddings=False,
        bos_token_id=2,
        eos_token_id=3,
    )
    torch.manual_seed(0)
    LlamaForCausalLM(config).eval().save_pretrained(directory)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "fmt, backend",
    [(FORMAT.GPTQ, BACKEND.TORCH), (FORMAT.GEMM, BACKEND.AWQ_TORCH)],
    ids=["gptq", "awq-gemm"],
)
def test_rtn_default_offload_quantizes_saves_and_reloads(tmp_path, device, fmt, backend):
    source = tmp_path / "src"
    _save_tiny_biased_llama(source)
    qcfg = RTNConfig(bits=4, group_size=32, sym=fmt == FORMAT.GPTQ, format=fmt)
    assert qcfg.offload.enabled  # the default path is the one that crashed

    model = GPTQModel.load(str(source), quantization=qcfg, placement=PlacementConfig(device=device), dtypes=DtypeConfig(compute=torch.float16))
    model.quantize(backend=backend)

    # The in-session model must be usable: every parameter keeps a counter.
    for name, param in model.model.named_parameters():
        assert not param.is_inference(), name
        param._version  # raises on a counterless tensor

    ids = torch.tensor([[2, 5, 6, 7, 8, 9]])
    model.model.to(device)
    with torch.inference_mode():
        in_session = model.model(input_ids=ids.to(device)).logits.float().cpu()
    assert torch.isfinite(in_session).all()

    out = tmp_path / "quant"
    model.save(str(out))
    del model
    reloaded = GPTQModel.load(str(out), placement=PlacementConfig(device=device), dtypes=DtypeConfig(compute=torch.float16), backend=backend)
    with torch.inference_mode():
        after = reloaded.model(input_ids=ids.to(device)).logits.float().cpu()
    assert torch.equal(in_session, after)
