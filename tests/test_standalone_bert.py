# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Check registered causal BERT heads against the production Torch kernel."""

import json

import pytest
import torch

from tests.test_standalone_llama import _worker


@pytest.fixture(scope="module", params=["bert", "bert-generation", "ernie"])
def packed_bert(request, tmp_path_factory):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedTokenizerFast

    root = tmp_path_factory.mktemp(request.param)
    config = AutoConfig.for_model(
        request.param,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_hidden_layers=2,
        vocab_size=96,
        max_position_embeddings=128,
        is_decoder=True,
        add_cross_attention=True,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        **({"use_task_id": True} if request.param == "ernie" else {}),
    )
    torch.manual_seed(654)
    model = AutoModelForCausalLM.from_config(config)
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, (torch.nn.Linear, torch.nn.LayerNorm)) and module.bias is not None:
                module.bias.uniform_(-0.02, 0.02)
    model.half().save_pretrained(root / "src", max_shard_size="40KB")
    vocab = {"[PAD]": 0, "[CLS]": 1, "[SEP]": 2, "[UNK]": 3}
    vocab.update({chr(32 + i): i for i in range(4, 96)})
    backend = Tokenizer(models.WordPiece(vocab=vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]", bos_token="[CLS]", eos_token="[SEP]"
    )
    tokenizer.save_pretrained(root / "src")
    _worker("convert", root / "src", "cpu", root / "packed")
    return root / "packed"


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device unavailable")
        ),
    ],
)
def test_bert_packed_logits_and_interleaved_generation(packed_bert, device, tmp_path):
    from safetensors.torch import load_file

    reference, actual = tmp_path / "ref.json", tmp_path / "actual.json"
    _worker("reference", packed_bert, device, reference)
    _worker("standalone", packed_bert, device, actual)
    expected = load_file(reference.with_suffix(".safetensors"))["logits"]
    outputs = load_file(actual.with_suffix(".safetensors"))
    assert set(outputs) == {"logits", "streamed"}
    for value in outputs.values():
        torch.testing.assert_close(value, expected, atol=1e-3, rtol=2e-3)
    assert json.loads(actual.read_text()) == json.loads(reference.read_text())


@torch.inference_mode()
def test_source_cross_attention_and_type_embeddings(packed_bert):
    from gptqmodel import BACKEND, GPTQModel
    from gptqmodel_torch import load_checkpoint

    packed = load_checkpoint(packed_bert, dtype=torch.float16)
    reference = GPTQModel.load(
        str(packed_bert), backend=BACKEND.TORCH, dtype=torch.float16, device="cpu", attn_implementation="eager"
    ).model.eval()
    torch.manual_seed(32)
    ids = torch.tensor([[1, 5, 11, 9]])
    source = torch.randn(1, 6, 64).half()
    args = {"encoder_hidden_states": source, "encoder_attention_mask": torch.tensor([[1, 1, 0, 1, 0, 1]])}
    if packed.family != "bert-generation":
        args["token_type_ids"] = torch.tensor([[0, 1, 1, 0]])
    if packed.family == "ernie":
        args["task_type_ids"] = torch.tensor([[1, 2, 2, 0]])
    expected = reference(input_ids=ids, **args).logits
    cache, pieces = None, []
    calls = []
    for layer in packed.backbone.encoder.layer:
        layer.crossattention.self.key.register_forward_hook(lambda *args: calls.append(1))
    for start, end in [(0, 2), (2, 3), (3, 4)]:
        step = {k: v[:, start:end] if k.endswith("type_ids") else v for k, v in args.items()}
        out = packed(input_ids=ids[:, start:end], cache=cache, use_cache=True, **step)
        pieces.append(out.logits)
        cache = out.cache
    assert len(calls) == 2
    torch.testing.assert_close(torch.cat(pieces, dim=1), expected, atol=1e-3, rtol=2e-3)


def test_reject_masked_lm():
    from gptqmodel_torch.bert import StandaloneBert

    with pytest.raises(ValueError, match="is_decoder"):
        StandaloneBert({"model_type": "bert", "architectures": ["BertForMaskedLM"]})
