# SPDX-License-Identifier: Apache-2.0
import base64

import pytest
import torch
import transformers
from test_llama_local_port import save_tokenizer

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, EagerAttn, GPTQModel, PlacementConfig
from gptqmodel.models.ports.fuyu.processing import FuyuImageProcessor, FuyuProcessor
from gptqmodel.models.ports.git.processing import GitProcessor
from gptqmodel.models.ports.moss_transcribe_diarize.processing import (
    MossTranscribeDiarizeFeatureExtractor,
    MossTranscribeDiarizeProcessor,
)
from gptqmodel.models.ports.native.clip.image_processing_clip import CLIPImageProcessor
from gptqmodel.models.ports.runtime import TokenizersBackend
from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
from gptqmodel.quantization import AWQConfig


def _checkpoint_and_row(source, family):
    source.mkdir()
    save_tokenizer(source)
    tokenizer = TokenizersBackend.load(source)
    text = {"hidden_size": 32, "num_attention_heads": 4, "num_hidden_layers": 2,
            "intermediate_size": 64, "vocab_size": 64, "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 0}
    ids = torch.arange(16)[None]
    if family == "fuyu":
        ref = transformers.FuyuForCausalLM(transformers.FuyuConfig(text_config=text, image_token_id=40, patch_size=2))
        FuyuProcessor(FuyuImageProcessor(), tokenizer).save(source)
        ids[0, 1:3] = 40
        row = {"input_ids": ids, "pixel_values": torch.randn(2, 12)}
        return ref, row, "model.vision_embed_tokens", 8
    if family == "git":
        vision = {**text, "num_hidden_layers": 1, "image_size": 8, "patch_size": 4}
        ref = transformers.GitForCausalLM(transformers.GitConfig(**text, vision_config=vision))
        GitProcessor(CLIPImageProcessor(), tokenizer).save(source)
        row = {"input_ids": ids, "pixel_values": torch.randn(1, 3, 8, 8)}
        return ref, row, "git.image_encoder.vision_model", 12
    if family == "moss_transcribe_diarize":
        audio = {"hidden_size": 16, "num_attention_heads": 2, "num_hidden_layers": 1,
                 "intermediate_size": 32, "num_mel_bins": 8, "max_source_positions": 12}
        text.update(num_key_value_heads=2, head_dim=8)
        config = transformers.MossTranscribeDiarizeConfig(audio_config=audio, text_config=text,
                                                         audio_token_id=40, audio_merge_size=2)
        ref = transformers.MossTranscribeDiarizeForConditionalGeneration(config)
        MossTranscribeDiarizeProcessor(MossTranscribeDiarizeFeatureExtractor(feature_size=8), tokenizer).save(source)
        ids[0, 1:7] = 40
        row = {"input_ids": ids, "input_features": torch.randn(1, 8, 24),
               "input_features_mask": torch.ones(1, 24, dtype=torch.long)}
        return ref, row, "model.audio_tower", 14

    from gptqmodel_torch.tokenization.emu3 import Emu3Tokenizer

    text.update(vocab_size=184622, num_key_value_heads=2, bos_token_id=151849, eos_token_id=151850, pad_token_id=151643)
    ref = transformers.Emu3ForCausalLM(transformers.Emu3TextConfig(**text))
    text_vocab = source / "emu3.tiktoken"
    visual_vocab = source / "emu3_vision_tokens.txt"
    text_vocab.write_bytes(b"".join(base64.b64encode(bytes([i])) + b" " + str(i).encode() + b"\n" for i in range(256)))
    visual_vocab.write_text("<|image token|>\n<|image start|>\n<|image end|>\n<|visual token 000000|>\n")
    tokens = Emu3Tokenizer(str(text_vocab), str(visual_vocab), pad_token="<|endoftext|>",
                           bos_token="<|extra_203|>", eos_token="<|extra_204|>")
    tokens.save(source)
    ids[:, 1] = tokens.encode("<|visual token 000000|>")[0]
    return ref, {"input_ids": ids}, "model.token_embedding", 14


@pytest.mark.parametrize("family", ["fuyu", "git", "moss_transcribe_diarize", "emu3_text_model"])
def test_public_multimodal_decoder_calibration_and_awq_reload(tmp_path, family):
    source = tmp_path / "source"
    ref, row, frontend, expected_linears = _checkpoint_and_row(source, family)
    ref.save_pretrained(source, save_original_format=False)
    del ref
    quant = AWQConfig(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), fallback=None)
    model = GPTQModel.load(str(source), quantization=quant, backend=BACKEND.TORCH,
                           dtypes=DtypeConfig(compute=torch.float16), attn=EagerAttn())
    calls = []
    handle = model.model.get_submodule(frontend).register_forward_hook(lambda *_: calls.append(True))
    text_row = {"input_ids": torch.arange(16)[None]}
    model.quantize(CalibrationConfig(dataset=[row, text_row], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    handle.remove()
    assert calls
    packed = {k for k, v in model.model.named_modules() if isinstance(v, AwqTorchLinear)}
    assert len(packed) == expected_linears
    row = {k: v.half() if v.is_floating_point() else v for k, v in row.items()}
    with torch.inference_mode():
        expected = model.model(**row).logits
    out = tmp_path / "packed"
    model.save(str(out))
    saved = GPTQModel.load(str(out), placement=PlacementConfig(device="cpu"), backend=BACKEND.AWQ_TORCH,
                           dtypes=DtypeConfig(compute=torch.float16), attn=EagerAttn())
    assert {k for k, v in saved.model.named_modules() if isinstance(v, AwqTorchLinear)} == packed
    with torch.inference_mode():
        actual = saved.model(**row).logits
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
