# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from tokenizers import AddedToken, Tokenizer
from tokenizers.models import WordLevel

from gptqmodel import (
    BACKEND,
    AWQConfig,
    CalibrationConfig,
    DtypeConfig,
    EagerAttn,
    GPTQConfig,
    GPTQModel,
    HubConfig,
    OffloadConfig,
    PlacementConfig,
)
from gptqmodel.models.definitions.kyutai_speech_to_text import KyutaiSpeechToTextQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.kyutai_speech_to_text.checkpoint import checkpoint_key
from gptqmodel.models.ports.kyutai_speech_to_text.configuration import KyutaiSpeechToTextConfig
from gptqmodel.models.ports.kyutai_speech_to_text.modeling import KyutaiSpeechToTextForConditionalGeneration
from gptqmodel.models.ports.native.auto import NativeForSpeechSeq2Seq, NativeProcessor
from gptqmodel.nn_modules.qlinear import BaseQuantLinear


SOURCE = Path(__file__).resolve().parents[1] / "fixtures/ports/kyutai_speech_to_text/config.json"
PROJECTIONS = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.fused_gate_up", "mlp.down"}
LEGACY = {
    "model.token_embedding.weight": "model.embed_tokens.embed_tokens.weight",
    "model.layers.0.self_attn.q.weight": "model.layers.0.self_attn.q_proj.linear.weight",
    "model.layers.0.mlp.fused_gate_up.weight": "model.layers.0.mlp.fc1.weight",
    "audio_codec.encoder.layers.0.conv.weight": "codec_model.encoder.layers.0.conv.weight",
    "audio_codec.encoder_transformer.layers.0.mlp.up.weight":
        "codec_model.encoder_transformer.layers.0.mlp.fc1.weight",
    "audio_codec.quantizer.acoustic_residual_vector_quantizer.layers.0.codebook.embed_sum":
        "codec_model.quantizer.acoustic_residual_vector_quantizer.layers.0.codebook.embed_sum",
}


def test_released_tensor_ownership_and_plan():
    config = KyutaiSpeechToTextConfig.from_dict(json.loads(SOURCE.read_text()))
    with torch.device("meta"):
        model = KyutaiSpeechToTextForConditionalGeneration(config)
    actual = {key: list(tensor.shape) for key, tensor in model.state_dict().items()}
    assert len(actual) == 737
    digest = hashlib.sha256(json.dumps(actual, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert digest == "b899f2225cd23c5581eb8438fb6de558c4033baa34487f75ce62ff9a942f2ac5"
    for native, released in LEGACY.items():
        assert checkpoint_key(released) == native
    assert model.lm_head.weight is not model.get_input_embeddings().weight
    plan = ModulePlan.from_tree(KyutaiSpeechToTextQModel.module_tree)
    for layer in model.model.layers:
        owners = {key.rpartition(".")[0] for key in layer.state_dict()}
        assert {owner for owner in owners if plan.find(owner).quantize} == PROJECTIONS
        assert KyutaiSpeechToTextQModel.awq_fold_declarations(None, layer) == []


@pytest.fixture
def checkpoint(tmp_path):
    codec = {
        "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 2,
        "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 8,
        "num_filters": 4, "upsampling_ratios": [2, 2], "upsample_groups": 16,
        "codebook_size": 8, "codebook_dim": 4, "vector_quantization_hidden_dimension": 4,
        "num_quantizers": 2, "sliding_window": 5, "sampling_rate": 64,
    }
    config = KyutaiSpeechToTextConfig(
        codec_config=codec, hidden_size=32, ffn_dim=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=4, head_dim=8, vocab_size=16, sliding_window=7,
        num_codebooks=2, codebook_vocab_size=9, audio_bos_token_id=8, audio_pad_token_id=34,
        bos_token_id=18, frame_size=8, attn_implementation="eager",
    )
    with torch.random.fork_rng():
        torch.manual_seed(37)
        dense = KyutaiSpeechToTextForConditionalGeneration(config).eval()
        for name, value in dense.named_buffers():
            if name.endswith("embed_sum"):
                value.normal_()
    destination = tmp_path / "nested" / "model"
    weights = {LEGACY.get(name, name): value for name, value in dense.state_dict().items()}
    destination.mkdir(parents=True)
    dense.config.save(destination)
    save_file(weights, destination / "model.safetensors", metadata={"format": "pt"})
    tokens = ["<unk>", "<s>", "</s>", "<pad>", "speech", "one", "two", *[f"w{i}" for i in range(7, 16)]]
    tokenizer = Tokenizer(WordLevel(vocab=dict(zip(tokens, range(len(tokens)))), unk_token="<unk>"))
    tokenizer.add_special_tokens([AddedToken(token, special=True) for token in tokens[:4]])
    tokenizer.save(str(destination / "tokenizer.json"))
    (destination / "tokenizer_config.json").write_text(json.dumps(
        {"tokenizer_class": "TokenizersBackend", "unk_token": "<unk>", "pad_token": "<pad>"}
    ))
    (destination / "preprocessor_config.json").write_text(json.dumps(
        {"processor_class": "KyutaiSpeechToTextProcessor", "sampling_rate": 64,
         "audio_silence_prefix_seconds": 0.125, "audio_delay_seconds": 0.25}
    ))
    return tmp_path, "nested/model", dense


@torch.inference_mode()
def test_processor_and_streaming_after_cache_wrap(checkpoint):
    src, subfolder, dense = checkpoint
    processor = NativeProcessor.load(src, subfolder=subfolder, local_files_only=True)
    model, report = NativeForSpeechSeq2Seq.load(
        src, subfolder=subfolder, local_files_only=True, dtype=torch.float32, output_loading_info=True
    )
    assert not report["missing_keys"] and not report["unexpected_keys"] and not report["mismatched_keys"]
    sample = processor(torch.sin(torch.arange(93) / 5), sampling_rate=64)
    assert sample.input_values.shape == (1, 1, 181)
    assert int(sample.padding_mask.sum()) == 93
    with pytest.raises(ValueError, match="64 Hz"):
        processor([0.0], sampling_rate=16000)
    waveform = sample.input_values[..., :-5]
    torch.testing.assert_close(dense._audio_tape(waveform), model._audio_tape(waveform))
    assert torch.equal(model._audio_tape(waveform), model._audio_tape(waveform, audio_window_size=3))
    cached = model.generate(**sample, return_dict_in_generate=True, output_scores=True)
    uncached = model.generate(**sample, use_cache=False, return_dict_in_generate=True, output_scores=True)
    assert torch.equal(cached.sequences, uncached.sequences)
    torch.testing.assert_close(cached.scores, uncached.scores, atol=2e-5, rtol=2e-5)
    for _ in range(2):
        streamed = torch.cat(list(model.generate_stream(waveform.split(24, dim=-1))), dim=-1)
        assert torch.equal(streamed, cached.sequences[:, 1:])
    with pytest.raises(ValueError, match="complete audio frames"):
        list(model.generate_stream([waveform[..., :7]]))


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_packed_checkpoint_keeps_mimi_and_transcribes(checkpoint, tmp_path, method):
    src, subfolder, dense = checkpoint
    options = {'dtypes': DtypeConfig(compute=torch.bfloat16), 'attn': EagerAttn(), 'backend': BACKEND.TORCH}
    quant = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), fallback=None, sym=method is GPTQConfig,
                   offload=OffloadConfig(enabled=method is GPTQConfig))
    model = GPTQModel.load(src, hub=HubConfig(subfolder=subfolder, offline=True), quantization=quant, **options)
    rows = [model.processor(torch.sin(torch.arange(100 + 8 * idx) / period))
            for idx, period in enumerate((3.1, 6.3, 8.2))]
    model.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    packed_dir = tmp_path / method.__name__
    model.save(packed_dir)
    packed = GPTQModel.load(packed_dir, hub=HubConfig(offline=True), placement=PlacementConfig(device="cpu"), **options)
    assert (packed_dir / "preprocessor_config.json").is_file()
    reprocessed = packed.processor(torch.sin(torch.arange(100) / 3.1))
    torch.testing.assert_close(dict(reprocessed), dict(rows[0]), atol=0, rtol=0)
    paths = {name for name, child in packed.model.named_modules() if isinstance(child, BaseQuantLinear)}
    assert paths == {f"model.layers.{index}.{leaf}" for index in range(2) for leaf in PROJECTIONS}
    for name, weight in dense.audio_codec.state_dict().items():
        actual = packed.model.audio_codec.state_dict()[name]
        assert actual.dtype == weight.dtype
        torch.testing.assert_close(actual, weight, atol=0, rtol=0)
    assert packed.model.lm_head.weight is not packed.model.get_input_embeddings().weight
    result = packed.generate(**reprocessed, max_new_tokens=3, return_dict_in_generate=True, output_scores=True)
    assert result.sequences.shape == (1, 4)
    assert all(torch.isfinite(score).all() for score in result.scores)
