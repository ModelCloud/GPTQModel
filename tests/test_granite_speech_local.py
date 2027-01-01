# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import hashlib
import json

import pytest
import torch
from safetensors.torch import save_file

from gptqmodel import (
    BACKEND,
    AWQConfig,
    CalibrationConfig,
    DtypeConfig,
    GPTQConfig,
    GPTQModel,
    OffloadConfig,
    PlacementConfig,
)
from gptqmodel.models.ports.granite_speech.configuration import GraniteSpeechConfig
from gptqmodel.models.ports.granite_speech.modeling import GraniteSpeechForConditionalGeneration
from gptqmodel.models.ports.granite_speech.processing import GraniteSpeechProcessor
from gptqmodel.models.ports.runtime import TokenizersBackend
from tests.tiny_tokenizer import write_tiny_tokenizer


@pytest.fixture
def checkpoint(tmp_path):
    config = GraniteSpeechConfig(
        audio_token_index=61, adapter_rank=4, adapter_alpha=2, pad_token_id=0, eos_token_id=2,
        encoder_config={"input_dim": 16, "hidden_dim": 32, "num_heads": 4, "dim_head": 8,
                        "num_layers": 2, "context_size": 6, "conv_kernel_size": 5},
        projector_config={"hidden_size": 32, "num_attention_heads": 4, "intermediate_size": 64,
                          "encoder_hidden_size": 32},
        text_config={"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
                     "num_attention_heads": 4, "num_key_value_heads": 2, "vocab_size": 64,
                     "pad_token_id": 0, "eos_token_id": 2},
    )
    write_tiny_tokenizer(tmp_path, vocab_size=61, texts=["transcribe this clip"])
    tokenizer = TokenizersBackend.load(tmp_path)
    tokenizer.add_special_tokens({"additional_special_tokens": ["<|audio|>"]})
    config.audio_token_id = tokenizer.convert_tokens_to_ids("<|audio|>")
    processor = GraniteSpeechProcessor(tokenizer, config)
    processor.save(tmp_path)
    with torch.random.fork_rng():
        torch.manual_seed(19)
        model = GraniteSpeechForConditionalGeneration(config).eval()
        adapter = {}
        for name, tensor in model.named_parameters():
            if ".lora_" not in name:
                continue
            with torch.no_grad():
                tensor.normal_(std=0.15)
            wire = (name.removeprefix("model.").replace("language_model.", "language_model.model.")
                    .replace(".q.", ".q_proj.").replace(".v.", ".v_proj.")
                    .replace(".lora_a.", ".lora_A.").replace(".lora_b.", ".lora_B."))
            adapter[wire] = tensor.detach().contiguous()
    model.save(tmp_path, state_dict={k: v for k, v in model.state_dict().items() if ".lora_" not in k})
    save_file(adapter, tmp_path / "adapter_model.safetensors")
    (tmp_path / "adapter_config.json").write_text(json.dumps({
        "r": 4, "lora_alpha": 2, "target_modules": ["q_proj", "v_proj"]
    }))
    return model, processor


def waveform(length):
    return torch.linspace(-0.3, 0.4, length)


def test_released_granite_speech_tensor_inventory():
    config = GraniteSpeechConfig(
        audio_token_index=49159,
        encoder_config={"num_layers": 16, "output_dim": 256},
        text_config={"vocab_size": 49160, "hidden_size": 2048, "intermediate_size": 8192,
                     "num_hidden_layers": 40, "num_attention_heads": 32, "num_key_value_heads": 8},
    )
    with torch.device("meta"):
        model = GraniteSpeechForConditionalGeneration(config)
    # Base tensor names and shapes from the pinned 3.3-2B release, translated
    # into the runtime namespace. The release omits the tied head and puts
    # the audio-only adapter in its own file.
    shapes = {name: tuple(tensor.shape) for name, tensor in model.state_dict().items()
              if ".lora_" not in name and name != "lm_head.weight"}
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest() == (
        "900f505a9302d241ae9b27dded57dfd57e0c3c69c8ad6333de2b6378db732bd7"
    )


@torch.no_grad()
def test_speech_adapter_cache_and_batch(tmp_path, checkpoint):
    reference, processor = checkpoint
    model = GPTQModel.load(str(tmp_path), placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32), backend=BACKEND.TORCH)
    speech = processor(["<|audio|> transcribe", "<|audio|> this clip"],
                       audio=[waveform(1300), waveform(7320)], padding=True, padding_side="left")
    assert speech.input_features_mask.sum(dim=1).tolist() == [3, 6]
    text = processor("transcribe this clip")
    for batch in (speech, text):
        torch.testing.assert_close(model.model(**batch).logits, reference(**batch).logits)
    torch.testing.assert_close(model.generate(**speech, max_new_tokens=3),
                               model.generate(**speech, max_new_tokens=3, use_cache=False))
    no_audio = model.model(**text, speech_adapter=False).logits
    audio_mode = model.model(**text, speech_adapter=True).logits
    assert not torch.allclose(no_audio, audio_mode)
    torch.testing.assert_close(model.model(**text).logits, no_audio)
    processor.chat_template = (
        "{% for message in messages %}{% for block in message.content %}"
        "{{ '<|audio|>' if block.type == 'audio' else block.text }}"
        "{% endfor %}{% endfor %}"
    )
    clip = waveform(1300).numpy()
    messages = [{"role": "user", "content": [
        {"type": "audio", "audio": clip}, {"type": "text", "text": " transcribe"},
    ]}]
    prepared = processor.apply_chat_template(messages, tokenize=True, return_dict=True, return_tensors="pt")
    torch.testing.assert_close(prepared, processor("<|audio|> transcribe", audio=clip))
    with pytest.raises(ValueError, match="placeholder"):
        processor("transcribe", audio=waveform(1300))


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_speech_quantization_reload(tmp_path, checkpoint, method):
    reference, processor = checkpoint
    data = processor("<|audio|> transcribe this clip", audio=waveform(8000))
    config = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=method is GPTQConfig))
    wrapper = GPTQModel.load(str(tmp_path), quantization=config, dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    wrapper.quantize(CalibrationConfig(dataset=[data], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dest = tmp_path / "packed"
    wrapper.save(str(dest))
    loaded = GPTQModel.load(str(dest), placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    prepared = loaded.processor("<|audio|> transcribe this clip", audio=waveform(8000))
    torch.testing.assert_close(prepared, data)
    for layer, original in zip(loaded.model.model.language_model.layers, reference.model.language_model.layers, strict=True):
        assert sum(hasattr(part, "qweight") for part in layer.modules()) == 7
        torch.testing.assert_close(layer.self_attn.q.lora_a.weight, original.self_attn.q.lora_a.weight.bfloat16())
        torch.testing.assert_close(layer.self_attn.v.lora_b.weight, original.self_attn.v.lora_b.weight.bfloat16())
    assert loaded.generate(**prepared, max_new_tokens=2).shape[1] > prepared.input_ids.shape[1]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("length", [10, 12])
@torch.inference_mode()
def test_conformer_attention_matches_reference(dtype, length):
    transformers = pytest.importorskip("transformers", minversion="5.26.0")
    from gptqmodel.models.ports.granite_speech.audio import BlockAttn
    from gptqmodel.models.ports.granite_speech.configuration import GraniteSpeechEncoderConfig

    options = {
        "input_dim": 16, "hidden_dim": 32, "num_layers": 1, "num_heads": 4, "dim_head": 8,
        "feedforward_mult": 4, "output_dim": 42, "context_size": 6, "max_pos_emb": 8,
        "conv_kernel_size": 5, "dropout": 0.0,
    }
    reference_config = transformers.GraniteSpeechEncoderConfig(**options)
    reference = transformers.models.granite_speech.modeling_granite_speech.GraniteSpeechConformerAttention(
        reference_config
    ).eval().to(dtype)
    local = BlockAttn(GraniteSpeechEncoderConfig(**options)).eval().to(dtype)
    mapping = {
        "pre_norm.": "norm.",
        "to_q.": "q.",
        "to_kv.": "kv.",
        "to_out.": "out.",
        "rel_pos_emb.": "relative_embedding.",
    }
    state = {}
    for name, tensor in reference.state_dict().items():
        for source, target in mapping.items():
            if name.startswith(source):
                name = target + name[len(source):]
                break
        state[name] = tensor
    local.load_state_dict(state, strict=True)

    indices = torch.arange(reference_config.context_size)
    distances = indices[:, None] - indices[None, :]
    distances = distances.clamp(-reference_config.context_size, reference_config.context_size)
    attention_dists = distances + reference_config.max_pos_emb
    hidden = torch.randn(
        2, length, options["hidden_dim"], generator=torch.Generator().manual_seed(11)
    ).to(dtype)
    expected = reference(hidden, attention_dists)
    actual = local(hidden)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("keep", [0, 2])
def test_granite_speech_aligned_loss_and_accumulation_count(checkpoint, keep):
    model, _ = checkpoint
    ids = torch.tensor([[1, 4, 5, 2]])
    targets = torch.tensor([[4, 5, 2, -100]])[:, -keep:]
    output = model(ids, labels=ids, shift_labels=targets, logits_to_keep=keep, num_items_in_batch=6)
    expected = torch.nn.functional.cross_entropy(output.logits.transpose(1, 2), targets, reduction="sum") / 6
    torch.testing.assert_close(output.loss, expected)


@torch.no_grad()
def test_speech_clip_boundaries(checkpoint):
    model, processor = checkpoint
    audio = [waveform(1300), waveform(7320)]
    batch = processor(["<|audio|> transcribe", "<|audio|> this clip"], audio=audio, padding=True)
    assert batch.input_features_mask.sum(1).tolist() == [3, 6]
    with pytest.raises(ValueError, match="clip"):
        model(**dict(batch, input_features_mask=batch.input_features_mask.flip(0)))
    combined = processor(["<|audio|> transcribe <|audio|>", "this clip"], audio=audio, padding=True)
    assert model(**combined).logits.isfinite().all()
