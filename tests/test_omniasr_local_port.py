# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import hashlib
import json

import numpy as np
import pytest
import torch
import transformers as oracle
from tokenizers import Tokenizer, models, pre_tokenizers

from gptqmodel.models.definitions.omniasr import OmniASRQModel
from gptqmodel.models.ports import omniasr
from gptqmodel.models.ports.native.parakeet.tokenization_parakeet import ParakeetTokenizer
from gptqmodel.models.ports.omniasr.tokenization_omniasr import TokenizersBackend


def audio_spec():
    return {"hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4,
                "conv_dim": [8, 16], "conv_kernel": [3, 2], "conv_stride": [2, 2], "num_conv_pos_embeddings": 4,
                "num_conv_pos_embedding_groups": 2, "layerdrop": 0.0}


def speech_spec():
    return {"audio_config": audio_spec(), "audio_token_id": 29,
                "text_config": {"vocab_size": 32, "hidden_size": 32, "intermediate_size": 64,
                                 "num_attention_heads": 4, "num_key_value_heads": 2, "num_hidden_layers": 2}}


def waveforms():
    signals = torch.sin(torch.arange(46).view(2, 1, 23).float())
    return signals, torch.arange(23)[None] < torch.tensor([13, 23])[:, None]


def _canonical_name(name):
    from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key, canonicalize_moe_router

    return canonicalize_moe_router(canonicalize_checkpoint_key(name))


def _canonical_state(state):
    return {_canonical_name(name): value for name, value in state.items()}


def _local_state_from(reference, local):
    local_names = {_canonical_name(name): name for name in local.state_dict()}
    return {local_names[canonical]: value for canonical, value in _canonical_state(reference.state_dict()).items()}


@pytest.mark.parametrize("cls,digest", [
    (omniasr.OmniASRForCTC, "be3767aa9c533dba67a22331598fe8a321ef1dab9d66018a96d33b1391a3b837"),
    (omniasr.OmniASRForConditionalGeneration, "3ecbc9fc28b12525599f9004b918e5829db03d5fb950259f1b0129d156f2104f"),
])
def test_released_300m_parameter_names_and_shapes(cls, digest):
    # Digest of the canonical runtime name/shape map for the pinned release (see port NOTICE).
    with torch.device("meta"):
        model = cls(cls.config_class())
    shapes = {key: list(tensor.shape) for key, tensor in model.state_dict().items()}
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == digest


@pytest.mark.parametrize("backend", ["eager", "sdpa"])
@pytest.mark.parametrize("family", ["omniasr_audio", "omniasr_ctc", "omniasr"])
@torch.no_grad()
def test_padded_speech_logits_loss_cache_and_safe_reload(tmp_path, backend, family):
    torch.manual_seed(8171)
    loader, ref_cls, spec = {
        "omniasr": (OmniASRQModel.loader, oracle.OmniASRForConditionalGeneration, speech_spec()),
        "omniasr_ctc": (omniasr.omniasr_ctc_loader, oracle.OmniASRForCTC,
                        {"audio_config": audio_spec(), "vocab_size": 11}),
        "omniasr_audio": (omniasr.omniasr_audio_loader, oracle.OmniASRAudioModel, audio_spec()),
    }[family]
    ref = ref_cls(ref_cls.config_class(attn_implementation=backend, **spec)).eval()
    ref.save_pretrained(tmp_path)
    config = json.loads((tmp_path / "config.json").read_text())
    config["auto_map"] = {"AutoModel": "hostile.Model"}
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "hostile.py").write_text("raise RuntimeError('untrusted source executed')")
    tested = loader.load(tmp_path, attn_implementation=backend, trust_remote_code=True).eval()
    assert type(tested).__module__.startswith("gptqmodel.")
    assert _canonical_state(tested.state_dict()).keys() == _canonical_state(ref.state_dict()).keys()
    values, padding = waveforms()
    args = {"input_values": values, "padding_mask": padding}
    if family == "omniasr":
        args["input_ids"] = torch.tensor([[1, 1, 3, 29, 29, 29], [3, 29, 29, 29, 29, 29]])
        args["attention_mask"] = args["input_ids"] != 1
        args["labels"] = args["input_ids"]
    elif family == "omniasr_ctc":
        args["labels"] = torch.tensor([[2, 4, -100], [3, 2, 8]])
    result, expected = tested(**args), ref(**args)
    if family == "omniasr_audio":
        torch.testing.assert_close(result.last_hidden_state, expected.last_hidden_state)
        torch.testing.assert_close(result.attention_mask, torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]]))
    else:
        torch.testing.assert_close(result.logits, expected.logits)
        torch.testing.assert_close(result.loss, expected.loss)
    if family == "omniasr":
        args.pop("labels")
        for use_cache in [False, True]:
            torch.testing.assert_close(tested.generate(**args, max_new_tokens=3, use_cache=use_cache),
                                       ref.generate(**args, max_new_tokens=3, use_cache=use_cache))
        projected = tested.get_audio_features(values, padding_mask=padding)
        torch.testing.assert_close(projected.pooler_output, ref.get_audio_features(values, padding_mask=padding).pooler_output)
        assert projected.pooler_output.shape == (8, 32)


def make_processor(ctc=False):
    vocab = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3, "x": 4, "<extra_id_1>": 29,
             "<extra_id_0>": 30, "<|lang:auto|>": 31}
    vocab.update({f"word{i}": i for i in range(5, 29)})
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    cls = ParakeetTokenizer if ctc else TokenizersBackend
    tokenizer = cls(tokenizer_object=tok, unk_token="<unk>", pad_token="<pad>", bos_token="<s>", eos_token="</s>",
                    additional_special_tokens=["<extra_id_1>", "<extra_id_0>", "<|lang:auto|>"])
    feat = omniasr.OmniASRFeatureExtractor()
    if ctc:
        return omniasr.OmniASRCTCProcessor(feat, tokenizer)
    return omniasr.OmniASRProcessor(feat, tokenizer, conv_kernel=[3, 2], conv_stride=[2, 2],
                                    chat_template="{% for message in messages %}<extra_id_1><extra_id_0><|lang:auto|><s>{% endfor %}")


@pytest.mark.parametrize("ctc", [False, True])
def test_processor_save_load_and_waveform_parity(tmp_path, ctc):
    processor = make_processor(ctc)
    processor.save(tmp_path)
    reloaded = type(processor).load(tmp_path, trust_remote_code=True)
    audio = [np.linspace(-1, 1, 23, dtype=np.float32), np.linspace(1, -1, 13, dtype=np.float32)]
    oracle_features = oracle.OmniASRFeatureExtractor()(audio, sampling_rate=16000)
    batch = reloaded(audio, sampling_rate=16000)
    for key in oracle_features:
        torch.testing.assert_close(batch[key], oracle_features[key])
    if ctc:
        assert reloaded.decode([4, 4, 1, 4]) == "x x"
    else:
        batch = reloaded(audio, text=["<extra_id_1>", "<extra_id_1>"], padding=True, output_labels=True)
        assert (batch.input_ids == 29).sum(-1).tolist() == [5, 3]
        assert torch.equal(batch.labels == -100, batch.attention_mask == 0)


def test_direct_chat_template_and_transcription_hint_share_language_resolution():
    processor = make_processor()
    processor.tokenizer.add_special_tokens({"additional_special_tokens": ["<|lang:eng_latn|>"]})
    processor.chat_template = "{{ messages[0].content[-1].language }}"
    audio = np.ones(23, dtype=np.float32)
    dialog = [{"role": "user", "content": [{"type": "audio", "audio": audio},
                                           {"type": "language", "language": "en"}]}]
    assert processor.apply_chat_template(dialog, tokenize=False) == "eng_latn"
    assert processor.apply_transcription_request(audio, language="en", tokenize=False) == ["eng_latn"]
    assert dialog[0]["content"][1]["language"] == "en"
    with pytest.raises(ValueError, match="Unknown transcription language"):
        processor.apply_transcription_request(audio, language="incorrect")


def test_public_awq_audio_calibration_decoder_only_and_roundtrip(tmp_path, monkeypatch):
    from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, PlacementConfig
    from gptqmodel.looper import awq_processor
    from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
    from gptqmodel.quantization.config import AWQConfig

    torch.manual_seed(221)
    source = tmp_path / "original"
    model = omniasr.OmniASRForConditionalGeneration(omniasr.OmniASRConfig(**speech_spec())).eval()
    model.save(source)
    make_processor().save(source)
    config = AWQConfig(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), fallback=None)
    wrapper = GPTQModel.load(str(source), quantization=config, backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.float16))
    waveform = np.sin(np.arange(71, dtype=np.float32) * 0.2)
    conversation = [{"role": "user", "content": [{"type": "audio", "audio": waveform}]}]
    batch = wrapper.processor.apply_chat_template(conversation, tokenize=True, return_dict=True,
                                                  return_tensors="pt").to(dtype=torch.float16)
    applied = []
    apply_scale = awq_processor.apply_scale

    def record_scales(module, scales, *args, **kwargs):
        applied.extend((source, tuple(targets)) for source, targets, _, _ in scales)
        return apply_scale(module, scales, *args, **kwargs)

    monkeypatch.setattr(awq_processor, "apply_scale", record_scales)
    wrapper.quantize(CalibrationConfig(dataset=[conversation, conversation], batch_size=1, min_length=1),
                     backend=BACKEND.TORCH)
    names = {k for k, v in wrapper.model.named_modules() if isinstance(v, AwqTorchLinear)}
    wanted = {k for k, v in model.named_modules() if isinstance(v, torch.nn.Linear) and
              k.startswith("model.language_model.layers.")}
    assert names == wanted
    assert applied == 2 * [
        ("input_layernorm", ("self_attn.q", "self_attn.k", "self_attn.v")),
        ("post_attn_layernorm", ("mlp.gate", "mlp.up")),
        ("mlp.up", ("mlp.down",)),
    ]
    with torch.inference_mode():
        expected = wrapper.model(**batch, use_cache=False).logits
        assert torch.isfinite(expected).all()
        dest = tmp_path / "packed"
        wrapper.save(str(dest))
        restored = GPTQModel.load(str(dest), backend=BACKEND.AWQ_TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float16))
        torch.testing.assert_close(restored.model(**batch, use_cache=False).logits, expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_speech_encoder_training_dropout_attention_and_gradients(dtype):
    spec = {**audio_spec(), "attn_implementation": "eager", "layerdrop": 0.1, "attention_dropout": 0.1}
    reference = oracle.OmniASRAudioModel(oracle.OmniASRAudioConfig(**spec)).to(dtype).train()
    local = omniasr.OmniASRAudioModel(omniasr.OmniASRAudioConfig(**spec)).to(dtype).train()
    local.load_state_dict(_local_state_from(reference, local))
    signals, padding = waveforms()
    results = []
    for model in (reference, local):
        torch.manual_seed(34)
        x = signals.to(dtype).clone().requires_grad_()
        result = model(x, padding_mask=padding, output_attentions=True, output_hidden_states=True)
        result.last_hidden_state.square().mean().backward()
        results.append((result.last_hidden_state, result.attentions, result.hidden_states, x.grad))
    tolerances = {"rtol": 1e-12, "atol": 1e-14} if dtype == torch.float64 else {}
    torch.testing.assert_close(results[0], results[1], **tolerances)


@pytest.mark.parametrize("padded", [False, True])
@torch.no_grad()
def test_omniasr_rejects_cross_prompt_audio(padded):
    model = omniasr.OmniASRForConditionalGeneration(omniasr.OmniASRConfig(**speech_spec())).eval()
    values, padding = waveforms()
    mask, first_len = (padding if padded else None), (3 if padded else 5)
    options, total = {"input_values": values, "padding_mask": mask, "use_cache": False}, first_len + 5
    gen = {"input_values": values, "padding_mask": mask, "num_beams": 2, "max_new_tokens": 1}
    ids, captured = torch.ones((2, total + 1), dtype=torch.long), []
    ids[0, :first_len], ids[1, :5] = 29, 29
    handle = model.model.language_model.register_forward_pre_hook(
        lambda _m, _a, kw: captured.append(kw["inputs_embeds"].detach().clone()), with_kwargs=True)
    try:
        assert model(ids, **options).logits.isfinite().all()
        separate_0 = model.get_audio_features(values[:1], padding_mask=None if mask is None else mask[:1]).pooler_output
        separate_1 = model.get_audio_features(values[1:], padding_mask=None if mask is None else mask[1:]).pooler_output
        torch.testing.assert_close(captured[-1][0, :first_len], separate_0)
        torch.testing.assert_close(captured[-1][1, :5], separate_1)
        grouped = torch.ones((2, total + 1), dtype=torch.long)
        grouped[1, :total] = 29
        assert model(grouped, **options).logits.isfinite().all()
        torch.testing.assert_close(captured[-1][1, :total], torch.cat((separate_0, separate_1), dim=0))
        for seq in (ids, grouped):
            assert model.generate(seq, **gen).shape[0] == 2
        expanded = model._expand_inputs_for_generation(
            2, input_ids=ids[:, :0], inputs_embeds=model.get_input_embeddings()(ids), **options)[1]
        assert expanded["input_values"].shape[0] == 4
        captured.clear()
        split = torch.ones((2, total + 1), dtype=torch.long)
        split[0, :first_len + 1], split[1, :4] = 29, 29
        for call in (lambda: model(split, **options), lambda: model.generate(split, **gen)):
            with pytest.raises((ValueError, RuntimeError), match="clip boundaries"):
                call()
        assert not captured
    finally:
        handle.remove()


def test_validate_media_groups_tensor_lengths_owners_and_compile():
    from gptqmodel_torch.ovis_legacy import StandaloneLegacyOvis
    from gptqmodel_torch.visual_tokens import partition_media_groups, validate_media_groups

    for device in ("cpu", *(("cuda",) if torch.cuda.is_available() else ())):
        compiled = torch.compile(validate_media_groups, fullgraph=True, dynamic=True)
        sizes = torch.tensor([3, 5], device=device)
        slots_3_5 = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.bool, device=device)
        slots_0_8 = torch.tensor([[0] * 8, [1] * 8], dtype=torch.bool, device=device)
        slots_4_4 = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 1, 0]], dtype=torch.bool, device=device)
        for valid in (slots_3_5, slots_0_8):
            compiled(valid, sizes, "split")
        assert partition_media_groups(slots_0_8, sizes, "split") == [0, 2]
        for bad, err in ((slots_4_4, "split"), (slots_4_4[:, :3], "count")):
            with pytest.raises(ValueError, match=err):
                validate_media_groups(bad, sizes, "split", total_message="count")
        equal_sizes, owners = torch.tensor([4, 4], device=device), torch.tensor([0, 1], device=device)
        compiled(slots_4_4, equal_sizes, "owner", owners=owners)
        assert partition_media_groups(slots_4_4, equal_sizes, "owner", owners=owners) == [1, 1]
        for bad_slots, bad_owners in ((slots_0_8, owners), (slots_4_4, torch.tensor([1, 0], device=device))):
            with pytest.raises(ValueError, match="owner"):
                validate_media_groups(bad_slots, equal_sizes, "owner", owners=bad_owners)
        cases = ((slots_0_8[:, :4], [4], [1], [0, 1]), (slots_0_8[:, :2] & False, [], None, [0, 0]))
        for slot, size, owner, part in cases:
            sz = torch.tensor(size, dtype=torch.long, device=device)
            ow = None if owner is None else torch.tensor(owner, dtype=torch.long, device=device)
            compiled(slot, sz, "edge", owners=ow)
            assert partition_media_groups(slot, sz, "edge", owners=ow) == part
    llm = {"model_type": "qwen2", "hidden_size": 16, "intermediate_size": 32, "vocab_size": 32,
           "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 2}
    aim = {"model_type": "aimv2", "image_size": 4, "patch_size": 2, "hidden_size": 8, "intermediate_size": 16,
           "num_hidden_layers": 1, "num_attention_heads": 2}
    vis = {"model_type": "aimv2_visual_tokenizer", "hidden_stride": 1, "vocab_size": 16, "backbone_config": aim}
    ovis = StandaloneLegacyOvis({"model_type": "ovis", "llm_config": llm, "visual_tokenizer_config": vis,
                                 "quantization_config": {"bits": 4, "group_size": 8, "sym": True, "desc_act": False,
                                                         "quant_method": "gptq"}}).eval()
    crops, n = [torch.randn(1, 3, 4, 4), torch.randn(1, 3, 4, 4)], ovis.visual_tokenizer.patches_per_crop
    valid_ids, stolen_ids = torch.full((2, 2 * n), 3, dtype=torch.long), torch.full((2, 2 * n), 3, dtype=torch.long)
    valid_ids[:, :n], stolen_ids[0, :] = ovis.atom, ovis.atom
    assert ovis.embed_media(valid_ids, crops).shape[:2] == valid_ids.shape
    with pytest.raises(ValueError, match="prompt row"):
        ovis.embed_media(stolen_ids, crops)
