# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""A layer-wide CPTC pack batch must publish the same checkpoint as the serial path."""

import torch
from tokenizers import Tokenizer, models
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import WordLevelTrainer

from gptqmodel import BACKEND, CPTCConfig, GPTQModel, OffloadConfig
from gptqmodel.looper import weight_only_looper
from gptqmodel.models.ports.native.qwen3_moe.configuration_qwen3_moe import Qwen3MoeConfig
from gptqmodel.models.ports.native.qwen3_moe.modeling_qwen3_moe import Qwen3MoeForCausalLM
from gptqmodel.models.ports.runtime import TokenizersBackend
from gptqmodel.quantization.config import CalibrationConfig
from gptqmodel.utils.load_policy import PlacementConfig
from gptqmodel.weight_loader import load_state_dict


TEXTS = [
    "layer prepack regression sample one with enough tokens to survive minimum length filtering",
    "layer prepack regression sample two with repeated words so expert routing stays exercised",
    "layer prepack regression sample three, deliberately verbose so trimming keeps every row",
]


def _fixture(tmp_path):
    torch.manual_seed(1234)
    config = Qwen3MoeConfig(
        num_hidden_layers=2,
        hidden_size=256,
        intermediate_size=512,
        moe_intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        vocab_size=64,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    Qwen3MoeForCausalLM(config).save(tmp_path)
    tokenizer = Tokenizer(models.WordLevel(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.train_from_iterator(
        TEXTS, trainer=WordLevelTrainer(special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]"])
    )
    fast = TokenizersBackend(
        tokenizer_object=tokenizer, bos_token="[BOS]", eos_token="[EOS]", unk_token="[UNK]", pad_token="[PAD]"
    )
    fast.save(tmp_path)
    return fast


def _quantize_and_save(path, output, tokenizer, workers, monkeypatch):
    pool_workers = workers
    monkeypatch.setattr(
        "gptqmodel.utils.threadx.cpu_pack_workers",
        lambda total=None, *, workers=None: pool_workers,
    )
    calibration = [
        {
            "input_ids": tokenizer(text, return_tensors="pt")["input_ids"],
            "attention_mask": tokenizer(text, return_tensors="pt")["attention_mask"],
        }
        for text in TEXTS
    ]
    qcfg = CPTCConfig(bits=4, trellis_depth=8, yaqa=True, offload=OffloadConfig(enabled=False), placement=PlacementConfig(device="cpu"))
    model = GPTQModel.load(str(path), quantization=qcfg, backend=BACKEND.TORCH)
    model.quantize(CalibrationConfig(dataset=calibration, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    in_session = {name: tensor.detach().cpu().clone() for name, tensor in model.model.state_dict().items()}
    model.save(str(output))
    return in_session, load_state_dict(output / "model.safetensors")


def _assert_same_payload(serial, worker):
    assert set(serial) == set(worker)
    assert any("cptc_" in name for name in serial), "fixture must produce CPTC buffers"
    for name, expected in serial.items():
        actual = worker[name]
        assert actual.dtype == expected.dtype, name
        assert actual.shape == expected.shape, name
        assert torch.equal(actual, expected), name


def test_layer_wide_pack_matches_serial_checkpoint(tmp_path, monkeypatch):
    source = tmp_path / "source"
    tokenizer = _fixture(source)
    prepared_by_layer = []
    emit = weight_only_looper.emit_device_telemetry

    def record_prepack(event, **fields):
        if event == "weight_only_layer_prepack":
            prepared_by_layer.append(fields["module_count"])
        return emit(event, **fields)

    monkeypatch.setattr(weight_only_looper, "emit_device_telemetry", record_prepack)
    serial_state, serial_file = _quantize_and_save(source, tmp_path / "serial", tokenizer, 0, monkeypatch)
    assert prepared_by_layer == []
    worker_state, worker_file = _quantize_and_save(source, tmp_path / "worker", tokenizer, 4, monkeypatch)
    # Each layer has four attention projections and three projections per expert.
    assert prepared_by_layer == [16, 16]

    _assert_same_payload(serial_state, worker_state)
    _assert_same_payload(serial_file, worker_file)
