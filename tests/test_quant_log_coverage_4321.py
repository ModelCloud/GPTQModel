# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Every quantizer must publish ``model.quant_log`` and write ``quant_log.csv``.

`ModuleLooper` used to copy a processor's log into `model.quant_log` only when
the processor name was one of `gptq/gptaq/awq/exl3/macaq`, so FOEM, QQQ, VPTQ,
Paro and FP8-GSQ runs ended with an empty log and the writer skipped
`quant_log.csv` (issue #4321). The model-level log is now assembled in one place
from the first log-owning processor, and both loopers use it.
"""

import csv
import os

import pytest
import torch

from gptqmodel import CalibrationConfig
from gptqmodel.looper.loop_processor import record_quant_log


# Processor labels that the old allow-list did not know about. The wiring test
# below must publish all of them without naming any of them in the looper.
_LOGGING_PROCESSORS = (
    "foem",
    "qqq",
    "vptq",
    "paro",
    "weight_only_rtn",
)


class _Model:
    quant_log = ["stale-entry"]


class _Processor:
    """Minimal processor exposing the attributes ``record_quant_log`` reads."""

    def __init__(self, name, log=None, *, owns_quant_log=True):
        self._name = name
        self.log = [] if log is None else log
        self.owns_quant_log = owns_quant_log

    def name(self):
        return self._name


@pytest.mark.parametrize("name", _LOGGING_PROCESSORS)
def test_record_quant_log_publishes_every_processor(name):
    model = _Model()
    processor_log = [{"module": f"{name}-0"}, {"module": f"{name}-1"}]

    entries = record_quant_log(model, [_Processor(name, processor_log)])

    assert model.quant_log == processor_log
    assert entries == processor_log


def test_record_quant_log_skips_processors_without_entries():
    model = _Model()
    record_quant_log(
        model,
        [
            _Processor("native"),
            _Processor("foem", [{"module": "a"}]),
            _Processor("eora", None, owns_quant_log=False),
        ],
    )
    assert model.quant_log == [{"module": "a"}]


def test_record_quant_log_does_not_alias_the_processor_log():
    model = _Model()
    processor_log = [{"module": "a"}]
    record_quant_log(model, [_Processor("qqq", processor_log)])
    model.quant_log.append({"module": "b"})
    assert processor_log == [{"module": "a"}]


def test_record_quant_log_does_not_concatenate_auxiliary_rows():
    """#4367: the EoRA pass must not append a second row per module."""

    model = _Model()
    primary = [{"module": "a", "loss": "1.0"}]
    adapter = [{"module": "a"}]

    record_quant_log(
        model,
        [
            _Processor("gptq", primary),
            _Processor("eora", adapter, owns_quant_log=False),
        ],
    )

    assert model.quant_log == primary


def test_record_quant_log_preserves_restored_log_for_auxiliary_only_pass():
    """#4367: the standalone EoRA-generate loop has no primary log to publish."""

    restored = [{"module": "a", "loss": "1.0"}]
    model = _Model()
    model.quant_log = list(restored)

    record_quant_log(
        model,
        [
            _Processor("dequantize"),
            _Processor("eora", [{"module": "a"}], owns_quant_log=False),
        ],
    )

    assert model.quant_log == restored


def _tiny_llama(path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    config = LlamaConfig(vocab_size=128, hidden_size=128, intermediate_size=256,
                         num_attention_heads=4, num_key_value_heads=4, num_hidden_layers=1)
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    model = LlamaForCausalLM(config).half().eval()
    os.makedirs(path, exist_ok=True)
    model.save_pretrained(path)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({str(i): i for i in range(128)}, unk_token="0")),
        unk_token="0", pad_token="0", eos_token="0",
    )
    tokenizer.save_pretrained(path)
    return str(path)


def _configs():
    from gptqmodel.quantization.config import (
        FOEMConfig,
        ParoConfig,
        QQQConfig,
        QuantizeConfig,
        RTNConfig,
        VPTQConfig,
    )

    return {
        "gptq": lambda: QuantizeConfig(bits=4, group_size=32),
        "rtn": lambda: RTNConfig(bits=4, group_size=32),
        "qqq": lambda: QQQConfig(bits=4, group_size=128),
        "vptq": lambda: VPTQConfig(vector_lens=[-1, 4], num_centroids=[-1, 4],
                                   num_res_centroids=[-1, 2], kmeans_iters=2,
                                   enable_norm=True, enable_perm=True, group_size=-1),
        "paro": lambda: ParoConfig(bits=4, group_size=32, opt_rotation_epochs=1,
                                        opt_finetune_epochs=0, opt_train_samples=4,
                                        opt_validation_samples=4, opt_batch_size=2),
        "foem": lambda: QuantizeConfig(bits=4, group_size=32,
                                       foem=FOEMConfig(alpha=0.25, beta=0.2)),
    }


@pytest.mark.parametrize("method", ["gptq", "rtn", "qqq", "vptq", "paro", "foem"])
def test_every_quantizer_writes_quant_log_csv(method, tmp_path):
    """Fail-before/pass-after coverage for #4321 (the log used to be empty)."""

    from gptqmodel import GPTQModel, PlacementConfig

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if method == "foem" and device == "cpu":
        pytest.skip("FOEM activation capture currently needs CUDA (unrelated CPU device bug)")

    source = _tiny_llama(tmp_path / "source")
    model = GPTQModel.load(source, quantization=_configs()[method](), placement=PlacementConfig(device=device))
    model.quantize(CalibrationConfig(dataset=[{"input_ids": list(range(1, 33))}], min_length=1))

    assert len(model.quant_log) > 0, f"{method}: quant_log is empty"
    for entry in model.quant_log:
        assert isinstance(entry, dict)
        assert entry.get("layer") is not None
        assert entry.get("module")

    out = tmp_path / "quantized"
    model.save(str(out))
    csv_path = out / "quant_log.csv"
    assert csv_path.is_file(), f"{method}: quant_log.csv was not written"
    with open(csv_path, newline="") as handle:
        rows = list(csv.reader(handle))
    assert rows[0] == ["layer", "module", "loss", "loss_kind", "samples", "damp", "time"]
    assert len(rows) == len(model.quant_log) + 1
    assert all(row[1] for row in rows[1:])


# Shared stat-row and quant-module helpers used by GPTQ/GPTAQ, QQQ, VPTQ,
# MACaQ, Paro and the weight-only processors. Key order is the console and
# ``quant_log`` column order, so rows are compared as ordered item lists.

def _stat_processor(dynamic=None):
    import threading
    from unittest.mock import Mock

    from gptqmodel.looper.qqq_processor import QQQProcessor
    from gptqmodel.quantization.config import QQQConfig

    processor = object.__new__(QQQProcessor)
    processor.qcfg = QQQConfig(bits=4, group_size=128, dynamic=dynamic)
    processor.lock = threading.Lock()
    processor._fwd_time_lock = threading.Lock()
    processor.fwd_time = 1.25
    processor.durations, processor.avg_losses, processor.module_names, processor.log = [], [], [], []
    processor.log_new_row = Mock()
    return processor


def _stat_module():
    from gptqmodel.looper.named_module import NamedModule

    module = NamedModule(torch.nn.Linear(8, 4, bias=False).half(), name="mlp.down_proj",
                         full_name="model.layers.3.mlp.down_proj", layer_index=3)
    module.state.update(in_features=8, out_features=4)
    return module


_IDENTITY = [("process", "qqq"), ("layer", 3), ("module", "mlp.down_proj"),
             ("feat: in, out", "8, 4"), ("dtype: size", "f16: 0.0MB")]


@pytest.mark.parametrize(
    ("loss", "shown", "tracked"),
    [(0.5, "0.5000000000", [0.5]), (2, "2.0000000000", [2]), ("rtn: 0.0123457", "rtn: 0.0123457", []),
     (None, "unknown", [])],
    ids=["float", "int", "string", "missing"],
)
def test_record_stat_row_columns_and_tracking(loss, shown, tracked):
    processor, module = _stat_processor(), _stat_module()

    processor.record_stat_row(module, loss=loss, nsamples=7, damp="0.01000", duration=0.12345,
                              extra={"(v)ram": "n/a", "workspace_cache_requests": "3"})

    (row,) = processor.log
    assert list(row.items()) == _IDENTITY + [
        ("loss", shown), ("samples", "7"), ("damp", "0.01000"), ("time", "0.123"), ("fwd_time", "1.250"),
        ("(v)ram", "n/a"), ("workspace_cache_requests", "3"),
    ]
    assert processor.durations == [0.12345]
    assert processor.avg_losses == tracked
    assert processor.module_names == ["layer-3-mlp.down_proj"]
    processor.log_new_row.assert_called_once_with(row)


@pytest.mark.parametrize("dynamic", [True, False])
def test_record_stat_row_dynamic_column_is_last_and_optional(dynamic):
    processor = _stat_processor(dynamic={r"+:.*down_proj.*": {"group_size": 32}})

    processor.record_stat_row(_stat_module(), loss=0.0, nsamples=1, damp="", duration=0.0,
                              extra={"(v)ram": "n/a"}, dynamic=dynamic)

    keys = list(processor.log[0])
    assert keys[-1] == ("dynamic" if dynamic else "(v)ram")
    if dynamic:
        assert processor.log[0]["dynamic"] == {"group_size": 32}


def test_record_stat_row_without_loss_columns_keeps_the_eora_row():
    processor = _stat_processor()

    returned = processor.record_stat_row(
        _stat_module(), duration=0.5, extra={"(v)ram": "0.00MB"}, include_loss=False,
    )

    (row,) = processor.log
    assert list(row.items()) == _IDENTITY + [
        ("time", "0.500"), ("fwd_time", "1.250"), ("(v)ram", "0.00MB"),
    ]
    assert returned is row
    assert processor.durations == [0.5]
    assert processor.avg_losses == []
    assert processor.module_names == ["layer-3-mlp.down_proj"]
    processor.log_new_row.assert_called_once_with(row)


def test_record_stat_row_untracked_keeps_the_weight_only_row():
    processor = _stat_processor()

    processor.record_stat_row(
        _stat_module(),
        loss="rtn: 0.0123457",
        nsamples=0,
        damp="0.00000",
        duration=0.0,
        extra={"(v)ram": "n/a", "lifecycle": "weight_only"},
        dynamic=False,
        track=False,
    )

    (row,) = processor.log
    assert list(row.items()) == _IDENTITY + [
        ("loss", "rtn: 0.0123457"), ("samples", "0"), ("damp", "0.00000"),
        ("time", "0.000"), ("fwd_time", "1.250"), ("(v)ram", "n/a"),
        ("lifecycle", "weight_only"),
    ]
    assert processor.durations == []
    assert processor.avg_losses == []
    assert processor.module_names == []
    processor.log_new_row.assert_called_once_with(row)


def test_build_quant_module_derives_kwargs_from_the_given_config(monkeypatch):
    from types import SimpleNamespace

    from gptqmodel.looper import loop_processor
    from gptqmodel.quantization.config import FORMAT, RTNConfig
    from gptqmodel.utils.backend import BACKEND

    calls = []
    monkeypatch.setattr(loop_processor, "create_quant_module", lambda **kwargs: calls.append(kwargs) or "kernel")
    processor = _stat_processor()
    module = _stat_module()
    module.state["resolved_module_config"] = resolved = object()
    model = SimpleNamespace(model=object(), lm_head="lm_head")
    rtn = RTNConfig(bits=3, group_size=32, sym=False)
    linear_cls = type("Kernel", (), {})

    assert processor.build_quant_module(module, model, linear_cls) == "kernel"
    assert processor.build_quant_module(module, model, linear_cls, qcfg=rtn, format="raw",
                                        backend=BACKEND.TORCH, dtype=torch.float16) == "kernel"

    common = {"name": "model.layers.3.mlp.down_proj", "linear_cls": linear_cls, "module": model.model,
              "submodule": module, "lm_head_name": "lm_head", "register_buffers": False, "install": False,
              "resolved_module_config": resolved, "dynamic": None}
    qqq = processor.qcfg
    assert calls[0] == {**common, "bits": 4, "desc_act": qqq.desc_act, "group_size": 128, "sym": qqq.sym,
                        "device": qqq.device, "pack_dtype": qqq.pack_dtype, "format": FORMAT.QQQ}
    assert calls[1] == {**common, "bits": 3, "desc_act": rtn.desc_act, "group_size": 32, "sym": False,
                        "device": rtn.device, "pack_dtype": rtn.pack_dtype, "format": "raw",
                        "backend": BACKEND.TORCH, "dtype": torch.float16}


def test_publish_quant_module_installs_then_drops_the_float_weight():
    from gptqmodel.looper.loop_processor import LoopProcessor
    from gptqmodel.looper.named_module import NamedModule

    root = torch.nn.Module()
    root.proj = torch.nn.Linear(4, 4, bias=False)
    module = NamedModule(root.proj, name="proj", full_name="proj", layer_index=0)
    kernel = torch.nn.Identity()

    LoopProcessor.publish_quant_module(module, type("M", (), {"model": root})(), kernel)

    assert root.proj is kernel
    assert "weight" not in module.module._parameters
