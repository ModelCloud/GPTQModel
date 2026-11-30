# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Shared looper stages read processor capabilities instead of isinstance checks.

Each expected value below is the ``isinstance`` predicate the stages used
before the capabilities were declared, evaluated against the real class
hierarchy, so a subclass (G2PTQ, test doubles) keeps inheriting its parent's
behaviour.
"""

from types import SimpleNamespace

import pytest

from gptqmodel.looper.awq_processor import AWQProcessor
from gptqmodel.looper.dequantize_processor import DequantizeProcessor
from gptqmodel.looper.eora_processor import EoraProcessor
from gptqmodel.looper.exllamav3_processor import EXL3Processor
from gptqmodel.looper.g2ptq_processor import G2PTQProcessor
from gptqmodel.looper.gptq_processor import GPTQProcessor
from gptqmodel.looper.input_cache import InputCache
from gptqmodel.looper.loop_processor import LoopProcessor
from gptqmodel.looper.macaq_processor import MacaqProcessor
from gptqmodel.looper.module_preprocessor import ModulePreProcessor
from gptqmodel.looper.native_processor import NativeProcessor
from gptqmodel.looper.paro_processor import ParoProcessor
from gptqmodel.looper.qqq_processor import QQQProcessor
from gptqmodel.looper.vptq_processor import VPTQProcessor
from gptqmodel.looper.weight_only_processor import WeightOnlyProcessor
from gptqmodel.quantization.config import CalibrationConfig, QuantizeConfig


PROCESSOR_CLASSES = (
    GPTQProcessor,
    G2PTQProcessor,
    QQQProcessor,
    VPTQProcessor,
    MacaqProcessor,
    EXL3Processor,
    AWQProcessor,
    ParoProcessor,
    NativeProcessor,
    EoraProcessor,
    DequantizeProcessor,
    ModulePreProcessor,
    WeightOnlyProcessor,
)

# capability -> the isinstance tuple the shared stages used to test.
OLD_ISINSTANCE_PREDICATES = {
    # stage_layer._should_drain_finalize_futures_synchronously / _should_empty_cache_after_sync_finalize
    "heavy_finalize": (ParoProcessor,),
    # stage_layer finalize worker: disk offload after submodule_finalize
    "offloads_finalized_modules": (GPTQProcessor, QQQProcessor, AWQProcessor, ParoProcessor),
    # stage_layer W4A replay toggle; module_looper._reusable_initial_capture (previous)
    "native_capture": (NativeProcessor,),
    # module_looper._reusable_initial_capture (current)
    "reuses_native_capture": (GPTQProcessor,),
    # module_looper is_awq_quantize (simple/full_layer_modules) and the DEBUG subset log
    "uses_awq_layer_modules": (AWQProcessor, ParoProcessor),
    # module_looper.create_named_modules preprocess(fallback=, region_timer=)
    "preprocess_receives_loop_fallback": (GPTQProcessor,),
}

# method -> classes whose isinstance branch the override replaces.
OLD_METHOD_BRANCHES = {
    "adopt_previous_calibration": (EoraProcessor, DequantizeProcessor),
    "on_named_module_created": (EoraProcessor,),
    "prewarm_runtime": (ParoProcessor,),
}


@pytest.mark.parametrize("cls", PROCESSOR_CLASSES, ids=lambda cls: cls.__name__)
@pytest.mark.parametrize("capability", sorted(OLD_ISINSTANCE_PREDICATES))
def test_capability_matches_old_isinstance_predicate(cls, capability):
    expected = issubclass(cls, OLD_ISINSTANCE_PREDICATES[capability])
    assert getattr(cls, capability) is expected


@pytest.mark.parametrize("cls", PROCESSOR_CLASSES, ids=lambda cls: cls.__name__)
@pytest.mark.parametrize("method", sorted(OLD_METHOD_BRANCHES))
def test_hook_overridden_exactly_where_old_branch_fired(cls, method):
    overridden = getattr(cls, method) is not getattr(LoopProcessor, method)
    assert overridden is issubclass(cls, OLD_METHOD_BRANCHES[method])


@pytest.mark.parametrize("cls", PROCESSOR_CLASSES, ids=lambda cls: cls.__name__)
def test_auto_dtype_cast_disabled_only_for_native_and_eora(cls):
    # The removed EoRA branch set ``auto_dtype_cast_forward_disabled`` and kept
    # the tree module; the generic ``allow_auto_dtype_cast`` branch does both.
    expected = issubclass(cls, (NativeProcessor, EoraProcessor))
    assert cls.lifecycle.forward.allow_auto_dtype_cast is (not expected)


def test_eora_adopts_previous_dataset_and_cache():
    processor = EoraProcessor(tokenizer=None, qcfg=QuantizeConfig(), calibration=CalibrationConfig())
    # LoopProcessor.__init__ stores [] for a missing dataset; EoRA only defers
    # to the previous processor when its dataset is None.
    processor.calibration_dataset = None
    assert processor.verify_calibration_dataset(1) is False
    assert processor.forward.allow_auto_dtype_cast is False

    dataset = [{"input_ids": [1, 2]}, {"input_ids": [3]}]
    cache = InputCache([["x"]], [[0]], [[1]], [{}])
    processor.adopt_previous_calibration(SimpleNamespace(calibration_dataset=dataset, inputs_cache=cache))

    assert processor.calibration_dataset is dataset
    assert processor.num_batches == 2
    assert processor.inputs_cache.unwrap() is cache


def test_dequantize_adopts_an_empty_dataset_and_cache():
    processor = DequantizeProcessor(quantized_modules={})
    assert processor.verify_calibration_dataset(0) is False

    previous = SimpleNamespace(calibration_dataset=[1], inputs_cache=InputCache([["x"]], [[0]], [[1]], [{}]))
    processor.adopt_previous_calibration(previous)

    assert processor.calibration_dataset is None
    assert processor.num_batches == 0
    cache = processor.inputs_cache.unwrap()
    assert type(cache) is InputCache
    assert cache.layer_inputs == [] and cache.layer_input_kwargs == []


def test_gptq_never_inherits_previous_calibration():
    """The removed GPTQ+GPTAQ/FOEM inheritance arm was unreachable.

    ``_loop_impl`` only adopts a previous calibration when
    ``verify_calibration_dataset`` is falsy. GPTQ (and G2PTQ, which inherits
    it) raises without a dataset and returns True with one, and it rejects
    ``set_calibration_dataset`` outright.
    """

    assert G2PTQProcessor.verify_calibration_dataset is GPTQProcessor.verify_calibration_dataset
    owner = GPTQProcessor.calibration_dataset_owner
    with pytest.raises(ValueError, match="GPTQProcessor's calibration_dataset must be provided"):
        GPTQProcessor.verify_calibration_dataset(
            SimpleNamespace(calibration_dataset=None, calibration_dataset_owner=owner), 1
        )
    assert GPTQProcessor.verify_calibration_dataset(
        SimpleNamespace(calibration_dataset=[], calibration_dataset_owner=owner), 1
    ) is True
    with pytest.raises(NotImplementedError):
        GPTQProcessor.set_calibration_dataset(None, [])
