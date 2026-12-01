# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

# -- do not touch
import os


os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

# -- end do not touch
import json  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402
from models.model_test import ModelTest  # noqa: E402
from parameterized import parameterized  # noqa: E402
from safetensors import safe_open  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402

from gptqmodel import BACKEND, GPTQModel  # noqa: E402
from gptqmodel.looper.gptq_processor import GPTQProcessor  # noqa: E402
from gptqmodel.looper.loop_processor import LoopProcessor  # noqa: E402
from gptqmodel.looper.named_module import NamedModule  # noqa: E402
from gptqmodel.looper.native_processor import NATIVE_INPUTS_STATE_KEY  # noqa: E402
from gptqmodel.nn_modules.qlinear import BaseQuantLinear  # noqa: E402
from gptqmodel.nn_modules.qlinear.marlin import MarlinLinear  # noqa: E402
from gptqmodel.nn_modules.qlinear.torch import TorchLinear  # noqa: E402
from gptqmodel.nn_modules.qlinear.tritonv2 import TritonV2Linear  # noqa: E402
from gptqmodel.quantization import Fallback, QuantizeConfig  # noqa: E402
from gptqmodel.quantization.config import CalibrationConfig  # noqa: E402
from gptqmodel.utils import safetensor  # noqa: E402
from tests.accelerator_gates import requires_nvidia_cuda  # noqa: E402


class TestDynamic(ModelTest):
    NATIVE_MODEL_ID = "/monster/data/model/Qwen2.5-0.5B-Instruct/"  # "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    tmp_quant_path = None

    def _generate(self, model, tokenizer, prompt: str = "The sky is blue today"):
        inputs = tokenizer(prompt, return_tensors="pt")
        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=8,
                num_beams=1,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        return outputs

    def _capture_reload_reference(self, model, tokenizer, prompt: str = None):
        """Capture fixed-input logits and greedy ids from a model."""

        if prompt is None:
            prompt = self.INFERENCE_PROMPT
        device = model.model.get_input_embeddings().weight.device
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.inference_mode():
            logits = model(**inputs).logits.detach().clone()
            generated = model.generate(
                **inputs,
                num_beams=1,
                do_sample=False,
                min_new_tokens=self.GENERATE_EVAL_SIZE_MIN,
                max_new_tokens=self.GENERATE_EVAL_SIZE_MIN,
                pad_token_id=tokenizer.pad_token_id,
            ).detach().clone()
        return prompt, inputs["input_ids"].shape[1], logits, generated

    def _assert_reload_matches_in_session(self, model, tokenizer, reference):
        """A reload must reproduce the in-session model exactly.

        An absolute repetition threshold is not a valid reload check: greedy
        output of a 0.5B 4-bit model can loop on a factual prompt, and the
        in-session model loops identically. What must hold is that save ->
        reload preserves the computation, so compare logits and greedy ids
        bit-for-bit against the model that produced the checkpoint.
        """

        prompt, prompt_tokens, ref_logits, ref_generated = reference
        _, _, logits, generated = self._capture_reload_reference(
            model, tokenizer, prompt
        )

        if not torch.equal(ref_logits, logits):
            max_abs = (ref_logits.float() - logits.float()).abs().max().item()
            self.fail(
                "reloaded logits differ from the in-session model: "
                f"max abs diff={max_abs:.6g}"
            )
        if not torch.equal(ref_generated, generated):
            if ref_generated.shape != generated.shape:
                self.fail(
                    "reloaded greedy token count differs from the in-session model: "
                    f"{tuple(ref_generated.shape)} vs {tuple(generated.shape)}"
                )
            mismatch = (ref_generated != generated).nonzero()
            self.fail(
                "reloaded greedy tokens differ from the in-session model: "
                f"first mismatch at {mismatch[0].tolist()}"
            )

        continuation = tokenizer.decode(
            generated[0, prompt_tokens:], skip_special_tokens=True
        ).lower()
        words = continuation.split()
        # Coherence floor only. Looping is allowed because the in-session
        # model is the reference; empty or token-soup output is not.
        self.assertGreaterEqual(len(words), 8, f"empty continuation: {continuation!r}")
        self.assertGreaterEqual(
            len(set(words)), 8, f"degenerate continuation: {continuation!r}"
        )

    def _assert_corrupted_checkpoint_is_detected(self, checkpoint_dir, reference):
        """Prove the reload comparison has teeth on a damaged skipped layer."""

        prompt, _, ref_logits, _ = reference
        key = "model.layers.0.self_attn.q_proj.weight"  # dense, dynamically skipped
        shard_paths = sorted(Path(checkpoint_dir).glob("*.safetensors"))
        self.assertTrue(shard_paths, f"no safetensors shards under {checkpoint_dir!r}")
        shard = None
        for path in shard_paths:
            with safe_open(str(path), framework="pt") as handle:
                if key in handle.keys():
                    shard = path
                    break
        self.assertIsNotNone(shard, f"{key!r} not found in the checkpoint shards")

        with tempfile.TemporaryDirectory() as corrupt_dir:
            shutil.copytree(checkpoint_dir, corrupt_dir, dirs_exist_ok=True)
            with safe_open(str(shard), framework="pt") as handle:
                metadata = handle.metadata()
            tensors = load_file(str(shard))
            corrupted = tensors[key].clone()
            flat = corrupted.reshape(-1)
            flat[0] = flat[0] + 1.0
            tensors[key] = corrupted
            save_file(tensors, os.path.join(corrupt_dir, shard.name), metadata=metadata)
            del tensors

            corrupted_model = GPTQModel.load(
                corrupt_dir, backend=BACKEND.TORCH, device=ref_logits.device
            )
            try:
                _, _, corrupted_logits, _ = self._capture_reload_reference(
                    corrupted_model, self.tokenizer, prompt
                )
            finally:
                del corrupted_model

        self.assertFalse(
            torch.equal(ref_logits, corrupted_logits),
            "the reload comparison did not detect a corrupted excluded-layer weight",
        )

    @classmethod
    def setUpClass(cls):
        cls.tmp_quant_path = tempfile.TemporaryDirectory()

        # support dynamic override of bits, group_size, desc_act, sym for each layer/module match
        dynamic = {
            # `.*\.` matches the layers_node prefix
            # layer index start at 0
            r".*\.up_proj.*": {"bits": 8, "group_size": 128},  # match layer 1 gate module
            r".*\.gate_proj.*": {"bits": 8, "group_size": 128},  # match layer 2 gate module
            r".*\.down_proj.*": {"bits": 4, "group_size": 32},

            # r".*\.0\..*gate.*": {"bits": 8, "group_size": 128},  # match layer 1 gate module
            # r".*\.1\..*gate.*": {"bits": 8, "group_size": 128},  # match layer 2 gate module
            # r".*\.2\..*gate.*": {"bits": 8, "group_size": 128},  # match layer 20 gate module
            # r".*\.3\..*gate.*": {"bits": 8, "group_size": 128},  # match layer 21 gate module
        }
        quantize_config = QuantizeConfig(
            bits=4,
            dynamic=dynamic,
            group_size=128,
        )
        model = GPTQModel.load(
            cls.NATIVE_MODEL_ID,
            quantize_config=quantize_config,
        )

        cls.tokenizer = model.tokenizer
        cls.calibration = cls.load_dataset(cls.tokenizer, rows=128)

        model.quantize(CalibrationConfig(dataset=cls.calibration, batch_size=2))

        print(f"Model: {model.model}")

        model.save(cls.tmp_quant_path.name)

        # print quant config
        with open(cls.tmp_quant_path.name + "/quantize_config.json", 'r') as file:
            config_data = json.load(file)
            print(f"quantize_config.json: {config_data}")

        safetensor.inspect_safetensors(cls.tmp_quant_path.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp_quant_path.cleanup()
        assert not os.path.exists(cls.tmp_quant_path.name)

    @parameterized.expand(
        [
            # exllama v1/v2 only supports 4bit so does not support dynamic bits control
            (BACKEND.TORCH, TorchLinear),
            (BACKEND.TRITON, TritonV2Linear),
            (BACKEND.MARLIN, MarlinLinear),
        ]
    )
    def test_dynamic_bits(self, backend, backendQLinear):
        if backend in (BACKEND.TRITON, BACKEND.MARLIN) and not requires_nvidia_cuda():
            self.skipTest(f"{backend.name} is CUDA-only")
        model = GPTQModel.load(
            self.tmp_quant_path.name,
            backend=backend,
        )

        for _, submodule in model.named_modules():
            if isinstance(submodule, backendQLinear):
                break
        else:
            raise ValueError(f"Did not find a `{backendQLinear}` linear layer for backend: `{backend}`")

        outputs = self._generate(model, self.tokenizer)
        self.assertGreater(outputs.shape[1], 0)

        del model


    def test_skip_module(self):
        dynamic = {
            r"-:model\.layers\.0\..*": {},  # skip 0 layers
        }
        # Pin the portable CPU kernel on both sides. AUTO packs a freshly
        # quantized GPTQ model with TorchLinear but reloads this checkpoint
        # with TorchCpuAvx512Linear when AVX512 is available; the two kernels
        # differ at bf16 rounding level, which is enough to move greedy tokens
        # after a few steps. That is kernel numerics, not a checkpoint
        # round-trip defect, so the comparison must hold the kernel fixed.
        model = GPTQModel.load(
            self.NATIVE_MODEL_ID,
            quantize_config=QuantizeConfig(dynamic=dynamic),
            backend=BACKEND.TORCH,
        )
        model.quantize(CalibrationConfig(dataset=self.calibration, batch_size=2))

        for name, submodule in model.named_modules():
            if name == 'model.model.layers.0.self_attn.q_proj' and isinstance(submodule, BaseQuantLinear):  # module 0 was skipped
                raise ValueError("first layer should be native module")

        with tempfile.TemporaryDirectory() as tmp_dir:
            reference = self._capture_reload_reference(model, self.tokenizer)
            model.save(tmp_dir)
            del model

            # Reload on the in-session model's device: a bitwise comparison
            # across devices measures kernel numerics, not the round trip.
            # Quantization leaves the model on CPU, while a plain reload
            # targets the default accelerator on a CUDA host.
            q_model = GPTQModel.load(
                tmp_dir, backend=BACKEND.TORCH, device=reference[2].device
            )
            self._assert_reload_matches_in_session(q_model, self.tokenizer, reference)
            self._assert_corrupted_checkpoint_is_detected(tmp_dir, reference)


######## test_dynamic_overrides.py #######


def _make_processor(qcfg: QuantizeConfig) -> GPTQProcessor:
    return GPTQProcessor(
        tokenizer=None,
        qcfg=qcfg,
        calibration=CalibrationConfig(dataset=[{"input_ids": [0], "attention_mask": [1]}]).bind(lambda calibration_dataset, **_kwargs: calibration_dataset),
    )


def test_dynamic_overrides_apply_per_module(monkeypatch):
    monkeypatch.setattr(LoopProcessor, "_init_device_smi_handles", lambda _self: {})

    qcfg = QuantizeConfig(
        dynamic={
            "model.linear": {
                "gptaq": {"alpha": 0.5, "device": "cpu"},
                "fallback": {"strategy": "median", "threshold": "2%"},
                "hessian": {"chunk_size": 32, "chunk_bytes": 1024, "staging_dtype": "bfloat16"},
            },
        }
    )

    processor = _make_processor(qcfg)

    module = NamedModule(
        torch.nn.Linear(4, 4, bias=False),
        name="linear",
        full_name="model.linear",
        layer_index=0,
    )
    module.state[NATIVE_INPUTS_STATE_KEY] = []
    # The real looper always passes a processor-level fallback
    # (`stage_subset` -> `preprocess(..., fallback=...)`). Calling
    # `preprocess(module)` without it is how the override was silently
    # overwritten in every real run (issue #4121 item 4).
    processor_fallback = Fallback(strategy="rtn", threshold="5%")
    processor.preprocess(module, fallback=processor_fallback)

    dynamic_cfg = processor.qcfg_dynamic
    assert dynamic_cfg is not None
    assert dynamic_cfg.gptaq is not None
    assert dynamic_cfg.gptaq.alpha == 0.5
    assert dynamic_cfg.gptaq.device == "cpu"
    assert dynamic_cfg.fallback is not None
    assert dynamic_cfg.fallback.strategy == "median"
    assert dynamic_cfg.fallback.threshold == "2%"
    assert dynamic_cfg.hessian.chunk_size == 32
    assert dynamic_cfg.hessian.chunk_bytes == 1024
    assert dynamic_cfg.hessian.staging_dtype == torch.bfloat16

    module_other = NamedModule(
        torch.nn.Linear(4, 4, bias=False),
        name="other",
        full_name="model.other",
        layer_index=0,
    )
    processor.preprocess(module_other, fallback=processor_fallback)

    other_cfg = processor.qcfg_dynamic
    assert other_cfg is not None
    assert other_cfg.gptaq is None
    # No per-module override: the processor-level fallback applies.
    assert other_cfg.fallback.strategy == "rtn"
    assert other_cfg.fallback.threshold == "5%"
    assert other_cfg.hessian.chunk_size == qcfg.hessian.chunk_size
    assert other_cfg.hessian.chunk_bytes == qcfg.hessian.chunk_bytes
    assert other_cfg.hessian.staging_dtype == qcfg.hessian.staging_dtype
