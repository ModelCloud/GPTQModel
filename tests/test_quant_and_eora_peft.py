# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

# -- do not touch
import os


os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
# -- end do not touch

import tempfile  # noqa: E402
from typing import Optional  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402


pytest.importorskip("peft")

from logbar import LogBar  # noqa: E402
from models.model_test import ModelTest  # noqa: E402
from peft import PeftModel  # noqa: E402
from peft.tuners.lora.gptq import GPTQLoraLinear  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

from gptqmodel import BACKEND, CalibrationConfig, GPTQModel, QuantizeConfig  # noqa: E402
from gptqmodel.adapter.adapter import HF_ADAPTER_FILE_NAME, HF_ADAPTER_WEIGHT_KEY_PREFIX, Lora  # noqa: E402
from gptqmodel.utils.dataset_loader import load_dataset  # noqa: E402
from gptqmodel.utils.logger import render_table  # noqa: E402
from gptqmodel.utils.torch import torch_empty_cache  # noqa: E402
from tests.eval import evaluate, format_eval_result_table  # noqa: E402


log = LogBar.shared()

BASE_RANK = 128
GATE_RANK = 256


class TestQuantAndEoraPeft(ModelTest):
    """Quantize with EoRA, then attach the exported adapter with PEFT.

    GPT-QModel checkpoints and their EoRA adapters use canonical run-time module
    names (``self_attn.v``, ``mlp.gate``), so ``dynamic`` rules name run-time
    modules and the adapter attaches to the model ``GPTQModel.load`` returns.
    """

    # NATIVE_MODEL_ID = "/monster/data/model/Qwen2.5-0.5B-Instruct/"
    # NATIVE_MODEL_ID = "/monster/data/model/tinyllama-15M-stories"
    NATIVE_MODEL_ID = "/monster/data/model/Llama-3.2-1B"
    DATASET_SIZE = 512
    DATASET_SIZE_FAST = 32

    EVAL_TASKS = {
        "arc_challenge": {
            "acc": {"value": 0.3567, "floor_pct": 0.36},
            "acc_norm": {"value": 0.3805, "floor_pct": 0.36},
        },
    }

    @classmethod
    def setUpClass(cls):
        pass

    def test_quant_and_eora(self):
        bits = 4
        group_size = 128
        desc_act = True
        rank = BASE_RANK
        batch_size = 1
        calibration_dataset_rows = self._mode_specific_test_setting("DATASET_SIZE")
        calibration_dataset_concat_size = None  # disable
        adapter_path = "eora"
        dataset_id = "allenai/c4"
        dataset_files = "en/c4-train.00001-of-01024.json.gz"

        config_dict = {
            "model_id": self.NATIVE_MODEL_ID,
            "dataset_id": dataset_id,
            "dataset_files": dataset_files,
            "bits": bits,
            "group_size": group_size,
            "desc_act": desc_act,
            "rank": rank,
            "batch_size": batch_size,
            "calibration_dataset_rows": calibration_dataset_rows,
            "calibration_dataset_concat_size": calibration_dataset_concat_size,
            "adapter_path": adapter_path,
        }

        calibration_dataset = load_dataset(
            dataset_id,
            local_only=False, data_files=dataset_files,
            split="train",
        ).select(range(calibration_dataset_rows))["text"]

        with tempfile.TemporaryDirectory() as tmpdir:
            eora = Lora(
                # for quant, path is save path. for load, it is loading path
                path=os.path.join(tmpdir, adapter_path),
                rank=rank,
            )

            quant_config = QuantizeConfig(
                bits=bits,
                group_size=group_size,
                desc_act=desc_act,  # bitblas only supports DESC_ACT=False
                adapter=eora,
                # Rules match run-time module names; `.*\.gate_proj.*` would match nothing.
                dynamic={
                    r".*\.mlp\.gate$": {
                        "adapter": {
                            "rank": GATE_RANK,
                        }
                    }
                },
            )

            model = GPTQModel.load(
                src=self.NATIVE_MODEL_ID,
                quantization=quant_config,
            )

            model.quantize(
                CalibrationConfig(
                    dataset=calibration_dataset,
                    batch_size=batch_size,
                    concat_size=calibration_dataset_concat_size,
                ),
            )

            # EoRA adapter is saved according to Lora.path property
            # if Lora.path is not set, we will save the lora as "lora.safetensors" in the same path as quant model
            # You can also pass `eora_path` to `model.save()` to override this save path
            model.save(tmpdir)

            del model
            torch_empty_cache()

            for backend in [BACKEND.MARLIN]:  # BACKEND.TORCH_FUSED, BACKEND.BITBLAS, BACKEND.EXLLAMA_V2V BACKEND.MARLIN
                eora_bench = self.bench(path=tmpdir, backend=backend, adapter=eora)  # inference using eora (lora)
                base_bench = self.bench(path=tmpdir, backend=backend, adapter=None)  # inference using qweights only

                print("--------GPT-QModel + EoRA Config ---------")

                table_data = [[key, value] for key, value in config_dict.items()]
                print(render_table(table_data, headers=["Key", "Value"], tablefmt="grid"))

                print("--------Eval GPTQ Result---------")
                print(format_eval_result_table(base_bench))

                print("--------Eval GPTQ + EoRA Result---------")
                print(format_eval_result_table(eora_bench))

    def bench(self, path: str, backend: BACKEND, adapter: Optional[Lora]):
        # test post-quant inference
        model = GPTQModel.load(src=path, backend=backend)

        if adapter:
            adapter_weights = load_file(os.path.join(adapter.path, HF_ADAPTER_FILE_NAME))

            log.info("PEFT: attaching the EoRA adapter to the GPTQModel.load model")
            peft_model = PeftModel.from_pretrained(model.model, adapter.path)
            # PEFT injects in place, so generation and eval below run the adapter.
            assert peft_model.base_model.model is model.model

            layer = model.model.model.layers[5]
            self.assert_adapter_load(layer, "self_attn.v", BASE_RANK, adapter_weights)
            self.assert_adapter_load(layer, "mlp.gate", GATE_RANK, adapter_weights)
            del adapter_weights

        print("model", model.model)

        tokens = model.generate("Capital of France is")[0]
        result = model.tokenizer.decode(tokens)
        print(f"BACKEND: {backend}, Result: {result}")
        # assert "paris" in result.lower(), f"`paris` not found in `{result}`"

        eval_tasks = ["arc_challenge"] if self._is_fast_model_test_mode() else ["arc_challenge", "mmlu_stem"]
        bench_result = evaluate(model_or_id_or_path=model, tasks=eval_tasks)

        del model
        torch_empty_cache()

        return bench_result

    def assert_adapter_load(self, layer, module_name: str, rank: int, adapter_weights):
        module = layer.get_submodule(module_name)
        assert isinstance(module, GPTQLoraLinear), f"{module_name} was not wrapped by PEFT"
        lora_a = module.lora_A["default"].weight.data
        lora_b = module.lora_B["default"].weight.data
        assert lora_a.shape[0] == rank
        assert lora_b.shape[1] == rank

        key = f"{HF_ADAPTER_WEIGHT_KEY_PREFIX}model.layers.5.{module_name}"
        assert torch.equal(adapter_weights[f"{key}.lora_A.weight"].to(lora_a), lora_a)
        assert torch.equal(adapter_weights[f"{key}.lora_B.weight"].to(lora_b), lora_b)
