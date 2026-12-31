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
import tempfile  # noqa: E402
import unittest  # noqa: E402

import torch  # noqa: E402

from gptqmodel import BACKEND, GPTQModel, PlacementConfig  # noqa: E402
from gptqmodel.quantization import (  # noqa: E402
    FORMAT,
    FORMAT_FIELD_CHECKPOINT,
    FORMAT_FIELD_CODE,
    METHOD_FIELD_CODE,
    QuantizeConfig,
)
from gptqmodel.quantization.config import (  # noqa: E402  # noqa: E402
    METHOD,
    AWQConfig,
    GGUFConfig,
    GPTAQConfig,
    HessianConfig,
    VramStrategy,
)
from tests.accelerator_gates import requires_nvidia_cuda  # noqa: E402


class TestSerialization(unittest.TestCase):
    MODEL_ID = "/monster/data/model/TinyLlama-1.1B-Chat-v1.0-GPTQ-4bit"

    def test_marlin_local_serialization(self):
        if not requires_nvidia_cuda():
            self.skipTest("Marlin has no ROCm kernel")
        model = GPTQModel.load(self.MODEL_ID, placement=PlacementConfig(device="cuda:0"), backend=BACKEND.MARLIN)

        with tempfile.TemporaryDirectory() as tmpdir:
            model.save(tmpdir)

            self.assertTrue(os.path.isfile(os.path.join(tmpdir, "model.safetensors")))

            model = GPTQModel.load(tmpdir, placement=PlacementConfig(device="cuda:0"), backend=BACKEND.MARLIN)

    def test_save_keeps_live_model_inference(self):
        if not requires_nvidia_cuda():
            self.skipTest("Marlin has no ROCm kernel")
        model = GPTQModel.load(self.MODEL_ID, placement=PlacementConfig(device="cuda:0"), backend=BACKEND.MARLIN)
        input_ids = torch.tensor([[1, 2, 3, 4, 5]], device="cuda:0")

        with torch.no_grad():
            before = model.model(input_ids).logits.float()

        with tempfile.TemporaryDirectory() as tmpdir:
            model.save(tmpdir)

        # `save()` must not swap `model.model` for a CPU shell whose logits
        # differ from the live kernel.
        with torch.no_grad():
            after = model.model(input_ids).logits.float()

        relative_error = ((after - before).norm() / before.norm()).item()
        self.assertLess(relative_error, 1e-3)

    def test_gptq_v1_to_v2_runtime_convert(self):
        if not requires_nvidia_cuda():
            self.skipTest("ExLlamaV2 GPTQ is CUDA-only")
        model = GPTQModel.load(self.MODEL_ID, placement=PlacementConfig(device="cuda:0"), backend=BACKEND.EXLLAMA_V2)
        self.assertEqual(model.quantize_config.runtime_format, FORMAT.GPTQ_V2)

    def test_gptq_v1_serialization(self):
        model = GPTQModel.load(self.MODEL_ID, placement=PlacementConfig(device="cpu"))
        model.quantize_config.format = FORMAT.GPTQ

        with tempfile.TemporaryDirectory() as tmpdir:
            model.save(tmpdir)

            with open(os.path.join(tmpdir, "quantize_config.json"), "r") as f:
                quantize_config = json.load(f)

            self.assertEqual(quantize_config[METHOD_FIELD_CODE], "gptq")
            self.assertEqual(quantize_config["quant_method"], "gptq")
            self.assertEqual(quantize_config[FORMAT_FIELD_CODE], "gptq")
            self.assertEqual(quantize_config[FORMAT_FIELD_CHECKPOINT], "gptq")

    def test_legacy_checkpoint_format_load_normalizes_to_format(self):
        cfg = QuantizeConfig.from_quant_config(
            {
                "bits": 4,
                "checkpoint_format": "gguf",
            }
        )

        self.assertIsInstance(cfg, GGUFConfig)
        self.assertEqual(cfg.format, "q_0")
        self.assertEqual(cfg.method, METHOD.GGUF)
        self.assertEqual(cfg.quant_method, METHOD.GGUF)

    def test_quantize_config_meta_only_fields_serialization(self):
        cfg = QuantizeConfig(
            gptaq=GPTAQConfig(alpha=0.75, device="cpu"),
            offload_to_disk=True,
            offload_to_disk_path="./offload-test",
            pack_impl="gpu",
            mse=0.125,
            mock_quantization=True,
            hessian=HessianConfig(
                chunk_size=256,
                chunk_bytes=4096,
                staging_dtype=torch.bfloat16,
            ),
            dense_vram_strategy=VramStrategy.BALANCED,
            dense_vram_strategy_devices=["cuda:0", "cuda:1"],
            moe_vram_strategy=VramStrategy.BALANCED,
            moe_vram_strategy_devices=["cuda:2", "cuda:3"],
        )

        payload = cfg.to_dict()
        meta = payload.get("meta")
        self.assertIsInstance(meta, dict)

        meta_only_fields = [
            "fallback",
            "gptaq",
            "offload_to_disk",
            "pack_impl",
            "mse",
            "mock_quantization",
            "act_group_aware",
            "hessian",
            "dense_vram_strategy",
            "dense_vram_strategy_devices",
            "moe_vram_strategy",
            "moe_vram_strategy_devices",
        ]
        for field in meta_only_fields:
            self.assertNotIn(field, payload)
            self.assertIn(field, meta)

        self.assertEqual(meta["gptaq"]["alpha"], cfg.gptaq.alpha)
        self.assertEqual(meta["gptaq"]["device"], cfg.gptaq.device)
        self.assertEqual(meta["offload_to_disk"], cfg.offload_to_disk)
        # The scratch path is machine-local and deliberately not published
        # (#4327); a loader must choose its own directory.
        self.assertNotIn("offload_to_disk_path", meta)
        self.assertEqual(meta["pack_impl"], cfg.pack_impl)
        self.assertEqual(meta["mse"], cfg.mse.norm)
        self.assertEqual(meta["mock_quantization"], cfg.mock_quantization)
        self.assertEqual(meta["act_group_aware"], cfg.act_group_aware)
        self.assertEqual(meta["hessian"]["chunk_size"], cfg.hessian.chunk_size)
        self.assertEqual(meta["hessian"]["chunk_bytes"], cfg.hessian.chunk_bytes)
        self.assertEqual(meta["hessian"]["staging_dtype"], "bfloat16")
        self.assertEqual(meta["hessian"]["dedup_shared_inputs"], cfg.hessian.dedup_shared_inputs)
        self.assertEqual(meta["dense_vram_strategy"], cfg.dense_vram_strategy.value)
        self.assertEqual(meta["dense_vram_strategy_devices"], cfg.dense_vram_strategy_devices)
        self.assertEqual(meta["moe_vram_strategy"], cfg.moe_vram_strategy.value)
        self.assertEqual(meta["moe_vram_strategy_devices"], cfg.moe_vram_strategy_devices)

    def test_gptaq_config_none_serialization(self):
        cfg = QuantizeConfig()

        payload = cfg.to_dict()
        meta = payload.get("meta")
        self.assertIsInstance(meta, dict)
        self.assertIn("gptaq", meta)
        self.assertIsNone(meta["gptaq"])

    def test_awq_scale_search_chunked_activations_roundtrip(self):
        cfg = AWQConfig(scale_search_chunked_activations=False)

        payload = cfg.to_dict()
        meta = payload.get("meta")
        self.assertIsInstance(meta, dict)
        self.assertIn("scale_search_chunked_activations", meta)
        self.assertFalse(meta["scale_search_chunked_activations"])

        loaded = QuantizeConfig.from_quant_config(payload)
        self.assertIsInstance(loaded, AWQConfig)
        self.assertFalse(loaded.scale_search_chunked_activations)
