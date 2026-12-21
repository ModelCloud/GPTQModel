# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from pathlib import Path

import pytest
import torch
from model_test import ModelTest
from ovis import image_to_test_dataset

from gptqmodel import BACKEND


def test_prepare_unlimited_ocr_dataset_reuses_shared_dataset(monkeypatch):
    calls = {}

    def fake_prepare_dataset(format_func, n_sample):
        calls["format_func"] = format_func
        calls["n_sample"] = n_sample
        return [format_func("image-url", "caption")]

    monkeypatch.setattr(image_to_test_dataset, "prepare_dataset", fake_prepare_dataset)

    dataset = image_to_test_dataset.prepare_unlimited_ocr_dataset(n_sample=3)

    assert calls == {
        "format_func": image_to_test_dataset.format_unlimited_ocr_dataset,
        "n_sample": 3,
    }
    assert dataset == [
        {
            "image": "image-url",
            "text": "<image>\nFree OCR.",
        }
    ]


@pytest.mark.parametrize("subfolder", ["", "processor"])
def test_unlimited_ocr_processor_reads_legacy_processor_config(tmp_path, subfolder):
    """The released checkpoint has no ``preprocessor_config.json``.

    Its image-processor settings live in the legacy ``processor_config.json``,
    which the Transformers loader does not discover. The port must build the
    native image processor from those settings instead of failing the load.
    """

    import json
    from types import SimpleNamespace

    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    from gptqmodel.models.ports.unlimited_ocr import UnlimitedOcrProcessor

    directory = tmp_path / subfolder
    directory.mkdir(exist_ok=True)
    (directory / "processor_config.json").write_text(
        json.dumps(
            {
                "candidate_resolutions": [[1024, 1024]],
                "image_mean": [0.5, 0.5, 0.5],
                "image_std": [0.5, 0.5, 0.5],
                "normalize": True,
                "patch_size": 16,
                "processor_class": "UnlimitedOCRHFProcessor",
            }
        ),
        encoding="utf-8",
    )
    backend = Tokenizer(
        WordLevel({f"token_{i}": i for i in range(15)} | {"<image>": 15}, unk_token="token_0")
    )
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="token_0", pad_token="token_0"
    )
    config = SimpleNamespace(
        vision_config=SimpleNamespace(sam_config=SimpleNamespace(patch_size=16))
    )

    processor = UnlimitedOcrProcessor.from_pretrained(
        str(tmp_path), config=config, tokenizer=tokenizer, subfolder=subfolder
    )

    assert processor.image_processor.size["height"] == 1024
    assert processor.image_processor.size["width"] == 1024
    assert tuple(processor.image_processor.image_mean) == (0.5, 0.5, 0.5)
    assert processor.image_processor.do_normalize is True


class TestUnlimitedOCR(ModelTest):
    NATIVE_MODEL_ID = "/monster/data/model/Unlimited-OCR"  # baidu/Unlimited-OCR
    TRUST_REMOTE_CODE = False
    USE_FLASH_ATTN = False
    # The checkpoint ships `processor_config.json` but no
    # `preprocessor_config.json`, so the harness-level `NativeProcessor` cannot
    # load it. `UnlimitedOCRQModel` loads its own processor through
    # `UnlimitedOcrProcessor`, which reads the shipped config.
    LOAD_PROCESSOR = False
    MODEL_COMPAT_FAST_LAYER_POSITION = "first"
    LOAD_BACKEND = BACKEND.AUTO

    def test_unlimited_ocr(self):
        with self.model_compat_test_context():
            self.model, _tokenizer, _processor = self.quantModel(
                self.NATIVE_MODEL_ID,
                trust_remote_code=self.TRUST_REMOTE_CODE,
                dtype=self.TORCH_DTYPE,
                batch_size=1,
                need_eval=False,
                call_perform_post_quant_validation=False,
            )

        self.check_kernel(self.model, self.KERNEL_INFERENCE)
        self._assert_real_image_ocr()

    def _assert_real_image_ocr(self):
        image_path = Path(__file__).resolve().parent / "ovis" / "baidu.png"
        self.assertTrue(image_path.is_file())

        inputs = self.model.prepare_dataset(
            [{"image": str(image_path), "text": "<image>\nFree OCR."}]
        )[0]
        data_device = self.model.model.model.language_model.token_embedding.weight.device
        inputs = self.model.move_input_capture_example(inputs, data_device)

        prompt_length = inputs["input_ids"].shape[1]
        tokenizer = getattr(self.model.tokenizer, "tokenizer", self.model.tokenizer)

        with torch.inference_mode(), torch.autocast(
            device_type=data_device.type,
            dtype=torch.bfloat16,
            enabled=data_device.type == "cuda",
        ):
            generated_ids = self.model.model.generate(
                **inputs, max_new_tokens=24, do_sample=False, use_cache=True,
            )

        output = tokenizer.decode(
            generated_ids[0, prompt_length:], skip_special_tokens=True
        )
        print("Unlimited-OCR image output:", output)
        self.assertIn("baidu", output.lower())
