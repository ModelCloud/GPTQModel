# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Raw CLIP images and packed image-conditioned inference."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch


@pytest.mark.parametrize(
    "options",
    [
        {"size": {"shortest_edge": 8}, "crop_size": {"height": 7, "width": 11}},
        {"size": {"height": 9, "width": 4}, "resample": 2, "crop_size": 10},
        {"size": 7, "resample": 0, "do_center_crop": False, "do_normalize": False},
        {"do_resize": False, "crop_size": 9, "do_rescale": False},
        {"do_resize": False, "crop_size": 9, "do_rescale": False, "do_normalize": False},
    ],
)
def test_clip_pixels(tmp_path, options):
    from PIL import Image
    from transformers import CLIPImageProcessor

    from gptqmodel.models.ports.native.clip.image_processing_clip import CLIPImageProcessor as NativeProcessor
    from gptqmodel_torch.clip_image import ClipImagePreprocessor

    native = NativeProcessor(**options)
    reference = CLIPImageProcessor(**options)
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(reference.to_dict()))
    process = ClipImagePreprocessor.from_checkpoint(tmp_path)
    data = torch.randint(256, (2, 3, 13, 19), dtype=torch.uint8)
    rgba = Image.frombytes("RGBA", (9, 17), bytes((5, 97, 220, 127)) * (9 * 17))
    gray = Image.frombytes("L", (9, 17), bytes(range(153)))
    for inputs in (data, [rgba, gray], data[0]):
        expected = reference(images=inputs, return_tensors="pt").pixel_values
        torch.testing.assert_close(process(inputs), expected, atol=0, rtol=0)
        torch.testing.assert_close(native(images=inputs, return_tensors="pt").pixel_values, expected, atol=0, rtol=0)


def test_unsupported_image_inputs(tmp_path):
    from gptqmodel_torch.clip_image import ClipImagePreprocessor

    sidecar = tmp_path / "preprocessor_config.json"
    sidecar.write_text('{"image_processor_type":"SiglipImageProcessor"}')
    with pytest.raises(ValueError, match="CLIP"):
        ClipImagePreprocessor.from_checkpoint(tmp_path)
    sidecar.write_text('{"image_processor_type":"CLIPImageProcessor","do_pad":true}')
    with pytest.raises(ValueError, match="unpadded"):
        ClipImagePreprocessor.from_checkpoint(tmp_path)
    sidecar.write_text('{"image_processor_type":"CLIPImageProcessor"}')
    process = ClipImagePreprocessor.from_checkpoint(tmp_path)
    with pytest.raises(ValueError, match="uint8"):
        process(torch.ones(3, 8, 8))
    with pytest.raises(ValueError, match="at least one"):
        process([])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_image_tensor():
    from transformers import CLIPImageProcessor

    from gptqmodel_torch.clip_image import ClipImagePreprocessor

    reference = CLIPImageProcessor(size=12, crop_size=10)
    images = torch.randint(256, (2, 3, 13, 18), dtype=torch.uint8, device="cuda")
    expected = reference(images=images, return_tensors="pt", device="cuda").pixel_values
    torch.testing.assert_close(ClipImagePreprocessor(reference.to_dict())(images), expected, atol=0, rtol=0)


def _blocked_prompt(root):
    from safetensors.torch import load_file, save_file

    from tests.test_standalone_llama import _block_model_dependencies

    _block_model_dependencies()

    class BlockVision:
        def find_spec(self, fullname, path=None, target=None):
            if fullname.partition(".")[0] in {"torchvision", "PIL", "datashoal"}:
                raise AssertionError(f"Tensor preprocessing attempted to import {fullname}")
            return None

    sys.meta_path.insert(0, BlockVision())
    from gptqmodel_torch.llava_prompt import LlavaPromptProcessor
    raw = load_file(root / "raw.safetensors")
    prompt = LlavaPromptProcessor.from_checkpoint(root / "source")((root / "prompt.txt").read_text(), raw["rgb"])
    save_file(prompt, root / "prompt.safetensors")


def _prepare_in_worker(root, rendered, image):
    from safetensors.torch import load_file, save_file

    (root / "prompt.txt").write_text(rendered)
    save_file({"rgb": image}, root / "raw.safetensors")
    subprocess.run([sys.executable, "-m", "tests.test_standalone_clip_image", str(root)], check=True, timeout=90)
    return load_file(root / "prompt.safetensors")


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
def test_raw_image_checkpoint_generation(tmp_path, device):
    from safetensors.torch import load_file, save_file
    from transformers import LlavaProcessor

    from tests.test_standalone_llava import _check_in_worker, _source

    _source(tmp_path, "default")
    raw = torch.randint(256, (3, 19, 13), dtype=torch.uint8)
    processor = LlavaProcessor.from_pretrained(tmp_path / "source")
    rendered = "USER: read <image> image\nASSISTANT:"
    reference = processor(images=raw, text=rendered, return_tensors="pt")
    values = _prepare_in_worker(tmp_path, rendered, raw)
    for key in values:
        torch.testing.assert_close(values[key], reference[key], atol=0, rtol=0)
    _check_in_worker("standalone", tmp_path, device)
    from gptqmodel_torch.llava_prompt import LlavaPromptProcessor

    packed = LlavaPromptProcessor.from_checkpoint(tmp_path / "packed")(rendered, raw)
    for key in values:
        torch.testing.assert_close(packed[key], values[key], atol=0, rtol=0)
    save_file(
        {"input_ids": reference.input_ids, "pixel_values": reference.pixel_values}, tmp_path / "prompt.safetensors"
    )
    _check_in_worker("reference", tmp_path, device)
    got = load_file(tmp_path / "standalone.safetensors")
    want = load_file(tmp_path / "reference.safetensors")
    torch.testing.assert_close(got["greedy"], want["greedy"], rtol=0, atol=0)
    torch.testing.assert_close(got["prompt"], want["prompt"], rtol=0.004, atol=0.0012)


@pytest.mark.parametrize("strategy", ["default", "full"])
def test_rendered_llava_prompt(tmp_path, strategy):
    from tokenizers import Tokenizer, models, pre_tokenizers, processors, trainers
    from transformers import LlavaProcessor

    from gptqmodel.models.ports.native.llava.processing_llava import LlavaProcessor as NativeProcessor
    from gptqmodel_torch.llava_prompt import LlavaPromptProcessor
    from tests.test_standalone_llava import _source

    _source(tmp_path, strategy)
    directory = tmp_path / "source"
    tokenizer_file = directory / "tokenizer.json"
    if strategy == "full":
        tok = Tokenizer(models.BPE(unk_token="<unk>"))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        trainer = trainers.BpeTrainer(vocab_size=64, special_tokens=["<pad>", "<s>", "<unk>", "<image>"])
        tok.train_from_iterator(["USER: read image. ASSISTANT: café", "read image"], trainer)
    else:
        tok = Tokenizer.from_file(str(tokenizer_file))
    tok.post_processor = processors.TemplateProcessing(single="<s> $A", special_tokens=[("<s>", 1)])
    tok.save(str(tokenizer_file))
    reference = LlavaProcessor.from_pretrained(directory)
    native = NativeProcessor.from_pretrained(directory)
    prepare = LlavaPromptProcessor.from_checkpoint(directory)
    images = torch.randint(256, (2, 3, 18, 13), dtype=torch.uint8)
    for text, media in [("read image", None), ("USER: café <image><image> image. ASSISTANT:", images)]:
        for add in (True, False):
            expected = reference(text=text, images=media, return_tensors="pt", add_special_tokens=add)
            integrated = native(text=text, images=media, return_tensors="pt", add_special_tokens=add)
            actual = prepare(text, images=media, add_special_tokens=add)
            assert (actual["input_ids"][0, 0].item() == 1) == add
            for key in actual:
                torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0)
                torch.testing.assert_close(integrated[key], expected[key], atol=0, rtol=0)
    with pytest.raises(ValueError, match="one image"):
        prepare("<image>", images)
    with pytest.raises(ValueError, match="one image"):
        prepare("<image>")
    metadata = directory / "tokenizer_config.json"
    metadata.write_text(json.dumps({**json.loads(metadata.read_text()), "tokenizer_class": "CustomTokenizer"}))
    with pytest.raises(ValueError, match="generic serialized"):
        LlavaPromptProcessor.from_checkpoint(directory)


@pytest.mark.skipif(not os.environ.get("LLAVA_15_ASSETS"), reason="requires local released LLaVA 1.5 processor assets")
def test_released_llava_15_prompt(tmp_path):
    from transformers import AutoTokenizer, LlavaProcessor

    from gptqmodel_torch.llava_prompt import LlavaPromptProcessor
    from gptqmodel_torch.tokenization import Tokenicer

    directory = os.environ["LLAVA_15_ASSETS"]
    reference = LlavaProcessor.from_pretrained(directory, local_files_only=True)
    native_tokenizer = Tokenicer.load(directory)
    auto_tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    prepare = LlavaPromptProcessor.from_checkpoint(directory)
    images = torch.arange(3 * 53 * 47, dtype=torch.int32).reshape(3, 53, 47).to(torch.uint8)
    conversation = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "What is this?"}]}]
    rendered = reference.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
    (tmp_path / "source").symlink_to(Path(directory).resolve(), target_is_directory=True)
    blocked = _prepare_in_worker(tmp_path, rendered, images)
    expected_chat = reference(images=images, text=rendered, return_tensors="pt")
    for key in blocked:
        torch.testing.assert_close(blocked[key], expected_chat[key], atol=0, rtol=0)
    for text in (rendered, "USER: café  世界<image>!\nASSISTANT:"):
        for add in (True, False):
            expected = reference(images=images, text=text, add_special_tokens=add, return_tensors="pt")
            actual = prepare(text, images=images, add_special_tokens=add)
            for key in actual:
                torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0)
            ids = actual["input_ids"][0].tolist()
            assert ids.count(32000) == 576
            expanded = text.replace("<image>", "<image>" * 576)
            assert ids == native_tokenizer.encode(expanded, add_special_tokens=add)
            assert ids == auto_tokenizer.encode(expanded, add_special_tokens=add)


if __name__ == "__main__":
    _blocked_prompt(Path(sys.argv[1]))
