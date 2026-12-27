# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
from gptqmodel.models.definitions.apertus import Apertus1p5QModel
from gptqmodel.models.definitions.base_qwen2_5_omni import BaseQwen2_5_OmniGPTQ
from gptqmodel.models.definitions.base_qwen2_vl import BaseQwen2VLGPTQ
from gptqmodel.models.definitions.base_qwen3_vl import BaseQwen3VLGPTQ
from gptqmodel.models.definitions.cohere_compass import CohereCompassQModel
from gptqmodel.models.definitions.deepseek_ocr2 import DeepSeekOCR2QModel
from gptqmodel.models.definitions.deepseek_vl import DeepSeekVLQModel
from gptqmodel.models.definitions.deepseek_vl_v2 import DeepSeekVLV2QModel
from gptqmodel.models.definitions.diffusion_gemma import DiffusionGemmaQModel
from gptqmodel.models.definitions.ernie4_5_vl_moe import Ernie4_5_VLMoeQModel
from gptqmodel.models.definitions.gemma3 import Gemma3ForConditionalGenerationGPTQ
from gptqmodel.models.definitions.hunyuan_vl import HunYuanVLQModel
from gptqmodel.models.definitions.inkling import InklingMMQModel
from gptqmodel.models.definitions.intern_s2_preview import InternS2PreviewQModel
from gptqmodel.models.definitions.interns1 import InternS1QModel
from gptqmodel.models.definitions.internvl import InternVLQModel
from gptqmodel.models.definitions.internvl_chat import InternVLChatQModel
from gptqmodel.models.definitions.lfm2_vl import LFM2VLQModel
from gptqmodel.models.definitions.lfm3_omni import LFM3OmniQModel
from gptqmodel.models.definitions.lfm3_vl import LFM3VLQModel
from gptqmodel.models.definitions.llava import LlavaQModel
from gptqmodel.models.definitions.locateanything import LocateAnythingQModel
from gptqmodel.models.definitions.minicpm_o import MiniCPMOQModel
from gptqmodel.models.definitions.minicpmv import MiniCPMVQModel
from gptqmodel.models.definitions.minicpmv_4_6 import MiniCPMV4_6QModel
from gptqmodel.models.definitions.minimax_m3_vl import MiniMaxM3VLGPTQ
from gptqmodel.models.definitions.muse_glimmer import MuseGlimmerQModel
from gptqmodel.models.definitions.nemotron_omni import NemotronOmniQModel
from gptqmodel.models.definitions.openvla import OpenVLAQModel
from gptqmodel.models.definitions.ovis import OvisQModel
from gptqmodel.models.definitions.ovis2 import Ovis2QModel
from gptqmodel.models.definitions.ovis2_5 import Ovis2_5QModel
from gptqmodel.models.definitions.ovis2_6_moe import Ovis2_6_MoeQModel
from gptqmodel.models.definitions.qwen3_omni_moe import Qwen3OmniMoeGPTQ
from gptqmodel.models.definitions.smolvlm import SmolVLMQModel
from gptqmodel.models.definitions.unlimited_ocr import UnlimitedOCRQModel
from gptqmodel.models.definitions.zdtaichu5 import ZDTaichu5QModel


def format_ovis_dataset(image, assistant):
    return {
        "image": image,
        "conversations": [
            {
                "from": "human",
                "value": "<image>\nWrite a detailed description of this image, do not forget about the texts on it if they exist. Also, do not forget to mention the type / style of the image. No bullet points. When writing descriptions, prioritize clarity and direct observation over embellishment or interpretation.\nDon't forget these rules:\n1. **Be Direct and Concise**: Provide straightforward descriptions without adding interpretative or speculative elements.\n2. **Use Segmented Details**: Break down details about different elements of an image into distinct sentences, focusing on one aspect at a time.\n3. **Maintain a Descriptive Focus**: Prioritize purely visible elements of the image, avoiding conclusions or inferences.\n4. **Follow a Logical Structure**: Begin with the central figure or subject and expand outward, detailing its appearance before addressing the surrounding setting.\n5. **Avoid Juxtaposition**: Do not use comparison or contrast language; keep the description purely factual.\n6. **Incorporate Specificity**: Mention age, gender, race, and specific brands or notable features when present, and clearly identify the medium if it's discernible."
            },
            {
                "from": "gpt",
                "value": assistant
            }
        ]
    }

def format_ovis2_dataset(image, assistant):
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": "Write a detailed description of this image, do not forget about the texts on it if they exist. Also, do not forget to mention the type / style of the image. No bullet points. When writing descriptions, prioritize clarity and direct observation over embellishment or interpretation.\nDon't forget these rules:\n1. **Be Direct and Concise**: Provide straightforward descriptions without adding interpretative or speculative elements.\n2. **Use Segmented Details**: Break down details about different elements of an image into distinct sentences, focusing on one aspect at a time.\n3. **Maintain a Descriptive Focus**: Prioritize purely visible elements of the image, avoiding conclusions or inferences.\n4. **Follow a Logical Structure**: Begin with the central figure or subject and expand outward, detailing its appearance before addressing the surrounding setting.\n5. **Avoid Juxtaposition**: Do not use comparison or contrast language; keep the description purely factual.\n6. **Incorporate Specificity**: Mention age, gender, race, and specific brands or notable features when present, and clearly identify the medium if it's discernible."},
            ],
        },
        {"role": "assistant", "content": assistant},
    ]


def format_qwen2_vl_dataset(image, assistant):
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": "generate a caption for this image"},
            ],
        },
        {"role": "assistant", "content": assistant},
    ]


def format_apertus_v15_dataset(image, assistant):
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "url": image},
                {"type": "text", "text": "generate a caption for this image"},
            ],
        },
        {"role": "assistant", "content": assistant},
    ]


def format_deepseek_vl_v2_dataset(image, assistant):
    return [
        {
            "role": "<|User|>",
            "content": "<image>\ngenerate a caption for this image",
            "images": [image],
        },
        {"role": "<|Assistant|>", "content": assistant},
    ]


def format_deepseek_vl_dataset(image, assistant):
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "url": image},
                {"type": "text", "text": "generate a caption for this image"},
            ],
        },
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": assistant},
            ],
        },
    ]


def format_deepseek_ocr2_dataset(image, assistant):
    del assistant
    return {
        "image": image,
        "text": "<image>\nFree OCR.",
    }


def format_unlimited_ocr_dataset(image, assistant):
    del assistant
    return {
        "image": image,
        "text": "<image>\nFree OCR.",
    }


def format_locateanything_dataset(image, assistant):
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": "Describe this image and transcribe any visible text."},
            ],
        },
        {"role": "assistant", "content": assistant},
    ]


def format_hunyuan_ocr_dataset(image, assistant):
    del assistant
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {
                    "type": "text",
                    "text": (
                        "提取文档图片中正文的所有信息用markdown格式表示，其中页眉、页脚部分忽略，"
                        "表格用html格式表达，文档中公式用latex格式表示，按照阅读顺序组织进行解析。"
                    ),
                },
            ],
        }
    ]


def format_openvla_dataset(image, assistant):
    # OpenVLA's calibration prompt is built by OpenVLAQModel from the sample's
    # instruction text; reuse the caption as the instruction content.
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": assistant},
            ],
        },
    ]


def format_qwen2_5_omni_dataset(image, assistant):
    return [
        {
         "role": "system",
         "content": [
            {"type": "text",
            "text": "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech."}
            ],
        },
        {
         "role": "user",
         "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": "generate a caption for this image"},
         ],
        },
        {"role": "assistant", "content": assistant},
    ]


def prepare_dataset(format_func, n_sample: int = 20) -> list[list[dict]]:
    from gptqmodel.utils.dataset_loader import load_dataset

    dataset = load_dataset(
        "laion/220k-GPT4Vision-captions-from-LIVIS", local_only=False, split=f"train[:{n_sample}]"
    )
    return [
        format_func(sample["url"], sample["caption"])
        for sample in dataset
    ]


def prepare_deepseek_vl_v2_dataset(n_sample: int = 20) -> list[list[dict]]:
    return prepare_dataset(format_deepseek_vl_v2_dataset, n_sample=n_sample)


def prepare_deepseek_vl_dataset(n_sample: int = 20) -> list[list[dict]]:
    return prepare_dataset(format_deepseek_vl_dataset, n_sample=n_sample)


def prepare_deepseek_ocr2_dataset(n_sample: int = 20) -> list[dict]:
    return prepare_dataset(format_deepseek_ocr2_dataset, n_sample=n_sample)


def prepare_unlimited_ocr_dataset(n_sample: int = 20) -> list[dict]:
    return prepare_dataset(format_unlimited_ocr_dataset, n_sample=n_sample)


def prepare_locateanything_dataset(n_sample: int = 20) -> list[list[dict]]:
    return prepare_dataset(format_locateanything_dataset, n_sample=n_sample)


def prepare_openvla_dataset(n_sample: int = 20) -> list[list[dict]]:
    return prepare_dataset(format_openvla_dataset, n_sample=n_sample)


def prepare_hunyuan_ocr_dataset(n_sample: int = 20) -> list[list[dict]]:
    return prepare_dataset(format_hunyuan_ocr_dataset, n_sample=n_sample)


def prepare_llava_dataset() -> list[list[dict]]:
    from pathlib import Path

    from PIL import Image

    image_path = Path(__file__).with_name("10016.jpg")
    with Image.open(image_path) as image:
        calibration_image = image.convert("RGB")

    return [[
        {
            "role": "user",
            "content": [
                {"type": "image", "image": calibration_image},
                {"type": "text", "text": "Describe the objects and scene in this image."},
            ],
        },
        {"role": "assistant", "content": "A mountain landscape at sunset."},
    ]]


def get_calib_dataset(model):
    if isinstance(model, LlavaQModel):
        return prepare_llava_dataset()

    if isinstance(model, Apertus1p5QModel):
        return prepare_dataset(format_apertus_v15_dataset, n_sample=20)

    if isinstance(model, OvisQModel):
        return prepare_dataset(format_ovis_dataset, n_sample=20)

    if isinstance(model, Ovis2QModel):
        return prepare_dataset(format_ovis2_dataset, n_sample=20)

    if isinstance(model, Ovis2_5QModel):
        return prepare_dataset(format_ovis2_dataset, n_sample=20)

    if isinstance(model, Ovis2_6_MoeQModel):
        return prepare_dataset(format_ovis2_dataset, n_sample=20)

    if (
        isinstance(model, BaseQwen2VLGPTQ)
        or isinstance(model, BaseQwen3VLGPTQ)
        or isinstance(model, DiffusionGemmaQModel)
        or isinstance(model, MiniCPMOQModel)
        or isinstance(model, MiniCPMVQModel)
        or isinstance(model, MiniCPMV4_6QModel)
        or isinstance(model, InternS1QModel)
        or isinstance(model, InternS2PreviewQModel)
        or isinstance(model, InternVLQModel)
        or isinstance(model, InternVLChatQModel)
        or isinstance(model, InklingMMQModel)
        or isinstance(model, Ernie4_5_VLMoeQModel)
        or isinstance(model, Gemma3ForConditionalGenerationGPTQ)
        or isinstance(model, LFM2VLQModel)
        or isinstance(model, LFM3VLQModel)
        or isinstance(model, LFM3OmniQModel)
        or isinstance(model, MiniMaxM3VLGPTQ)
        or isinstance(model, MuseGlimmerQModel)
        or isinstance(model, NemotronOmniQModel)
        or isinstance(model, SmolVLMQModel)
        or isinstance(model, ZDTaichu5QModel)
    ):
        return prepare_dataset(format_qwen2_vl_dataset, n_sample=20)

    if isinstance(model, (BaseQwen2_5_OmniGPTQ, Qwen3OmniMoeGPTQ)):
        return prepare_dataset(format_qwen2_5_omni_dataset, n_sample=20)

    if isinstance(model, DeepSeekVLV2QModel):
        return prepare_deepseek_vl_v2_dataset(n_sample=20)

    if isinstance(model, (CohereCompassQModel, DeepSeekVLQModel)):
        return prepare_deepseek_vl_dataset(n_sample=20)

    if isinstance(model, DeepSeekOCR2QModel):
        return prepare_deepseek_ocr2_dataset(n_sample=20)

    if isinstance(model, UnlimitedOCRQModel):
        return prepare_unlimited_ocr_dataset(n_sample=20)

    if isinstance(model, LocateAnythingQModel):
        return prepare_locateanything_dataset(n_sample=20)

    if isinstance(model, OpenVLAQModel):
        return prepare_openvla_dataset(n_sample=20)

    if isinstance(model, HunYuanVLQModel):
        return prepare_hunyuan_ocr_dataset(n_sample=20)


    raise NotImplementedError(f"Unsupported MODEL: {model.__class__}")
