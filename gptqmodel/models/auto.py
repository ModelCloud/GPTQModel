# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
# ruff: noqa: I001

from __future__ import annotations

import copy
import os

from .._alloc_conf import apply_default_alloc_conf
from ..utils.logger import setup_logger
from ..utils.engram import EngramConfig, quantize_engrams
from ..utils.kv_policy import KVCacheConfig
from ..utils.quant_metadata import describe_unsupported_metadata, find_unsupported_metadata

log = setup_logger()

ASCII_LOGO = r"""
┌─────────────┐    ┌────────────────────────┐    ┌────────────┐    ┌─────────┐
│ GPT-QModel  │ -> │ ▓▓▓▓▓▓▓▓▓▓▓▓ 16bit     │ -> │ ▒▒▒▒ 8bit  │ -> │ ░░ 4bit │
└─────────────┘    └────────────────────────┘    └────────────┘    └─────────┘
"""

# if not os.environ.get("PYTHON_GIL", None):
#     os.environ["PYTHON_GIL"] = '0'
#     log.info("ENV: Auto disable GIL and use free-threading mode when applicable: Python 3.13t+. You must install the -t edition of Python.")

# Normally already installed by `gptqmodel/__init__.py` before Torch touched
# CUDA; repeated here so importing this module directly still gets the default.
_installed_alloc_conf = apply_default_alloc_conf()
if _installed_alloc_conf is not None:
    log.info("ENV: Auto setting PYTORCH_ALLOC_CONF='%s' for memory saving.", _installed_alloc_conf)

if not os.environ.get("CUDA_DEVICE_ORDER", None):
    os.environ["CUDA_DEVICE_ORDER"] = 'PCI_BUS_ID'
    log.info("ENV: Auto setting CUDA_DEVICE_ORDER=PCI_BUS_ID for correctness.")

# if not os.environ.get("NCCL_SHM_DISABLE", None):
#     os.environ["NCCL_SHM_DISABLE"] = '1'
#     log.info("ENV: Auto setting NCCL_SHM_DISABLE=1 for multi-gpu memory safety.")

import os.path  # noqa: E402
from os.path import isdir, join  # noqa: E402
from typing import TYPE_CHECKING as _TYPE_CHECKING  # noqa: E402
from typing import Any, Dict, Iterable, List, Optional, Union  # noqa: E402

import torch  # noqa: E402
from gptqmodel_torch.checkpoint_paths import validate_checkpoint_auth  # noqa: E402
from .ports.runtime import ConfigBase, TokenizerBase  # noqa: E402

from ..adapter.adapter import Adapter, Lora  # noqa: E402
from ..adapter.remote import RemoteAdapter  # noqa: E402
from ..quantization import (  # noqa: E402
    FORMAT,
    METHOD,
    QUANT_CONFIG_FILENAME,
    AutoModuleDecoderConfig,
    CalibrationConfig,
    QuantizeConfig,
)
from ..utils import BACKEND, PROFILE  # noqa: E402
from ..utils.backend import normalize_backend, normalize_profile  # noqa: E402
from ..utils.fd_limit import ensure_nofile_limit  # noqa: E402
from ..utils.loading import (  # noqa: E402
    INTERNAL_CHECKPOINT_SELECTION_KWARG,
    CheckpointSelection,
    get_config_selection_kwargs,
    get_gguf_load_kwargs,
    load_model_config,
    normalize_gguf_src,
    normalize_dtype,
    resolve_trust_remote_code,
)
from ..utils.hub import list_repo_files  # noqa: E402
from ..utils.importer import auto_select_device  # noqa: E402
from ..utils.linalg_warmup import (  # noqa: E402
    kick_torch_linear_prewarm,
    kick_torch_quantize_prewarm,
)
from ..utils.model import auto_dtype, find_modules  # noqa: E402
from ..utils.kernel import configure_kernel, resolve_kernel_config  # noqa: E402
from ..dtypes import DtypeConfig, DtypePlan  # noqa: E402
from ..load_config import HubConfig, RemoteCodeConfig, apply_load_controls  # noqa: E402
from ..kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, Compatibility, CompatibilityIssue, KernelCapabilities
from ..capabilities import ATTN, FEATURE, TRAIT, ModelCapabilities, capabilities_for
from ..utils.backend_config import AttnConfig, Backend, RuntimeConfig, resolve_quantize_backend  # noqa: E402
from ..utils.load_policy import PlacementConfig  # noqa: E402
from ..utils.torch import torch_empty_cache  # noqa: E402
from ._const import normalize_device  # noqa: E402
from ..utils.looper_helpers import normalize_device_like, select_forward_devices  # noqa: E402
from .base import BaseQModel  # noqa: E402
from .loader import _explicit_requested_devices, _quantization_placement, native_floatx_source_format  # noqa: E402
from .definitions.afmoe import AfMoeQModel  # noqa: E402
from .definitions.agnes import AgnesQModel  # noqa: E402
from .definitions.apertus import Apertus1p5QModel, Apertus1p5TextQModel, ApertusQModel  # noqa: E402
from .definitions.axk2 import AXK2QModel  # noqa: E402
from .definitions.baichuan import BaiChuanQModel  # noqa: E402
from .definitions.bailing_moe import BailingMoeQModel  # noqa: E402
from .definitions.bloom import BloomQModel  # noqa: E402
from .definitions.brumby import BrumbyQModel  # noqa: E402
from .definitions.chatglm import ChatGLMQModel  # noqa: E402
from .definitions.codegen import CodeGenQModel  # noqa: E402
from .definitions.clover_moe import CloverMoeQModel  # noqa: E402
from .definitions.cohere2_moe import Cohere2MoeQModel  # noqa: E402
from .definitions.cohere_compass import CohereCompassQModel  # noqa: E402
from .definitions.dbrx import DbrxQModel  # noqa: E402
from .definitions.dots3_note import Dots3NoteQModel  # noqa: E402
from .definitions.decilm import DeciLMQModel  # noqa: E402
from .definitions.decision_transformer import DecisionTransformerQModel  # noqa: E402
from .definitions.deepseek_v2 import DeepSeekV2QModel  # noqa: E402
from .definitions.deepseek_v3 import DeepSeekV3QModel  # noqa: E402
from .definitions.deepseek_v32 import DeepSeekV32QModel  # noqa: E402
from .definitions.raon1_mini import Raon1MiniQModel  # noqa: E402
from .definitions.flint import FlintQModel  # noqa: E402
from .definitions.ricursive import RicursiveQModel  # noqa: E402
from .definitions.deepseek_v4 import DeepSeekV4QModel  # noqa: E402
from .definitions.deepseek_v41_flash import DeepSeekV41FlashQModel  # noqa: E402
from .definitions.deepseek_ocr2 import DeepSeekOCR2QModel  # noqa: E402
from .definitions.deepseek_vl import DeepSeekVLQModel  # noqa: E402
from .definitions.deepseek_vl_hybrid import DeepSeekVLHybridQModel  # noqa: E402
from .definitions.janus import JanusQModel  # noqa: E402
from .definitions.deepseek_vl_v2 import DeepSeekVLV2QModel  # noqa: E402
from .definitions.diffusion_gemma import DiffusionGemmaQModel  # noqa: E402
from .definitions.dots1 import Dots1QModel  # noqa: E402
from .definitions.dots_ocr import DotsOCRQModel  # noqa: E402
from .definitions.dream import DreamQModel  # noqa: E402
from .definitions.ernie import ernie_definition  # noqa: E402
from .definitions.ernie4_5 import Ernie4_5QModel  # noqa: E402
from .definitions.ernie4_5_moe import Ernie4_5_MoeQModel  # noqa: E402
from .definitions.ernie4_5_vl_moe import Ernie4_5_VLMoeQModel  # noqa: E402
from .definitions.ernie5_5 import Ernie5_5QModel  # noqa: E402
from .definitions.exaone import ExaOneQModel  # noqa: E402
from .definitions.exaone4 import Exaone4QModel, Exaone4_5QModel  # noqa: E402
from .definitions.falcon_h1 import FalconH1QModel  # noqa: E402
from .definitions.falcon_mamba import FalconMambaQModel  # noqa: E402
from .definitions.gemma2 import Gemma2QModel  # noqa: E402
from .definitions.gemma3 import Gemma3ForConditionalGenerationGPTQ, Gemma3QModel  # noqa: E402
from .definitions.gemma3n import Gemma3nForConditionalGenerationGPTQ, Gemma3nTextQModel  # noqa: E402
from .definitions.gemma4_assistant import Gemma4AssistantQModel, Gemma4UnifiedAssistantQModel  # noqa: E402
from .definitions.gemma4 import Gemma4ForConditionalGenerationGPTQ, Gemma4TextQModel  # noqa: E402
from .definitions.gemma4_unified import Gemma4UnifiedForConditionalGenerationGPTQ, Gemma4UnifiedTextQModel  # noqa: E402
from .definitions.gigachat35 import GigaChat35QModel  # noqa: E402
from .definitions.gigachat4 import GigaChat4QModel  # noqa: E402
from .definitions.glm import GlmQModel  # noqa: E402
from .definitions.glm4_moe import GLM4MoEGPTQ  # noqa: E402
from .definitions.glm4_moe_lite import Glm4MoeLiteQModel  # noqa: E402
from .definitions.glm4v import Glm4vGPTQ  # noqa: E402
from .definitions.glm4v_moe import Glm4vMoeQModel, Glm4vMoeTextQModel  # noqa: E402
from .definitions.glm_moe_dsa import GlmMoeDsaQModel  # noqa: E402
from .definitions.glm5_next import Glm5NextQModel  # noqa: E402
from .definitions.glm_ocr import GlmOCRGPTQ  # noqa: E402
from .definitions.glmasr import GlmASRGPTQ  # noqa: E402
from .definitions.gpt2 import GPT2QModel  # noqa: E402
from .definitions.gpt_bigcode import GptBigCodeQModel  # noqa: E402
from .definitions.gpt_neo import GptNeoQModel  # noqa: E402
from .definitions.gpt_neox import GPTNeoXQModel  # noqa: E402
from .definitions.gpt_oss import GPTOSSGPTQ  # noqa: E402
from .definitions.gptj import GptJQModel  # noqa: E402
from .definitions.granitemoe import GraniteMoeQModel
from .definitions.granitemoehybrid import GraniteMoeHybridQModel
from .definitions.granitemoe_swa import GraniteMoeSWAQModel
from .definitions.granite4_vision import Granite4VisionQModel
from .definitions.granite_speech import GraniteSpeechQModel
from .definitions.granite_speech_plus import GraniteSpeechPlusQModel
from .definitions.granite_swa import GraniteSWAQModel
from .definitions.grinmoe import GrinMoeQModel  # noqa: E402
from .definitions.hrm_text import HrmTextCausalQModel, HrmTextQModel  # noqa: E402
from .definitions.hunyuan_v1_dense import HunYuanDenseV1QModel  # noqa: E402
from .definitions.hunyuan_v1_moe import HunYuanMoEV1QModel  # noqa: E402
from .definitions.hunyuan_vl import HunYuanVLQModel  # noqa: E402
from .definitions.hy_v3 import HYV3QModel  # noqa: E402
from .definitions.hymba import HymbaQModel  # noqa: E402
from .definitions.instella import InstellaQModel  # noqa: E402
from .definitions.inkling import InklingMMQModel  # noqa: E402
from .definitions.inkling2_loop import Inkling2LoopQModel  # noqa: E402
from .definitions.idefics import IdeficsQModel  # noqa: E402
from .definitions.idefics2 import Idefics2QModel  # noqa: E402
from .definitions.idefics3 import Idefics3QModel  # noqa: E402
from .definitions.internlm import InternLMQModel  # noqa: E402
from .definitions.internlm2 import InternLM2QModel  # noqa: E402
from .definitions.intern_s2_preview import InternS2PreviewQModel  # noqa: E402
from .definitions.interns2_mobius import InternS2MobiusQModel  # noqa: E402
from .definitions.interns1 import InternS1QModel  # noqa: E402
from .definitions.internvl import InternVLQModel  # noqa: E402
from .definitions.qianfan_ocr import QianfanOCRQModel  # noqa: E402
from .definitions.internvl_chat import InternVLChatQModel  # noqa: E402
from .definitions.jamba import JambaQModel  # noqa: E402
from .definitions.k2_horizon import K2HorizonQModel  # noqa: E402
from .definitions.klear import KlearQModel  # noqa: E402
from .definitions.kimi_k25 import KimiK25QModel  # noqa: E402
from .definitions.kimi_k3 import KimiK3QModel, KimiLinearQModel  # noqa: E402
from .definitions.kimi_linear import KimiLinearNativeQModel, is_kimi_k3_config  # noqa: E402
from .definitions.kimi_vl import KimiVLQModel  # noqa: E402
from .definitions.laguna import LagunaQModel  # noqa: E402
from .definitions.lfm2 import LFM2QModel  # noqa: E402
from .definitions.lfm2_moe import LFM2MoeQModel  # noqa: E402
from .definitions.lfm2_vl import LFM2VLQModel  # noqa: E402
from .definitions.lfm3 import LFM3QModel  # noqa: E402
from .definitions.lfm3_omni import LFM3OmniQModel  # noqa: E402
from .definitions.lfm3_vl import LFM3VLQModel  # noqa: E402
from .definitions.llada2 import LLaDA2MoeQModel
from .definitions.dory import DoryQModel  # noqa: E402
from .definitions.ergo import ErgoQModel  # noqa: E402
from .definitions.sdar import SDARQModel  # noqa: E402
from .definitions.granite_docling import GraniteDoclingQModel  # noqa: E402
from .definitions.hy_v4_vl import HYV4VLQModel  # noqa: E402
from .definitions.inkling2 import Inkling2QModel  # noqa: E402
from .definitions.jev import JevQModel  # noqa: E402
from .definitions.jet_nemotron import JetNemotronQModel  # noqa: E402
from .definitions.kolibri1_1 import Kolibri1_1QModel  # noqa: E402
from .definitions.language_variants import (  # noqa: E402
    InternLM3QModel,
    IQuestCoderQModel,
    Param2MoeQModel,
    SarvamMoEQModel,
    SarvamMLAQModel,
)
from .definitions.lara_mini import LaraMiniQModel  # noqa: E402
from .definitions.llava_onevision import LlavaOnevisionQModel  # noqa: E402
from .definitions.llava_onevision1_5 import LlavaOnevision15QModel  # noqa: E402
from .definitions.minicpm5_moe import MiniCPM5MoeQModel  # noqa: E402
from .definitions.omniasr import OmniASRCTCQModel, OmniASRQModel  # noqa: E402
from .definitions.llama import LlamaQModel  # noqa: E402
from .definitions.llava import LlavaQModel  # noqa: E402
from .definitions.llava_next import LlavaNextQModel  # noqa: E402
from .definitions.llava_next_video import LlavaNextVideoQModel  # noqa: E402
from .definitions.video_llava import VideoLlavaQModel  # noqa: E402
from .definitions.video_llama_3 import VideoLlama3QModel  # noqa: E402
from .definitions.hyperclovax_vision_v2 import HyperCLOVAXVisionV2QModel  # noqa: E402
from .definitions.vipllava import VipLlavaQModel  # noqa: E402
from .definitions.llama4 import Llama4QModel, Llama4TextQModel  # noqa: E402
from .definitions.llava_qwen2 import LlavaQwen2QModel  # noqa: E402
from .definitions.longcat_flash import LongCatFlashQModel  # noqa: E402
from .definitions.locateanything import LocateAnythingQModel  # noqa: E402
from .definitions.mage_vl import MageVLQModel  # noqa: E402
from .definitions.mimo import MimoQModel  # noqa: E402
from .definitions.mimo_v2 import MimoV2QModel  # noqa: E402
from .definitions.mimo_v2_flash import MimoV2FlashQModel  # noqa: E402
from .definitions.minicpm import MiniCPMGPTQ  # noqa: E402
from .definitions.minicpm3 import MiniCpm3QModel  # noqa: E402
from .definitions.minicpm_sala import MiniCPMSALAQModel  # noqa: E402
from .definitions.minicpm_o import MiniCPMOQModel  # noqa: E402
from .definitions.minicpmv import MiniCPMVQModel  # noqa: E402
from .definitions.minicpm_ocr import MiniCPMOcrQModel  # noqa: E402
from .definitions.minicpmv_4_6 import MiniCPMV4_6QModel  # noqa: E402
from .definitions.minicpmv_4_7 import MiniCPMV4_7QModel  # noqa: E402
from .definitions.minimax_m2 import MiniMaxM2GPTQ, MiniMaxQModel  # noqa: E402
from .definitions.minimax_m3_vl import MiniMaxM3VLGPTQ  # noqa: E402
from .definitions.ministral3 import Ministral3GPTQ  # noqa: E402
from .definitions.lighton_ocr import LightOnOcrQModel
from .definitions.mistral3 import Mistral3GPTQ
from .definitions.mistral_large4 import MistralLarge4QModel  # noqa: E402
from .definitions.mixtral import MixtralQModel  # noqa: E402
from .definitions.mllama import MLlamaQModel, MLlamaTextQModel  # noqa: E402
from .definitions.mobilellm import MobileLLMQModel  # noqa: E402
from .definitions.molmo2 import Molmo2QModel  # noqa: E402
from .definitions.molmo3 import Molmo3QModel  # noqa: E402
from .definitions.moss import MossQModel  # noqa: E402
from .definitions.mpt import MptQModel  # noqa: E402
from .definitions.muse_glimmer import MuseGlimmerQModel  # noqa: E402
from .definitions.nanbeige import NanbeigeQModel  # noqa: E402
from .definitions.nemotron_labs_diffusion import NemotronLabsDiffusionQModel  # noqa: E402
from .definitions.nemotron_h import NemotronHQModel  # noqa: E402
from .definitions.nemotron_h_puzzle import NemotronHPuzzleQModel  # noqa: E402
from .definitions.nemotron_omni import NemotronOmniQModel  # noqa: E402
from .definitions.cohere_asr_v2 import CohereAsrV2QModel  # noqa: E402
from .definitions.paligemma import PaliGemmaQModel  # noqa: E402
from .definitions.pix2struct import Pix2StructQModel  # noqa: E402
from .definitions.trocr_vision import TrOCRVisionQModel  # noqa: E402
from .definitions.donut import DonutQModel  # noqa: E402
from .definitions.grounding_dino import GroundingDinoFeaturesQModel, GroundingDinoQModel  # noqa: E402
from .definitions.parakeet import ParakeetCTCQModel, ParakeetRNNTQModel, ParakeetTDTQModel  # noqa: E402
from .definitions.qwen3_asr import Qwen3ASRQModel  # noqa: E402
from .definitions.kyutai_speech_to_text import KyutaiSpeechToTextQModel  # noqa: E402
from .definitions.nemotron_asr_streaming import NemotronAsrStreamingQModel  # noqa: E402
from .definitions.nemotron_parse import NemotronParseQModel  # noqa: E402
from .definitions.olmo2 import Olmo2QModel  # noqa: E402
from .definitions.olmo3 import Olmo3QModel  # noqa: E402
from .definitions.olmo_hybrid import OlmoHybridQModel  # noqa: E402
from .definitions.olmoe import OlmoeQModel  # noqa: E402
from .definitions.openvla import OpenVLAQModel  # noqa: E402
from .definitions.opt import OptQModel  # noqa: E402
from .definitions.ouro import OuroQModel  # noqa: E402
from .definitions.iquestloopcoder import IQuestLoopCoderQModel  # noqa: E402
from .definitions.iquest_q1 import IQuestQ1QModel  # noqa: E402
from .definitions.ovis import OvisQModel  # noqa: E402
from .definitions.ovis2 import Ovis2QModel  # noqa: E402
from .definitions.ovis2_5 import Ovis2_5QModel  # noqa: E402
from .definitions.ovis2_6_moe import Ovis2_6_MoeQModel  # noqa: E402
from .definitions.ovis2_6_moe import Ovis2_6_NextQModel  # noqa: E402
from .definitions.paddleocr_vl import PaddleOCRVLQModel  # noqa: E402
from .definitions.pangu_alpha import PanguAlphaQModel  # noqa: E402
from .definitions.phi import PhiQModel  # noqa: E402
from .definitions.phi3 import Phi3QModel, PhiMoEGPTQForCausalLM  # noqa: E402
from .definitions.phi3_v import Phi3VQModel  # noqa: E402
from .definitions.phi3small import Phi3SmallQModel  # noqa: E402
from .definitions.phi4 import Phi4MMGPTQ  # noqa: E402
from .definitions.plamo3 import Plamo3QModel  # noqa: E402
from .definitions.qwen import QwenQModel  # noqa: E402
from .definitions.qwen2 import Qwen2QModel  # noqa: E402
from .definitions.qwen2_5_omni import Qwen2_5_OmniGPTQ
from .definitions.qwen2_5_vl import Qwen2_5_VLQModel, Qwen2_5_VLTextQModel  # noqa: E402
from .definitions.qwen2_audio import Qwen2AudioGPTQ  # noqa: E402
from .definitions.qwen2_moe import Qwen2MoeQModel  # noqa: E402
from .definitions.qwen2_vl import Qwen2VLQModel, Qwen2VLTextQModel  # noqa: E402
from .definitions.qwen3 import Qwen3QModel  # noqa: E402
from .definitions.qwen3_moe import Qwen3MoeQModel  # noqa: E402
from .definitions.qwen3_next import Qwen3NextGPTQ  # noqa: E402
from .definitions.qwen3_omni_moe import Qwen3OmniMoeGPTQ
from .definitions.qwen3_vl import Qwen3_VLQModel, Qwen3_VL_MoeQModel
from .definitions.qwen_drive import QwenDriveQModel  # noqa: E402
from .definitions.qwen4 import (  # noqa: E402
    Qwen4MoeQModel,
    Qwen4MoeTextQModel,
    Qwen4QModel,
    Qwen4TextQModel,
    is_qwen4_text_only_config,
)
from .definitions.qwen4_exp import Qwen4ExpQModel, Qwen4ExpTextQModel  # noqa: E402
from .definitions.rw import FalconQModel, RwgQModel  # noqa: E402
from .definitions.sensenova_loop import SenseNovaLoopQModel  # noqa: E402
from .definitions.solar_open import SolarOpenQModel  # noqa: E402
from .definitions.solar_open2 import SolarOpen2QModel  # noqa: E402
from .definitions.smolvlm import SmolVLMQModel  # noqa: E402
from .definitions.spark2_5 import Spark2_5QModel  # noqa: E402
from .definitions.starcoder2 import Starcoder2QModel  # noqa: E402
from .definitions.step3p5 import Step3p5QModel  # noqa: E402
from .definitions.step3p7 import Step3p7QModel  # noqa: E402
from .definitions.step5 import Step5TextQModel, Step5VLQModel  # noqa: E402
from .definitions.step_robotics import StepRoboticsQModel  # noqa: E402
from .definitions.led import LEDQModel, LEDQuestionAnsweringQModel  # noqa: E402
from .definitions.pegasus_x import PegasusXQModel  # noqa: E402
from .definitions.longt5 import LongT5FeaturesQModel, LongT5QModel  # noqa: E402
from .definitions.t5_qa import T5QuestionAnsweringQModel  # noqa: E402
from .definitions.m2m100 import M2M100QModel  # noqa: E402
from .definitions.switch_transformers import SwitchTransformersFeaturesQModel, SwitchTransformersQModel  # noqa: E402
from .definitions.t5 import MT5QModel, T5EncoderQModel, T5SequenceClassificationQModel, T5QModel, UMT5QModel  # noqa: E402
from .definitions.udop import UdopQModel, udop_definition  # noqa: E402
from .definitions.t5_token import T5TokenQModel  # noqa: E402
from .definitions.telechat2 import TeleChat2QModel
from .definitions.unlimited_ocr import UnlimitedOCRQModel  # noqa: E402
from .definitions.vits import VitsQModel  # noqa: E402
from .definitions.voxtral import VoxtralGPTQ  # noqa: E402
from .definitions.vibevoice_asr import VibeVoiceAsrQModel  # noqa: E402
from .definitions.audioflamingo3 import AudioFlamingo3QModel  # noqa: E402
from .definitions.musicflamingo import MusicFlamingoQModel  # noqa: E402
from .definitions.voxtral_realtime import VoxtralRealtimeQModel  # noqa: E402
from .definitions.xing4_0 import Xing4_0QModel  # noqa: E402
from .definitions.xverse import XverseQModel  # noqa: E402
from .definitions.zamba import ZambaQModel  # noqa: E402
from .definitions.zamba2 import Zamba2QModel  # noqa: E402


from .definitions.qwen3_5 import Qwen3_5QModel  # noqa: E402
from .definitions.qwen3_5_moe import Qwen3_5_MoeQModel  # noqa: E402
from .definitions.qwen3_5_moe_text import Qwen3_5_MoeTextQModel  # noqa: E402
from .definitions.qwen3_5_text import Qwen3_5TextQModel  # noqa: E402
from .definitions.zdtaichu5 import ZDTaichu5QModel  # noqa: E402
from .definitions.aria import AriaQModel  # noqa: E402
from .definitions.aria_text import AriaTextQModel  # noqa: E402
from .definitions.bamba import BambaQModel  # noqa: E402
from .definitions.albert import AlbertQModel, albert_definition  # noqa: E402
from .definitions.beam import BeamQModel  # noqa: E402
from .definitions.bert import bert_definition  # noqa: E402
from .definitions.distilbert import DistilBertQModel, distilbert_definition  # noqa: E402
from .definitions.bert_decoders import (  # noqa: E402
    BertDecoderQModel,
    BertGenerationQModel,
    BigBirdDecoderQModel,
    CamembertDecoderQModel,
    Data2VecTextDecoderQModel,
    ElectraDecoderQModel,
    ErnieDecoderQModel,
    MegatronBertDecoderQModel,
    RemBertDecoderQModel,
    RoCBertDecoderQModel,
    RoFormerDecoderQModel,
    RobertaDecoderQModel,
    RobertaPreLayerNormDecoderQModel,
    XLMRobertaDecoderQModel,
    XLMRobertaXLDecoderQModel,
    XmodDecoderQModel,
)
from .definitions.electra import electra_definition  # noqa: E402
from .definitions.biogpt import BioGptQModel, biogpt_definition  # noqa: E402
from .definitions.blt import BltQModel  # noqa: E402
from .definitions.cpmant import CpmAntQModel  # noqa: E402
from .definitions.ctrl import CTRLClassificationQModel, CTRLQModel  # noqa: E402
from .definitions.cwm import CwmQModel  # noqa: E402
from .definitions.decoder_variants import (  # noqa: E402
    AXK1QModel,
    ArceeQModel,
    HyperCLOVAXQModel,
    Kolibri1QModel,
    MinistralQModel,
    NemotronQModel,
    VaultGemmaQModel,
    YoutuQModel,
)
from .definitions.differential import BitNetQModel, DiffLlamaQModel  # noqa: E402
from .definitions.doge import DogeQModel  # noqa: E402
from .definitions.emu3 import Emu3DecoderQModel  # noqa: E402
from .definitions.exaone_moe import ExaoneMoeQModel  # noqa: E402
from .definitions.flex_olmo import FlexOlmoQModel  # noqa: E402
from .definitions.fuyu import FuyuQModel  # noqa: E402
from .definitions.git import GitQModel  # noqa: E402
from .definitions.blip import BlipFeaturesQModel, BlipQModel, BlipRetrievalQModel, BlipTextQModel, BlipVisionQModel, BlipVQAQModel  # noqa: E402
from .definitions.kosmos2 import Kosmos2QModel  # noqa: E402
from .definitions.kosmos25 import Kosmos25QModel  # noqa: E402
from .definitions.florence2 import Florence2FeaturesQModel, Florence2QModel  # noqa: E402
from .definitions.fastvlm import FastVlmQModel  # noqa: E402
from .definitions.pp_chart2table import PPChart2TableQModel  # noqa: E402
from .definitions.pp_formulanet import PPFormulaNetQModel  # noqa: E402
from .definitions.ast import ASTFeaturesQModel, ASTQModel  # noqa: E402
from .definitions.swin2sr import Swin2SRFeaturesQModel, Swin2SRQModel  # noqa: E402
from .definitions.swinv2 import Swinv2QModel, swinv2_definition  # noqa: E402
from .definitions.focalnet import FocalNetBackboneQModel, FocalNetFeaturesQModel, FocalNetMaskedQModel, FocalNetQModel  # noqa: E402
from .definitions.superglue import SuperGlueQModel  # noqa: E402
from .definitions.lightglue import LightGlueQModel  # noqa: E402
from .definitions.swiftformer import SwiftFormerFeaturesQModel, SwiftFormerQModel  # noqa: E402
from .definitions.convnext import ConvNextBackboneQModel, ConvNextV2BackboneQModel  # noqa: E402
from .definitions.convnext import ConvNextFeaturesQModel, ConvNextQModel, ConvNextV2FeaturesQModel, ConvNextV2QModel  # noqa: E402
from .definitions.hiera import HieraQModel, hiera_definition  # noqa: E402
from .definitions.sam import SamHQQModel, SamHQVisionQModel, SamQModel, SamVisionQModel  # noqa: E402
from .definitions.sam2 import Sam2QModel, Sam2VisionQModel  # noqa: E402
from .definitions.seggpt import SegGptFeaturesQModel, SegGptQModel  # noqa: E402
from .definitions.vitmatte import VitMatteQModel  # noqa: E402
from .definitions.vitpose import VitPoseBackboneQModel, VitPoseQModel  # noqa: E402
from .definitions.mobilevit import MobileViTQModel, mobilevit_definition  # noqa: E402
from .definitions.levit import LevitQModel, levit_definition  # noqa: E402
from .definitions.cvt import CvtFeaturesQModel, CvtQModel  # noqa: E402
from .definitions.maskformer import MaskFormerFeaturesQModel, MaskFormerQModel  # noqa: E402
from .definitions.mask2former import Mask2FormerFeaturesQModel, Mask2FormerQModel  # noqa: E402
from .definitions.swin import SwinQModel, swin_definition  # noqa: E402
from .definitions.beit import BeitQModel, beit_definition  # noqa: E402
from .definitions.data2vec_vision import Data2VecVisionQModel, data2vec_vision_definition  # noqa: E402
from .definitions.deit import DeiTFeaturesQModel, DeiTMaskedQModel, DeiTQModel, DeiTSingleHeadQModel  # noqa: E402
from .definitions.videomae import VideoMAEQModel, videomae_definition  # noqa: E402
from .definitions.vivit import VivitQModel, vivit_definition  # noqa: E402
from .definitions.timesformer import TimesformerFeaturesQModel, TimesformerQModel  # noqa: E402
from .definitions.vit_mae import ViTMAEFeaturesQModel, ViTMAEQModel  # noqa: E402
from .definitions.clip import CLIPImageClassificationQModel, CLIPQModel, CLIPTextProjectionQModel, CLIPTextQModel, CLIPVisionFeaturesQModel, CLIPVisionQModel  # noqa: E402
from .definitions.xclip import XCLIPQModel, XCLIPTextQModel, XCLIPVisionQModel  # noqa: E402
from .definitions.flava import FlavaImageQModel, FlavaMultimodalQModel, FlavaQModel, FlavaTextQModel  # noqa: E402
from .definitions.altclip import AltCLIPQModel, AltCLIPTextQModel, AltCLIPVisionQModel  # noqa: E402
from .definitions.chinese_clip import ChineseCLIPQModel, ChineseCLIPTextQModel, ChineseCLIPVisionQModel  # noqa: E402
from .definitions.clap import ClapAudioProjectionQModel, ClapAudioQModel, ClapQModel, ClapTextProjectionQModel, ClapTextQModel  # noqa: E402
from .definitions.layoutlm import LayoutLMMaskedQModel, LayoutLMQModel, LayoutLMQuestionAnsweringQModel, LayoutLMSequenceQModel, LayoutLMTokenQModel  # noqa: E402
from .definitions.lxmert import LxmertFeaturesQModel, LxmertPreTrainingQModel, LxmertQModel  # noqa: E402
from .definitions.visual_bert import (  # noqa: E402
    VisualBertFeaturesQModel,
    VisualBertMultipleChoiceQModel,
    VisualBertPreTrainingQModel,
    VisualBertQModel,
    VisualBertReasoningQModel,
)
from .definitions.layoutlmv3 import (  # noqa: E402
    LayoutLMv3QAModel,
    LayoutLMv3QModel,
    LayoutLMv3SequenceQModel,
    LayoutLMv3TokenQModel,
)
from .definitions.bridgetower import BridgeTowerQModel, bridgetower_definition  # noqa: E402
from .definitions.vilt import ViltFeaturesQModel, ViltPairQModel, ViltQModel, ViltRetrievalQModel  # noqa: E402
from .definitions.groupvit import GroupViTQModel, GroupViTTextQModel, GroupViTVisionQModel  # noqa: E402
from .definitions.clipseg import CLIPSegFeaturesQModel, CLIPSegQModel, CLIPSegTextQModel, CLIPSegVisionQModel  # noqa: E402
from .definitions.siglip import SiglipClassificationQModel, SiglipQModel, SiglipTextQModel, SiglipVisionQModel  # noqa: E402
from .definitions.siglip2 import Siglip2ClassificationQModel, Siglip2QModel, Siglip2TextQModel, Siglip2VisionQModel  # noqa: E402
from .definitions.vit import ViTMaskedQModel, ViTQModel  # noqa: E402
from .definitions.vit_hybrid import ViTHybridFeaturesQModel, ViTHybridQModel  # noqa: E402
from .definitions.ijepa import IJepaQModel  # noqa: E402
from .definitions.vit_msn import ViTFeaturesQModel, ViTMSNQModel, vit_msn_definition  # noqa: E402
from .definitions.vjepa2 import VJEPA2QModel  # noqa: E402
from .definitions.pvt import PvtQModel, pvt_definition  # noqa: E402
from .definitions.pvt_v2 import PvtV2QModel, pvt_v2_definition  # noqa: E402
from .definitions.glpn import GLPNQModel, glpn_definition  # noqa: E402
from .definitions.segformer import SegformerQModel, segformer_definition  # noqa: E402
from .definitions.upernet import UperNetQModel  # noqa: E402
from .definitions.depth_anything import DepthAnythingQModel  # noqa: E402
from .definitions.dpt import DPTQModel, dpt_definition  # noqa: E402
from .definitions.zoedepth import ZoeDepthQModel  # noqa: E402
from .definitions.dinov2 import Dinov2QModel, Dinov2WithRegistersQModel, dinov2_definition  # noqa: E402
from .definitions.dinov3_vit import DINOv3ViTBackboneQModel, DINOv3ViTQModel  # noqa: E402
from .definitions.dinov3_convnext import DINOv3ConvNextBackboneQModel, DINOv3ConvNextQModel  # noqa: E402
from .definitions.pp_ocrv5_mobile_rec import PPOCRV5MobileRecQModel  # noqa: E402
from .definitions.pp_ocrv5_server_rec import PPOCRV5ServerRecQModel  # noqa: E402
from .definitions.pp_ocrv6_rec import PPOCRV6SmallRecQModel, PPOCRV6TinyRecQModel  # noqa: E402
from .definitions.blip2 import Blip2QModel  # noqa: E402
from .definitions.instructblip import InstructBlipFeaturesQModel, InstructBlipQModel, InstructBlipVideoQModel  # noqa: E402
from .definitions.gpt_neox_japanese import GPTNeoXJapaneseQModel  # noqa: E402
from .definitions.granitemoeshared import GraniteMoeSharedQModel  # noqa: E402
from .definitions.hy_v4 import HYV4QModel  # noqa: E402
from .definitions.jais2 import Jais2QModel  # noqa: E402
from .definitions.jetmoe import JetMoeQModel  # noqa: E402
from .definitions.mamba_ssm import Mamba2QModel, MambaQModel  # noqa: E402
from .definitions.mellum import MellumQModel  # noqa: E402
from .definitions.modernbert_decoder import ModernBertDecoderQModel, modernbert_decoder_definition  # noqa: E402
from .definitions.roberta_prelayernorm import roberta_prelayernorm_definition  # noqa: E402
from .definitions.roformer import roformer_definition  # noqa: E402
from .definitions.moshi import MoshiQModel  # noqa: E402
from .definitions.moonshine import MoonshineQModel  # noqa: E402
from .definitions.moonshine_streaming import MoonshineStreamingQModel  # noqa: E402
from .definitions.canary import CanaryQModel  # noqa: E402
from .definitions.speech_to_text import Speech2TextQModel  # noqa: E402
from .definitions.seamless_m4t import SeamlessM4TQModel, SeamlessM4TTextQModel  # noqa: E402
from .definitions.seamless_m4t_v2 import SeamlessM4Tv2QModel, SeamlessM4Tv2TextQModel  # noqa: E402
from .definitions.speecht5 import SpeechT5QModel  # noqa: E402
from .definitions.data2vec_audio import Data2VecAudioCTCQModel, data2vec_audio_definition  # noqa: E402
from .definitions.unispeech_sat import UniSpeechSatCTCQModel, unispeech_sat_definition  # noqa: E402
from .definitions.hubert import HubertCTCQModel, hubert_definition  # noqa: E402
from .definitions.unispeech import UniSpeechCTCQModel, unispeech_definition  # noqa: E402
from .definitions.sew import SEWCTCQModel, sew_definition  # noqa: E402
from .definitions.sew_d import SEWDCTCQModel, sewd_definition  # noqa: E402
from .definitions.wavlm import WavLMCTCQModel, wavlm_definition  # noqa: E402
from .definitions.wav2vec2 import Wav2Vec2CTCQModel, wav2vec2_definition  # noqa: E402
from .definitions.fun_asr_nano import FunAsrNanoQModel  # noqa: E402
from .definitions.granite_speech5 import GraniteSpeech5CTCQModel  # noqa: E402
from .definitions.lasr import LasrCTCQModel  # noqa: E402
from .definitions.wav2vec2_bert import Wav2Vec2BertCTCQModel, wav2vec2_bert_definition  # noqa: E402
from .definitions.wav2vec2_conformer import Wav2Vec2ConformerCTCQModel  # noqa: E402
from .definitions.moss_transcribe_diarize import MossTranscribeDiarizeQModel  # noqa: E402
from .definitions.musicgen import (  # noqa: E402
    MusicgenCompositeQModel,
    MusicgenMelodyCompositeQModel,
    MusicgenMelodyQModel,
    MusicgenQModel,
)
from .definitions.nanochat import NanoChatQModel  # noqa: E402
from .definitions.native_media_decoders import GotOcr2QModel, Phi4MultimodalQModel  # noqa: E402
from .definitions.openai_gpt import OpenAIGPTClassificationQModel, OpenAIGPTQModel  # noqa: E402
from .definitions.persimmon import PersimmonClassificationQModel, PersimmonQModel, PersimmonTokenClassificationQModel  # noqa: E402
from .definitions.prophetnet import ProphetNetQModel  # noqa: E402
from .definitions.recurrent_gemma import RecurrentGemmaQModel  # noqa: E402
from .definitions.reformer_masked import ReformerMaskedQModel  # noqa: E402
from .definitions.reformer import ReformerQModel, ReformerSequenceClassificationQModel  # noqa: E402
from .definitions.reformer_qa import ReformerQuestionAnsweringQModel  # noqa: E402
from .definitions.roberta import roberta_definition  # noqa: E402
from .definitions.rwkv import RwkvQModel  # noqa: E402
from .definitions.deformable_detr import DeformableDetrFeaturesQModel, DeformableDetrQModel  # noqa: E402
from .definitions.conditional_detr import ConditionalDetrFeaturesQModel, ConditionalDetrQModel  # noqa: E402
from .definitions.rf_detr import RfDetrQModel, rf_detr_definition  # noqa: E402
from .definitions.lw_detr import LwDetrQModel  # noqa: E402
from .definitions.dab_detr import DabDetrQModel  # noqa: E402
from .definitions.detr import DetrQModel, TableTransformerQModel, detr_definition  # noqa: E402
from .definitions.pp_doclayout_v2 import PPDocLayoutV2FeaturesQModel, PPDocLayoutV2QModel  # noqa: E402
from .definitions.pp_doclayout_v3 import PPDocLayoutV3FeaturesQModel, PPDocLayoutV3QModel  # noqa: E402
from .definitions.pp_doclayout_v4 import PPDocLayoutV4FeaturesQModel, PPDocLayoutV4QModel  # noqa: E402
from .definitions.rt_detr_v2 import RTDetrQModel, RTDetrV2FeaturesQModel, RTDetrV2QModel  # noqa: E402
from .definitions.owlvit import OwlViTDualQModel, OwlViTQModel, OwlViTTextQModel, OwlViTVisionQModel  # noqa: E402
from .definitions.owlv2 import Owlv2DualQModel, Owlv2QModel, Owlv2TextQModel, Owlv2VisionQModel  # noqa: E402
from .definitions.yolos import YolosFeaturesQModel, YolosQModel  # noqa: E402
from .definitions.d_fine import DFineFeaturesQModel, DFineQModel  # noqa: E402
from .definitions.deimv2 import Deimv2FeaturesQModel, Deimv2QModel  # noqa: E402
from .definitions.fsmt import FSMTQModel
from .definitions.marian import marian_definition
from .definitions.mbart import mbart_definition
from .definitions.megatron_bert import megatron_bert_definition
from .definitions.seq_decoders import (  # noqa: E402
    BartQModel,
    BigBirdPegasusQModel,
    BlenderbotQModel,
    BlenderbotSmallQModel,
    MBartQModel,
    MarianQModel,
    MvpQModel,
    PLBartQModel,
    PegasusQModel,
    TrOCRQModel,
    WhisperDecoderQModel,
    whisper_definition,
)
from .definitions.text_backbones import (  # noqa: E402
    CohereCompassTextQModel,
    Dots3NoteTextQModel,
    Inkling2LoopTextQModel,
    Inkling2TextQModel,
    InklingTextQModel,
    MiniMaxM3VLTextQModel,
)
from .definitions.xglm import XGLMQModel  # noqa: E402
from .definitions.xlm_causal import XLMDecoderQModel  # noqa: E402
from .definitions.xlnet_decoder import XLNetDecoderQModel  # noqa: E402
from .definitions.xlstm import xLSTMQModel  # noqa: E402
from .definitions.zaya import ZayaQModel  # noqa: E402


if _TYPE_CHECKING:
    from ..nn_modules.qlinear.torch import TorchLinear as TorchLinear


def __getattr__(name: str):
    if name == "TorchLinear":
        from ..nn_modules.qlinear.torch import TorchLinear

        globals()[name] = TorchLinear
        return TorchLinear
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | {"TorchLinear"})


MODEL_MAP = {
    "arcee": ArceeQModel,
    "aria": AriaQModel,
    "aria_text": AriaTextQModel,
    "axk1": AXK1QModel,
    "bamba": BambaQModel,
    "bart": BartQModel,
    "albert": AlbertQModel,
    "beam": BeamQModel,
    "bert": BertDecoderQModel,
    "bert-generation": BertGenerationQModel,
    "big_bird": BigBirdDecoderQModel,
    "bigbird_pegasus": BigBirdPegasusQModel,
    "biogpt": BioGptQModel,
    "bitnet": BitNetQModel,
    "blenderbot": BlenderbotQModel,
    "blenderbot-small": BlenderbotSmallQModel,
    "blt": BltQModel,
    "camembert": CamembertDecoderQModel,
    "cohere_compass_text": CohereCompassTextQModel,
    "cpmant": CpmAntQModel,
    "ctrl": CTRLQModel,
    "cwm": CwmQModel,
    "data2vec-text": Data2VecTextDecoderQModel,
    "distilbert": DistilBertQModel,
    "diffllama": DiffLlamaQModel,
    "doge": DogeQModel,
    "dots3_note_text": Dots3NoteTextQModel,
    "electra": ElectraDecoderQModel,
    "Emu3": Emu3DecoderQModel,
    "emu3_text_model": Emu3DecoderQModel,
    "ernie": ErnieDecoderQModel,
    "exaone_moe": ExaoneMoeQModel,
    "flex_olmo": FlexOlmoQModel,
    "fuyu": FuyuQModel,
    "git": GitQModel,
    "blip": BlipQModel,
    "blip_text_model": BlipTextQModel,
    "blip_vision_model": BlipVisionQModel,
    "kosmos-2": Kosmos2QModel,
    "kosmos-2.5": Kosmos25QModel,
    "florence2": Florence2QModel,
    "pp_chart2table": PPChart2TableQModel,
    "fast_vlm": FastVlmQModel,
    "pp_formulanet": PPFormulaNetQModel,
    "audio-spectrogram-transformer": ASTQModel,
    "swin2sr": Swin2SRQModel,
    "swinv2": Swinv2QModel,
    "focalnet": FocalNetQModel,
    "convnext": ConvNextQModel,
    "superglue": SuperGlueQModel,
    "lightglue": LightGlueQModel,
    "swiftformer": SwiftFormerQModel,
    "convnextv2": ConvNextV2QModel,
    "hiera": HieraQModel,
    "sam": SamQModel,
    "sam_vision_model": SamVisionQModel,
    "sam_hq": SamHQQModel,
    "sam_hq_vision_model": SamHQVisionQModel,
    "sam2_video": Sam2QModel,
    "sam2_vision_model": Sam2VisionQModel,
    "seggpt": SegGptQModel,
    "vitmatte": VitMatteQModel,
    "vitpose": VitPoseQModel,
    "vitpose_backbone": VitPoseBackboneQModel,
    "mobilevit": MobileViTQModel,
    "levit": LevitQModel,
    "cvt": CvtQModel,
    "maskformer": MaskFormerQModel,
    "mask2former": Mask2FormerQModel,
    "swin": SwinQModel,
    "beit": BeitQModel,
    "data2vec-vision": Data2VecVisionQModel,
    "deit": DeiTQModel,
    "videomae": VideoMAEQModel,
    "vivit": VivitQModel,
    "timesformer": TimesformerQModel,
    "vit_mae": ViTMAEQModel,
    "clip": CLIPQModel,
    "clip_text_model": CLIPTextQModel,
    "clip_vision_model": CLIPVisionQModel,
    "xclip": XCLIPQModel,
    "xclip_vision_model": XCLIPVisionQModel,
    "xclip_text_model": XCLIPTextQModel,
    "flava": FlavaQModel,
    "flava_image_model": FlavaImageQModel,
    "flava_text_model": FlavaTextQModel,
    "flava_multimodal_model": FlavaMultimodalQModel,
    "altclip": AltCLIPQModel,
    "altclip_text_model": AltCLIPTextQModel,
    "altclip_vision_model": AltCLIPVisionQModel,
    "chinese_clip": ChineseCLIPQModel,
    "chinese_clip_text_model": ChineseCLIPTextQModel,
    "chinese_clip_vision_model": ChineseCLIPVisionQModel,
    "clap": ClapQModel,
    "clap_audio_model": ClapAudioQModel,
    "clap_text_model": ClapTextQModel,
    "layoutlm": LayoutLMQModel,
    "lxmert": LxmertQModel,
    "layoutlmv3": LayoutLMv3QModel,
    "visual_bert": VisualBertQModel,
    "bridgetower": BridgeTowerQModel,
    "vilt": ViltQModel,
    "groupvit": GroupViTQModel,
    "groupvit_text_model": GroupViTTextQModel,
    "groupvit_vision_model": GroupViTVisionQModel,
    "clipseg": CLIPSegQModel,
    "clipseg_vision_model": CLIPSegVisionQModel,
    "clipseg_text_model": CLIPSegTextQModel,
    "siglip": SiglipQModel,
    "siglip_text_model": SiglipTextQModel,
    "siglip_vision_model": SiglipVisionQModel,
    "siglip2": Siglip2QModel,
    "siglip2_text_model": Siglip2TextQModel,
    "siglip2_vision_model": Siglip2VisionQModel,
    "vit": ViTQModel,
    "vit-hybrid": ViTHybridQModel,
    "ijepa": IJepaQModel,
    "vit_msn": ViTMSNQModel,
    "vjepa2": VJEPA2QModel,
    "pvt": PvtQModel,
    "pvt_v2": PvtV2QModel,
    "glpn": GLPNQModel,
    "segformer": SegformerQModel,
    "upernet": UperNetQModel,
    "depth_anything": DepthAnythingQModel,
    "dpt": DPTQModel,
    "zoedepth": ZoeDepthQModel,
    "dinov2": Dinov2QModel,
    "dinov2_with_registers": Dinov2WithRegistersQModel,
    "dinov3_vit": DINOv3ViTQModel,
    "dinov3_convnext": DINOv3ConvNextQModel,
    "pp_ocrv5_mobile_rec": PPOCRV5MobileRecQModel,
    "pp_ocrv5_server_rec": PPOCRV5ServerRecQModel,
    "pp_ocrv6_small_rec": PPOCRV6SmallRecQModel,
    "pp_ocrv6_tiny_rec": PPOCRV6TinyRecQModel,
    "blip-2": Blip2QModel,
    "instructblip": InstructBlipQModel,
    "instructblipvideo": InstructBlipVideoQModel,
    "got_ocr2": GotOcr2QModel,
    "gpt-sw3": GPT2QModel,
    "gpt_neox_japanese": GPTNeoXJapaneseQModel,
    "granitemoeshared": GraniteMoeSharedQModel,
    "hy_v4": HYV4QModel,
    "hyperclovax": HyperCLOVAXQModel,
    "inkling2_loop_text": Inkling2LoopTextQModel,
    "inkling2_text": Inkling2TextQModel,
    "inkling_text": InklingTextQModel,
    "jais2": Jais2QModel,
    "jetmoe": JetMoeQModel,
    "kolibri1": Kolibri1QModel,
    "mamba": MambaQModel,
    "mamba2": Mamba2QModel,
    "table-transformer": TableTransformerQModel,
    "deformable_detr": DeformableDetrQModel,
    "conditional_detr": ConditionalDetrQModel,
    "rf_detr": RfDetrQModel,
    "lw_detr": LwDetrQModel,
    "dab-detr": DabDetrQModel,
    "detr": DetrQModel,
    "rt_detr": RTDetrQModel,
    "pp_doclayout_v2": PPDocLayoutV2QModel,
    "pp_doclayout_v3": PPDocLayoutV3QModel,
    "pp_doclayout_v4": PPDocLayoutV4QModel,
    "rt_detr_v2": RTDetrV2QModel,
    "owlvit": OwlViTQModel,
    "owlvit_text_model": OwlViTTextQModel,
    "owlvit_vision_model": OwlViTVisionQModel,
    "owlv2": Owlv2QModel,
    "owlv2_text_model": Owlv2TextQModel,
    "owlv2_vision_model": Owlv2VisionQModel,
    "yolos": YolosQModel,
    "d_fine": DFineQModel,
    "deimv2": Deimv2QModel,
    "fsmt": FSMTQModel,
    "marian": MarianQModel,
    "mbart": MBartQModel,
    "megatron-bert": MegatronBertDecoderQModel,
    "mellum": MellumQModel,
    "minimax_m3_vl_text": MiniMaxM3VLTextQModel,
    "ministral": MinistralQModel,
    "modernbert-decoder": ModernBertDecoderQModel,
    "moshi": MoshiQModel,
    "moonshine": MoonshineQModel,
    "moonshine_streaming": MoonshineStreamingQModel,
    "speech_to_text": Speech2TextQModel,
    "canary": CanaryQModel,
    "seamless_m4t": SeamlessM4TQModel,
    "seamless_m4t_v2": SeamlessM4Tv2QModel,
    "speecht5": SpeechT5QModel,
    "data2vec-audio": Data2VecAudioCTCQModel,
    "unispeech-sat": UniSpeechSatCTCQModel,
    "hubert": HubertCTCQModel,
    "unispeech": UniSpeechCTCQModel,
    "wav2vec2": Wav2Vec2CTCQModel,
    "fun_asr_nano": FunAsrNanoQModel,
    "granite_speech5_ctc": GraniteSpeech5CTCQModel,
    "lasr_ctc": LasrCTCQModel,
    "wav2vec2-bert": Wav2Vec2BertCTCQModel,
    "wav2vec2-conformer": Wav2Vec2ConformerCTCQModel,
    "sew": SEWCTCQModel,
    "sew-d": SEWDCTCQModel,
    "wavlm": WavLMCTCQModel,
    "moss_transcribe_diarize": MossTranscribeDiarizeQModel,
    "musicgen": MusicgenCompositeQModel,
    "musicgen_melody": MusicgenMelodyCompositeQModel,
    "musicgen_decoder": MusicgenQModel,
    "musicgen_melody_decoder": MusicgenMelodyQModel,
    "mvp": MvpQModel,
    "nanochat": NanoChatQModel,
    "nemotron": NemotronQModel,
    "openai-gpt": OpenAIGPTQModel,
    "pegasus": PegasusQModel,
    "pegasus_x": PegasusXQModel,
    "persimmon": PersimmonQModel,
    "phi4_multimodal": Phi4MultimodalQModel,
    "plbart": PLBartQModel,
    "plamo3": Plamo3QModel,
    "prophetnet": ProphetNetQModel,
    "recurrent_gemma": RecurrentGemmaQModel,
    "reformer": ReformerQModel,
    "rembert": RemBertDecoderQModel,
    "roberta": RobertaDecoderQModel,
    "roberta-prelayernorm": RobertaPreLayerNormDecoderQModel,
    "roc_bert": RoCBertDecoderQModel,
    "roformer": RoFormerDecoderQModel,
    "rwkv": RwkvQModel,
    "switch_transformers": SwitchTransformersQModel,
    "t5": T5QModel,
    "udop": UdopQModel,
    "mt5": MT5QModel,
    "umt5": UMT5QModel,
    "longt5": LongT5QModel,
    "led": LEDQModel,
    "m2m_100": M2M100QModel,
    "trocr": TrOCRQModel,
    "trocr_vision": TrOCRVisionQModel,
    "vaultgemma": VaultGemmaQModel,
    "whisper": WhisperDecoderQModel,
    "xglm": XGLMQModel,
    "xlm": XLMDecoderQModel,
    "xlm-roberta": XLMRobertaDecoderQModel,
    "xlm-roberta-xl": XLMRobertaXLDecoderQModel,
    "xlnet": XLNetDecoderQModel,
    "xlstm": xLSTMQModel,
    "xmod": XmodDecoderQModel,
    "youtu": YoutuQModel,
    "zaya": ZayaQModel,
    "dots3_note": Dots3NoteQModel,
    "agnes": AgnesQModel,
    "apertus": ApertusQModel,
    "apertus1p5": Apertus1p5QModel,
    "apertus1p5_text": Apertus1p5TextQModel,
    "axk2": AXK2QModel,
    "diffusion_gemma": DiffusionGemmaQModel,
    "dream": DreamQModel,
    "bloom": BloomQModel,
    "brumby": BrumbyQModel,
    "gpt_neo": GptNeoQModel,
    "kimi_k2": DeepSeekV3QModel, # 100% DeepSeekV3QModel clone
    "kimi_k25": KimiK25QModel,
    "kimi_k3": KimiK3QModel,
    "kimi_linear": KimiLinearQModel,
    "kimi_vl": KimiVLQModel,
    "klear": KlearQModel,
    "laguna": LagunaQModel,
    "gpt_neox": GPTNeoXQModel,
    "gptj": GptJQModel,
    "gpt2": GPT2QModel,
    # Decision Transformer wraps a GPT-2 decoder under `encoder` and has no
    # tokenizer; see definitions/decision_transformer.py.
    "decision_transformer": DecisionTransformerQModel,
    "internlm3": InternLM3QModel,
    "iquestcoder": IQuestCoderQModel,
    "param2moe": Param2MoeQModel,
    "sarvam_moe": SarvamMoEQModel,
    "sarvam_mla": SarvamMLAQModel,
    "inkling2": Inkling2QModel,
    "jev": JevQModel,
    "lara_mini": LaraMiniQModel,
    "minicpm5_moe": MiniCPM5MoeQModel,
    "molmo2": Molmo2QModel,
    "molmo3": Molmo3QModel,
    "omniasr": OmniASRQModel,
    "omniasr_ctc": OmniASRCTCQModel,
    "granite_docling": GraniteDoclingQModel,
    "llava_onevision1_5": LlavaOnevision15QModel,
    "kolibri1_1": Kolibri1_1QModel,
    "dory": DoryQModel,
    "ergo": ErgoQModel,
    "sdar": SDARQModel,
    "hy_v4_vl": HYV4VLQModel,
    "llama": LlamaQModel,
    "smollm3": LlamaQModel,  # llama-compatible quantization module tree
    "smolvlm": SmolVLMQModel,
    "llama4": Llama4QModel,
    "llama4_text": Llama4TextQModel,
    "opt": OptQModel,
    "moss": MossQModel,
    "chatglm": ChatGLMQModel,
    "glm": GlmQModel,
    "glm4": GlmQModel,
    "glm4v": Glm4vGPTQ,
    "glm4v_moe": Glm4vMoeQModel,
    "glm4v_moe_text": Glm4vMoeTextQModel,
    "glmasr": GlmASRGPTQ,
    "glm_ocr": GlmOCRGPTQ,
    "glm4_moe": GLM4MoEGPTQ,
    "glm4_moe_lite": Glm4MoeLiteQModel,
    "glm_moe_dsa": GlmMoeDsaQModel,
    "glm5_next": Glm5NextQModel,
    "gpt_bigcode": GptBigCodeQModel,
    "codegen": CodeGenQModel,
    "clover_moe": CloverMoeQModel,
    "cohere": LlamaQModel, # 100% llama clone
    "cohere2": LlamaQModel, # 100% llama clone
    "cohere2_moe": Cohere2MoeQModel,
    "cohere_compass": CohereCompassQModel,
    "refinedWebModel": RwgQModel,
    "refinedWeb": RwgQModel,
    "falcon": FalconQModel,
    "falcon_mamba": FalconMambaQModel,
    "baichuan": BaiChuanQModel,
    "idefics": IdeficsQModel,
    "idefics2": Idefics2QModel,
    "idefics3": Idefics3QModel,
    "internlm": InternLMQModel,
    "internlm2": InternLM2QModel,
    "intern_s2_preview": InternS2PreviewQModel,
    "interns2_mobius": InternS2MobiusQModel,
    "interns1": InternS1QModel,
    "internvl": InternVLQModel,
    "qianfan_ocr": QianfanOCRQModel,
    "internvl_chat": InternVLChatQModel,
    "hrm_text": HrmTextQModel,
    "hunyuan_v1_dense": HunYuanDenseV1QModel,
    "hunyuan_v1_moe": HunYuanMoEV1QModel,
    "hunyuan_vl": HunYuanVLQModel,
    "hy_v3": HYV3QModel,
    "jamba": JambaQModel,
    "k2_horizon": K2HorizonQModel,
    "qwen": QwenQModel,
    "mistral": LlamaQModel, # 100% llama clone
    "yi": LlamaQModel, # 100% llama clone
    "xverse": XverseQModel,
    "xing4_0": Xing4_0QModel,
    "deci": DeciLMQModel,
    "nemotron-nas": DeciLMQModel,
    "stablelm_epoch": LlamaQModel, # 100% llama clone
    "stablelm": LlamaQModel, # 100% llama clone
    "starcoder2": Starcoder2QModel,
    "mixtral": MixtralQModel,
    "qwen2": Qwen2QModel,
    "qwen3": Qwen3QModel,
    "qwen_drive": QwenDriveQModel,
    "longllama": LlamaQModel,  # 100% llama clone
    "gemma": LlamaQModel, # 100% llama clone
    "gemma2": Gemma2QModel,
    "gemma3_text": Gemma3QModel,
    "gemma3": Gemma3ForConditionalGenerationGPTQ,
    "gemma3n_text": Gemma3nTextQModel,
    "gemma3n": Gemma3nForConditionalGenerationGPTQ,
    "gemma4_text": Gemma4TextQModel,
    "gemma4_assistant": Gemma4AssistantQModel,
    "gemma4_unified_assistant": Gemma4UnifiedAssistantQModel,
    "gemma4": Gemma4ForConditionalGenerationGPTQ,
    "gemma4_unified_text": Gemma4UnifiedTextQModel,
    "gemma4_unified": Gemma4UnifiedForConditionalGenerationGPTQ,
    "gigachat3_5": GigaChat35QModel,
    "gigachat4": GigaChat4QModel,
    "phi": PhiQModel,
    "phi3": Phi3QModel,
    "phi3_v": Phi3VQModel,
    "phi3small": Phi3SmallQModel,
    "phi4mm": Phi4MMGPTQ,
    "phimoe": PhiMoEGPTQForCausalLM,
    "mpt": MptQModel,
    "minicpm": MiniCPMGPTQ,
    "minicpm3": MiniCpm3QModel,
    "minicpm_sala": MiniCPMSALAQModel,
    "minicpmo": MiniCPMOQModel,
    "minicpmv": MiniCPMVQModel,
    "minicpm_ocr": MiniCPMOcrQModel,
    "minicpmv4_6": MiniCPMV4_6QModel,
    "minicpmv4_7": MiniCPMV4_7QModel,
    "minimax": MiniMaxQModel,
    "minimax_m2": MiniMaxM2GPTQ,
    "minimax_m3_vl": MiniMaxM3VLGPTQ,
    "muse_glimmer": MuseGlimmerQModel,
    "nanbeige": NanbeigeQModel,
    "ministral3": Ministral3GPTQ,
    "qwen2_moe": Qwen2MoeQModel,
    "qwen3_moe": Qwen3MoeQModel,
    "qwen3_next": Qwen3NextGPTQ,
    "qwen2_vl": Qwen2VLQModel,
    "qwen2_vl_text": Qwen2VLTextQModel,
    "qwen2_5_vl": Qwen2_5_VLQModel,
    "qwen2_5_vl_text": Qwen2_5_VLTextQModel,
    "qwen2_5_omni": Qwen2_5_OmniGPTQ,
    "qwen2_audio": Qwen2AudioGPTQ,
    "qwen3_omni_moe": Qwen3OmniMoeGPTQ,
    "qwen3_vl": Qwen3_VLQModel,
    "qwen3_vl_moe": Qwen3_VL_MoeQModel,
    "qwen4_exp": Qwen4ExpQModel,
    "qwen4_exp_text": Qwen4ExpTextQModel,
    "qwen4": Qwen4QModel,
    "qwen4_text": Qwen4TextQModel,
    "qwen4_moe": Qwen4MoeQModel,
    "qwen4_moe_text": Qwen4MoeTextQModel,
    "qwen4_dense": Qwen4QModel,
    "qwen4_dense_text": Qwen4TextQModel,
    "qwen4moe": Qwen4MoeQModel,
    "qwen4dense": Qwen4QModel,
    "dbrx": DbrxQModel,
    "deepseek_v2": DeepSeekV2QModel,
    "deepseek_v3": DeepSeekV3QModel,
    "deepseek_v32": DeepSeekV32QModel,
    "raon1_mini": Raon1MiniQModel,
    "flint": FlintQModel,
    "ricursive": RicursiveQModel,
    "deepseek_v4": DeepSeekV4QModel,
    "deepseek_v41": DeepSeekV41FlashQModel,
    "deepseek_ocr2": DeepSeekOCR2QModel,
    "deepseek_vl": DeepSeekVLQModel,
    "deepseek_vl_hybrid": DeepSeekVLHybridQModel,
    "janus": JanusQModel,
    "deepseek_vl_v2": DeepSeekVLV2QModel,
    "dots_ocr": DotsOCRQModel,
    "dots1": Dots1QModel,
    "exaone": ExaOneQModel,
    "exaone4": Exaone4QModel,
    "exaone4_5": Exaone4_5QModel,
    "exaone4_5_text": Exaone4QModel,
    "grinmoe": GrinMoeQModel,
    "mllama": MLlamaQModel,
    "mllama_text_model": MLlamaTextQModel,
    "marin": Qwen3QModel,
    "mage_vl": MageVLQModel,
    "granite": LlamaQModel, # 100% llama clone
    "granite_swa": GraniteSWAQModel,
    "granite4_vision": Granite4VisionQModel,
    "granite_speech": GraniteSpeechQModel,
    "granite_speech_plus": GraniteSpeechPlusQModel,
    "granitemoe": GraniteMoeQModel,
    "granitemoehybrid": GraniteMoeHybridQModel,
    "granitemoe_swa": GraniteMoeSWAQModel,
    "mobilellm": MobileLLMQModel,
    "hymba": HymbaQModel,
    "olmo": LlamaQModel, # 100% llama clone (OlmoModel == LlamaModel module layout)
    "olmo2": Olmo2QModel,
    "olmo3": Olmo3QModel,
    "olmo_hybrid": OlmoHybridQModel,
    "helium": LlamaQModel, # 100% llama clone (HeliumModel == LlamaModel module layout)
    "olmoe": OlmoeQModel,
    "openvla": OpenVLAQModel,
    "ouro": OuroQModel,
    "iquestloopcoder": IQuestLoopCoderQModel,
    "iquest_q1": IQuestQ1QModel,
    "ovis": OvisQModel,
    "ovis2": Ovis2QModel,
    "ovis2_5": Ovis2_5QModel,
    "ovis2_6_moe": Ovis2_6_MoeQModel,
    "ovis2_6_next": Ovis2_6_NextQModel,
    "paddleocr_vl": PaddleOCRVLQModel,
    "telechat": TeleChat2QModel,
    "instella": InstellaQModel,
    "inkling_mm_model": InklingMMQModel,
    "inkling2_loop": Inkling2LoopQModel,
    "mimo": MimoQModel,
    "mimo_v2": MimoV2QModel,
    "mimo_v2_flash": MimoV2FlashQModel,
    "falcon_h1": FalconH1QModel,
    "zamba": ZambaQModel,
    "zamba2": Zamba2QModel,
    "gpt_pangu": PanguAlphaQModel,
    "ernie4_5": Ernie4_5QModel,
    "ernie4_5_moe": Ernie4_5_MoeQModel,
    "ernie4_5_moe_vl": Ernie4_5_VLMoeQModel, # Backward Compatibility alias
    "ernie4_5_vl_moe": Ernie4_5_VLMoeQModel,
    "ernie5_5_moe": Ernie5_5QModel,
    "seed_oss": LlamaQModel, # 100% llama clone
    "solar_open": SolarOpenQModel,
    "solar_open2": SolarOpen2QModel,
    "spark2_5": Spark2_5QModel,
    "sensenova_loop": SenseNovaLoopQModel,
    "gpt_oss": GPTOSSGPTQ,
    "longcat_flash": LongCatFlashQModel,
    "locateanything": LocateAnythingQModel,
    "llava": LlavaQModel,
    "llava_next": LlavaNextQModel,
    "llava_next_video": LlavaNextVideoQModel,
    "video_llava": VideoLlavaQModel,
    "video_llama_3": VideoLlama3QModel,
    "hyperclovax_vision_v2": HyperCLOVAXVisionV2QModel,
    "vipllava": VipLlavaQModel,
    "llava_onevision": LlavaOnevisionQModel,
    "llava_qwen2": LlavaQwen2QModel,
    "nemotron_h": NemotronHQModel,
    "nemotron_h_puzzle": NemotronHPuzzleQModel,
    "nemotron_labs_diffusion": NemotronLabsDiffusionQModel,
    "cohere_asr_v2": CohereAsrV2QModel,
    "paligemma": PaliGemmaQModel,
    "pix2struct": Pix2StructQModel,
    "donut": DonutQModel,
    "grounding-dino": GroundingDinoQModel,
    "parakeet_ctc": ParakeetCTCQModel,
    "parakeet_rnnt": ParakeetRNNTQModel,
    "parakeet_tdt": ParakeetTDTQModel,
    "qwen3_asr": Qwen3ASRQModel,
    "kyutai_speech_to_text": KyutaiSpeechToTextQModel,
    "nemotron_asr_streaming": NemotronAsrStreamingQModel,
    "nemotron_parse": NemotronParseQModel,
    "nemotronh_nano_omni_reasoning_v3": NemotronOmniQModel,
    "bailing_moe": BailingMoeQModel,
    "bailing_hybrid": BailingMoeQModel,
    "lfm2": LFM2QModel,
    "lfm2_moe": LFM2MoeQModel,
    "lfm2_vl": LFM2VLQModel,
    "lfm3": LFM3QModel,
    "lfm3_omni": LFM3OmniQModel,
    "lfm3_vl": LFM3VLQModel,
    "llada2_moe": LLaDA2MoeQModel,
    "mistral3": Mistral3GPTQ,
    "lighton_ocr": LightOnOcrQModel,
    "mistral_large4": MistralLarge4QModel,
    "afmoe": AfMoeQModel,
    # The published baidu/Unlimited-OCR config uses `unlimited_ocr`; keep the
    # hyphenated key so older local configs keep resolving.
    "unlimited_ocr": UnlimitedOCRQModel,
    "unlimited-ocr": UnlimitedOCRQModel,
    "vits": VitsQModel,
    "voxtral": VoxtralGPTQ,
    "vibevoice_asr": VibeVoiceAsrQModel,
    "audioflamingo3": AudioFlamingo3QModel,
    "musicflamingo": MusicFlamingoQModel,
    "voxtral_realtime": VoxtralRealtimeQModel,
    "jet_nemotron": JetNemotronQModel,
}

MODEL_MAP["qwen3_5"] = Qwen3_5QModel
MODEL_MAP["qwen3_5_text"] = Qwen3_5TextQModel
MODEL_MAP["qwen3_5_moe"] = Qwen3_5_MoeQModel
MODEL_MAP["qwen3_5_moe_text"] = Qwen3_5_MoeTextQModel
MODEL_MAP["step3p5"] = Step3p5QModel
MODEL_MAP["step3p7"] = Step3p7QModel
MODEL_MAP["step5"] = Step5TextQModel
MODEL_MAP["step5_vl"] = Step5VLQModel
MODEL_MAP["zdtaichu5_0"] = ZDTaichu5QModel
MODEL_MAP["step_robotics"] = StepRoboticsQModel

SUPPORTED_MODELS = list(MODEL_MAP.keys())

# A few legacy registrations retain camelCase model types (for example
# RefinedWeb). The casing of `config.model_type` is not part of the lookup
# contract, so resolve definitions case-insensitively instead of letting
# `.lower()` miss a registered key.
MODEL_MAP_CASEFOLD = {
    model_type.lower(): definition for model_type, definition in MODEL_MAP.items()
}


def _unsupported_quantization_metadata(quantization_config: dict):
    """Return the first unsupported quantization feature in this payload."""

    return find_unsupported_metadata(quantization_config)


# Quantization methods whose checkpoint metadata routes ``GPTQModel.load`` to
# the quantized loader.
_LOADABLE_QUANT_METHODS = frozenset({
    METHOD.GPTQ,
    METHOD.ADMMQ,
    METHOD.QUANTEASE,
    METHOD.SIGNROUND,
    METHOD.VQROUND,
    METHOD.OSTQUANT,
    METHOD.OMNIQUANT,
    METHOD.QESC,
    METHOD.TSGO,
    METHOD.TESSERAQ,
    METHOD.GGUF,
    METHOD.FP8,
    METHOD.BITSANDBYTES,
    METHOD.AWQ,
    METHOD.PARO,
    METHOD.QQQ,
    METHOD.VPTQ,
    METHOD.TETRA,
    METHOD.AQLM,
    METHOD.LLVQ,
    METHOD.FITQ,
    METHOD.CDQUANT,
    METHOD.RPTQ,
    METHOD.KRONQ,
    METHOD.OWQ,
    METHOD.MIXLLM,
    METHOD.QUIK,
    METHOD.SQUEEZELLM,
    METHOD.RECAST,
    METHOD.AFFINEQUANT,
    METHOD.FLATQUANT,
    METHOD.DUQUANT,
    METHOD.GPTVQ,
    METHOD.AAAC,
    METHOD.SPQR,
    METHOD.SLIM_LLM,
    METHOD.FTQ,
    METHOD.MDBF,
    METHOD.MACAQ,
    METHOD.NF12,
    METHOD.CPTC,
    METHOD.EXL3,
    METHOD.TT_BLOCKFLOAT,
})


def _is_supported_quantization_config(config: ConfigBase) -> bool:
    quantization_config = getattr(config, "quantization_config", None)
    if not isinstance(quantization_config, dict):
        return False

    # Fail fast before model selection so checkpoints that expect activation or
    # KV-cache quantization do not proceed down a weight-only loader path.
    unsupported = _unsupported_quantization_metadata(quantization_config)
    if unsupported is not None:
        message = describe_unsupported_metadata(unsupported)
        log.error(message)
        raise ValueError(message)

    # Either ``quant_format`` or ``method`` may name the method; ``quant_method``
    # is read only when the ``method`` key is absent.
    return any(
        isinstance(value, str) and value.lower() in _LOADABLE_QUANT_METHODS
        for value in (
            quantization_config.get("quant_format"),
            quantization_config.get("method", quantization_config.get("quant_method")),
        )
    )


def _uses_auto_module_decoder(quantization: Optional[QuantizeConfig]) -> bool:
    """Return whether an explicit target config decodes a floatx source checkpoint."""

    if quantization is None:
        return False
    return any(
        isinstance(preprocessor, AutoModuleDecoderConfig)
        for preprocessor in (getattr(quantization, "preprocessors", None) or [])
    )


_LLAVA_HF_ARCHITECTURES = frozenset({"LlavaForConditionalGeneration"})


def _is_original_llava_config(config) -> bool:
    """Return whether ``config`` belongs to an original (non-HF) LLaVA checkpoint.

    Both the Hugging Face checkpoint and the original liuhaotian checkpoint use
    ``model_type: llava``. The Hugging Face one declares
    ``LlavaForConditionalGeneration``; the original one declares a plain
    causal-LM architecture (``LlavaLlamaForCausalLM``) and points at its vision
    tower through ``mm_vision_tower``, so building the Hugging Face shell from
    it fails deep inside the loader. ``text_config`` cannot be used here because
    ``AutoConfig`` fills it with defaults for both layouts.
    """

    architectures = getattr(config, "architectures", None) or []
    if isinstance(architectures, str):
        architectures = [architectures]
    architectures = [str(arch) for arch in architectures]

    if any(arch in _LLAVA_HF_ARCHITECTURES for arch in architectures):
        return False

    if any(arch.endswith("ForCausalLM") for arch in architectures):
        return True

    return bool(getattr(config, "mm_vision_tower", None))


def _get_config_load_kwargs(kwargs: dict) -> dict:
    """Config-selection kwargs for model-type detection.

    Detection must read the same config file the loader will read. Forwarding
    only ``gguf_file`` made a nested checkpoint (``subfolder=...``) or a pinned
    ``revision`` resolve against the repository root/default revision here, so
    dispatch raised "Unrecognized model" even though the loader could load it.
    """

    config_kwargs = get_config_selection_kwargs(kwargs)
    config_kwargs.update(get_gguf_load_kwargs(kwargs))
    return config_kwargs


def _legacy_sidecar_names() -> tuple:
    """The sidecar filenames a legacy checkpoint may carry."""

    return (QUANT_CONFIG_FILENAME, "quant_config.json")


def _cached_sidecar_exists(
    repo_id: str,
    filename: str,
    *,
    subfolder: str,
    revision,
    cache_dir: Optional[str] = None,
    token: Optional[str] = None,
) -> bool:
    """Whether the local Hub cache holds one sidecar file for this selection."""

    try:
        from huggingface_hub import hf_hub_download

        kwargs = {
            "repo_id": repo_id,
            "filename": filename,
            "subfolder": subfolder or None,
            "revision": revision,
            "local_files_only": True,
        }
        if cache_dir is not None:
            kwargs["cache_dir"] = cache_dir
        if token is not None:
            kwargs["token"] = token
        hf_hub_download(**kwargs)
        return True
    except Exception:  # pragma: no cover - missing cache entry / offline miss
        return False


def _has_legacy_quant_sidecar(
    src,
    config_kwargs: dict,
    *,
    treat_as_local_path: bool,
    selection: Optional[CheckpointSelection] = None,
) -> bool:
    """Whether the *selected* checkpoint carries a legacy quantize sidecar.

    The probe has to resolve the same ``subfolder``/``revision`` as the config
    and the weights (#5379): a nested checkpoint keeps its sidecar beside its
    config, and a pinned revision keeps it in that revision. An offline caller
    must never list the remote repository, so offline probes consult only the
    local cache.
    """

    if selection is None:
        selection = CheckpointSelection.from_selection_kwargs(
            src, config_kwargs
        )
        if treat_as_local_path:
            selection = selection.materialize(src)
    elif treat_as_local_path and selection.local_path is None:
        selection = selection.materialize(src)

    if selection.local_path is not None:
        return any(
            os.path.exists(join(selection.local_path, name))
            for name in _legacy_sidecar_names()
        )

    from huggingface_hub import constants as hub_constants

    lookup = selection.lookup_policy
    # ``local_files_only=True`` is the caller's offline policy even when the
    # process-wide ``HF_HUB_OFFLINE`` flag is unset. Probing a sidecar must
    # never turn that load into a remote listing.
    if hub_constants.HF_HUB_OFFLINE or lookup.get("local_files_only"):
        cache_dir = lookup.get("cache_dir")
        token = selection.hub_kwargs.get("token")
        cached_kwargs = {
            "subfolder": selection.subfolder,
            "revision": selection.revision,
        }
        if cache_dir is not None:
            cached_kwargs["cache_dir"] = cache_dir
        if token is not None:
            cached_kwargs["token"] = token
        return any(
            _cached_sidecar_exists(selection.source, name, **cached_kwargs)
            for name in _legacy_sidecar_names()
        )
    list_kwargs = {"repo_id": selection.source, "revision": selection.revision}
    token = selection.hub_kwargs.get("token")
    if token is not None:
        list_kwargs["token"] = token
    files = set(list_repo_files(**list_kwargs))
    return any(
        (f"{selection.subfolder}/{name}" if selection.subfolder else name) in files
        for name in _legacy_sidecar_names()
    )


def select_model_definition(model_type: str, config) -> type:
    """Return the definition the loader uses for an already-resolved ``config``.

    Mirrors `check_and_get_model_definition` without reading a checkpoint, so
    tests (for example the meta-device MoE coverage sweep) resolve exactly the
    definition a real load would pick.
    """

    model_type = (model_type or "").lower()

    # Unsupported model types use BaseQModel and fail closed unless the caller
    # supplies an explicit model definition/module tree.
    definition = MODEL_MAP_CASEFOLD.get(model_type, BaseQModel)
    if model_type == "florence2" and getattr(config, "architectures", None) == ["Florence2Model"]:
        return Florence2FeaturesQModel
    if model_type == "reformer" and getattr(config, "architectures", None) == ["ReformerForMaskedLM"]:
        return ReformerMaskedQModel
    if model_type == "reformer" and getattr(config, "architectures", None) == ["ReformerForSequenceClassification"]:
        return ReformerSequenceClassificationQModel
    if model_type == "reformer" and getattr(config, "architectures", None) == ["ReformerForQuestionAnswering"]:
        return ReformerQuestionAnsweringQModel
    if model_type == "t5" and getattr(config, "architectures", None) == ["T5ForSequenceClassification"]:
        return T5SequenceClassificationQModel
    if model_type == "t5" and getattr(config, "architectures", None) == ["T5EncoderModel"]:
        return T5EncoderQModel
    if model_type == "electra":
        return electra_definition(getattr(config, "architectures", None))
    if model_type == "biogpt":
        return biogpt_definition(getattr(config, "architectures", None))
    if model_type == "hrm_text" and getattr(config, "prefix_lm", True) is False:
        return HrmTextCausalQModel

    if model_type == "pp_doclayout_v2" and getattr(config, "architectures", None) == ["PPDocLayoutV2Model"]:
        return PPDocLayoutV2FeaturesQModel
    if model_type == "pp_doclayout_v3" and getattr(config, "architectures", None) == ["PPDocLayoutV3Model"]:
        return PPDocLayoutV3FeaturesQModel
    if model_type == "deformable_detr" and getattr(config, "architectures", None) == ["DeformableDetrModel"]:
        return DeformableDetrFeaturesQModel
    if model_type == "clap_audio_model" and getattr(config, "architectures", None) == ["ClapAudioModelWithProjection"]:
        return ClapAudioProjectionQModel
    if model_type == "clap_text_model" and getattr(config, "architectures", None) == ["ClapTextModelWithProjection"]:
        return ClapTextProjectionQModel
    if model_type == "clip" and getattr(config, "architectures", None) == ["CLIPForImageClassification"]:
        return CLIPImageClassificationQModel
    if model_type == "clip_text_model":
        architectures = getattr(config, "architectures", None)
        if architectures == ["CLIPTextModelWithProjection"]:
            return CLIPTextProjectionQModel
        if architectures not in (None, [], ["CLIPTextModel"]):
            raise ValueError("Standalone CLIP text checkpoints require CLIPTextModel or CLIPTextModelWithProjection")
    if model_type == "clip_vision_model":
        architectures = getattr(config, "architectures", None)
        if architectures == ["CLIPVisionModel"]:
            return CLIPVisionFeaturesQModel
        if architectures != ["CLIPVisionModelWithProjection"]:
            raise ValueError("Standalone CLIP vision checkpoints require CLIPVisionModel or CLIPVisionModelWithProjection")
    if model_type == "layoutlm" and getattr(config, "architectures", None) == ["LayoutLMForMaskedLM"]:
        return LayoutLMMaskedQModel
    if model_type == "layoutlm" and getattr(config, "architectures", None) == ["LayoutLMForQuestionAnswering"]:
        return LayoutLMQuestionAnsweringQModel
    if model_type == "layoutlm" and getattr(config, "architectures", None) == ["LayoutLMForTokenClassification"]:
        return LayoutLMTokenQModel
    if model_type == "layoutlm" and getattr(config, "architectures", None) == ["LayoutLMForSequenceClassification"]:
        return LayoutLMSequenceQModel
    if model_type == "lxmert" and getattr(config, "architectures", None) == ["LxmertForPreTraining"]:
        return LxmertPreTrainingQModel
    if model_type == "lxmert" and getattr(config, "architectures", None) == ["LxmertModel"]:
        return LxmertFeaturesQModel
    if model_type == "albert":
        return albert_definition(getattr(config, "architectures", None))
    if model_type == "distilbert":
        return distilbert_definition(getattr(config, "architectures", None))
    if model_type == "bert":
        return bert_definition(getattr(config, "architectures", None))
    if model_type == "visual_bert" and getattr(config, "architectures", None) == ["VisualBertForPreTraining"]:
        return VisualBertPreTrainingQModel
    if model_type == "visual_bert" and getattr(config, "architectures", None) == ["VisualBertModel"]:
        return VisualBertFeaturesQModel
    if model_type == "bridgetower":
        return bridgetower_definition(getattr(config, "architectures", None))
    if model_type == "visual_bert" and getattr(config, "architectures", None) == ["VisualBertForMultipleChoice"]:
        return VisualBertMultipleChoiceQModel
    if model_type == "visual_bert" and getattr(config, "architectures", None) == ["VisualBertForVisualReasoning"]:
        return VisualBertReasoningQModel
    if model_type == "instructblip" and getattr(config, "architectures", None) == ["InstructBlipModel"]:
        return InstructBlipFeaturesQModel
    if model_type == "hiera":
        return hiera_definition(getattr(config, "architectures", None))
    if model_type == "swin2sr" and getattr(config, "architectures", None) == ["Swin2SRModel"]:
        return Swin2SRFeaturesQModel
    if model_type == "switch_transformers" and getattr(config, "architectures", None) == ["SwitchTransformersModel"]:
        return SwitchTransformersFeaturesQModel
    if model_type == "seamless_m4t_v2" and getattr(config, "architectures", None) == ["SeamlessM4Tv2ForTextToText"]:
        return SeamlessM4Tv2TextQModel
    if model_type == "swinv2":
        return swinv2_definition(getattr(config, "architectures", None))
    if model_type == "maskformer" and getattr(config, "architectures", None) == ["MaskFormerModel"]:
        return MaskFormerFeaturesQModel
    if model_type == "swin":
        return swin_definition(getattr(config, "architectures", None))

    if model_type in ("dinov2", "dinov2_with_registers"):
        return dinov2_definition(model_type, getattr(config, "architectures", None))

    if model_type == "megatron-bert":
        return megatron_bert_definition(getattr(config, "architectures", None))
    if model_type == "ernie":
        return ernie_definition(getattr(config, "architectures", None))
    if model_type == "vivit":
        return vivit_definition(getattr(config, "architectures", None))
    if model_type == "videomae":
        return videomae_definition(getattr(config, "architectures", None))

    if model_type == "layoutlmv3":
        architectures = getattr(config, "architectures", None) or ()
        if "LayoutLMv3ForQuestionAnswering" in architectures:
            return LayoutLMv3QAModel
        if "LayoutLMv3ForSequenceClassification" in architectures:
            return LayoutLMv3SequenceQModel
        if "LayoutLMv3ForTokenClassification" in architectures:
            return LayoutLMv3TokenQModel
    if model_type == "vilt":
        architectures = getattr(config, "architectures", None) or ()
        if "ViltModel" in architectures:
            return ViltFeaturesQModel
        if "ViltForImagesAndTextClassification" in architectures:
            return ViltPairQModel
        if "ViltForImageAndTextRetrieval" in architectures:
            return ViltRetrievalQModel
    if model_type == "clipseg" and "CLIPSegModel" in (getattr(config, "architectures", None) or ()):
        return CLIPSegFeaturesQModel
    if model_type == "rt_detr_v2" and "RTDetrV2Model" in (getattr(config, "architectures", None) or ()):
        return RTDetrV2FeaturesQModel
    if model_type == "openai-gpt" and getattr(config, "architectures", None) == ["OpenAIGPTForSequenceClassification"]:
        return OpenAIGPTClassificationQModel

    if model_type == "longt5" and "LongT5Model" in (getattr(config, "architectures", None) or ()):
        return LongT5FeaturesQModel
    if model_type == "seamless_m4t" and "SeamlessM4TForTextToText" in (getattr(config, "architectures", None) or ()):
        return SeamlessM4TTextQModel
    if model_type == "owlvit" and "OwlViTModel" in (getattr(config, "architectures", None) or ()):
        return OwlViTDualQModel
    if model_type == "owlv2" and "Owlv2Model" in (getattr(config, "architectures", None) or ()):
        return Owlv2DualQModel
    if model_type == "grounding-dino" and getattr(config, "architectures", None) == ["GroundingDinoModel"]:
        return GroundingDinoFeaturesQModel
    if model_type == "blip" and "BlipModel" in (getattr(config, "architectures", None) or ()):
        return BlipFeaturesQModel
    if model_type == "blip" and "BlipForQuestionAnswering" in (getattr(config, "architectures", None) or ()):
        return BlipVQAQModel
    if model_type == "blip" and "BlipForImageTextRetrieval" in (getattr(config, "architectures", None) or ()):
        return BlipRetrievalQModel
    if model_type == "roberta-prelayernorm":
        return roberta_prelayernorm_definition(
            getattr(config, "architectures", None), getattr(config, "is_decoder", False),
            getattr(config, "add_cross_attention", False),
        )
    if model_type == "roformer":
        return roformer_definition(getattr(config, "architectures", None))
    if model_type == "hubert":
        return hubert_definition(getattr(config, "architectures", None))
    if model_type == "wav2vec2-conformer":
        from .definitions.wav2vec2_conformer import wav2vec2_conformer_definition

        return wav2vec2_conformer_definition(getattr(config, "architectures", None))
    if model_type == "wav2vec2":
        return wav2vec2_definition(getattr(config, "architectures", None))

    if model_type == "wav2vec2-bert":
        return wav2vec2_bert_definition(getattr(config, "architectures", None))

    if model_type == "sew":
        return sew_definition(getattr(config, "architectures", None))
    if model_type == "sew-d":
        return sewd_definition(getattr(config, "architectures", None))

    if model_type == "persimmon" and "PersimmonForSequenceClassification" in (getattr(config, "architectures", None) or ()):
        return PersimmonClassificationQModel
    if model_type == "persimmon" and "PersimmonForTokenClassification" in (getattr(config, "architectures", None) or ()):
        return PersimmonTokenClassificationQModel
    if model_type == "pvt":
        return pvt_definition(getattr(config, "architectures", None))
    if model_type == "pvt_v2":
        return pvt_v2_definition(getattr(config, "architectures", None))

    if model_type == "mask2former" and getattr(config, "architectures", None) == ["Mask2FormerModel"]:
        return Mask2FormerFeaturesQModel
    if model_type == "glpn":
        return glpn_definition(getattr(config, "architectures", None))
    if model_type == "seggpt" and getattr(config, "architectures", None) == ["SegGptModel"]:
        return SegGptFeaturesQModel
    if model_type == "segformer":
        return segformer_definition(getattr(config, "architectures", None))

    if model_type == "pp_doclayout_v4" and getattr(config, "architectures", None) == ["PPDocLayoutV4Model"]:
        return PPDocLayoutV4FeaturesQModel

    if model_type == "rf_detr":
        return rf_detr_definition(getattr(config, "architectures", None))

    if model_type == "d_fine" and getattr(config, "architectures", None) == ["DFineModel"]:
        return DFineFeaturesQModel
    if model_type == "deimv2" and getattr(config, "architectures", None) == ["Deimv2Model"]:
        return Deimv2FeaturesQModel
    if model_type == "conditional_detr" and getattr(config, "architectures", None) == ["ConditionalDetrModel"]:
        return ConditionalDetrFeaturesQModel

    if model_type == "detr":
        return detr_definition(getattr(config, "architectures", None))

    if model_type == "audio-spectrogram-transformer" and getattr(config, "architectures", None) == ["ASTModel"]:
        return ASTFeaturesQModel
    if model_type == "cvt" and getattr(config, "architectures", None) == ["CvtModel"]:
        return CvtFeaturesQModel

    if model_type == "focalnet" and getattr(config, "architectures", None) == ["FocalNetBackbone"]:
        return FocalNetBackboneQModel
    if model_type == "focalnet" and getattr(config, "architectures", None) == ["FocalNetForMaskedImageModeling"]:
        return FocalNetMaskedQModel
    if model_type == "focalnet" and getattr(config, "architectures", None) == ["FocalNetModel"]:
        return FocalNetFeaturesQModel
    if model_type == "dinov3_vit" and getattr(config, "architectures", None) == ["DINOv3ViTBackbone"]:
        return DINOv3ViTBackboneQModel
    if model_type == "dinov3_convnext" and getattr(config, "architectures", None) == ["DINOv3ConvNextBackbone"]:
        return DINOv3ConvNextBackboneQModel
    if model_type == "convnext" and getattr(config, "architectures", None) == ["ConvNextBackbone"]:
        return ConvNextBackboneQModel
    if model_type == "convnext" and getattr(config, "architectures", None) == ["ConvNextModel"]:
        return ConvNextFeaturesQModel
    if model_type == "convnextv2" and getattr(config, "architectures", None) == ["ConvNextV2Backbone"]:
        return ConvNextV2BackboneQModel
    if model_type == "convnextv2" and getattr(config, "architectures", None) == ["ConvNextV2Model"]:
        return ConvNextV2FeaturesQModel
    if model_type == "levit":
        return levit_definition(getattr(config, "architectures", None))
    if model_type == "swiftformer" and getattr(config, "architectures", None) == ["SwiftFormerModel"]:
        return SwiftFormerFeaturesQModel
    if model_type == "mobilevit":
        return mobilevit_definition(getattr(config, "architectures", None))

    if model_type == "unispeech":
        return unispeech_definition(getattr(config, "architectures", None))
    if model_type == "unispeech-sat":
        return unispeech_sat_definition(getattr(config, "architectures", None))
    if model_type == "dpt":
        return dpt_definition(getattr(config, "architectures", None))
    if model_type == "siglip" and getattr(config, "architectures", None) == ["SiglipForImageClassification"]:
        return SiglipClassificationQModel
    if model_type == "timesformer" and getattr(config, "architectures", None) == ["TimesformerModel"]:
        return TimesformerFeaturesQModel
    if model_type == "ijepa":
        from .definitions.ijepa import ijepa_definition

        return ijepa_definition(getattr(config, "architectures", None))
    if model_type == "yolos" and getattr(config, "architectures", None) == ["YolosModel"]:
        return YolosFeaturesQModel
    if model_type == "vit_mae" and getattr(config, "architectures", None) == ["ViTMAEModel"]:
        return ViTMAEFeaturesQModel
    if model_type == "vit" and getattr(config, "architectures", None) == ["ViTForMaskedImageModeling"]:
        return ViTMaskedQModel
    if model_type == "t5" and getattr(config, "architectures", None) == ["T5ForTokenClassification"]:
        return T5TokenQModel
    if model_type == "modernbert-decoder":
        return modernbert_decoder_definition(getattr(config, "architectures", None))
    if model_type == "udop":
        return udop_definition(getattr(config, "architectures", None))
    if model_type == "vit_msn":
        return vit_msn_definition(getattr(config, "architectures", None))
    if model_type == "vit" and getattr(config, "architectures", None) == ["ViTModel"]:
        return ViTFeaturesQModel
    if model_type == "vit-hybrid" and getattr(config, "architectures", None) == ["ViTHybridModel"]:
        return ViTHybridFeaturesQModel
    if model_type == "deit" and getattr(config, "architectures", None) == ["DeiTModel"]:
        return DeiTFeaturesQModel
    if model_type == "deit" and getattr(config, "architectures", None) == ["DeiTForImageClassification"]:
        return DeiTSingleHeadQModel
    if model_type == "deit" and getattr(config, "architectures", None) == ["DeiTForMaskedImageModeling"]:
        return DeiTMaskedQModel
    if model_type == "siglip2" and getattr(config, "architectures", None) == ["Siglip2ForImageClassification"]:
        return Siglip2ClassificationQModel
    if model_type == "data2vec-audio":
        return data2vec_audio_definition(getattr(config, "architectures", None))
    if model_type == "data2vec-vision":
        return data2vec_vision_definition(getattr(config, "architectures", None))
    if model_type in ("camembert", "data2vec-text", "xlm-roberta"):
        return definition.for_architecture(
            getattr(config, "architectures", None), getattr(config, "is_decoder", False),
            getattr(config, "add_cross_attention", False),
        )
    if model_type == "roberta":
        return roberta_definition(
            getattr(config, "architectures", None), getattr(config, "is_decoder", False),
            getattr(config, "add_cross_attention", False),
        )
    if model_type == "beit":
        return beit_definition(getattr(config, "architectures", None))

    if model_type == "led":
        architectures = getattr(config, "architectures", None)
        if architectures == ["LEDForQuestionAnswering"]:
            return LEDQuestionAnsweringQModel
        if architectures and "LEDForConditionalGeneration" not in architectures:
            raise ValueError(f"Unsupported LED architecture: {architectures}")
        return LEDQModel

    if model_type == "t5" and getattr(config, "architectures", None) == ["T5ForQuestionAnswering"]:
        return T5QuestionAnsweringQModel

    if model_type == "ctrl" and getattr(config, "architectures", None) == ["CTRLForSequenceClassification"]:
        return CTRLClassificationQModel
    if model_type == "mbart":
        return mbart_definition(getattr(config, "architectures", None), config.is_encoder_decoder)

    if model_type == "marian":
        return marian_definition(getattr(config, "architectures", None))

    if model_type == "wavlm":
        return wavlm_definition(getattr(config, "architectures", None))
    if model_type == "whisper":
        return whisper_definition(getattr(config, "architectures", None))

    # `kimi_linear` covers two incompatible layouts: the legacy AttnRes/K3
    # checkpoint, which the ordinary looper cannot quantize, and native Transformers
    # `KimiLinearForCausalLM` (no AttnRes), which quantizes with the ordinary
    # looper. Dispatch on config fields rather than on the registry key.
    if model_type == "kimi_linear" and not is_kimi_k3_config(config):
        return KimiLinearNativeQModel

    if model_type == "qwen4_exp" and is_qwen4_text_only_config(config):
        return Qwen4ExpTextQModel
    if model_type in {"qwen4", "qwen4_dense", "qwen4dense"} and is_qwen4_text_only_config(config):
        return Qwen4TextQModel
    if model_type in {"qwen4_moe", "qwen4moe"} and is_qwen4_text_only_config(config):
        return Qwen4MoeTextQModel

    return definition


def check_and_get_model_definition(model_dir, trust_remote_code=False, *, _config=None, **config_load_kwargs):
    config = _config
    if config is None:
        if "gguf_file" not in config_load_kwargs:
            model_dir = normalize_gguf_src(
                model_dir,
                config_load_kwargs,
                api_name="check_and_get_model_definition",
            )
        trust_remote_code = resolve_trust_remote_code(model_dir, trust_remote_code=trust_remote_code, **config_load_kwargs)
        config = load_model_config(model_dir, trust_remote_code=trust_remote_code, **config_load_kwargs)
    # Keep the checkpoint's own spelling for dispatch: NativeConfig normalizes
    # aliases such as `qwen4` to the vendored class it can build, but the
    # definition should still be chosen from the published model type.
    model_type = str(getattr(config, "gptqmodel_source_model_type", config.model_type)).lower()

    definition = select_model_definition(model_type, config)

    # `model_type: llava` covers both the Hugging Face composite checkpoint and
    # the original liuhaotian checkpoint, which declares a plain causal-LM
    # architecture and cannot be built as a `LlavaForConditionalGeneration`
    # shell (issue #4229).
    if model_type == "llava" and _is_original_llava_config(config):
        raise ValueError(
            f"Original (non-HF) LLaVA checkpoints are not supported: `{model_dir}` "
            "resolves to `model_type=llava` with architecture(s) "
            f"{list(getattr(config, 'architectures', None) or [])}, which is not a "
            "Hugging Face `LlavaForConditionalGeneration` checkpoint. Use the "
            "Hugging Face format instead, e.g. `llava-hf/llava-1.5-7b-hf`."
        )

    return definition


def _explicit_prewarm_dtype(kwargs) -> Optional[torch.dtype]:
    """
    Return the dtype the caller pinned explicitly, if any.

    Only real `torch.dtype` values count: the loader's own dtype resolution ignores
    string dtypes, so treating one as a decision here would warm the wrong dtype.
    """
    value = kwargs.get("dtype")
    return value if isinstance(value, torch.dtype) else None


def _config_prewarm_dtype(model_cfg, target: torch.device) -> Optional[torch.dtype]:
    """Mirror the loader's own dtype resolution so the prewarm warms the dtype the model will use."""
    try:
        family = normalize_device(target)
        return auto_dtype(config=model_cfg, device=family)
    except Exception as exc:
        log.debug(f"linear prewarm dtype unresolved for {model_cfg}: {exc}")
        return None


def _quantize_warmup_devices(quantization, device) -> Optional[List[torch.device]]:
    """Concrete accelerators this load may warm, or ``None`` for the old pool.

    The loopers narrow the quantization/forward pool with
    ``quantize_config.placement.compute_device_filter``, but the eager linalg warmup and
    the quantize/linear prewarms were resolved from the ``device=``/``placement=``
    load kwargs alone. A caller who excluded a GPU through the documented filter
    therefore still warmed that GPU, which created a full context there and
    reserved hundreds of MiB (issue #4653).

    Return the same filtered pool the loopers use. ``None`` keeps the historical
    family-wide warmup whenever this load has no restriction to honor (no filter
    and no explicit device sequence), or when the filter rejects everything --
    the loopers keep the full pool in that case, so the warmup must match.

    ``placement`` is not consulted on purpose: a quantization load runs the
    dense model on CPU and places layers through ``quantization``, so a placement
    describes inference placement rather than the quantization pool.
    """

    # The quantization pool may span compute capabilities (#4875).
    explicit_devices = _explicit_requested_devices(device, validate_families=False)
    compute_device_filter = getattr(getattr(quantization, "placement", None), "compute_device_filter", None)
    if explicit_devices is None and compute_device_filter is None:
        return None

    base_device = None
    configured = getattr(getattr(quantization, "placement", None), "device", None)
    if configured is not None:
        base_device = normalize_device_like(configured)
    elif explicit_devices:
        base_device = explicit_devices[0]
    elif device is not None:
        base_device = normalize_device_like(device)
    else:
        base_device = normalize_device_like(
            auto_select_device(None, None)
        )

    if explicit_devices is not None:
        # The caller named the exact pool, which may span compute capabilities
        # for a quantization run (#4875). ``select_forward_devices`` would keep
        # only the first capability group.
        candidates = list(explicit_devices)
    else:
        candidates = select_forward_devices(base_device)
    if compute_device_filter is not None:
        filtered = compute_device_filter(candidates)
        # The loopers keep the full pool when the filter rejects everything.
        if not filtered:
            return None
        candidates = list(filtered)

    devices: List[torch.device] = []
    for candidate in candidates:
        target = normalize_device_like(candidate)
        if target is not None and target not in devices:
            devices.append(target)
    return devices or None


def _resolve_prewarm_device(device, placement, quantization=None) -> Optional[torch.device]:
    warmup_pool = _quantize_warmup_devices(quantization, device)
    if warmup_pool:
        return warmup_pool[0]

    from ..utils.importer import coerce_placement, placement_execution_devices
    from .loader import resolve_accel_device

    candidates = []
    if device is not None:
        candidates.append(resolve_accel_device(device))
    if placement is not None:
        candidates.extend(placement_execution_devices(coerce_placement(placement)) or [])
    if not candidates:
        # No explicit placement: the loader auto-selects the first accelerator.
        return torch.device("cuda")
    for candidate in candidates:
        if isinstance(candidate, int):
            candidate = f"cuda:{candidate}"
        try:
            resolved = torch.device(candidate)
        except (RuntimeError, TypeError, ValueError):
            continue
        if resolved.type in ("cuda", "xpu", "npu"):
            return resolved
    return None


def _kick_quantize_prewarms(device, placement, kwargs, model_cfg=None, quantization=None) -> None:
    """
    Hide the one-time accelerator library and kernel inits behind the model load.

    The first `linear` forward of the quantization pass otherwise pays the full
    one-time library init inline (measured ~1.2 s on ROCm), and the first launch
    of each distinct quantization kernel otherwise pays an accelerator module
    load inline (measured 1.5 s of a 2.25 s cold pass on MI350X). Starting both
    on background threads while the CPU-bound model load is still running moves
    that cost off the critical path of the quantization pass.

    Without `model_cfg` only an explicitly pinned dtype is warmed: the config that
    decides the default dtype has not been read yet, and guessing a dtype would
    spend the init on a warmup the first forward cannot use.
    """
    target = _resolve_prewarm_device(device, placement, quantization)
    if target is None:
        return
    dtype = _explicit_prewarm_dtype(kwargs)
    if dtype is None and model_cfg is not None:
        dtype = _config_prewarm_dtype(model_cfg, target)
    if dtype is None:
        return
    kick_torch_linear_prewarm(target, dtype)
    kick_torch_quantize_prewarm(target, dtype)


def _prebuild_device_thread_pool(device=None, quantization=None) -> None:
    """
    Build the device thread pool before the quantization loop starts.

    Pool construction kicks the one-time accelerator warmups on its workers (see
    `DeviceThreadPool._kick_worker_warmups`). Building the pool at load time lets
    those warmups overlap with the (CPU-bound) model load instead of serializing
    in front of the first quantization task.

    When the caller named concrete accelerators (`device=("cuda:1",)`), only
    those devices may be warmed. The pool still knows about every visible
    device, but the excluded ones keep no CUDA context and no linalg warmup
    allocations until work is actually submitted to them.
    """
    from .. import resize_device_thread_pool

    warmup_devices = _quantize_warmup_devices(quantization, device)
    if not resolve_kernel_config(quantization).pool_prewarm:
        # Do not build eagerly, but still retune a pool an earlier load created.
        resize_device_thread_pool(warmup_devices=warmup_devices, create=False)
        return

    # Resize the singleton to the policy installed for *this* run. A later load
    # that asks for a different ``cpu_workers`` must not inherit the first
    # load's worker count (issue #4396).
    pool = resize_device_thread_pool(warmup_devices=warmup_devices)
    # A retained pool keeps the worker threads (and their already-installed
    # policy) but must still honor this load's warmup allow-list: the eager
    # warmup is submitted once, when the pool is built.
    setter = getattr(pool, "set_warmup_devices", None)
    if callable(setter):
        setter(warmup_devices)


def _install_kernel_policy(kernel) -> None:
    """Install a load's process policy and report retired env vars set since import."""
    from .. import warn_retired_kernel_env_vars

    configure_kernel(kernel)
    warn_retired_kernel_env_vars()


def _load_recipe(quantization):
    if isinstance(quantization, dict):
        return QuantizeConfig(**copy.deepcopy(quantization))
    if quantization is not None and not isinstance(quantization, QuantizeConfig):
        raise TypeError("quantization must be a QuantizeConfig or dictionary")
    return copy.deepcopy(quantization)


class GPTQModel:
    def __init__(self):
        raise EnvironmentError("Use GPTQModel.load() to open a source or quantized checkpoint.")

    @staticmethod
    def capabilities(model_type: str, *, config=None) -> ModelCapabilities:
        """Inspect a registered architecture without fetching a checkpoint."""
        key = model_type.lower()
        definition = MODEL_MAP_CASEFOLD[key]
        if config is not None:
            definition = select_model_definition(key, config)
        return capabilities_for(definition, key)

    @classmethod
    def supports(cls, model_type: str, feature: FEATURE) -> bool:
        return feature in cls.capabilities(model_type).supports

    @classmethod
    def list_models(cls, *, traits: Iterable[TRAIT] = (), supports: Iterable[FEATURE] = ()) -> list[str]:
        """Require every requested trait and feature, in registry order."""
        required_traits, required_features = frozenset(traits), frozenset(supports)
        result = []
        for name in MODEL_MAP:
            caps = cls.capabilities(name)
            if required_traits <= caps.traits and required_features <= caps.supports:
                result.append(name)
        return result

    @staticmethod
    def kernel_capabilities(backend, *, method=METHOD.GPTQ, format=FORMAT.GPTQ) -> KernelCapabilities:
        """Resolve one explicit backend using the selectable registry."""
        from ..utils.importer import get_kernel_for_backend

        return get_kernel_for_backend(backend, METHOD(method), FORMAT(format)).capabilities()

    @staticmethod
    def list_kernels(*, traits: Iterable[KERNEL_TRAIT] = (), supports: Iterable[KERNEL_FEATURE] = (),
                     bits=None, device=None, dtype=None, method=None, format=None) -> list[type]:
        """Filter declared domains. Use compatibility() for runtime availability."""
        from ..models._const import DEVICE
        from ..utils.importer import get_kernel_inventory, selector_device_family

        required_traits, required_features = frozenset(traits), frozenset(supports)
        family = selector_device_family(device)
        result = []
        for kernel in get_kernel_inventory():
            caps = kernel.capabilities()
            c = caps.constraints
            if not (required_traits <= caps.traits and required_features <= caps.supports):
                continue
            if bits is not None and bits not in c.bits:
                continue
            if family is not None and DEVICE.ALL not in c.devices and family not in c.devices:
                continue
            if method is not None and METHOD(method) not in c.methods:
                continue
            if format is not None and FORMAT(format) not in c.formats:
                continue
            if kernel.supports_dtype(dtype):
                result.append(kernel)
        return result

    @staticmethod
    def method_capabilities(method):
        """Inspect the default recipe for a METHOD or pass a configured recipe."""
        from ..quantization.capabilities import method_capabilities

        return method_capabilities(method)

    @classmethod
    def list_methods(cls, *, traits=(), supports=(), format=None, bits=None):
        required, features = frozenset(traits), frozenset(supports)
        result = []
        for method in METHOD:
            caps = cls.method_capabilities(method)
            if not required <= caps.traits or not features <= caps.supports:
                continue
            if format is not None and FORMAT(format) not in caps.constraints.formats:
                continue
            if bits is None or bits in caps.constraints.bits:
                result.append(method)
        return result

    @staticmethod
    def attn_capabilities(backend):
        from .attn_support import attn_capabilities

        return attn_capabilities(backend)

    @classmethod
    def compatibility(cls, model_type: str, *, quantization=None, backend=BACKEND.AUTO, attn=None,
                      device=None, dtype=None, kv=None, config=None, local_only=False, **selection) -> Compatibility:
        """Validate a recipe's exported layout, attention and KV policy without loading weights."""
        from ..quantization.config import GPTQConfig, resolve_quant_format
        from ..utils.importer import _selector_devices, select_quant_linear
        from ..utils.rocm import IS_ROCM
        from ..utils.torch import HAS_NPU, HAS_XLA, xla_device_count
        from ._const import DEVICE
        from .attn_support import attn_issue

        issues = []
        if "multi_select" in selection:
            raise TypeError("Use list_kernels for discovery")
        for key in ("quant", "quantize_config", "quantize"):
            if key in selection:
                raise TypeError(f"Use quantization= instead of {key}=")

        recipe = None
        try:
            if quantization is not None:
                recipe = _load_recipe(quantization)
                if isinstance(recipe, GPTQConfig) and recipe.method == METHOD.GPTQ:
                    # Mirror refinement exports explicit zero points even with symmetric initialization.
                    recipe = recipe.iterative_gptq_storage_config()
                fields = {
                    "bits": recipe.bits, "group_size": recipe.group_size, "desc_act": recipe.desc_act,
                    "sym": recipe.sym, "format": resolve_quant_format(recipe.format, recipe.method),
                    "method": recipe.export_quant_method(), "pack_dtype": recipe.pack_dtype,
                    "dynamic": recipe.dynamic,
                }
                conflicts = fields.keys() & selection.keys()
                if conflicts:
                    raise ValueError(f"Already supplied by quantization: {', '.join(sorted(conflicts))}")
                selection.update(fields)
                if device is None:
                    device = recipe.placement.device
            explicit_method = "method" in selection
            method = METHOD(selection.pop("method", METHOD.GPTQ))
            domain = cls.method_capabilities(recipe if recipe is not None else method).constraints
            fmt = FORMAT(selection.pop("format", domain.formats[0]))
            if fmt not in domain.formats:
                raise ValueError(f"{method.value} does not support {fmt.value}")
            if recipe is None:
                from ..quantization.config import _normalize_quant_bits, _resolve_export_quant_method

                if explicit_method and "bits" in selection:
                    selection["bits"] = _normalize_quant_bits(
                        selection["bits"], format_value=fmt, valid_bit_widths=domain.bits, method=method,
                    )
                method = _resolve_export_quant_method(fmt, fallback_method=method)
        except (TypeError, ValueError, KeyError, AttributeError) as exc:
            issues.append(CompatibilityIssue("quantization", str(exc)))

        try:
            requested = ATTN.AUTO if attn is None else ATTN(getattr(attn, "backend", attn))
        except ValueError as exc:
            issues.append(CompatibilityIssue("attn", str(exc)))
            requested = ATTN.AUTO
        caps = None
        try:
            caps = cls.capabilities(model_type, config=config)
            caps.validate(model_type, requested)
        except (KeyError, ValueError) as exc:
            issues.append(CompatibilityIssue("model", str(exc)))
        else:
            try:
                reason = attn_issue(requested, config, device, dtype, local_only=local_only)
            except (ValueError, RuntimeError, ImportError, OSError) as exc:
                reason = str(exc)
            if reason:
                issues.append(CompatibilityIssue("attn", reason))

        if kv is not None:
            try:
                if not isinstance(kv, KVCacheConfig):
                    raise TypeError("kv must be a KVCacheConfig")
                if kv.quantization is not None or kv.backend == "paged":
                    if getattr(config, "is_encoder_decoder", False) or (caps and caps.has_trait(TRAIT.ENCODER_DECODER)):
                        raise ValueError("Paged or compressed KV requires a decoder-only model")
                if kv.backend == "dynamic" and kv.quantization is not None and config is not None:
                    from ..utils.turboquant import make_kv_quant_cache
                    make_kv_quant_cache(config, kv.quantization)
            except (KeyError, TypeError, ValueError, RuntimeError) as exc:
                issues.append(CompatibilityIssue("kv", str(exc)))

        try:
            # Pass the same concrete ordinals to kernel selection. A bare
            # integer there means the entire active accelerator family.
            _explicit_requested_devices(device, validate_families=False)
            targets = _selector_devices(device)
            for target in targets or ():
                if target.type == "cuda":
                    # Explicit families distinguish AMD from NVIDIA. Torch
                    # device strings use the CUDA namespace on both builds.
                    if isinstance(target, DEVICE) and (target == DEVICE.ROCM) != IS_ROCM:
                        count = 0
                    else:
                        count = torch.cuda.device_count() if torch.cuda.is_available() else 0
                elif target.type == "xpu":
                    count = torch.xpu.device_count() if hasattr(torch, "xpu") and torch.xpu.is_available() else 0
                elif target.type == "mps":
                    count = int(torch.backends.mps.is_available())
                elif target.type == "npu":
                    count = torch.npu.device_count() if HAS_NPU else 0
                elif target.type == "xla":
                    count = xla_device_count() if HAS_XLA else 0
                else:
                    continue
                if count == 0 or (target.index is not None and target.index >= count):
                    issues.append(CompatibilityIssue("device", f"{target} unavailable ({count} visible devices)"))
        except (TypeError, ValueError, RuntimeError, ImportError, OSError) as exc:
            issues.append(CompatibilityIssue("device", str(exc)))

        kernel = None
        if not any(issue.component in ("quantization", "device") for issue in issues):
            try:
                backend, _ = resolve_quantize_backend(backend, recipe)
                kernel = select_quant_linear(
                    device=targets, dtype=dtype, backend=backend, quant_method=method, format=fmt,
                    **{"bits": 4, "group_size": 128, "sym": True, "desc_act": False, **selection},
                )
            except (TypeError, ValueError, RuntimeError, ImportError, KeyError, OSError) as exc:
                issues.append(CompatibilityIssue("kernel", str(exc)))
        return Compatibility(kernel, tuple(issues))

    @staticmethod
    def quantize_mlx(src: str, dst: str, method: str = "gptq", **kwargs):
        """Quantize a dense model directly in MLX and save an MLX-LM checkpoint.

        This Apple silicon path uses a fused Metal GPTQ update or MLX-LM's
        native AWQ implementation. It does not load a Torch model.
        """
        from ..quantization.mlx_native import quantize_mlx

        return quantize_mlx(src, dst, method=method, **kwargs)

    @classmethod
    def load(
            cls,
            src: Optional[Union[str, os.PathLike[str]]],
            *,
            quantization: Optional[QuantizeConfig | Dict] = None,
            dtypes: Optional[DtypeConfig] = None,
            auth: Optional[str] = None,
            placement: Optional[PlacementConfig] = None,
            backend: Backend = BACKEND.AUTO,
            profile: Union[str, int, PROFILE] = PROFILE.AUTO,
            hub: Optional[HubConfig] = None,
            remote: Optional[RemoteCodeConfig] = None,
            adapter: Optional[Adapter | RemoteAdapter] = None,
            fuse: bool = False,
            module_tree: Optional[Union[str, List[Any], tuple]] = None,
            runtime: Optional[RuntimeConfig] = None,
            attn: Optional[AttnConfig] = None,
            tokenizer: Optional[TokenizerBase] = None,
            convert_bin: bool = False,
            engram: Optional[EngramConfig] = None,
            kv: Optional[KVCacheConfig] = None,
            **kwargs,
    ):
        if adapter is not None and not isinstance(adapter, (Adapter, RemoteAdapter)):
            raise TypeError("adapter must be an Adapter or RemoteAdapter")
        if "kernel" in kwargs:
            raise TypeError("Use a typed backend and runtime=RuntimeConfig(...) instead of kernel=")
        if "device" in kwargs or "p2p" in kwargs:
            raise TypeError("Use placement=PlacementConfig(device=..., p2p=...)")
        if placement is not None and not isinstance(placement, PlacementConfig):
            raise TypeError("placement must be a PlacementConfig")
        request = placement or PlacementConfig()
        device, placement, p2p = request.device, request.plan, request.p2p
        if "dtype" in kwargs:
            raise TypeError("Use dtypes=DtypeConfig(compute=...) instead of dtype=")
        dtype = None
        if dtypes is not None:
            if not isinstance(dtypes, DtypeConfig):
                raise TypeError("dtypes must be a DtypeConfig or None")
            dtype = dtypes.compute
            if quantization is not None and (dtypes.weights is not None or dtypes.dynamic):
                raise ValueError("Quantization owns weight storage. Use DtypeConfig(compute=...) with quantization=.")
        trust_remote_code = apply_load_controls(kwargs, hub, remote)
        if "attn_implementation" in kwargs:
            raise TypeError(
                'GPTQModel.load: `attn_implementation` was removed. Use `attn=SDPAttn()` '
                'or another AttnConfig subclass.'
            )
        if attn is not None:
            if not isinstance(attn, AttnConfig):
                raise TypeError("attn must be an AttnConfig or None")
        validate_checkpoint_auth(auth)
        ensure_nofile_limit()
        for key in ("quant", "quantize", "quantize_config"):
            if key in kwargs:
                raise TypeError(f"GPTQModel.load: unexpected keyword argument `{key}`. Use quantization=.")
        for key in (
            "_dense_dtypes", "token", "use_auth_token", "torch_dtype", "state", "state_quant", "kv_quant", "kv_cache", "kv_config",
            "auto_bin_to_safetensor", "allow_remote_adapter", "adapter_revision", "adapter_sha256",
        ):
            if key in kwargs:
                raise TypeError(f"GPTQModel.load: unexpected keyword argument `{key}`")
        if auth is not None:
            kwargs["token"] = auth
        if dtype is not None:
            kwargs["dtype"] = dtype
        # Resolving policy, device pools and model-specific defaults mutates
        # the working recipe. Never publish that state back to the caller.
        quantize_config = _load_recipe(quantization)
        if kv is not None and not isinstance(kv, KVCacheConfig):
            raise TypeError("kv must be a KVCacheConfig")
        if type(fuse) is not bool:
            raise TypeError("Fusion enabled must be bool")
        if type(convert_bin) is not bool:
            raise TypeError("convert_bin must be bool")
        if convert_bin:
            kwargs["convert_bin"] = True
        from .loader import _reject_accelerate_placement_kwargs

        _reject_accelerate_placement_kwargs("GPTQModel.load", kwargs)
        kwargs["fuse"] = fuse
        if quantize_config is not None:
            configured = getattr(quantize_config, "placement", PlacementConfig())
            if p2p is not None and configured.p2p is not None and p2p != configured.p2p:
                raise ValueError("Conflicting P2P settings on placement and quantization")
            if request.compute_device_filter is not None and configured.compute_device_filter is not None:
                raise ValueError("Specify compute_device_filter once")
            p2p = p2p or configured.p2p
            quantize_config.placement = _quantization_placement(PlacementConfig(
                device=configured.device, p2p=p2p,
                compute_device_filter=request.compute_device_filter or configured.compute_device_filter,
            ), device)
        elif request.compute_device_filter is not None:
            raise ValueError("compute_device_filter requires quantization")
        # Source definitions resolve the original options against the quantization config.
        requested_backend = backend
        backend, kernel = resolve_quantize_backend(backend, quantize_config, runtime=runtime)
        _install_kernel_policy(kernel)
        if quantize_config is not None:
            _kick_quantize_prewarms(device, placement, kwargs, quantization=quantize_config)
            _prebuild_device_thread_pool(device, quantization=quantize_config)

        if isinstance(src, os.PathLike):
            src = os.fspath(src)
        src = normalize_gguf_src(
            src,
            kwargs,
            api_name="GPTQModel.load",
        )
        if isinstance(src, str):
            src = src.strip()
        treat_as_local_path = isinstance(src, str) and (
            isdir(src) or os.path.isabs(src)
        )
        # Resolve the checkpoint selection once. Every consumer below either
        # receives the original source plus these kwargs (Hub/Transformers) or
        # the materialized local directory (filesystem-only), never both.
        selection = CheckpointSelection.from_selection_kwargs(
            src, _get_config_load_kwargs(kwargs)
        )
        if treat_as_local_path and isdir(src):
            selection = selection.materialize(src)
        config_load_kwargs = selection.hub_kwargs
        trust_remote_code = resolve_trust_remote_code(
            src,
            trust_remote_code=trust_remote_code,
            **config_load_kwargs,
        )

        backend = normalize_backend(backend)
        profile = normalize_profile(profile)

        is_gptqmodel_quantized = False

        model_cfg = None
        if not (treat_as_local_path and not isdir(src)):
            if trust_remote_code and "code_revision" in kwargs:
                config_load_kwargs = {**config_load_kwargs, "code_revision": kwargs["code_revision"]}
            model_cfg = load_model_config(
                src,
                trust_remote_code=trust_remote_code,
                **config_load_kwargs,
            )

        native_floatx_source = (
            native_floatx_source_format(
                model_cfg, model_local_path=selection.local_path
            )
            if model_cfg is not None
            else None
        )
        if (
            quantize_config is not None
            and model_cfg is not None
            and native_floatx_source is not None
        ):
            log.info(
                "Loader: treating native FP8/NVFP4 checkpoint as a source model for new quantization."
            )
        elif (
            model_cfg is not None
            and _is_supported_quantization_config(model_cfg)
            and (
                not _uses_auto_module_decoder(quantize_config)
                or native_floatx_source is None
            )
        ):
            # only if the model is quantized or compatible with gptqmodel should we set is_quantized to true
            is_gptqmodel_quantized = True
        else:
            # TODO FIX ME...not decoded to check if quant method is compatible or quantized by gptqmodel
            is_gptqmodel_quantized = _has_legacy_quant_sidecar(
                src,
                config_load_kwargs,
                treat_as_local_path=treat_as_local_path,
                selection=selection,
            )

        # `tokenizer=None` means "let the definition load the checkpoint's own".
        # Forwarding the default would put `tokenizer` into every definition's
        # kwargs, and a definition that rejects unknown load arguments
        # (`deepseek_v41_flash`) then fails before the checkpoint is read
        # (#6403).
        if tokenizer is not None:
            kwargs["tokenizer"] = tokenizer

        if "dtype" in kwargs:
            kwargs["dtype"] = normalize_dtype(kwargs["dtype"])
        if quantize_config is None:
            from .. import resize_device_thread_pool

            resize_device_thread_pool(create=False)
        if is_gptqmodel_quantized:
            if quantize_config is not None:
                raise ValueError(
                    "GPTQModel.load: `quantization` cannot be applied to a "
                    "quantized checkpoint; its quantization settings are read "
                    "from the checkpoint. Load without `quantization` to use "
                    "them, or pass an unquantized model to quantize."
                )
            if profile != PROFILE.AUTO:
                raise ValueError("GPTQModel.load: profile applies only to source checkpoints.")
        elif adapter is not None:
            raise ValueError("GPTQModel.load: adapter requires a quantized checkpoint.")

        definition = check_and_get_model_definition(
            src, trust_remote_code, _config=model_cfg, **config_load_kwargs,
        )
        if attn is not None and attn.backend is not ATTN.AUTO:
            if model_cfg is not None:
                model_type = str(getattr(model_cfg, "gptqmodel_source_model_type", model_cfg.model_type)).lower()
                capabilities_for(definition, model_type).validate(model_type, attn.backend)
            kwargs["attn"] = attn
        if dtypes is not None and quantize_config is None:
            if (is_gptqmodel_quantized or native_floatx_source or get_gguf_load_kwargs(kwargs)
                    or getattr(definition, "owns_weight_dtypes", False)):
                if dtypes.weights is not None or dtypes.dynamic:
                    raise ValueError("Packed checkpoints own weight storage. Use DtypeConfig(compute=...).")
            else:
                kwargs["_dense_dtypes"] = dtypes
        kwargs[INTERNAL_CHECKPOINT_SELECTION_KWARG] = selection
        if is_gptqmodel_quantized:
            m = definition._load_quantized(
                src=src,
                placement=placement,
                device=device,
                p2p=p2p,
                kernel=kernel,
                backend=backend,
                trust_remote_code=trust_remote_code,
                adapter=adapter,
                module_tree=module_tree,
                **kwargs,
            )
        else:
            if quantize_config is not None:
                _kick_quantize_prewarms(device, placement, kwargs, model_cfg, quantize_config)
            m = definition._load_source(
                src=src,
                quantization=quantize_config,
                placement=placement,
                device=device,
                backend=requested_backend,
                profile=profile,
                trust_remote_code=trust_remote_code,
                kernel=None,
                runtime=runtime,
                p2p=p2p,
                module_tree=module_tree,
                **kwargs,
            )

        model = getattr(m, "model", None)
        if isinstance(model, torch.nn.Module):
            # Attention forwards use this load's settings even after another
            # load replaces the shared kernel policy.
            sdpa_force_gqa = attn.sdpa_force_gqa if attn is not None else False
            flash_attention_deterministic = attn.flash_deterministic if attn is not None else False
            for module in model.modules():
                if hasattr(module, "kv_groups"):
                    module._sdpa_force_gqa = sdpa_force_gqa
                if hasattr(module, "config"):
                    module._flash_attention_deterministic = flash_attention_deterministic

        if dtypes is not None and not hasattr(m, "dtypes"):
            compute = getattr(getattr(model, "config", None), "dtype", None) or dtypes.compute
            if not isinstance(compute, torch.dtype):
                compute = getattr(model, "dtype", None)
            if isinstance(model, torch.nn.Module) and isinstance(compute, torch.dtype):
                m.dtypes = DtypePlan.from_model(model, compute)
        if engram is not None:
            quantize_engrams(m, engram)
        if kv is not None:
            m.configure_kv(kv)

        # Weight quantization does not change the cache, so state what context
        # costs as soon as a model is loaded for inference.
        m.log_budget()

        return m

    class adapter:
        @classmethod
        def generate(
            cls,
            src: str | os.PathLike[str],
            *,
            packed: str | os.PathLike[str],
            adapter: Lora,
            calibration: CalibrationConfig,
            auth: Optional[str] = None,
            tokenizer: Optional[TokenizerBase] = None,
            # pass-through vars for load()
            remote: Optional[RemoteCodeConfig] = None,
            dtypes: Optional[DtypeConfig] = None,
            placement: Optional[PlacementConfig] = None,
        ):
            """Generate and save a LoRA correction from reference and packed checkpoints."""
            validate_checkpoint_auth(auth)
            if not isinstance(adapter, Lora):
                raise ValueError(f"Adapter: expected `adapter` type to be `Lora`: actual = `{adapter}`.")
            if not isinstance(calibration, CalibrationConfig):
                raise TypeError(
                    "GPTQModel.adapter.generate(calibration=...) must be a CalibrationConfig, "
                    f"got {type(calibration).__name__}."
                )

            adapter.validate_path(local=True)

            from ..nn_modules.qlinear.torch import TorchLinear

            options = {
                "auth": auth,
                "backend": BACKEND.GPTQ_TORCH,
                "placement": placement,
                "remote": remote,
                "dtypes": dtypes,
            }
            log.info("Model: Loading packed checkpoint")
            packed_model = GPTQModel.load(src=packed, **options)
            qcfg = packed_model.quantize_config
            packed_modules = find_modules(module=packed_model.model, layers=[TorchLinear])
            del packed_model
            torch_empty_cache()

            log.info("Model: Loading reference checkpoint")
            model = GPTQModel.load(src=src, quantization=qcfg, **options)

            log.info("Model: Adapter generation started")
            model._eora_generate(
                adapter=adapter,
                quantized_modules=packed_modules,
                calibration=calibration,
                tokenizer=tokenizer,
            )
            return


__all__ = sorted({name for name in globals() if not name.startswith("_")} | {"TorchLinear"})
