# isort: off
# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

# Many model architectures inherit from LlamaGPTQ, so it’s necessary to import llama first to avoid circular imports.
from .llama import LlamaQModel

# other model
from .baichuan import BaiChuanQModel
from .bloom import BloomQModel
from .brumby import BrumbyQModel
from .chatglm import ChatGLMQModel
from .clover_moe import CloverMoeQModel
from .codegen import CodeGenQModel
from .cohere2_moe import Cohere2MoeQModel
from .cohere_compass import CohereCompassQModel
from .dbrx import DbrxQModel
from .decilm import DeciLMQModel
from .decision_transformer import DecisionTransformerQModel
from .deepseek_v2 import DeepSeekV2QModel
from .deepseek_v3 import DeepSeekV3QModel
from .deepseek_v32 import DeepSeekV32QModel
from .raon1_mini import Raon1MiniQModel
from .flint import FlintQModel
from .ricursive import RicursiveQModel
from .deepseek_v4 import DeepSeekV4QModel
from .deepseek_ocr2 import DeepSeekOCR2QModel
from .deepseek_vl import DeepSeekVLQModel
from .deepseek_vl_v2 import DeepSeekVLV2QModel
from .diffusion_gemma import DiffusionGemmaQModel
from .dots1 import Dots1QModel
from .dots_ocr import DotsOCRQModel
from .dream import DreamQModel
from .exaone import ExaOneQModel
from .exaone4 import Exaone4QModel, Exaone4_5QModel
from .ernie4_5 import Ernie4_5QModel
from .ernie4_5_moe import Ernie4_5_MoeQModel
from .ernie4_5_vl_moe import Ernie4_5_VLMoeQModel
from .ernie5_5 import Ernie5_5QModel
from .gemma2 import Gemma2QModel
from .gemma3 import Gemma3QModel
from .gemma3n import Gemma3nForConditionalGenerationGPTQ, Gemma3nTextQModel
from .gemma4 import Gemma4ForConditionalGenerationGPTQ, Gemma4TextQModel
from .gemma4_unified import Gemma4UnifiedForConditionalGenerationGPTQ, Gemma4UnifiedTextQModel
from .glm import GlmQModel
from .glmasr import GlmASRGPTQ
from .glm_ocr import GlmOCRGPTQ
from .glm_moe_dsa import GlmMoeDsaQModel
from .glm5_next import Glm5NextQModel
from .gpt2 import GPT2QModel
from .gpt_bigcode import GptBigCodeQModel
from .gpt_neo import GptNeoQModel
from .gpt_neox import GPTNeoXQModel
from .gptj import GptJQModel
from .granitemoe import GraniteMoeQModel
from .granitemoe_swa import GraniteMoeSWAQModel
from .granite_swa import GraniteSWAQModel
from .grinmoe import GrinMoeQModel
from .hrm_text import HrmTextQModel
from .hunyuan_v1_dense import HunYuanDenseV1QModel
from .hunyuan_v1_moe import HunYuanMoEV1QModel
from .hunyuan_vl import HunYuanVLQModel
from .hy_v3 import HYV3QModel
from .hymba import HymbaQModel
from .instella import InstellaQModel
from .inkling import InklingMMQModel
from .inkling2_loop import Inkling2LoopQModel
from .internlm import InternLMQModel
from .internlm2 import InternLM2QModel
from .intern_s2_preview import InternS2PreviewQModel
from .interns2_mobius import InternS2MobiusQModel
from .interns1 import InternS1QModel
from .internvl import InternVLQModel
from .iquestloopcoder import IQuestLoopCoderQModel
from .iquest_q1 import IQuestQ1QModel
from .internvl_chat import InternVLChatQModel
from .k2_horizon import K2HorizonGPTQ, K2HorizonQModel
from .kimi_k3 import KimiK3QModel, KimiLinearQModel
from .lfm2_vl import LFM2VLQModel
from .lfm3 import LFM3QModel
from .lfm3_omni import LFM3OmniQModel
from .lfm3_vl import LFM3VLQModel
from .mage_vl import MageVLQModel
from .llama4 import Llama4QModel, Llama4TextQModel
from .mimo import MimoQModel
from .minicpm3 import MiniCpm3QModel
from .minicpm_sala import MiniCPMSALAQModel
from .minicpm_o import MiniCPMOQModel
from .minicpmv import MiniCPMVQModel
from .minicpmv_4_6 import MiniCPMV4_6QModel
from .minimax_m2 import MiniMaxM2GPTQ
from .minimax_m3_vl import MiniMaxM3VLGPTQ
from .ministral3 import Ministral3GPTQ
from .mimo_v2 import MimoV2QModel
from .mixtral import MixtralQModel
from .mllama import MLlamaQModel, MLlamaTextQModel
from .mobilellm import MobileLLMQModel
from .moss import MossQModel
from .mpt import MptQModel
from .muse_glimmer import MuseGlimmerQModel
from .nanbeige import NanbeigeQModel
from .nemotron_labs_diffusion import NemotronLabsDiffusionQModel
from .nemotron_h_puzzle import NemotronHPuzzleQModel
from .olmo2 import Olmo2QModel
from .olmo3 import Olmo3QModel
from .olmo_hybrid import OlmoHybridQModel
from .olmoe import OlmoeQModel
from .openvla import OpenVLAQModel
from .opt import OptQModel
from .ouro import OuroQModel
from .ovis import OvisQModel
from .ovis2_5 import Ovis2_5QModel
from .ovis2_6_moe import Ovis2_6_MoeQModel
from .ovis2_6_moe import Ovis2_6_NextQModel
from .paddleocr_vl import PaddleOCRVLQModel
from .phi import PhiQModel
from .phi3 import Phi3QModel
from .phi3small import Phi3SmallQModel
from .plamo3 import Plamo3QModel
from .qwen import QwenQModel
from .qwen2 import Qwen2QModel
from .qwen2_5_vl import Qwen2_5_VLQModel, Qwen2_5_VLTextQModel
from .qwen2_audio import Qwen2AudioGPTQ
from .qwen2_moe import Qwen2MoeQModel
from .qwen2_vl import Qwen2VLQModel, Qwen2VLTextQModel
from .qwen3 import Qwen3QModel
from .qwen3_moe import Qwen3MoeQModel
from .qwen_drive import QwenDriveQModel
from .qwen3_vl import Qwen3_VLQModel, Qwen3_VL_MoeQModel
from .qwen4 import Qwen4MoeQModel, Qwen4MoeTextQModel, Qwen4QModel, Qwen4TextQModel
from .qwen4_exp import Qwen4ExpQModel, Qwen4ExpTextQModel
from .rw import RwgQModel
from .smolvlm import SmolVLMQModel
from .solar_open import SolarOpenQModel
from .solar_open2 import SolarOpen2QModel
from .spark2_5 import Spark2_5QModel
from .starcoder2 import Starcoder2QModel
from .step3p5 import Step3p5QModel
from .step3p7 import Step3p7QModel
from .step5 import Step5TextQModel, Step5VLQModel
from .step_robotics import StepRoboticsQModel
from .telechat2 import TeleChat2QModel
from .unlimited_ocr import UnlimitedOCRQModel
from .xing4_0 import Xing4_0QModel
from .xverse import XverseQModel
from .falcon_h1 import FalconH1QModel
from .falcon_mamba import FalconMambaQModel
from .jamba import JambaQModel
from .zamba import ZambaQModel
from .zamba2 import Zamba2QModel
from .zdtaichu5 import ZDTaichu5QModel
from .pangu_alpha import PanguAlphaQModel
from .longcat_flash import LongCatFlashQModel
from .locateanything import LocateAnythingQModel
from .apertus import Apertus1p5QModel, Apertus1p5TextQModel, ApertusQModel
from .axk2 import AXK2QModel
from .klear import KlearQModel
from .laguna import LagunaQModel
from .llava import LlavaQModel
from .llava_qwen2 import LlavaQwen2QModel
from .nemotron_h import NemotronHQModel
from .qwen3_omni_moe import Qwen3OmniMoeGPTQ
from .mistral3 import Mistral3GPTQ
from .mistral_large4 import MistralLarge4QModel
from .afmoe import AfMoeQModel
from .agnes import AgnesQModel
from .glm4v import Glm4vGPTQ
from .glm4v_moe import Glm4vMoeQModel, Glm4vMoeTextQModel
from .voxtral import VoxtralGPTQ
from .voxtral_realtime import VoxtralRealtimeQModel
from .glm4_moe_lite import Glm4MoeLiteQModel

from .dory import DoryQModel
from .ergo import ErgoQModel
from .granite_docling import GraniteDoclingQModel
from .hy_v4_vl import HYV4VLQModel
from .inkling2 import Inkling2QModel
from .jev import JevQModel
from .jet_nemotron import JetNemotronQModel
from .kolibri1_1 import Kolibri1_1QModel
from .language_variants import (
    InternLM3QModel,
    IQuestCoderQModel,
    Param2MoeQModel,
    SarvamMoEQModel,
    SarvamMLAQModel,
)
from .lara_mini import LaraMiniQModel
from .llava_onevision1_5 import LlavaOnevision15QModel
from .minicpm5_moe import MiniCPM5MoeQModel
from .omniasr import OmniASRQModel
from .sdar import SDARQModel
