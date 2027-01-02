# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Definition-owned, lazy loaders for modeling code shipped with GPT-QModel."""

from dataclasses import dataclass
from importlib import import_module
from typing import Callable


_OPTIONAL_MODULE_EXTRAS = {
    "PIL": "media",
    "torchvision": "media",
    "einops": "media",
    "cv2": "video",
    "qwen_vl_utils": "video",
    "soundfile": "audio",
    "scipy": "audio",
    "librosa": "audio",
}


def _local_class(path: str):
    module, _, name = path.rpartition(".")
    if not module.startswith("gptqmodel.") or not name.isidentifier():
        raise ValueError(f"Local model classes must belong to gptqmodel: {path!r}")
    try:
        return getattr(import_module(module), name)
    except ModuleNotFoundError as exc:
        extra = _OPTIONAL_MODULE_EXTRAS.get(exc.name)
        if extra is None:
            raise
        raise ImportError(f"{name} requires {exc.name}. Install it with `pip install 'gptqmodel[{extra}]'`.") from exc


def _checkpoint_keys(src, subfolder=None) -> list[str]:
    """Tensor keys of the selected local checkpoint, without reading weights."""

    from pathlib import Path

    from ..utils.checkpoint_paths import assert_source_read_allowed, resolve_checkpoint_subfolder
    from ..weight_loader.session import CheckpointSession

    path = Path(resolve_checkpoint_subfolder(src, subfolder))
    if not path.is_dir():
        return []
    keys = {}
    candidates = sorted((*path.glob("*.safetensors"), *path.glob("*.safetensors.index.json")))
    for file in candidates:
        assert_source_read_allowed(str(path), str(file), kind="safetensors checkpoint")
        session = CheckpointSession(src=file)
        keys.update(session.weight_map)
    return list(keys)


@dataclass(frozen=True)
class LocalModelLoader:
    """Use as a definition's ``loader``; checkpoint ``auto_map`` is never read.

    Class paths are trusted package metadata, never values from config.json.
    Importing a definition does not import its optional modeling dependencies.
    """

    config_class: str
    model_class: str
    processor_class: str | None = None
    tokenizer_class: str | None = None
    # Explicit opt-in for released config.json files that omit model_type.
    # These are trusted class names supplied by the package, never import paths
    # or a heuristic derived from a checkpoint directory/model identifier.
    config_architectures: tuple[str, ...] = ()
    # Immutable, package-declared normalization defaults, consumed by Tokenicer
    # after class selection. Explicit caller options take precedence.
    tokenicer_options: tuple[tuple[str, object], ...] = ()
    # Model types whose released tokenizer exists only as checkpoint Python
    # (tokenizer_config.json ``auto_map``). Model and config stay package-owned;
    # only the tokenizer may run checkpoint code, and only with both
    # ``trust_remote_code=True`` and the safety bypass.
    remote_tokenizer_model_types: tuple[str, ...] = ()
    # Family-specific eager aliases take precedence if the runtime slot exists.
    checkpoint_key_for_load: Callable[[str], str] | None = None
    # Recover misplaced tensor names from the selected, validated shard headers.
    checkpoint_index_from_shard_headers: bool = False

    def __post_init__(self):
        if not isinstance(self.tokenicer_options, tuple) or any(
            not isinstance(option, tuple) or len(option) != 2
            or not isinstance(option[0], str) or not option[0].isidentifier()
            or option[0] in {"config", "model_config", "trust_remote_code", "code_revision"}
            for option in self.tokenicer_options
        ) or len(dict(self.tokenicer_options)) != len(self.tokenicer_options):
            raise ValueError("Local tokenicer_options must be unique normalization option pairs")
        if not isinstance(self.remote_tokenizer_model_types, tuple) or any(
            not isinstance(name, str) or not name or name != name.lower() for name in self.remote_tokenizer_model_types
        ):
            raise ValueError("Local remote_tokenizer_model_types must be a tuple of lowercase model types")
        if not isinstance(self.config_architectures, tuple) or any(
            not isinstance(name, str) or not name.isidentifier() for name in self.config_architectures
        ):
            raise ValueError("Local config_architectures must be a tuple of class names")
        paths = (self.config_class, self.model_class)
        if self.processor_class is not None:
            paths += (self.processor_class,)
        if self.tokenizer_class is not None:
            paths += (self.tokenizer_class,)
        for path in paths:
            module, _, name = path.rpartition(".")
            if not module.startswith("gptqmodel.") or not name.isidentifier():
                raise ValueError(f"Local model classes must belong to gptqmodel: {path!r}")

    def validate_checkpoint(self, config):
        """Reject a declared prediction-only head when restoring a causal LM."""
        task = self.model_class.rsplit(".", 1)[-1]
        architectures = getattr(config, "architectures", None)
        if task.endswith(("ForCausalLM", "LMHeadModel")) and architectures and all(
            architecture.endswith(("ForSequenceClassification", "ForTokenClassification",
                                   "ForQuestionAnswering", "ForMultipleChoice", "ForNextSentencePrediction"))
            for architecture in architectures
        ):
            raise ValueError(f"Checkpoint declares {architectures}, but this definition loads {task}.")

    def load_config(self, src, **kwargs):
        kwargs.pop("trust_remote_code", None)
        kwargs.pop("code_revision", None)
        config = _local_class(self.config_class).load(src, **kwargs)
        self.validate_checkpoint(config)
        return config

    def build(self, config, **kwargs):
        kwargs.pop("trust_remote_code", None)
        kwargs.pop("code_revision", None)
        return _local_class(self.model_class).build(config, **kwargs)

    def load(self, src, **kwargs):
        kwargs.pop("trust_remote_code", None)
        kwargs.pop("code_revision", None)
        if kwargs.get("config") is None:
            kwargs["config"] = self.load_config(src, **kwargs)
        else:
            self.validate_checkpoint(kwargs["config"])
        # GPT-QModel supplies its own kernels. Keep Hub kernelization opt-in at load.
        kwargs.setdefault("use_kernels", False)
        kwargs["use_safetensors"] = True
        if kwargs.get("key_mapping") is None:
            key_mapping = self._native_key_mapping(
                src,
                kwargs["config"],
                subfolder=kwargs.get("subfolder"),
            )
            if key_mapping:
                kwargs["key_mapping"] = key_mapping
        return _local_class(self.model_class).load(src, **kwargs)

    def _native_key_mapping(self, src, config, *, subfolder=None):
        """Exact legacy -> canonical renames for direct checkpoint loading.

        The lazy loader validates each rename against the shell; the direct
        path needs the same mapping up front. Build the
        runtime name set on ``meta`` so no weights are allocated.
        """

        import pcre
        import torch

        from gptqmodel_torch.checkpoint_keys import native_checkpoint_key_mapping

        try:
            keys = _checkpoint_keys(src, subfolder=subfolder)
        except Exception:
            # Mapping discovery is optional. The framework load below retains
            # the canonical error and trust boundary for an unreadable shard.
            return None
        if not keys:
            return None
        try:
            with torch.device("meta"):
                model = _local_class(self.model_class).build(config)
            runtime = set(model.state_dict())
        except Exception:
            return None
        mapping = native_checkpoint_key_mapping(
            runtime,
            keys,
            base_model_prefix=getattr(model, "base_model_prefix", None),
        )
        if self.checkpoint_key_for_load is not None:
            for key in keys:
                if key in runtime:
                    continue
                candidate = self.checkpoint_key_for_load(key)
                if candidate in runtime:
                    mapping[key] = candidate
        # The conversion engine applies patterns in sequence. A discovered
        # layer_norm.weight must never rewrite a nested self_attn_layer_norm.weight.
        return {f"^{pcre.escape(source)}$": target for source, target in mapping.items()} or None

    def load_processor(self, src, **kwargs):
        if self.processor_class is None:
            raise ValueError("This local model loader does not declare a processor class")
        kwargs.pop("trust_remote_code", None)
        kwargs.pop("code_revision", None)
        return _local_class(self.processor_class).load(src, **kwargs)

    def load_tokenizer(self, src, *, auth: str | None = None, **kwargs):
        from gptqmodel.models.ports.native.auto import NativeTokenizer, _hub_options
        from gptqmodel.utils.checkpoint_paths import native_load_options
        from gptqmodel_torch.tokenization import Tokenicer
        from gptqmodel_torch.tokenization.owned_bytelevel import enable_owned_bytelevel_decode

        if self.tokenizer_class is None:
            raise ValueError("This local model loader does not declare a tokenizer class")
        kwargs.pop("trust_remote_code", None)
        kwargs.pop("code_revision", None)
        options = _hub_options(auth, kwargs)
        provider = _local_class(self.tokenizer_class)
        kwargs = Tokenicer.prepare_load_kwargs(src, **options)
        if issubclass(provider, NativeTokenizer):
            kwargs = native_load_options(kwargs)
        tokenizer = Tokenicer.load_provider(provider, src, **kwargs)
        return enable_owned_bytelevel_decode(tokenizer, options)


def local_model_loader(model_type):
    """Resolve only definition-owned metadata, with no global HF registration."""
    from .auto import MODEL_MAP_CASEFOLD

    definition = MODEL_MAP_CASEFOLD.get(str(model_type or "").lower())
    loader = getattr(definition, "loader", None)
    return loader if isinstance(loader, LocalModelLoader) else None


def is_legacy_ministral(payload):
    # The original Ministral 2410 config used the Mistral model type but explicitly
    # alternated full-context and sliding-window layers.
    schedule = payload.get("layer_types")
    return (payload.get("model_type") == "mistral" and isinstance(schedule, list)
            and "full_attention" in schedule and "sliding_attention" in schedule)


def is_legacy_lighton_ocr(payload):
    return payload.get("model_type") == "mistral3" and payload.get("architectures") in (
        ["LightOnOCRForConditionalGeneration"], ["LightOnOcrForConditionalGeneration"],
    )


def is_donut_vision_checkpoint(payload):
    encoder, decoder = payload.get("encoder"), payload.get("decoder")
    return (payload.get("model_type") == "vision-encoder-decoder" and isinstance(encoder, dict)
            and encoder.get("model_type") == "donut-swin" and isinstance(decoder, dict)
            and decoder.get("model_type") == "mbart")


def is_trocr_vision_checkpoint(payload):
    encoder, decoder = payload.get("encoder"), payload.get("decoder")
    return (payload.get("model_type") == "vision-encoder-decoder" and isinstance(encoder, dict)
            and encoder.get("model_type") == "vit" and isinstance(decoder, dict)
            and decoder.get("model_type") == "trocr")


def local_model_loader_for_config(payload):
    """Select trusted package metadata without executing checkpoint code.

    A present model_type is authoritative except for known released aliases.
    Legacy inference requires every architecture to name the same unique
    package-declared loader; partial matches and conflicting declarations fail
    before either trust handling or a Transformers dynamic-module lookup.
    """
    if payload.get("model_type", "umt5") == "umt5":
        from .definitions.umt5 import umt5_definition

        definition = umt5_definition(payload.get("architectures"))
        if definition is not None:
            return definition.loader

    if payload.get("model_type") == "bridgetower":
        from .definitions.bridgetower import bridgetower_definition

        return bridgetower_definition(payload.get("architectures")).loader

    # The original BridgeTower ITM checkpoint identifies only its two encoders.
    if (
        "model_type" not in payload and "architectures" not in payload
        and payload.get("link_tower_type") == "add"
        and payload.get("share_cross_modal_transformer_layers") is True
        and isinstance(payload.get("text_config"), dict)
        and isinstance(payload.get("vision_config"), dict)
        and payload["text_config"].get("architectures") == ["BridgeTowerTextModel"]
        and payload["vision_config"].get("architectures") == ["BridgeTowerVisionModel"]
    ):
        from .definitions.bridgetower import BridgeTowerQModel

        return BridgeTowerQModel.loader

    if payload.get("model_type") == "nystromformer":
        from .definitions.nystromformer import nystromformer_definition

        return nystromformer_definition(payload.get("architectures")).loader

    if payload.get("model_type") == "maskformer" and payload.get("architectures") == ["MaskFormerModel"]:
        from .definitions.maskformer import MaskFormerFeaturesQModel

        return MaskFormerFeaturesQModel.loader

    if payload.get("model_type") == "hiera":
        from .definitions.hiera import hiera_definition

        return hiera_definition(payload.get("architectures")).loader

    if payload.get("model_type") == "switch_transformers" and payload.get("architectures") == ["SwitchTransformersModel"]:
        from .definitions.switch_transformers import SwitchTransformersFeaturesQModel

        return SwitchTransformersFeaturesQModel.loader

    if payload.get("model_type") == "seamless_m4t_v2" and payload.get("architectures") == ["SeamlessM4Tv2ForTextToText"]:
        from .definitions.seamless_m4t_v2 import SeamlessM4Tv2TextQModel

        return SeamlessM4Tv2TextQModel.loader

    if payload.get("model_type") == "swin":
        from .definitions.swin import swin_definition

        return swin_definition(payload.get("architectures")).loader

    if payload.get("model_type") == "megatron-bert":
        from .definitions.megatron_bert import megatron_bert_definition

        return megatron_bert_definition(payload.get("architectures")).loader

    if payload.get("model_type") == "ernie":
        from .definitions.ernie import ernie_definition

        return ernie_definition(payload.get("architectures")).loader

    if payload.get("model_type") == "vjepa2":
        from .definitions.vjepa2 import vjepa2_definition

        return vjepa2_definition(payload.get("architectures")).loader

    if payload.get("model_type") == "ijepa":
        from .definitions.ijepa import ijepa_definition

        return ijepa_definition(payload.get("architectures")).loader

    if payload.get("model_type") in ("dinov2", "dinov2_with_registers"):
        from .definitions.dinov2 import dinov2_definition

        return dinov2_definition(payload["model_type"], payload.get("architectures")).loader

    if payload.get("model_type") == "videomae":
        from .definitions.videomae import videomae_definition

        return videomae_definition(payload.get("architectures")).loader

    if payload.get("model_type") == "roberta-prelayernorm":
        from .definitions.roberta_prelayernorm import roberta_prelayernorm_definition

        return roberta_prelayernorm_definition(
            payload.get("architectures"), payload.get("is_decoder", False), payload.get("add_cross_attention", False),
        ).loader

    if payload.get("model_type") == "xlm-roberta-xl":
        from .definitions.xlm_roberta_xl import xlm_roberta_xl_definition

        return xlm_roberta_xl_definition(
            payload.get("architectures"), payload.get("is_decoder", False), payload.get("add_cross_attention", False),
        ).loader

    if payload.get("model_type") == "roformer":
        from .definitions.roformer import roformer_definition

        return roformer_definition(payload.get("architectures")).loader

    if payload.get("model_type") == "hubert":
        from .definitions.hubert import hubert_definition

        return hubert_definition(payload.get("architectures")).loader

    if payload.get("model_type") == "wav2vec2-conformer":
        from .definitions.wav2vec2_conformer import wav2vec2_conformer_definition

        return wav2vec2_conformer_definition(payload.get("architectures")).loader

    if payload.get("model_type") == "lxmert" and payload.get("architectures") == ["LxmertModel"]:
        from .definitions.lxmert import LxmertFeaturesQModel

        return LxmertFeaturesQModel.loader

    if payload.get("model_type") == "bert":
        from .definitions.bert import bert_definition

        return bert_definition(payload.get("architectures")).loader

    if payload.get("model_type") == "visual_bert" and payload.get("architectures") == ["VisualBertForPreTraining"]:
        from .definitions.visual_bert import VisualBertPreTrainingQModel

        return VisualBertPreTrainingQModel.loader

    if payload.get("model_type") == "visual_bert" and payload.get("architectures") == ["VisualBertModel"]:
        from .definitions.visual_bert import VisualBertFeaturesQModel

        return VisualBertFeaturesQModel.loader

    if payload.get("model_type") == "wav2vec2":
        from .definitions.wav2vec2 import wav2vec2_definition

        return wav2vec2_definition(payload.get("architectures")).loader

    if payload.get("model_type") == "wav2vec2-bert":
        from .definitions.wav2vec2_bert import wav2vec2_bert_definition

        return wav2vec2_bert_definition(payload.get("architectures")).loader

    if payload.get("model_type") == "mask2former" and payload.get("architectures") == ["Mask2FormerModel"]:
        from .definitions.mask2former import Mask2FormerFeaturesQModel

        return Mask2FormerFeaturesQModel.loader

    if payload.get("model_type") == "segformer":
        from .definitions.segformer import segformer_definition

        return segformer_definition(payload.get("architectures")).loader

    if payload.get("model_type") == "sew":
        from .definitions.sew import sew_definition

        return sew_definition(payload.get("architectures")).loader

    if payload.get("model_type") == "pp_doclayout_v2" and payload.get("architectures") == ["PPDocLayoutV2Model"]:
        from .definitions.pp_doclayout_v2 import PPDocLayoutV2FeaturesQModel

        return PPDocLayoutV2FeaturesQModel.loader

    if payload.get("model_type") == "pp_doclayout_v3" and payload.get("architectures") == ["PPDocLayoutV3Model"]:
        from .definitions.pp_doclayout_v3 import PPDocLayoutV3FeaturesQModel

        return PPDocLayoutV3FeaturesQModel.loader

    if payload.get("model_type") == "pp_doclayout_v4" and payload.get("architectures") == ["PPDocLayoutV4Model"]:
        from .definitions.pp_doclayout_v4 import PPDocLayoutV4FeaturesQModel

        return PPDocLayoutV4FeaturesQModel.loader

    if payload.get("model_type") == "deformable_detr" and payload.get("architectures") == ["DeformableDetrModel"]:
        from .definitions.deformable_detr import DeformableDetrFeaturesQModel

        return DeformableDetrFeaturesQModel.loader

    if payload.get("model_type") == "electra":
        from .definitions.electra import electra_definition

        return electra_definition(payload.get("architectures")).loader

    if payload.get("model_type") == "biogpt":
        from .definitions.biogpt import biogpt_definition

        return biogpt_definition(payload.get("architectures")).loader

    if payload.get("model_type") == "sew-d":
        from .definitions.sew_d import sewd_definition

        return sewd_definition(payload.get("architectures")).loader

    if payload.get("model_type") == "deberta":
        from .definitions.deberta import deberta_definition

        return deberta_definition(payload.get("architectures")).loader

    if payload.get("model_type") == "deberta-v2":
        from .definitions.deberta_v2 import deberta_v2_definition

        return deberta_v2_definition(payload.get("architectures")).loader

    if payload.get("model_type") == "d_fine" and payload.get("architectures") == ["DFineModel"]:
        from .definitions.d_fine import DFineFeaturesQModel

        return DFineFeaturesQModel.loader

    if payload.get("model_type") == "t5" and payload.get("architectures") == ["T5ForQuestionAnswering"]:
        from .definitions.t5_qa import T5QuestionAnsweringQModel

        return T5QuestionAnsweringQModel.loader

    if payload.get("model_type") == "openai-gpt" and payload.get("architectures") == ["OpenAIGPTForSequenceClassification"]:
        from .definitions.openai_gpt import OpenAIGPTClassificationQModel

        return OpenAIGPTClassificationQModel.loader

    if payload.get("model_type") == "mt5" and payload.get("architectures") == ["MT5EncoderModel"]:
        from .definitions.mt5 import MT5EncoderQModel

        return MT5EncoderQModel.loader

    if payload.get("model_type") == "mt5" and payload.get("architectures") == ["MT5ForSequenceClassification"]:
        from .definitions.mt5 import MT5SequenceClassificationQModel

        return MT5SequenceClassificationQModel.loader

    if payload.get("model_type") == "mt5" and payload.get("architectures") == ["MT5ForTokenClassification"]:
        from .definitions.mt5 import MT5TokenQModel

        return MT5TokenQModel.loader

    if payload.get("model_type") == "mt5" and payload.get("architectures") == ["MT5ForQuestionAnswering"]:
        from .definitions.mt5 import MT5QuestionAnsweringQModel

        return MT5QuestionAnsweringQModel.loader

    if payload.get("model_type") == "mt5" and payload.get("architectures") == ["MT5Model"]:
        from .definitions.mt5 import MT5FeaturesQModel

        return MT5FeaturesQModel.loader

    if payload.get("model_type") == "longt5" and "LongT5Model" in (payload.get("architectures") or ()):
        from .definitions.longt5 import LongT5FeaturesQModel

        return LongT5FeaturesQModel.loader

    if payload.get("model_type") == "seamless_m4t" and "SeamlessM4TForTextToText" in (payload.get("architectures") or ()):
        from .definitions.seamless_m4t import SeamlessM4TTextQModel

        return SeamlessM4TTextQModel.loader

    if payload.get("model_type") == "deimv2" and payload.get("architectures") == ["Deimv2Model"]:
        from .definitions.deimv2 import Deimv2FeaturesQModel

        return Deimv2FeaturesQModel.loader

    if payload.get("model_type") == "conditional_detr" and payload.get("architectures") == ["ConditionalDetrModel"]:
        from .definitions.conditional_detr import ConditionalDetrFeaturesQModel

        return ConditionalDetrFeaturesQModel.loader

    if payload.get("model_type") == "jetmoe" and "JetMoeForSequenceClassification" in (payload.get("architectures") or ()):
        from .definitions.jetmoe import JetMoeClassificationQModel

        return JetMoeClassificationQModel.loader
    if payload.get("model_type") == "persimmon" and "PersimmonForSequenceClassification" in (payload.get("architectures") or ()):
        from .definitions.persimmon import PersimmonClassificationQModel

        return PersimmonClassificationQModel.loader
    if payload.get("model_type") == "persimmon" and "PersimmonForTokenClassification" in (payload.get("architectures") or ()):
        from .definitions.persimmon import PersimmonTokenClassificationQModel

        return PersimmonTokenClassificationQModel.loader

    if payload.get("model_type") == "rf_detr":
        from .definitions.rf_detr import rf_detr_definition

        return rf_detr_definition(payload.get("architectures")).loader

    if payload.get("model_type") == "detr":
        from .definitions.detr import detr_definition

        return detr_definition(payload.get("architectures")).loader
    if payload.get("model_type") == "clap_audio_model" and payload.get("architectures") == ["ClapAudioModelWithProjection"]:
        from .definitions.clap import ClapAudioProjectionQModel

        return ClapAudioProjectionQModel.loader

    if payload.get("model_type") == "clap_text_model" and payload.get("architectures") == ["ClapTextModelWithProjection"]:
        from .definitions.clap import ClapTextProjectionQModel

        return ClapTextProjectionQModel.loader

    if payload.get("model_type") == "clip_text_model" and payload.get("architectures") == ["CLIPTextModelWithProjection"]:
        from .definitions.clip import CLIPTextProjectionQModel

        return CLIPTextProjectionQModel.loader

    if payload.get("model_type") == "clip_vision_model" and payload.get("architectures") == ["CLIPVisionModel"]:
        from .definitions.clip import CLIPVisionFeaturesQModel

        return CLIPVisionFeaturesQModel.loader

    if payload.get("model_type") == "t5" and payload.get("architectures") == ["T5ForTokenClassification"]:
        from .definitions.t5_token import T5TokenQModel

        return T5TokenQModel.loader

    if payload.get("model_type") == "luke":
        from .definitions.luke import luke_definition

        return luke_definition(payload.get("architectures")).loader

    if payload.get("model_type") == "squeezebert":
        from .definitions.squeezebert import squeezebert_definition

        return squeezebert_definition(payload.get("architectures")).loader
    if payload.get("model_type") == "modernbert":
        from .definitions.modernbert import modernbert_definition

        return modernbert_definition(payload.get("architectures")).loader

    if payload.get("model_type") == "modernbert-decoder":
        from .definitions.modernbert_decoder import modernbert_decoder_definition

        return modernbert_decoder_definition(payload.get("architectures")).loader

    if payload.get("model_type") == "udop":
        from .definitions.udop import udop_definition

        return udop_definition(payload.get("architectures")).loader

    if payload.get("model_type") == "vit_msn":
        from .definitions.vit_msn import vit_msn_definition

        return vit_msn_definition(payload.get("architectures")).loader

    if payload.get("model_type") == "levit":
        from .definitions.levit import levit_definition

        return levit_definition(payload.get("architectures")).loader

    if payload.get("model_type") == "mobilevit":
        from .definitions.mobilevit import mobilevit_definition

        return mobilevit_definition(payload.get("architectures")).loader
    if payload.get("model_type") == "doge" and payload.get("architectures") == ["DogeForSequenceClassification"]:
        from .definitions.doge import DogeClassificationQModel

        return DogeClassificationQModel.loader
    if payload.get("model_type") == "ctrl" and payload.get("architectures") == ["CTRLForSequenceClassification"]:
        from .definitions.ctrl import CTRLClassificationQModel

        return CTRLClassificationQModel.loader

    if payload.get("model_type") == "mbart":
        from .definitions.mbart import mbart_definition

        return mbart_definition(payload.get("architectures"), payload.get("is_encoder_decoder", True)).loader
    if payload.get("model_type") == "unispeech":
        from .definitions.unispeech import unispeech_definition

        return unispeech_definition(payload.get("architectures")).loader
    if payload.get("model_type") == "unispeech-sat":
        from .definitions.unispeech_sat import unispeech_sat_definition

        return unispeech_sat_definition(payload.get("architectures")).loader
    if payload.get("model_type") == "dpt":
        from .definitions.dpt import dpt_definition

        return dpt_definition(payload.get("architectures")).loader
    if payload.get("model_type") == "data2vec-audio":
        from .definitions.data2vec_audio import data2vec_audio_definition

        return data2vec_audio_definition(payload.get("architectures")).loader
    if payload.get("model_type") == "data2vec-vision":
        from .definitions.data2vec_vision import data2vec_vision_definition

        return data2vec_vision_definition(payload.get("architectures")).loader
    if payload.get("model_type") in ("big_bird", "camembert", "data2vec-text", "roc_bert", "xlm-roberta", "xmod"):
        from .auto import MODEL_MAP_CASEFOLD

        return MODEL_MAP_CASEFOLD[payload["model_type"]].for_architecture(
            payload.get("architectures"), payload.get("is_decoder", False), payload.get("add_cross_attention", False),
        ).loader
    if payload.get("model_type") == "rembert":
        from .definitions.rembert import rembert_definition

        return rembert_definition(
            payload.get("architectures"), payload.get("is_decoder", False), payload.get("add_cross_attention", False),
        ).loader

    if payload.get("model_type") == "roberta":
        from .definitions.roberta import roberta_definition

        return roberta_definition(
            payload.get("architectures"), payload.get("is_decoder", False), payload.get("add_cross_attention", False),
        ).loader

    if payload.get("model_type") == "beit":
        from .definitions.beit import beit_definition

        return beit_definition(payload.get("architectures")).loader
    if payload.get("model_type") == "marian":
        from .definitions.marian import marian_definition

        return marian_definition(payload.get("architectures")).loader
    if payload.get("model_type") == "wavlm":
        from .definitions.wavlm import wavlm_definition

        return wavlm_definition(payload.get("architectures")).loader
    if payload.get("model_type") == "whisper":
        from .definitions.seq_decoders import whisper_definition

        return whisper_definition(payload.get("architectures")).loader
    if is_legacy_ministral(payload):
        return local_model_loader("ministral")
    if is_legacy_lighton_ocr(payload):
        return local_model_loader("lighton_ocr")
    if is_donut_vision_checkpoint(payload):
        return local_model_loader("donut")
    if is_trocr_vision_checkpoint(payload):
        return local_model_loader("trocr_vision")
    if "model_type" in payload:
        return local_model_loader(payload["model_type"])
    architectures = payload.get("architectures")
    if not isinstance(architectures, (list, tuple)) or not architectures:
        return None
    names = {name for name in architectures if isinstance(name, str)}

    from .auto import MODEL_MAP_CASEFOLD

    candidates = []
    for definition in MODEL_MAP_CASEFOLD.values():
        loader = getattr(definition, "loader", None)
        if not isinstance(loader, LocalModelLoader) or not names.intersection(loader.config_architectures):
            continue
        if loader not in candidates:
            candidates.append(loader)
    if not candidates:
        # Unknown checkpoint families retain the ordinary explicit trust+bypass
        # policy. Merely having architectures metadata does not grant local trust.
        return None
    if any(not isinstance(name, str) for name in architectures) or len(candidates) != 1 or not names.issubset(candidates[0].config_architectures):
        raise ValueError("Ambiguous or conflicting package model architectures in checkpoint config")
    return candidates[0]


class DecoderCheckpointLoader(LocalModelLoader):
    """A shared config identifies this decoder, an encoder, or other prediction heads."""

    def validate_checkpoint(self, config):
        task = self.model_class.rsplit(".", 1)[-1]
        if config.architectures and task not in config.architectures:
            raise ValueError(f"This quantization definition requires a standalone {task} checkpoint.")
