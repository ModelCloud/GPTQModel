# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import torch
from torch.nn import functional as F
from transformers import AddedToken
from transformers.feature_extraction_utils import BatchFeature
from transformers.image_processing_backends import TorchvisionBackend
from transformers.image_utils import PILImageResampling, make_nested_list_of_images
from transformers.processing_utils import ProcessorMixin
from transformers.utils import cached_file

from ..native.auto import NativeTokenizer, _checkpoint_json


_PALIGEMMA_TOKENIZER = "google/paligemma-3b-pt-224"
_PALIGEMMA_REVISION = "35e4f46485b4d07967e7e9935bc3786aad50687c"


class PI05ImageProcessor(TorchvisionBackend):
    do_convert_rgb = True
    do_resize = True
    do_pad = True
    do_rescale = True
    do_normalize = True
    size = {"max_height": 224, "max_width": 224}
    pad_size = {"height": 224, "width": 224}
    resample = PILImageResampling.BICUBIC
    image_mean = (0.5, 0.5, 0.5)
    image_std = (0.5, 0.5, 0.5)

    def __init__(self, image_seq_length=256, **kwargs):
        super().__init__(**kwargs)
        self.image_seq_length = image_seq_length


class PI05Processor(ProcessorMixin):
    def __init__(
        self,
        image_processor=None,
        tokenizer=None,
        chat_template=None,
        state_mean=None,
        state_std=None,
        actions_mean=None,
        actions_std=None,
        state_q01=None,
        state_q99=None,
        actions_q01=None,
        actions_q99=None,
        max_state_dim=32,
        chunk_size=50,
        **kwargs,
    ):
        super().__init__(image_processor, tokenizer, chat_template=chat_template)
        self.image_token = getattr(tokenizer, "image_token", "<image>")
        tokenizer.add_special_tokens(
            {"extra_special_tokens": [AddedToken(self.image_token, normalized=False, special=True)]},
            replace_extra_special_tokens=False,
        )
        # PaliGemma's location and segment tokens occupy fixed positions in its vocabulary.
        tokenizer.add_tokens([f"<loc{i:04d}>" for i in range(1024)] + [f"<seg{i:03d}>" for i in range(128)])
        self.image_token_id = tokenizer.convert_tokens_to_ids(self.image_token)
        self.image_seq_length = image_processor.image_seq_length
        self.state_mean, self.state_std = state_mean, state_std
        self.actions_mean, self.actions_std = actions_mean, actions_std
        self.state_q01, self.state_q99 = state_q01, state_q99
        self.actions_q01, self.actions_q99 = actions_q01, actions_q99
        self.max_state_dim = max_state_dim
        self.chunk_size = chunk_size

    @classmethod
    def _resolve_subprocessors(cls, pretrained_model_name_or_path, processor_dict, **kwargs):
        kwargs.pop("config", None)
        kwargs.pop("trust_remote_code", None)
        kwargs.pop("code_revision", None)
        selection = {
            key: kwargs[key]
            for key in ("revision", "subfolder", "cache_dir", "local_files_only", "token")
            if key in kwargs
        }
        policy = {} if processor_dict else _checkpoint_json(pretrained_model_name_or_path, "config.json", **selection)
        legacy = policy.get("type") == "pi05"
        tokenizer = kwargs.pop("tokenizer", None)
        image_processor = kwargs.pop("image_processor", None)
        if legacy:
            processor_dict.setdefault("max_state_dim", policy.get("max_state_dim", 32))
            processor_dict.setdefault("chunk_size", policy.get("chunk_size", 50))
            if image_processor is None:
                height, width = policy.get("image_resolution", (224, 224))
                image_processor = PI05ImageProcessor(
                    size={"max_height": height, "max_width": width},
                    pad_size={"height": height, "width": width},
                    image_seq_length=(height // 14) * (width // 14),
                )
            if (
                tokenizer is None
                and cached_file(
                    pretrained_model_name_or_path,
                    "tokenizer.json",
                    _raise_exceptions_for_missing_entries=False,
                    _raise_exceptions_for_connection_errors=False,
                    **selection,
                )
                is None
            ):
                recipe = _checkpoint_json(pretrained_model_name_or_path, "policy_preprocessor.json", **selection)
                source = next(
                    (
                        step.get("config", {}).get("tokenizer_name")
                        for step in recipe.get("steps", [])
                        if step.get("registry_name") == "tokenizer_processor"
                    ),
                    None,
                )
                if source != _PALIGEMMA_TOKENIZER:
                    raise ValueError(
                        "This PI0.5 checkpoint has no local tokenizer. Pass tokenizer= with its tokenizer instance."
                    )
                # The tokenizer has a separate repository and revision. Never forward the policy subfolder.
                access = {
                    key: selection[key] for key in ("cache_dir", "local_files_only", "token") if key in selection
                }
                try:
                    tokenizer = NativeTokenizer.from_pretrained(
                        _PALIGEMMA_TOKENIZER, model_type="paligemma", revision=_PALIGEMMA_REVISION, **access
                    )
                except (OSError, ValueError) as error:
                    raise OSError(
                        f"PI0.5 requires the tokenizer from {_PALIGEMMA_TOKENIZER}. Supply tokenizer= with a loaded "
                        "tokenizer, or grant access to the PaliGemma repository and cache its tokenizer files."
                    ) from error
        if tokenizer is None:
            tokenizer = NativeTokenizer.from_pretrained(pretrained_model_name_or_path, **selection)
        if image_processor is None:
            image_processor = PI05ImageProcessor.from_pretrained(pretrained_model_name_or_path, **selection)
        processor_dict.update(tokenizer=tokenizer, image_processor=image_processor)
        return processor_dict, kwargs

    def _normalize(self, values, kind):
        values = torch.as_tensor(values, dtype=torch.float32)
        low, high = getattr(self, kind + "_q01"), getattr(self, kind + "_q99")
        if low is not None and high is not None:
            low, high = values.new_tensor(low), values.new_tensor(high)
            return 2 * (values - low) / (high - low + 1.0e-8) - 1
        mean, std = getattr(self, kind + "_mean"), getattr(self, kind + "_std")
        if mean is None or std is None:
            raise ValueError(f"Processing {kind} requires dataset normalization statistics")
        return (values - values.new_tensor(mean)) / (values.new_tensor(std) + 1.0e-8)

    def __call__(self, images=None, text=None, actions=None, state=None, **kwargs):
        cameras = make_nested_list_of_images(images)
        tasks = [text] if isinstance(text, str) else text
        if tasks is None or len(tasks) != len(cameras):
            raise ValueError("Each camera batch needs one task prompt")
        states = None
        if state is not None:
            states = self._normalize(state, "state").reshape(len(tasks), -1)
            states = ((states + 1) * 128).floor().clamp(-1, 255).long().tolist()

        views = [len(row) for row in cameras]
        flat = self.image_processor(
            [image for row in cameras for image in row], return_tensors="pt", **kwargs.pop("images_kwargs", {})
        ).pixel_values
        pixels = torch.nn.utils.rnn.pad_sequence(flat.split(views), batch_first=True)
        camera_mask = (
            torch.arange(pixels.shape[1], device=pixels.device)[None]
            < torch.tensor(views, device=pixels.device)[:, None]
        )
        prompts = []
        for i, task in enumerate(tasks):
            command = task.strip().replace("_", " ").replace("\n", " ")
            state_text = "" if states is None else ", State: " + " ".join(map(str, states[i]))
            prompts.append(
                self.image_token * (views[i] * self.image_seq_length)
                + self.tokenizer.bos_token
                + f"Task: {command}{state_text};\nAction: "
            )

        output_type = kwargs.pop("return_tensors", "pt")
        text_options = {
            "padding": "max_length",
            "max_length": 200,
            "padding_side": "right",
            **kwargs.pop("text_kwargs", {}),
            **kwargs,
        }
        encoded = self.tokenizer(prompts, **text_options)
        result = {**encoded, "pixel_values": pixels, "pixel_attention_mask": camera_mask}
        if actions is not None:
            targets = self._normalize(actions, "actions")
            if targets.ndim == 2:
                targets = targets.unsqueeze(0)
            if targets.shape[-1] > self.max_state_dim or targets.shape[1] != self.chunk_size:
                raise ValueError("Action chunks must match chunk_size and fit max_state_dim")
            result["actions"] = F.pad(targets, (0, self.max_state_dim - targets.shape[-1]))
        return BatchFeature(result, tensor_type=output_type)
