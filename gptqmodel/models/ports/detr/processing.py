# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..d_fine.processing import DFineImageProcessor, DFineProcessor
from ..yolos.processing import YolosImageProcessor


class DetrImageProcessor(DFineImageProcessor):
    size = {"shortest_edge": 800, "longest_edge": 1333}
    do_normalize = True
    default_to_square = False
    do_pad = True
    model_input_names = ["pixel_values", "pixel_mask"]
    post_process_object_detection = YolosImageProcessor.post_process_object_detection

    def __init__(self, **kwargs):
        # The published table detector stores its two edge limits as separate scalars.
        if isinstance(kwargs.get("size"), int) and kwargs.get("max_size") is not None:
            kwargs["size"] = {"shortest_edge": kwargs["size"], "longest_edge": kwargs.pop("max_size")}
        super().__init__(**kwargs)

    def _preprocess(self, images, *, do_pad, pad_size=None, return_tensors=None, **kwargs):
        batch = super()._preprocess(images, do_pad=False, pad_size=None, return_tensors=None, **kwargs)
        if do_pad:
            batch["pixel_values"], batch["pixel_mask"] = self.pad(
                batch["pixel_values"], pad_size=pad_size, return_mask=True
            )
        return batch.convert_to_tensors(return_tensors)


class DetrProcessor(DFineProcessor):
    model_input_names = DetrImageProcessor.model_input_names

    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        return cls(DetrImageProcessor.load(src, **kwargs))
