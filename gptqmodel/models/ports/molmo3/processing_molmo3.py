# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pcre
import torch
from torch.nn import functional as F
from transformers.image_processing_utils import BatchFeature
from transformers.image_utils import make_flat_list_of_images
from transformers.processing_utils import ProcessorMixin
from transformers.video_utils import make_batched_videos


class Molmo3Processor(ProcessorMixin):
    return_mm_token_type_ids = True

    def __init__(self, image_processor=None, video_processor=None, tokenizer=None, chat_template=None, subpatch_location_size=4, **kwargs):
        self.subpatch_location_size = subpatch_location_size
        super().__init__(image_processor, video_processor, tokenizer, chat_template=chat_template)
        self.image_token = getattr(tokenizer, "image_token", "<|image|>")
        self.video_token = getattr(tokenizer, "video_token", "<|video|>")
        self.image_token_id = tokenizer.convert_tokens_to_ids(self.image_token)
        self.video_token_id = tokenizer.convert_tokens_to_ids(self.video_token)

    @property
    def model_input_names(self):
        return [*self.tokenizer.model_input_names, *self.image_processor.model_input_names, "mm_token_type_ids", "grounding_indices"]

    def _token(self, name, default):
        return getattr(self.tokenizer, name, default)

    def _image_prompt(self, grid):
        low_h, low_w, high_h, high_w = grid
        end = self._token("image_end_token", "<im_end>")
        low = self._token("image_low_res_token", "<im_low>")
        patch = self._token("image_patch_token", "<im_patch>")
        col = self._token("image_col_token", "<im_col>")
        return (
            self._token("low_res_image_start_token", "<low_res_im_start>") + low * (low_h * low_w) + end
            + self._token("image_start_token", "<im_start>") + (patch * high_w + col) * high_h + end
        )

    def _video_prompt(self, grid, metadata):
        frames, height, width = grid
        unit = self._token("image_patch_token", "<im_patch>") * (height * width)
        fps = getattr(metadata, "fps", None) or self.video_processor.max_fps
        indices = getattr(metadata, "frames_indices", None)
        if indices is None:
            indices = range(frames)
        text = " ".join(f"{index / fps:.1f} {unit}" for index in indices)
        return self._token("frame_start_token", "<frame_start>") + text + self._token("frame_end_token", "<frame_end>")

    def _modal_types(self, ids):
        names = (
            ("image_patch_token", "<im_patch>"), ("image_low_res_token", "<im_low>"),
            ("image_start_token", "<im_start>"), ("low_res_image_start_token", "<low_res_im_start>"),
            ("image_end_token", "<im_end>"), ("image_col_token", "<im_col>"),
            ("frame_start_token", "<frame_start>"), ("frame_end_token", "<frame_end>"),
        )
        codes = [self.tokenizer.convert_tokens_to_ids(self._token(name, default)) for name, default in names]
        vision_ids = {code for code in codes if code is not None and code != self.tokenizer.unk_token_id}
        result = []
        for row in ids:
            current = 1
            kinds = []
            for token in row:
                if token == codes[-2]:
                    current = 2
                kinds.append(current if token in vision_ids else 0)
                if token == codes[-1]:
                    current = 1
            result.append(kinds)
        return result

    def _image_records(self, images, options):
        media = self.image_processor(make_flat_list_of_images(images), return_tensors="pt", **options)
        grids = media["image_grids"].tolist()
        sizes = media["image_num_crops"].tolist()
        lengths = [low_h * low_w + h * w for low_h, low_w, h, w in grids]
        pixels = media["pixel_values"].split(sizes)
        positions = media["image_position_ids"].split(sizes)
        pooling = media["image_token_pooling"].split(lengths)
        return iter(
            (self._image_prompt(grid), grid, crop, pos, group, 2)
            for grid, crop, pos, group in zip(grids, pixels, positions, pooling)
        )

    def _video_records(self, videos, options):
        media = self.video_processor(make_batched_videos(videos), return_tensors="pt", return_metadata=True, **options)
        grids = media["video_grids"].tolist()
        counts = [grid[0] for grid in grids]
        lengths = [count * height * width for count, height, width in grids]
        metadata = media.get("video_metadata") or [None] * len(grids)
        pixels = media["pixel_values_videos"].split(counts)
        positions = media["video_position_ids"].split(counts)
        pooling = media["video_token_pooling"].split(lengths)
        return iter(
            (self._video_prompt(grid, details), [frames * height, width, 0, 0], crop, pos, group, frames)
            for grid, details, crop, pos, group in zip(grids, metadata, pixels, positions, pooling)
            for frames, height, width in (grid,)
        )

    def __call__(
        self, images=None, text=None, videos=None, return_tensors=None, padding=False,
        images_kwargs=None, videos_kwargs=None, text_kwargs=None, grounding_indices=None, grounding=None, **kwargs,
    ):
        if text is None:
            raise ValueError("Molmo3 needs text with a placeholder for every image or video")
        prompts = [text] if isinstance(text, str) else list(text)
        streams = {}
        if images is not None and (not isinstance(images, (list, tuple)) or images):
            streams[self.image_token] = self._image_records(images, images_kwargs or {})
        if videos is not None and (not isinstance(videos, (list, tuple)) or videos):
            streams[self.video_token] = self._video_records(videos, videos_kwargs or {})
        pattern = pcre.compile("|".join(pcre.escape(token) for token in (self.image_token, self.video_token)))
        grids, pixels, positions, pooling, expanded = [], [], [], [], []
        for prompt in prompts:
            time = 0

            def substitute(match):
                nonlocal time
                name = match[0]
                record = next(streams.get(name, iter(())), None)
                if record is None:
                    raise ValueError(f"No media input for {name}")
                replacement, grid, crop, coordinates, group, duration = record
                shifted = coordinates.clone()
                shifted[..., 0] += time
                time += duration
                grids.append(grid)
                pixels.append(crop)
                positions.append(shifted)
                pooling.append(group)
                return replacement

            expanded.append(pattern.sub(substitute, prompt))
        if any(next(source, None) is not None for source in streams.values()):
            raise ValueError("Every supplied visual needs a placeholder in the text")

        options = {"padding": padding, "return_attention_mask": True, "return_token_type_ids": False}
        options.update(text_kwargs or {})
        options.pop("return_tensors", None)
        options.update(kwargs)
        options.pop("return_mm_token_type_ids", None)
        encoded = dict(self.tokenizer(expanded, **options))
        if pixels:
            encoded["mm_token_type_ids"] = self._modal_types(encoded["input_ids"])
            widest = max(group.shape[-1] for group in pooling)
            encoded.update({
                "pixel_values": torch.cat(pixels),
                "image_grids": torch.tensor(grids),
                "image_num_crops": torch.tensor([len(crop) for crop in pixels]),
                "image_position_ids": torch.cat(positions),
                "image_token_pooling": torch.cat([F.pad(group, (0, widest - group.shape[-1]), value=-1) for group in pooling]),
            })
        if grounding_indices is None:
            batch = encoded["input_ids"]
            grounding_indices = self._prompt_grounding(batch, grounding if grounding is not None else [[] for _ in batch])
        elif grounding is not None:
            raise ValueError("Supply either grounding records or grounding_indices")
        encoded["grounding_indices"] = grounding_indices
        return BatchFeature(encoded, tensor_type=return_tensors)

    def _prompt_grounding(self, batch, records):
        if len(batch) != len(records):
            raise ValueError("Supply one list of grounding records per prompt")
        tokens = self.tokenizer.convert_tokens_to_ids
        patch = {
            tokens(self._token("point_patch_token", "<|POINT_PATCH|>")),
            tokens(self._token("center_patch_token", "<|CENTER_PATCH|>")),
        }
        part = tokens(self._token("point_subpatch_token", "<|POINT_SUBPATCH|>"))
        location = tokens(self._token("point_location_token", "<|POINT_LOC|>"))
        mask = tokens(self._token("segmentation_mask_token", "<|SEG_MASK|>"))
        payload = []
        for ids, messages in zip(batch, records):
            points = [point for entry in messages for point in entry.get("point_indices", ())]
            masks = [anchor for entry in messages for anchor in entry.get("mask_indices", ())]
            point_starts = [i for i, token in enumerate(ids[:-1]) if token in patch and ids[i + 1] == part]
            mask_starts = [i for i, token in enumerate(ids[:-1]) if token in patch and ids[i + 1] == mask]
            if len(points) != len(point_starts) or len(masks) != len(mask_starts):
                raise ValueError("Grounding records must match the point and mask tokens in the prompt")
            feedback = [[-1, -1, -1] for _ in ids]
            for where, (p, s, xy) in zip(point_starts, points):
                if where + 2 >= len(ids) or ids[where + 2] != location:
                    raise ValueError("A location token must follow each grounding subpatch")
                feedback[where + 1] = [p, -1, -1]
                feedback[where + 2] = [p, s, -1]
                if where + 3 < len(ids):
                    feedback[where + 3] = [p, s, xy]
            for where, anchor in zip(mask_starts, masks):
                feedback[where + 1] = [anchor, -1, -1]
            payload.append(feedback)
        return payload

    def _visual_grids(self, inputs):
        if "image_grids" not in inputs:
            return [[] for _ in inputs["input_ids"]]
        sizes = torch.as_tensor(inputs["image_grids"]).cpu()
        groups = torch.as_tensor(inputs["image_token_pooling"]).cpu().split((sizes[:, :2].prod(-1) + sizes[:, 2:].prod(-1)).tolist())
        positions = torch.as_tensor(inputs["image_position_ids"]).cpu().split(torch.as_tensor(inputs["image_num_crops"]).tolist())
        low_token = self.tokenizer.convert_tokens_to_ids(self._token("low_res_image_start_token", "<low_res_im_start>"))
        video_token = self.tokenizer.convert_tokens_to_ids(self._token("frame_start_token", "<frame_start>"))
        pending = iter(zip(groups, positions))
        return [
            [next(pending) for token in ids if int(token) in (low_token, video_token)]
            for ids in inputs["input_ids"]
        ]

    def post_process_grounding(self, generated_ids, grounding, inputs, target_sizes=None, video_metadata=None, mask_threshold=0.5):
        """Decode the patch coordinates and segmentation masks for each sequence."""
        if len(generated_ids) != len(grounding) or len(inputs["input_ids"]) != len(grounding):
            raise ValueError("Supply one grounding record and one prompt per generated sequence")
        result = []
        for row, (records, visuals) in enumerate(zip(grounding, self._visual_grids(inputs))):
            declared_sizes = None if target_sizes is None else target_sizes[row]
            result.append(self._decode_regions(records, visuals, declared_sizes, mask_threshold))
        return result

    def _decode_regions(self, records, visuals, declared_sizes, threshold):
        bounds = [0]
        for table, _ in visuals:
            bounds.append(bounds[-1] + len(table))
        side = self.subpatch_location_size
        output = []
        for patch, subpatch, location in records.point_indices:
            for index, ((table, positions), first, last) in enumerate(zip(visuals, bounds, bounds[1:])):
                if not first <= patch < last:
                    continue
                coords = positions.flatten(0, 1)
                time, y, x = coords[table[patch - first, subpatch]].tolist()
                h, w = (coords[coords[:, 0] == time, 1:].amax(0) + 1).tolist()
                sx, sy = (location % side + 0.5) / side, (location // side + 0.5) / side
                point = torch.tensor([[(x + sx) / w, (y + sy) / h]])
                if declared_sizes is not None:
                    height, width = declared_sizes[index]
                    point *= point.new_tensor([width, height])
                output.append({"type": "points", "label": None, "points": point, "image_index": index})
                break
        for anchor, scores in zip(records.mask_indices, records.mask_scores):
            for index, ((table, positions), first, last) in enumerate(zip(visuals, bounds, bounds[1:])):
                if not first <= anchor < last:
                    continue
                valid = (table >= 0) & (scores[first:last].cpu() >= 0).any(-1)
                coords = positions.flatten(0, 1)[table[valid]]
                if not coords.numel():
                    break
                values = scores[first:last].cpu()[valid]
                height, width = (coords[:, 1:].amax(0) + 1).tolist()
                grid = torch.zeros((1, side**2, height, width), dtype=values.dtype)
                grid[0, :, coords[:, 1], coords[:, 2]] = values.T
                mask = F.pixel_shuffle(grid, side)
                if declared_sizes is not None:
                    mask = F.interpolate(mask, size=declared_sizes[index], mode="bilinear", align_corners=False)
                output.append({"type": "segmentation", "label": None, "mask": mask[0, 0] >= threshold, "image_index": index})
                break
        return output
