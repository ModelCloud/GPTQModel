# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from torch.nn import functional as F

from ..depth_anything.processing import DepthAnythingImageProcessor, DepthAnythingProcessor
from ..runtime import BatchFeature
from ..runtime.image_utils import PILImageResampling


def padding(height, width):
    return tuple(int(3 * (dim / 2) ** 0.5) for dim in (height, width))


class ZoeDepthImageProcessor(DepthAnythingImageProcessor):
    resample = PILImageResampling.BILINEAR
    do_pad = True
    ensure_multiple_of = 32
    image_mean = [0.5] * 3
    image_std = [0.5] * 3
    size = {"height": 384, "width": 512}

    def _preprocess(
        self,
        images,
        *,
        do_resize,
        resample,
        size,
        do_rescale,
        rescale_factor,
        do_normalize,
        image_mean,
        image_std,
        do_pad,
        return_tensors,
        keep_aspect_ratio,
        ensure_multiple_of,
        **kwargs,
    ):
        from ..runtime.image_utils import pil_torch_interpolation_mapping

        interpolation = pil_torch_interpolation_mapping.get(resample, resample)
        mode = interpolation.value if interpolation is not None else "bilinear"
        values = []
        for image in images:
            batch = image[None].float()
            if do_rescale:
                batch = batch * rescale_factor
            if do_pad:
                h, w = padding(*image.shape[-2:])
                batch = F.pad(batch, (w, w, h, h), "reflect")
            if do_resize:
                target = self._resize_target(batch.shape[-2:], size, keep_aspect_ratio, ensure_multiple_of)
                if mode in ("bilinear", "bicubic"):
                    batch = F.interpolate(batch, (target.height, target.width), mode=mode, align_corners=True)
                else:
                    batch = self.resize(batch, target, resample=resample)
            if do_normalize:
                batch = self.normalize(batch, image_mean, image_std)
            values.append(batch[0])
        return BatchFeature({"pixel_values": values}, tensor_type=return_tensors)

    def post_process_depth_estimation(
        self, outputs, source_sizes=None, target_sizes=None, outputs_flipped=None, do_remove_padding=None
    ):
        depths = outputs.predicted_depth
        if outputs_flipped is not None:
            depths = (depths + outputs_flipped.predicted_depth.flip(-1)) / 2
        remove = self.do_pad if do_remove_padding is None else do_remove_padding
        if remove and source_sizes is None:
            raise ValueError("Removing ZoeDepth padding requires source sizes")
        if any(sizes is not None and len(sizes) != len(depths) for sizes in (source_sizes, target_sizes)):
            raise ValueError("Provide one size per depth map")
        results = []
        for i, depth in enumerate(depths):
            value = depth[None, None]
            if source_sizes is not None:
                h, w = map(int, source_sizes[i])
                ph, pw = padding(h, w) if remove else (0, 0)
                value = F.interpolate(value, (h + 2 * ph, w + 2 * pw), mode="bicubic", align_corners=False)
                value = value[:, :, ph : ph + h, pw : pw + w]
            if target_sizes is not None:
                value = F.interpolate(value, tuple(target_sizes[i]), mode="bicubic", align_corners=False)
            results.append({"predicted_depth": value[0, 0]})
        return results


class ZoeDepthProcessor(DepthAnythingProcessor):
    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        return cls(ZoeDepthImageProcessor.load(src, **kwargs))

    def post_process_depth_estimation(self, outputs, source_sizes=None, **kwargs):
        return self.image_processor.post_process_depth_estimation(outputs, source_sizes=source_sizes, **kwargs)
