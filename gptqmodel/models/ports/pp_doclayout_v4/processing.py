# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Scale page quadrilaterals and sort selected regions in reading order."""

import torch

from ..d_fine.processing import DFineProcessor
from ..pp_doclayout_v2.processing import PPDocLayoutV2ImageProcessor


def _reading_ranks(relative, successor):
    """Join confident successor links, then place each chain by its mean pairwise rank."""
    count = len(relative)
    if count < 2:
        return torch.zeros(count, dtype=torch.long, device=relative.device)
    predecessors = relative.float().sigmoid().sum(0).tolist()
    confidence, target = successor.max(-1)
    sources = (confidence > 0).nonzero().flatten()
    sources = sources[confidence[sources].argsort(descending=True, stable=True)]
    chains = [[index] for index in range(count)]
    for source, destination in torch.stack((sources, target[sources]), dim=1).tolist():
        left, right = chains[source], chains[destination]
        if left is right or left[-1] != source or right[0] != destination:
            continue
        left.extend(right)
        for index in right:
            chains[index] = left
    groups = [chain for index, chain in enumerate(chains) if chain[0] == index]
    groups.sort(key=lambda chain: sum(predecessors[i] for i in chain) / len(chain))
    sequence = [index for chain in groups for index in chain]
    return torch.tensor(sequence, device=relative.device).argsort()


class PPDocLayoutV4ImageProcessor(PPDocLayoutV2ImageProcessor):
    def resize(self, image, size, resample=None, **kwargs):
        # Round once after bicubic interpolation. The accelerated uint8 path can
        # saturate intermediate values at high-contrast page edges.
        if image.dtype == torch.uint8:
            scaled = super().resize(image.float(), size, resample, **kwargs)
            return scaled.clamp(0, 255).round().to(image.dtype)
        return super().resize(image, size, resample, **kwargs)

    def post_process_object_detection(self, outputs, threshold=0.5, target_sizes=None):
        boxes = outputs.pred_boxes.float()
        if target_sizes is None:
            raise ValueError("Provide target_sizes to map quadrilaterals to the original pages")
        sizes = torch.as_tensor(target_sizes, device=boxes.device)
        if sizes.shape != (boxes.shape[0], 2):
            raise ValueError("Provide one (height, width) pair per page")
        corners = boxes[..., 2:].unflatten(-1, (4, 2)) - 0.5 + boxes[..., None, :2]
        polygons = corners * sizes.flip(-1)[:, None, None, :]
        _, queries, classes = outputs.logits.shape
        scores, candidates = outputs.logits.sigmoid().flatten(1).topk(queries, dim=1)
        regions = candidates.div(classes, rounding_mode="floor")
        labels = candidates.remainder(classes)
        results = []
        for index, confidence in enumerate(scores):
            keep = torch.where(confidence > threshold)[0]
            # A region may have multiple labels, but contributes only once to the page order.
            unique, inverse = regions[index, keep].unique(return_inverse=True)
            order = outputs.relative_order_logits[index][unique][:, unique]
            successor = outputs.successor_order_logits[index][unique][:, unique]
            sequence = _reading_ranks(order, successor)[inverse]
            ranks, permutation = sequence.sort(stable=True)
            selected = keep[permutation]
            vertices = polygons[index, regions[index, selected]]
            results.append({
                "scores": confidence[selected],
                "labels": labels[index, selected],
                "polygon_points": vertices,
                "boxes": torch.cat((vertices.amin(1), vertices.amax(1)), dim=-1),
                "order_seq": ranks,
                "warp_params": outputs.warp_params[index],
            })
        return results


class PPDocLayoutV4Processor(DFineProcessor):
    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        return cls(PPDocLayoutV4ImageProcessor.load(src, **kwargs))
