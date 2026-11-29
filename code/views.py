"""Fixed overlapping views for the same detector and image."""

import torch
from torchvision.ops import box_iou

from detector import image_candidates

CROP_FRACTION = 0.625
CORNERS = ((0, 0), (1, 0), (0, 1), (1, 1))


def crops(width, height):
    crop_w = round(width * CROP_FRACTION)
    crop_h = round(height * CROP_FRACTION)
    for right, bottom in CORNERS:
        left = right * (width - crop_w)
        top = bottom * (height - crop_h)
        yield left, top, left + crop_w, top + crop_h


def forward_views(model, images, *, flip=False):
    if images.ndim == 4:
        base = model(images)
        return base, model(images.flip((-1,))) if flip else None, None

    full = images[:, 0].contiguous(memory_format=torch.channels_last)
    base = model(full)
    mirror = model(full.flip((-1,))) if flip else None
    windows = [model(images[:, index].contiguous(memory_format=torch.channels_last))
               for index in range(1, images.shape[1])]
    return base, mirror, windows


def tiled_candidates(model, base, windows, index, active, size, native_size, top_count):
    boxes, quality, raw = base
    regions = [(boxes, quality, raw)]
    width, height = native_size
    edge_margin = size * 0.014
    for (right, bottom), (left, top, x2, y2), output in zip(CORNERS, crops(width, height), windows):
        boxes, q, logits = image_candidates(model, output, index, active, size, top_count=400)
        # A crop can cut an object at an internal edge. Keep the full-image
        # candidate available for those objects and retain real tile boundaries.
        mask = torch.ones(len(boxes), dtype=torch.bool, device=boxes.device)
        if right:
            mask &= boxes[:, 0] >= edge_margin
        else:
            mask &= boxes[:, 2] <= size - edge_margin
        if bottom:
            mask &= boxes[:, 1] >= edge_margin
        else:
            mask &= boxes[:, 3] <= size - edge_margin
        box_scale = boxes.new_tensor(((x2 - left) / width, (y2 - top) / height) * 2)
        origin = boxes.new_tensor((left * size / width, top * size / height) * 2)
        regions.append((boxes[mask] * box_scale + origin, q[mask], logits[mask]))

    confirmed = [torch.zeros(len(q), dtype=torch.bool, device=q.device) for _, q, _ in regions]
    for i, (a, qa, _) in enumerate(regions):
        for j in range(i + 1, len(regions)):
            b, qb, _ = regions[j]
            if len(a) and len(b):
                agreement = (box_iou(a, b) >= 0.50) & (qa[:, None] >= 0.30) & (qb[None, :] >= 0.30)
                confirmed[i] |= agreement.any(dim=1)
                confirmed[j] |= agreement.any(dim=0)

    boxes, quality, raw = (torch.cat(parts) for parts in zip(*regions))
    selected = quality.topk(min(len(quality), top_count)).indices
    return boxes[selected], quality[selected], raw[selected], torch.cat(confirmed)[selected]
