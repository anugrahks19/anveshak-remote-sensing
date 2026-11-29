"""A scratch-trained aerial detector with class-independent boxes and fixed class slots."""

from collections import OrderedDict
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18
from torchvision.ops import FeaturePyramidNetwork, generalized_box_iou_loss


STRIDES = (4, 8, 16, 32)
NUM_CLASSES = 50
FEATURES = 64


class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        norm = partial(nn.GroupNorm, 16)
        backbone = resnet18(weights=None, norm_layer=norm)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.stages = nn.ModuleList((backbone.layer1, backbone.layer2, backbone.layer3, backbone.layer4))
        self.pyramid = FeaturePyramidNetwork((64, 128, 256, 512), FEATURES)
        self.head = nn.Sequential(nn.Conv2d(FEATURES, FEATURES, 3, padding=1), norm(FEATURES), nn.SiLU())
        self.geometry = nn.Conv2d(FEATURES, 4, 3, padding=1)
        self.objectness = nn.Conv2d(FEATURES, 1, 3, padding=1)
        self.embedding = nn.Conv2d(FEATURES, FEATURES, 1)
        self.class_weights = nn.Parameter(torch.empty(NUM_CLASSES, FEATURES))
        self.class_bias = nn.Parameter(torch.zeros(NUM_CLASSES))
        nn.init.normal_(self.class_weights, std=0.1)
        nn.init.constant_(self.objectness.bias, -2.2)
        nn.init.normal_(self.geometry.weight, std=0.02)
        nn.init.zeros_(self.geometry.bias)
        with torch.no_grad():
            self.geometry.bias[2:].fill_(1.6)

    def forward(self, images):
        x = self.stem(images.float() / 127.5 - 1.0)
        layers = OrderedDict()
        for index, stage in enumerate(self.stages):
            x = stage(x)
            layers[str(index)] = x
        results = []
        for feature in self.pyramid(layers).values():
            hidden = self.head(feature)
            results.append((self.objectness(hidden), self.geometry(hidden), self.embedding(hidden)))
        return results

    def class_logits(self, features, classes):
        return logits(features, self.class_weights[:classes], self.class_bias[:classes])


def logits(features, weights, bias):
    return 12 * (F.normalize(features.float(), dim=-1) @ F.normalize(weights.float(), dim=-1).T) + bias


def instances_at_cells(boxes, height, width, stride):
    centers = (boxes[:, :2] + boxes[:, 2:]) * (0.5 / stride)
    offsets = torch.arange(-1, 2, device=boxes.device)
    yy, xx = torch.meshgrid(offsets, offsets, indexing="ij")
    locations = centers.floor().long()[:, None, :] + torch.stack((xx.flatten(), yy.flatten()), dim=1)
    delta = locations.float() + 0.5 - centers[:, None, :]
    inside = ((locations[..., 0] >= 0) & (locations[..., 0] < width) &
              (locations[..., 1] >= 0) & (locations[..., 1] < height))
    cells = (locations[..., 1] * width + locations[..., 0])[inside]
    gt = torch.arange(len(boxes), device=boxes.device)[:, None].expand_as(inside)[inside]
    distance = delta.square().sum(dim=-1)[inside]
    cost = (distance * 1_000_000).round().long() * len(boxes) + gt
    best = torch.full((height * width,), torch.iinfo(torch.long).max, device=boxes.device)
    best.scatter_reduce_(0, cells, cost, reduce="amin", include_self=True)
    chosen = best[cells] == cost
    return cells[chosen], gt[chosen]


def cell_centers(indices, width):
    return torch.stack((indices.remainder(width), indices // width), dim=-1).float() + 0.5


def decoded_boxes(regression, indices, width, stride):
    grid = cell_centers(indices, width)
    regression = regression.float()
    center = (grid + regression[:, :2].clamp(-8, 8)) * stride
    half_size = regression[:, 2:].clamp(-4, 6).exp() * (stride / 2)
    return torch.cat((center - half_size, center + half_size), dim=-1)


def gather_sites(outputs, targets):
    for image_idx, (boxes, classes) in enumerate(targets):
        if not len(boxes):
            continue
        sizes = ((boxes[:, 2:] - boxes[:, :2]).prod(dim=1)).sqrt()
        levels = torch.bucketize(sizes, sizes.new_tensor((44, 96, 200)))
        for level, (scores, geometry, embedding) in enumerate(outputs):
            height, width = scores.shape[-2:]
            subset = levels == level
            level_boxes, level_classes = boxes[subset], classes[subset]
            cells, matches = instances_at_cells(level_boxes, height, width, STRIDES[level])
            yield (level, width, cells, level_boxes[matches], level_classes[matches],
                   embedding[image_idx].flatten(1).T, scores[image_idx].flatten().float(),
                   geometry[image_idx].flatten(1).T)


def loss_terms(model, outputs, targets, class_reweight, *, refine=False):
    cls_features, cls_labels = [], []
    object_loss = sum(level[0].sum() * 0.0 for level in outputs)
    box_loss = sum(level[1].sum() * 0.0 for level in outputs)
    positives = 0
    for level, width, cells, gt_boxes, gt_labels, features, q, params in gather_sites(outputs, targets):
        if len(cells):
            positives += len(cells)
            stride = STRIDES[level]
            regression = params[cells].float()
            decoded = decoded_boxes(regression, cells, width, stride)
            box_loss = box_loss + generalized_box_iou_loss(decoded, gt_boxes, reduction="sum")
            if refine:
                target_size = (gt_boxes[:, 2:] - gt_boxes[:, :2]) / stride
                target_center = (gt_boxes[:, 2:] + gt_boxes[:, :2]) / (2 * stride)
                encoded = torch.cat((target_center - cell_centers(cells, width), target_size.log()), dim=1)
                box_loss = box_loss + 0.25 * F.smooth_l1_loss(regression, encoded, beta=0.3, reduction="sum")
                with torch.no_grad():
                    intersection = (torch.minimum(decoded[:, 2:], gt_boxes[:, 2:]) -
                                    torch.maximum(decoded[:, :2], gt_boxes[:, :2])).clamp_min(0).prod(dim=1)
                    union = ((decoded[:, 2:] - decoded[:, :2]).prod(dim=1) +
                             (gt_boxes[:, 2:] - gt_boxes[:, :2]).prod(dim=1) - intersection)
                    quality = (intersection / union.clamp_min(1e-6)).clamp(0.15, 1.0)
                # Keep a small foreground target for poorly localized positive sites.
                quality = 0.18 + 0.82 * quality
                object_loss = object_loss + F.binary_cross_entropy_with_logits(q[cells], quality, reduction="sum")
            else:
                object_loss = object_loss + F.softplus(-q[cells]).sum()
            cls_features.append(features[cells])
            cls_labels.append(gt_labels)
        # Limit weak negative gradients in partially annotated Set A. Empty
        # tiles are unresolved, and Set B does not use this loss.
        negative = torch.ones(len(q), dtype=torch.bool, device=q.device)
        negative[cells] = False
        q_negative = q[negative]
        if len(q_negative):
            scale = (3.0 if refine else 0.45) * max(32, len(cells)) / len(q_negative)
            object_loss = object_loss + scale * (q_negative.sigmoid().square() * F.softplus(q_negative)).sum()
    if cls_features:
        cls_loss = F.cross_entropy(model.class_logits(torch.cat(cls_features), 30),
                                   torch.cat(cls_labels), weight=class_reweight)
    else:
        cls_loss = sum(level[2].sum() * 0.0 for level in outputs)
    normalizer = max(64, positives)
    return object_loss / normalizer, 3.0 * box_loss / normalizer, cls_loss


def image_candidates(model, outputs, image_idx, active_classes, size, top_count=1200, *, embeddings=False):
    boxes, quality, class_logits = [], [], []
    for level, (scores, geometry, features) in enumerate(outputs):
        flat_scores = scores[image_idx].flatten().float().sigmoid()
        q, indices = flat_scores.topk(min(len(flat_scores), max(250, top_count // 2)))
        box = decoded_boxes(geometry[image_idx].flatten(1).T[indices], indices, scores.shape[-1], STRIDES[level])
        boxes.append(box.clamp_(0, size))
        quality.append(q)
        sites = features[image_idx].flatten(1).T[indices]
        class_logits.append(sites if embeddings else model.class_logits(sites, active_classes))
    quality = torch.cat(quality)
    selected = quality.topk(min(len(quality), top_count)).indices
    return torch.cat(boxes)[selected], quality[selected], torch.cat(class_logits)[selected]
