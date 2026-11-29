"""Fit a box-quality calibrator on released, annotated Set A training sites."""

import numpy as np
import torch
from torch.nn import functional as F
from torchvision.ops import box_iou

from detector import image_candidates
from train import Tiles, batches


def quality_features(boxes, quality, embeddings, size):
    dimensions = ((boxes[:, 2:] - boxes[:, :2]).clamp_min(1) / size).log()
    semantic = F.normalize(embeddings.float(), dim=-1) * (embeddings.shape[-1] ** 0.5)
    return torch.cat((quality.clamp(1e-4, 1 - 1e-4).logit()[:, None], dimensions, semantic), dim=1)


def blend_quality(boxes, quality, embeddings, size, probe, blend):
    features = quality_features(boxes, quality, embeddings, size)
    weights = features.new_tensor(probe["weights"])
    estimated = (features @ weights + probe["bias"]).sigmoid()
    return torch.lerp(quality, estimated, blend)


def training_pairs(model, folder, size, device, batch, workers):
    data = Tiles(folder, size, subset="train", annotated=True, require_boxes=True)
    gen = np.random.default_rng(773)
    data.samples = [data.samples[index] for index in gen.permutation(len(data))[:220]]
    rows, targets = [], []
    with torch.no_grad():
        for images, annotations, _ in batches(data, batch, workers):
            outputs = model(images.to(device))
            for index, (truth, _) in enumerate(annotations):
                boxes, q, embedding = image_candidates(model, outputs, index, 0, size, top_count=1200,
                                                        embeddings=True)
                iou = box_iou(boxes, truth.to(device)).amax(dim=1)
                for condition, label in ((iou >= 0.55, 1.0), ((iou >= 0.14) & (iou < 0.34), 0.0)):
                    indices = condition.nonzero().flatten()
                    if len(indices):
                        indices = indices[torch.linspace(0, len(indices) - 1,
                                                          min(len(indices), 96), device=device).long()]
                        rows.append(quality_features(boxes[indices], q[indices], embedding[indices], size))
                        targets.append(q.new_full((len(indices),), label))
    return torch.cat(rows), torch.cat(targets)


def fit_quality_probe(model, folder, size, device, batch, workers):
    features, labels = training_pairs(model, folder, size, device, batch, workers)
    pos = int(labels.sum())
    neg = len(labels) - pos
    if min(pos, neg) < 32:
        raise ValueError(f"Need enough labelled localization pairs for a calibrator ({pos}, {neg}).")
    weights = torch.nn.Parameter(torch.zeros(features.shape[1], device=device))
    bias = torch.nn.Parameter(torch.zeros((), device=device))
    balance = torch.where(labels > 0.5, 0.5 / pos, 0.5 / neg)
    optimizer = torch.optim.LBFGS((weights, bias), max_iter=40, line_search_fn="strong_wolfe")

    def objective():
        optimizer.zero_grad()
        per_example = F.binary_cross_entropy_with_logits(features @ weights + bias, labels, reduction="none")
        loss = (per_example * balance).sum() + 0.015 * weights.square().sum()
        loss.backward()
        return loss

    optimizer.step(objective)
    return {"weights": weights.detach().cpu().tolist(), "bias": float(bias.detach()),
            "positive_examples": pos, "nearby_negative_examples": neg}
