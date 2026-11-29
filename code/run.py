"""Continue the fixed detector with new classes and export organizer-format CSVs."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F
from torchvision.ops import batched_nms, box_iou

from detector import gather_sites, image_candidates, logits, NUM_CLASSES
from quality_probe import blend_quality, fit_quality_probe
from train import Tiles, atomic_save, batches, choose_device, label_map, load_model, move
from views import forward_views, tiled_candidates


HEADER = ("image_id", "class_name", "score", "xmin", "ymin", "xmax", "ymax")
DEFAULT_POLICY = {"known_quality": 0.24, "known_confidence": 0.32, "new_margin": 0.55,
                  "unknown_quality": 0.54, "nms": 0.46}


def annotated_features(model, outputs, targets, size, *, proposals):
    if not proposals:
        for _, _, cells, _, labels, embeddings, _, _ in gather_sites(outputs, targets):
            if len(cells):
                yield embeddings[cells], labels
        return
    for image, (truth, labels) in enumerate(targets):
        boxes, _, embeddings = image_candidates(model, outputs, image, 0, size, top_count=1200, embeddings=True)
        iou, assignment = box_iou(boxes, truth).max(dim=1)
        # Give an object at most a few actual inference sites, even when its
        # detector response covers a large cluster of neighbouring cells.
        qualifying = (iou >= 0.45).nonzero().flatten()
        for obj in assignment[qualifying].unique():
            indices = qualifying[assignment[qualifying] == obj]
            good = indices[iou[indices].topk(min(len(indices), 3)).indices]
            yield embeddings[good], labels[assignment[good]]


@torch.inference_mode()
def feature_bank(model, dataset, classes, device, batch, workers, limit, *, proposals=False):
    by_class = {label: [] for label in classes}
    remaining = dict.fromkeys(classes, limit)
    for images, targets, _ in batches(dataset, batch, workers):
        remaining_labels = set(label for label, left in remaining.items() if left > 0)
        if not remaining_labels:
            break
        use = [(i, (boxes, y)) for i, (boxes, y) in enumerate(targets)
               if any(label in remaining_labels for label in y.tolist())]
        if not use:
            continue
        index, targets = zip(*use)
        images, targets = move(images[list(index)], targets, device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            outputs = model(images)
        for embeddings, labels in annotated_features(model, outputs, targets, dataset.size, proposals=proposals):
            features = embeddings.float().cpu()
            labels = labels.cpu()
            for label in labels.unique().tolist():
                if remaining.get(label, 0) <= 0:
                    continue
                indices = (labels == label).nonzero().flatten()
                count = min(len(indices), remaining[label], 24)
                selected = indices[torch.linspace(0, len(indices) - 1, count).long()]
                by_class[label].append(features[selected])
                remaining[label] -= count
    empty = [label for label, parts in by_class.items() if not parts]
    if empty and not proposals:
        raise ValueError(f"No training examples in label files for IDs {empty}")
    collected = [torch.cat(parts) for parts in by_class.values() if parts]
    features = torch.cat(collected) if collected else torch.empty((0, model.class_weights.shape[1]))
    labels = torch.cat([torch.full((limit - remaining[label],), label) for label in by_class])
    return features, labels


def enroll(args, device):
    start = time.perf_counter()
    model, state = load_model(args.start, device)
    old_classes = state["active"]
    end = old_classes + args.classes
    expected = (state["stage"], args.stage, old_classes)
    if expected not in (("A", "B", 30), ("B", "R2", 40)) or args.classes != 10 or end > NUM_CLASSES:
        raise ValueError("Use Set A for B and verified Round 1 B for R2.")
    if len(args.old) != (1 if args.stage == "B" else 2):
        raise ValueError("Pass Set A for B, or Set A followed by Set B for R2.")
    size = state["size"]
    subset = "train" if args.stage == "B" else "all"
    train = Tiles(args.new, size, subset=subset, annotated=True, require_boxes=True)
    torch.manual_seed(state["seed"])
    random.seed(state["seed"])
    # Feature caches contain only annotated regions of released training images.
    fresh_features, fresh_labels = feature_bank(model, train, range(old_classes, end),
                                                 device, args.batch, args.workers, limit=240)
    if args.matched_proposals:
        observed, observed_labels = feature_bank(model, train, range(old_classes, end), device,
                                                 args.batch, args.workers, limit=160, proposals=True)
        fresh_features = torch.cat((fresh_features, observed))
        fresh_labels = torch.cat((fresh_labels, observed_labels))
        print(f"IoU-matched features from released incoming labels: {len(observed)}", flush=True)
    refined = bool(state.get("refined_training"))
    if refined and args.stage == "B":
        train.augment = True
        train.zoom = True
        extra_features, extra_labels = feature_bank(model, train, range(old_classes, end),
                                                     device, args.batch, args.workers, limit=120)
        fresh_features = torch.cat((fresh_features, extra_features))
        fresh_labels = torch.cat((fresh_labels, extra_labels))
    past_features, past_labels = [], []
    for i, folder in enumerate(args.old):
        old = Tiles(folder, size, subset="train", annotated=True, require_boxes=True)
        rng = np.random.default_rng(state["seed"] + i)
        order = rng.permutation(len(old))
        old.samples = [old.samples[n] for n in order]
        label_range = range(30) if i == 0 else range(30, old_classes)
        replay_limit = 140 if args.hard_negatives else 80
        features, labels = feature_bank(model, old, label_range, device, args.batch, args.workers, limit=replay_limit)
        past_features.append(features)
        past_labels.append(labels)

    features = torch.cat([fresh_features, *past_features]).to(device)
    labels = torch.cat([fresh_labels, *past_labels]).to(device)
    with torch.no_grad():
        initial = torch.stack([F.normalize(F.normalize(features[labels == label], dim=-1).mean(dim=0), dim=0)
                               for label in range(old_classes, end)])
        old_weights = model.class_weights[:old_classes].detach()
        old_bias = model.class_bias[:old_classes].detach()
        old_scores = logits(features, old_weights, old_bias)
    weights = torch.nn.Parameter(initial)
    bias = torch.nn.Parameter(torch.zeros(end - old_classes, device=device))
    optimizer = torch.optim.AdamW((weights, bias), lr=0.018, weight_decay=0.01)
    counts = torch.bincount(labels, minlength=end).float().clamp_min(1)
    balanced = counts[labels].reciprocal()
    sample_weights = balanced
    for step in range(args.steps):
        if args.hard_negatives and step >= 60 and step % 20 == 0:
            with torch.no_grad():
                incoming = logits(features, weights, bias).amax(dim=1)
                confusion = torch.sigmoid((incoming - old_scores.amax(dim=1)) * 1.5)
                replay_boost = torch.where(labels < old_classes, 1.0 + 3.0 * confusion, 1.0)
                sample_weights = balanced * replay_boost
        index = torch.multinomial(sample_weights, min(384, len(features)), replacement=True)
        new_scores = logits(features[index], weights, bias)
        score = torch.cat((old_scores[index], new_scores), dim=1)
        loss = F.cross_entropy(score, labels[index]) + 0.01 * bias.square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        model.class_weights[old_classes:end].copy_(weights)
        model.class_bias[old_classes:end].copy_(bias)

    policy = state.get("policy", DEFAULT_POLICY)
    calibration = None
    if args.stage == "B":
        policy, calibration = calibrate_policy(model, args.old[0], args.new, size, device,
                                               args.batch, args.workers, refined=refined)
    elapsed = time.perf_counter() - start
    history = list(state.get("enrollment_history", []))
    history.append({"stage": args.stage, "seconds": elapsed, "new_feature_counts": counts[old_classes:end].int().tolist(),
                    "hard_negative_replay": args.hard_negatives,
                    "matched_proposals": args.matched_proposals,
                    "previous_sha256": file_hash(args.start)})
    output = {"model": model.state_dict(), "active": end, "previous_active": old_classes,
              "size": size, "stage": args.stage, "steps": state["steps"], "seed": state["seed"],
              "policy": policy, "policy_calibration": calibration, "enrollment_history": history,
              "refined_training": refined}
    if "inference_size" in state:
        output["inference_size"] = state["inference_size"]
    atomic_save(output, args.output)
    print(f"{args.stage} | activated {old_classes}-{end-1} | tiles={len(train)} | seconds={elapsed:.1f} | loss={loss.item():.3f}", flush=True)


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def class_decisions(logit, previous, policy):
    softmax = logit.softmax(dim=-1)
    confidence, labels = softmax.max(dim=-1)
    if previous:
        old = logit[:, :previous]
        old_raw, old_labels = old.max(dim=-1)
        old_confidence = old.softmax(dim=-1).amax(dim=-1)
        new_raw, new_labels = logit[:, previous:].max(dim=-1)
        new_probability = softmax.gather(1, (new_labels + previous)[:, None]).flatten()
        margin = torch.where(old_confidence >= 0.72, policy["new_margin"], 0.0)
        incoming_threshold = policy.get("new_confidence", policy["known_confidence"])
        new_wins = (new_raw > old_raw + margin) & (new_probability >= incoming_threshold)
        labels = torch.where(new_wins, new_labels + previous, old_labels)
        confidence = torch.where(new_wins, new_probability, old_confidence)
    return labels, confidence


def cross_conflicts(boxes, labels, class_conflict=None):
    if not len(boxes) or not np.any(labels >= 0):
        return np.ones(len(boxes), dtype=bool)
    if class_conflict is None and not np.any(labels == -1):
        return np.ones(len(boxes), dtype=bool)
    kept = np.ones(len(boxes), dtype=bool)
    areas = np.prod(boxes[:, 2:] - boxes[:, :2], axis=-1)
    unknown = labels == -1
    for index, box in enumerate(boxes):
        if not kept[index]:
            continue
        same_stream = unknown[index + 1:] == unknown[index]
        eligible = ~same_stream
        if class_conflict is not None and not unknown[index]:
            eligible |= labels[index + 1:] != labels[index]
        conflict = np.flatnonzero(kept[index + 1:] & eligible) + index + 1
        if len(conflict):
            regions = boxes[conflict]
            intersect = np.maximum(0, np.minimum(box[2:], regions[:, 2:]) -
                                   np.maximum(box[:2], regions[:, :2])).prod(axis=-1)
            cutoff = (np.where(unknown[conflict] == unknown[index], class_conflict, 0.5)
                      if class_conflict is not None else 0.5)
            kept[conflict[intersect >= cutoff * (areas[index] + areas[conflict] - intersect)]] = False
    return kept


def select_predictions(boxes, quality, raw, previous, policy, *, corroborated=None):
    labels, semantic = class_decisions(raw, previous, policy)
    finite = torch.isfinite(boxes).all(dim=-1) & torch.isfinite(quality) & torch.isfinite(semantic)
    valid = finite & ((boxes[:, 2:] - boxes[:, :2]) >= 1).all(dim=-1)
    known = (quality >= policy["known_quality"]) & (semantic >= policy["known_confidence"])
    unknown = (quality >= policy["unknown_quality"]) & (semantic < policy["known_confidence"])
    if policy.get("corroborate_unknown"):
        if corroborated is None:
            raise ValueError("Cross-window agreement is missing from the proposals.")
        unknown &= corroborated
    keep = valid & (known | unknown)
    label = torch.where(known, labels, -1)[keep]
    known_score = quality.pow(policy.get("known_quality_power", 1.0)) * semantic
    unknown_score = quality * (1 - semantic).pow(policy.get("unknown_novelty_power", 1.0))
    score = torch.where(known, known_score, unknown_score)[keep]
    boxes = boxes[keep]
    if not len(boxes):
        return boxes.cpu().numpy(), score.cpu().numpy(), label.cpu().numpy()
    keep_nms = batched_nms(boxes, score, label + 1, policy["nms"])
    selected_boxes = boxes[keep_nms]
    if policy.get("average_boxes"):
        neighbourhood = (box_iou(selected_boxes, boxes) >= 0.60) & (label[keep_nms, None] == label)
        weights = neighbourhood.float() * score.square()
        selected_boxes = (weights @ boxes) / weights.sum(dim=1, keepdim=True).clamp_min(1e-9)
    boxes = selected_boxes.cpu().numpy()
    score = score[keep_nms].cpu().numpy()
    label = label[keep_nms].cpu().numpy()
    order = np.lexsort((boxes[:, 3], boxes[:, 2], boxes[:, 1], boxes[:, 0], label, -score))
    boxes, score, label = boxes[order], score[order], label[order]
    if "unknown_cap" in policy:
        within_budget = (label >= 0) | ((label == -1).cumsum() <= policy["unknown_cap"])
        boxes, score, label = boxes[within_budget], score[within_budget], label[within_budget]
    keep_cross = np.flatnonzero(cross_conflicts(boxes, label, policy.get("class_conflict")))[:1000]
    return boxes[keep_cross], score[keep_cross], label[keep_cross]


def count_class_matches(scores, predicted, true_labels, overlap, records):
    used = np.zeros(len(true_labels), dtype=bool)
    for idx, (score, label) in enumerate(zip(scores, predicted)):
        if label < 0:
            continue
        possible = np.flatnonzero((true_labels == label) & ~used)
        hit = False
        if len(possible):
            best = possible[overlap[possible, idx].argmax()]
            if overlap[best, idx] >= 0.5:
                used[best] = True
                hit = True
        records[int(label)].append((float(score), hit))


def mean_ap50(records, totals):
    average_precision = []
    for label, count in totals.items():
        hits = np.asarray([hit for _, hit in sorted(records[label], key=lambda row: -row[0])],
                          dtype=np.float64)
        if not len(hits):
            average_precision.append(0.0)
            continue
        precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
        envelope = np.maximum.accumulate(precision[::-1])[::-1]
        average_precision.append(float(envelope[hits > 0].sum() / count))
    return float(np.mean(average_precision)) if average_precision else None


def unknown_matches(overlap, labels, predicted):
    unmatched = np.flatnonzero(labels == -1)
    matched = 0
    for index in np.flatnonzero(predicted == -1):
        if not len(unmatched):
            break
        best = int(overlap[unmatched, index].argmax())
        if overlap[unmatched[best], index] >= 0.5:
            matched += 1
            unmatched = np.delete(unmatched, best)
    return matched


def voted_candidates(base, mirrored, size):
    boxes, quality, raw = base
    other, other_quality, other_raw = mirrored
    other = torch.stack((size - other[:, 2], other[:, 1],
                         size - other[:, 0], other[:, 3]), dim=1)
    agreement, matched = box_iou(boxes, other).max(dim=1)
    reliable = agreement >= 0.5
    quality = torch.where(reliable, (quality + other_quality[matched]) * 0.5, quality * 0.72)
    raw = torch.where(reliable[:, None], (raw + other_raw[matched]) * 0.5, raw)
    return boxes, quality, raw


def prediction_inputs(model, outputs, image, active, size, mirrored=None, *, top_count=1200):
    base = image_candidates(model, outputs, image, active, size, top_count=top_count)
    if mirrored is None:
        return base
    other = image_candidates(model, mirrored, image, active, size, top_count=top_count)
    return voted_candidates(base, other, size)


def tile_inputs(model, outputs, image, active, size, info, mirror, windows, policy):
    base = prediction_inputs(model, outputs, image, active, size, mirror)
    if "quality_probe" in policy:
        boxes, q, raw = base
        _, _, features = image_candidates(model, outputs, image, active, size, embeddings=True)
        q = blend_quality(boxes, q, features, size, policy["quality_probe"], policy["probe_blend"])
        base = boxes, q, raw
    if windows is None:
        return (*base, None)
    return tiled_candidates(model, base, windows, image, active, size, info[1:], 1200)


@torch.inference_mode()
def calibrate_policy(model, folder_a, folder_b, size, device, batch, workers, *,
                     refined=False, previous_policy=None, audit_policy=None, balance_policy=None, window_policy=None,
                     rank_policy=None, probe_policy=None, partition="calibration"):
    sets = [Tiles(path, size, subset=partition, annotated=True, require_boxes=True)
            for path in (folder_a, folder_b)]
    rng = np.random.default_rng(22)
    sets[0].samples = [sets[0].samples[i] for i in rng.permutation(len(sets[0]))[:100]]
    policies = [DEFAULT_POLICY] + [
        {**DEFAULT_POLICY, "known_confidence": known, "unknown_quality": quality}
        for known in (0.28, 0.38, 0.46)
        for quality in (0.54, 0.70, 0.82)
    ]
    if refined:
        policies = [
            {**DEFAULT_POLICY, "known_quality": q, "known_confidence": confidence,
             "unknown_quality": unknown, "flip_vote": flip, "class_conflict": 0.80}
            for q, confidence in ((0.23, 0.28), (0.30, 0.32), (0.38, 0.40))
            for unknown in (0.39, 0.48, 0.57, 0.66)
            for flip in (False, True)
        ]
    elif previous_policy is not None:
        policies = [previous_policy] + [
            {**previous_policy, "known_quality": q, "known_confidence": confidence,
             "unknown_quality": unknown, "flip_vote": flip, "class_conflict": 0.80}
            for q, confidence in ((0.28, 0.36), (0.54, 0.37), (0.72, 0.40))
            for unknown in (0.82, 0.90, 0.94)
            for flip in (False, True)
        ]
    if audit_policy is not None:
        policies = [audit_policy]
    if balance_policy is not None:
        policies = [balance_policy] + [
            {**balance_policy, "new_confidence": confidence, "unknown_quality": threshold,
             "unknown_cap": cap}
            for confidence in (0.38, 0.46, 0.55, 0.64)
            for threshold, cap in ((0.50, 10), (0.56, 8), (0.60, 6), (0.64, 5))
        ]
    if window_policy is not None:
        policies = [window_policy] + [
            {**window_policy, "windows": True, "flip_vote": False, "corroborate_unknown": corroborate,
             "known_quality": known, "unknown_quality": unknown, "unknown_cap": cap}
            for known, unknown, cap in ((0.30, 0.55, 12), (0.34, 0.62, 8), (0.38, 0.66, 6),
                                        (0.34, 0.57, 8))
            for corroborate in (False, True)
        ]
    if rank_policy is not None:
        policies = [rank_policy] + [
            {**rank_policy, "average_boxes": average, "known_quality_power": quality_power,
             "unknown_novelty_power": novelty_power, "unknown_quality": threshold, "unknown_cap": cap}
            for average, quality_power in ((False, 1.7), (True, 1.0), (True, 1.7))
            for novelty_power, threshold, cap in ((1.0, rank_policy["unknown_quality"], 12), (0.0, 0.54, 6),
                                                  (0.5, 0.56, 10))
        ]
    if probe_policy is not None:
        parent, probe = probe_policy
        policies = [parent] + [
            {**parent, "quality_probe": probe, "probe_blend": blend, "unknown_quality": threshold, "unknown_cap": 12}
            for blend in (0.25, 0.5, 0.75) for threshold in (0.54, 0.62, 0.69)
        ]
    use_windows = any(policy.get("windows") for policy in policies)
    for tiles in sets:
        tiles.windows = use_windows
    use_mirror = any(policy.get("flip_vote") for policy in policies)
    use_probe = any("quality_probe" in policy for policy in policies)
    representatives = [torch.tensor([*range(30), *group], device=device)
                       for group in (range(30, 35), range(35, 40))]
    totals = [Counter(), Counter()]
    results = [[{"records": defaultdict(list), "unknown_rows": 0, "unknown_hits": 0}
                for _ in policies] for _ in representatives]
    for tiles in sets:
        for images, targets, info in batches(tiles, batch, workers):
            images = images.to(device)
            outputs, mirror, windows = forward_views(model, images, flip=use_mirror)
            for image, (truth, ids) in enumerate(targets):
                budget = 1200 if (use_windows or use_probe or rank_policy is not None or audit_policy is not None) else 650
                base = prediction_inputs(model, outputs, image, 40, size, top_count=budget)
                combined = (voted_candidates(base, image_candidates(
                    model, mirror, image, 40, size, top_count=budget), size) if mirror is not None else base)
                tiled = (tiled_candidates(model, base, windows, image, 40, size, info[image][1:], budget)
                         if use_windows else None)
                embeddings = (image_candidates(model, outputs, image, 40, size, top_count=budget, embeddings=True)[2]
                              if use_probe else None)
                calibrated = {}
                truth = truth.to(device)
                actual = ids.numpy()
                for fold, active in enumerate(representatives):
                    mapping = active.cpu().numpy()
                    targets_in_fold = np.where(np.isin(actual, mapping), actual, -1)
                    totals[fold].update(targets_in_fold.tolist())
                    for policy, result in zip(policies, results[fold]):
                        if policy.get("windows"):
                            boxes, q, raw, corroborated = tiled
                        else:
                            boxes, q, raw = combined if policy.get("flip_vote") else base
                            corroborated = None
                            if "quality_probe" in policy:
                                blend = policy["probe_blend"]
                                if blend not in calibrated:
                                    calibrated[blend] = blend_quality(boxes, q, embeddings, size,
                                                                        policy["quality_probe"], blend)
                                q = calibrated[blend]
                        final, scores, pred = select_predictions(boxes, q, raw[:, active], 30, policy,
                                                                  corroborated=corroborated)
                        pred = np.where(pred >= 0, mapping[pred], -1)
                        overlap = box_iou(truth, torch.as_tensor(final, device=device)).cpu().numpy()
                        count_class_matches(scores, pred, targets_in_fold, overlap, result["records"])
                        result["unknown_rows"] += int((pred == -1).sum())
                        result["unknown_hits"] += unknown_matches(overlap, targets_in_fold, pred)

    summaries = []
    for index, policy in enumerate(policies):
        measures = []
        for fold, counts in enumerate(totals):
            result = results[fold][index]
            known = mean_ap50(result["records"], {label: count for label, count in counts.items() if label >= 0})
            later = {label: count for label, count in counts.items() if label >= 30}
            new_ap = mean_ap50(result["records"], later) or 0.0
            new_guesses = [hit for label in later for _, hit in result["records"][label]]
            hits = result["unknown_hits"]
            # Unmatched rows are counted conservatively for threshold selection.
            # The released labels do not establish real unknown precision.
            unknown = 2 * hits / max(result["unknown_rows"] + counts[-1], 1)
            measures.append({"known_ap50": known, "proxy_unknown_f1": unknown,
                             "new_class_ap50": new_ap, "new_class_precision": sum(new_guesses) / max(len(new_guesses), 1),
                             "matched_unknown": hits, "proxy_unknown_boxes": counts[-1],
                             "proxy_unknown_precision": hits / max(result["unknown_rows"], 1),
                             "proxy_unknown_recall": hits / max(counts[-1], 1),
                             "unknown_alerts": result["unknown_rows"]})
        summaries.append({"index": index, "policy": policy, "folds": measures,
                          "mean_proxy": float(np.mean([
                              2 * m["known_ap50"] * m["proxy_unknown_f1"] /
                              max(m["known_ap50"] + m["proxy_unknown_f1"], 1e-9)
                              for m in measures]))})
    def known_mean(summary):
        return float(np.mean([m["known_ap50"] for m in summary["folds"]]))

    feasible = summaries
    if previous_policy is not None:
        floor = known_mean(summaries[0]) * 0.95
        feasible = [summary for summary in summaries if known_mean(summary) >= floor]
    if balance_policy is not None:
        parent = summaries[0]
        hits = sum(f["matched_unknown"] for f in parent["folds"])
        parent_novel_ap = sum(f["new_class_ap50"] for f in parent["folds"])
        feasible = [parent] + [
            summary for summary in summaries[1:]
            if sum(f["matched_unknown"] for f in summary["folds"]) >= max(4, hits + 1)
            and known_mean(summary) >= 0.95 * known_mean(parent)
            and sum(f["new_class_ap50"] for f in summary["folds"]) >= 0.95 * parent_novel_ap
        ]
    if window_policy is not None or rank_policy is not None or probe_policy is not None:
        parent = summaries[0]
        known_floor = known_mean(parent) * 0.98
        novel_floor = sum(f["new_class_ap50"] for f in parent["folds"]) * 0.95
        hits = sum(f["matched_unknown"] for f in parent["folds"])
        feasible = [parent] + [
            summary for summary in summaries[1:]
            if known_mean(summary) >= known_floor
            and sum(f["new_class_ap50"] for f in summary["folds"]) >= novel_floor
            and sum(f["matched_unknown"] for f in summary["folds"]) >= hits
        ]
    selected = max(feasible, key=lambda row: (row["mean_proxy"], known_mean(row), -row["index"]))
    without_vote = max((s for s in summaries if not s["policy"].get("flip_vote")),
                       key=lambda s: s["mean_proxy"], default=None)
    best_windows = max((s for s in summaries if s["policy"].get("windows")),
                       key=lambda s: s["mean_proxy"], default=None)
    best_alternative = max(summaries[1:], key=lambda s: s["mean_proxy"], default=None)
    if audit_policy is None:
        print(f"Selected export thresholds {selected['policy']} | conservative masked-class proxy", flush=True)
    return selected["policy"], {"selected": selected, "baseline": summaries[0],
                                "best_without_vote": without_vote, "best_windows": best_windows,
                                "best_alternative": best_alternative,
                                "partition": partition,
                                "tile_counts": [len(x) for x in sets]}


def development(args, device):
    start = time.perf_counter()
    model, state = load_model(args.checkpoint, device)
    policy = state.get("policy", DEFAULT_POLICY)
    if args.policy_from:
        policy = torch.load(args.policy_from, map_location="cpu", weights_only=True)["policy"]
    size = args.size or state.get("inference_size", state["size"])
    metrics = {}
    for folder in args.dataset:
        data = Tiles(folder, size, subset=args.partition, annotated=True, require_boxes=True,
                     windows=policy.get("windows", False))
        if len(data) > args.limit:
            rng = np.random.default_rng(67)
            data.samples = [data.samples[i] for i in rng.permutation(len(data))[:args.limit]]
        total, proposal_hits, correct, wrong_unknown, matched_unknown = 0, 0, 0, 0, 0
        small_total, small_hits, final_hits, unknown_rows = 0, 0, 0, 0
        label_totals, records = Counter(), defaultdict(list)
        with torch.inference_mode():
            for images, targets, info in batches(data, args.batch, args.workers):
                images, targets = move(images, targets, device)
                outputs, mirror, windows = forward_views(model, images, flip=policy.get("flip_vote", False))
                for i, (truth, labels) in enumerate(targets):
                    boxes, q, raw, corroborated = tile_inputs(model, outputs, i, state["active"], size,
                                                              info[i], mirror, windows, policy)
                    total += len(truth)
                    proposed = box_iou(truth, boxes).amax(dim=1) >= 0.5
                    proposal_hits += int(proposed.sum())
                    _, width, height = info[i]
                    dimensions = (truth[:, 2:] - truth[:, :2]) * truth.new_tensor((width, height)) / size
                    small = dimensions.amin(dim=1) < 16
                    small_total += int(small.sum())
                    small_hits += int((small & proposed).sum())
                    label_totals.update(label for label in labels.tolist() if label < state["active"])
                    final, scores, predicted = select_predictions(boxes, q, raw, state["previous_active"], policy,
                                                                  corroborated=corroborated)
                    unknown_rows += int((predicted == -1).sum())
                    if len(final):
                        iou = box_iou(truth, torch.as_tensor(final, device=device))
                        count_class_matches(scores, predicted, labels.cpu().numpy(), iou.cpu().numpy(), records)
                        overlap = iou >= 0.5
                        final_hits += int(overlap.any(dim=1).sum())
                        predicted = torch.as_tensor(predicted, device=device)
                        correct += int((overlap & (labels[:, None] == predicted)).any(dim=1).sum())
                        hits = (overlap & (predicted == -1)).any(dim=1)
                        wrong_unknown += int((hits & (labels < state["active"])).sum())
                        matched_unknown += int((hits & (labels >= state["active"])).sum())
        labelled_predictions = [hit for label in label_totals for _, hit in records[label]]
        metrics[folder.name] = {"tiles": len(data), "verified_boxes": total,
                                "proposal_coverage_at_50": proposal_hits / max(total, 1),
                                "under_16px_proposal_coverage_at_50": small_hits / max(small_total, 1),
                                "exported_box_coverage_at_50": final_hits / max(total, 1),
                                "correct_label_coverage_at_50": correct / max(total, 1),
                                "labelled_split_map50_proxy": mean_ap50(records, label_totals),
                                "labelled_known_precision50_proxy": sum(labelled_predictions) /
                                max(len(labelled_predictions), 1),
                                "evaluated_known_classes": len(label_totals),
                                "unknown_rows": unknown_rows,
                                "known_boxes_overlapping_unknown_flags": wrong_unknown,
                                "unseen_boxes_overlapping_unknown_flags": matched_unknown}
    payload = {"stage": state["stage"], "base_steps": state["steps"], "inference_size": size,
               "partition": args.partition,
               "elapsed_seconds": time.perf_counter() - start, "metrics": metrics,
               "enrollment_history": state.get("enrollment_history", [])}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)


@torch.inference_mode()
def export(args, device):
    model, state = load_model(args.checkpoint, device)
    labels = label_map(args.classes)
    if set(range(state["active"])) - labels.keys():
        raise ValueError("A class list must include every active model class ID.")
    policy = state.get("policy", DEFAULT_POLICY)
    size = state.get("inference_size", state["size"])
    data = Tiles(args.images, size, windows=policy.get("windows", False))
    if args.limit:
        data.samples = data.samples[:args.limit]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(".part")
    total_rows, n_unknown, processed = 0, 0, 0
    begin = time.perf_counter()
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(HEADER)
        for images, _, info in batches(data, args.batch, args.workers):
            images = images.to(device)
            outputs, mirror, windows = forward_views(model, images, flip=policy.get("flip_vote", False))
            for i, (tile, width, height) in enumerate(info):
                proposals, q, raw, corroborated = tile_inputs(model, outputs, i, state["active"], size,
                                                              info[i], mirror, windows, policy)
                boxes, scores, kinds = select_predictions(proposals, q, raw, state["previous_active"], policy,
                                                          corroborated=corroborated)
                factor = np.array((width, height, width, height), dtype=np.float32) / size
                rows = set()
                for box, score, kind in zip(boxes * factor, scores, kinds):
                    x1, y1, x2, y2 = (round(float(v), 3) for v in box)
                    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
                    label = "unknown" if kind == -1 else labels[int(kind)]
                    row = (tile, label, f"{float(score):.6f}", x1, y1, x2, y2)
                    if x1 < x2 and y1 < y2 and row not in rows:
                        writer.writerow(row)
                        rows.add(row)
                        n_unknown += int(kind == -1)
                total_rows += len(rows)
                processed += 1
            if processed % 100 < len(info) or processed == len(data):
                print(f"{processed}/{len(data)} tiles | {total_rows} rows | {n_unknown} unknown", flush=True)
    if len(data) and total_rows == 0:
        raise RuntimeError("No predictions survived. Inspect the checkpoint and development thresholds.")
    temp.replace(args.output)
    print(f"Exported {args.output} | seconds={time.perf_counter()-begin:.1f} | SHA256={file_hash(args.output)}", flush=True)


def compare_resolution(args, device):
    model, state = load_model(args.checkpoint, device)
    if state["stage"] != "B" or state["active"] != 40:
        raise ValueError("Resolution calibration requires the Round 1 checkpoint.")
    previous = state["policy_calibration"]["selected"]
    old_policy = state["policy"] if args.precision_policy else None
    policy, calibration = calibrate_policy(model, args.dataset_a, args.dataset_b, args.size, device,
                                           args.batch, args.workers, refined=bool(state.get("refined_training")),
                                           previous_policy=old_policy)
    candidate = calibration["selected"]
    known_previous = np.mean([fold["known_ap50"] for fold in previous["folds"]])
    known_candidate = np.mean([fold["known_ap50"] for fold in candidate["folds"]])
    use_candidate = (candidate["mean_proxy"] > previous["mean_proxy"] + 0.001
                     and known_candidate >= known_previous * 0.95)
    result = {"candidate_size": args.size, "baseline_size": state.get("inference_size", state["size"]),
              "baseline": previous, "candidate": candidate, "accepted": bool(use_candidate)}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    if use_candidate:
        state["inference_size"] = args.size
        state["policy"] = policy
        state["policy_calibration"] = calibration
        atomic_save(state, args.output)


def audit_unknown(args, device):
    model, state = load_model(args.checkpoint, device)
    size = state.get("inference_size", state["size"])
    _, report = calibrate_policy(model, args.dataset_a, args.dataset_b, size, device,
                                 args.batch, args.workers, audit_policy=state["policy"],
                                 partition=args.partition)
    report = {"audit": report["selected"], "tile_counts": report["tile_counts"],
              "split": args.partition, "base_train_steps": state["steps"]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


def balance_precision(args, device):
    model, state = load_model(args.checkpoint, device)
    size = state.get("inference_size", state["size"])
    policy, report = calibrate_policy(model, args.dataset_a, args.dataset_b, size, device,
                                      args.batch, args.workers, balance_policy=state["policy"])
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if policy != state["policy"]:
        state["policy"] = policy
        state["policy_calibration"] = report
        atomic_save(state, args.output)


def compare_windows(args, device):
    model, state = load_model(args.checkpoint, device)
    if state["stage"] != "B" or state["active"] != 40:
        raise ValueError("Window calibration requires 40 enrolled Round 1 classes.")
    size = state.get("inference_size", state["size"])
    policy, report = calibrate_policy(model, args.dataset_a, args.dataset_b, size, device,
                                      args.batch, args.workers, window_policy=state["policy"])
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if policy != state["policy"]:
        state["policy"] = policy
        state["policy_calibration"] = report
        atomic_save(state, args.output)


def compare_ranking(args, device):
    model, state = load_model(args.checkpoint, device)
    if state["stage"] != "B" or state["active"] != 40:
        raise ValueError("Ranking calibration requires 40 enrolled Round 1 classes.")
    size = state.get("inference_size", state["size"])
    policy, report = calibrate_policy(model, args.dataset_a, args.dataset_b, size, device,
                                      args.batch, args.workers, rank_policy=state["policy"])
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if policy != state["policy"]:
        state["policy"] = policy
        state["policy_calibration"] = report
        atomic_save(state, args.output)


def compare_probe(args, device):
    model, state = load_model(args.checkpoint, device)
    parent = state["policy"]
    if state["stage"] != "B" or parent.get("windows") or parent.get("flip_vote"):
        raise ValueError("Box quality calibration requires the single-view Round 1 model.")
    size = state.get("inference_size", state["size"])
    probe = fit_quality_probe(model, args.dataset_a, size, device, args.batch, args.workers)
    print(f"Fitted IoU calibrator on {probe['positive_examples']} positives and "
          f"{probe['nearby_negative_examples']} nearby negatives.", flush=True)
    policy, report = calibrate_policy(model, args.dataset_a, args.dataset_b, size, device,
                                      args.batch, args.workers, probe_policy=(parent, probe))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if policy != parent:
        state["policy"] = policy
        state["policy_calibration"] = report
        atomic_save(state, args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    update = sub.add_parser("enroll")
    update.add_argument("--start", type=Path, required=True)
    update.add_argument("--new", type=Path, required=True)
    update.add_argument("--old", type=Path, nargs="+", required=True)
    update.add_argument("--output", type=Path, required=True)
    update.add_argument("--stage", choices=("B", "R2"), required=True)
    update.add_argument("--classes", type=int, default=10)
    update.add_argument("--steps", type=int, default=160)
    update.add_argument("--hard-negatives", action="store_true")
    update.add_argument("--matched-proposals", action="store_true")
    audit = sub.add_parser("audit")
    audit.add_argument("--checkpoint", type=Path, required=True)
    audit.add_argument("--dataset", type=Path, nargs="+", required=True)
    audit.add_argument("--output", type=Path)
    audit.add_argument("--size", type=int)
    audit.add_argument("--policy-from", type=Path)
    audit.add_argument("--partition", choices=("calibration", "audit"), default="audit")
    audit.add_argument("--limit", type=int, default=220)
    predict = sub.add_parser("export")
    predict.add_argument("--checkpoint", type=Path, required=True)
    predict.add_argument("--classes", type=Path, nargs="+", required=True)
    predict.add_argument("--images", type=Path, required=True)
    predict.add_argument("--output", type=Path, required=True)
    predict.add_argument("--limit", type=int)
    comparison = sub.add_parser("compare-resolution")
    comparison.add_argument("--checkpoint", type=Path, required=True)
    comparison.add_argument("--dataset-a", type=Path, required=True)
    comparison.add_argument("--dataset-b", type=Path, required=True)
    comparison.add_argument("--size", type=int, required=True)
    comparison.add_argument("--report", type=Path, required=True)
    comparison.add_argument("--output", type=Path, required=True)
    comparison.add_argument("--precision-policy", action="store_true")
    unknown = sub.add_parser("audit-unknown")
    unknown.add_argument("--checkpoint", type=Path, required=True)
    unknown.add_argument("--dataset-a", type=Path, required=True)
    unknown.add_argument("--dataset-b", type=Path, required=True)
    unknown.add_argument("--output", type=Path, required=True)
    unknown.add_argument("--partition", choices=("calibration", "audit"), default="audit")
    balance = sub.add_parser("balance-precision")
    balance.add_argument("--checkpoint", type=Path, required=True)
    balance.add_argument("--dataset-a", type=Path, required=True)
    balance.add_argument("--dataset-b", type=Path, required=True)
    balance.add_argument("--output", type=Path, required=True)
    balance.add_argument("--report", type=Path, required=True)
    windows = sub.add_parser("compare-windows")
    windows.add_argument("--checkpoint", type=Path, required=True)
    windows.add_argument("--dataset-a", type=Path, required=True)
    windows.add_argument("--dataset-b", type=Path, required=True)
    windows.add_argument("--output", type=Path, required=True)
    windows.add_argument("--report", type=Path, required=True)
    ranking = sub.add_parser("compare-ranking")
    ranking.add_argument("--checkpoint", type=Path, required=True)
    ranking.add_argument("--dataset-a", type=Path, required=True)
    ranking.add_argument("--dataset-b", type=Path, required=True)
    ranking.add_argument("--output", type=Path, required=True)
    ranking.add_argument("--report", type=Path, required=True)
    probe = sub.add_parser("compare-probe")
    probe.add_argument("--checkpoint", type=Path, required=True)
    probe.add_argument("--dataset-a", type=Path, required=True)
    probe.add_argument("--dataset-b", type=Path, required=True)
    probe.add_argument("--output", type=Path, required=True)
    probe.add_argument("--report", type=Path, required=True)
    for command in (update, audit, predict, comparison, unknown, balance, windows, ranking, probe):
        command.add_argument("--batch", type=int, default=2)
        command.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    device = choose_device()
    torch.set_num_threads(4)
    {"enroll": enroll, "audit": development, "export": export,
     "compare-resolution": compare_resolution, "audit-unknown": audit_unknown,
     "balance-precision": balance_precision, "compare-windows": compare_windows,
     "compare-ranking": compare_ranking, "compare-probe": compare_probe}[args.command](args, device)


if __name__ == "__main__":
    main()
