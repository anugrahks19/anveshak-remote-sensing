"""Find a labelled development example where class enrollment changes the same box."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torchvision.ops import box_iou

from run import select_predictions, tile_inputs
from train import Tiles, batches, choose_device, label_map, load_model
from views import forward_views


@torch.inference_mode()
def example(args):
    device = choose_device()
    torch.set_num_threads(4)
    model, state = load_model(args.after, device)
    before = torch.load(args.before, map_location="cpu", weights_only=True)
    old_active = before["active"]
    if state["previous_active"] != old_active or before["size"] != state["size"]:
        raise ValueError("Supply the parent Set A checkpoint and the resulting Set B checkpoint.")
    for name, after in state["model"].items():
        original = before["model"][name]
        if name in ("class_weights", "class_bias"):
            original, after = original[:old_active], after[:old_active]
        if not torch.equal(original, after):
            raise ValueError(f"{name} changed outside the incoming rows.")

    size = state.get("inference_size", state["size"])
    labels = label_map([args.classes])
    policy = state["policy"]
    data = Tiles(args.dataset, size, subset="audit", annotated=True, require_boxes=True,
                 windows=policy.get("windows", False))
    best = None
    for images, targets, info in batches(data, 4, 0):
        images = images.to(device)
        outputs, mirror, windows = forward_views(model, images, flip=policy.get("flip_vote", False))
        for (boxes, q, raw, confirmed), (truth, ids), (tile, width, height) in zip(
            (tile_inputs(model, outputs, j, state["active"], size, info[j], mirror, windows, policy)
             for j in range(len(info))),
            targets, info
        ):
            earlier, scores_a, labels_a = select_predictions(boxes, q, raw[:, :old_active], 0,
                                                            policy, corroborated=confirmed)
            later, scores_b, labels_b = select_predictions(boxes, q, raw, old_active, policy,
                                                           corroborated=confirmed)
            if not (len(earlier) and len(later)):
                continue
            ious = box_iou(truth, torch.from_numpy(later)).numpy()
            for row in np.flatnonzero(labels_b >= old_active):
                match = (ious[:, row] >= 0.5) & (ids.numpy() == labels_b[row])
                same = np.flatnonzero(np.all(earlier == later[row], axis=1) & (labels_a != labels_b[row]))
                if not match.any() or not len(same):
                    continue
                old = same[0]
                overlap = float(ious[match, row].max())
                rank = (labels_a[old] == -1, overlap, float(scores_b[row]))
                if best is None or rank > best[0]:
                    native = later[row] * np.array((width, height, width, height), dtype=np.float32) / size
                    record = {"tile": tile, "width": width, "height": height, "box": native.tolist(),
                              "before": "unknown" if labels_a[old] == -1 else labels[int(labels_a[old])],
                              "after": labels[int(labels_b[row])], "iou": overlap,
                              "before_score": float(scores_a[old]), "after_score": float(scores_b[row])}
                    best = rank, record
    if best is None:
        print("No verified same-proposal label change found on the held-out Set B tiles.")
        return
    _, recorded = best
    xmin, ymin, xmax, ymax = recorded["box"]
    width, height = recorded["width"], recorded["height"]
    side = int(min(width, height, max(104, 3.7 * max(xmax - xmin, ymax - ymin))))
    left = int(max(0, min(width - side, (xmin + xmax - side) / 2)))
    top = int(max(0, min(height - side, (ymin + ymax - side) / 2)))
    recorded["box_fraction"] = [(xmin - left)/side, (ymin - top)/side,
                                (xmax - left)/side, (ymax - top)/side]
    args.output.mkdir(parents=True, exist_ok=True)
    with Image.open(args.dataset / "images" / f"{recorded['tile']}.tif") as image:
        image.convert("RGB").crop((left, top, left+side, top+side)).save(args.output / "development_crop.png")
    (args.output / "development_example.json").write_text(json.dumps(recorded, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(recorded, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "dataset", "classes", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    example(parser.parse_args())


if __name__ == "__main__":
    main()
