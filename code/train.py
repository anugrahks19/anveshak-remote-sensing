"""Load released tile manifests and train the Set A detector from scratch."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from detector import Detector, loss_terms
from views import crops


DEFAULT_DATA = Path("round1/round1")


def tile_names(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return [row["tile_id"] for row in csv.DictReader(stream)]


def label_map(paths):
    labels = {}
    for path in paths:
        with path.open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                if row["label"] != "unknown":
                    key = int(row["class_id"])
                    if key in labels and labels[key] != row["label"]:
                        raise ValueError(f"Conflicting names for class ID {key}")
                    labels[key] = row["label"]
    return labels


def bucket_split(tile_id):
    digest = hashlib.blake2s(tile_id.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "little") % 100


def zoom_to_label(image, annotations):
    width, height = image.size
    fraction = random.uniform(0.62, 0.9)
    crop_w, crop_h = round(width * fraction), round(height * fraction)
    scale = annotations.new_tensor((width, height))
    boxes = annotations[:, :4].reshape(-1, 2, 2) * scale
    center = boxes[random.randrange(len(boxes))].mean(dim=0)
    left = max(0, min(width - crop_w, round(float(center[0]) - crop_w * random.uniform(0.3, 0.7))))
    top = max(0, min(height - crop_h, round(float(center[1]) - crop_h * random.uniform(0.3, 0.7))))
    dimensions = annotations.new_tensor((crop_w, crop_h))
    region = (boxes - annotations.new_tensor((left, top))) / dimensions
    clipped = region.clamp(0, 1)
    area = (region[:, 1] - region[:, 0]).prod(dim=1)
    visible = (clipped[:, 1] - clipped[:, 0]).prod(dim=1)
    keep = (visible >= 0.72 * area) & (visible > 0)
    if keep.any():
        return image.crop((left, top, left + crop_w, top + crop_h)), torch.cat(
            (clipped[keep].reshape(-1, 4), annotations[keep, 4:]), dim=1)
    return image, annotations


class Tiles(Dataset):
    def __init__(self, folder, size, *, subset="all", annotated=False, augment=False, require_boxes=False, zoom=False,
                 windows=False):
        self.folder = folder
        self.size = size
        self.augment = augment
        self.zoom = zoom
        self.windows = windows
        self.samples = []
        for tile_id in tile_names(folder / "tiles.csv"):
            bucket = bucket_split(tile_id)
            if subset == "train" and bucket >= 80 or subset == "calibration" and not 80 <= bucket < 90:
                continue
            if subset == "audit" and bucket < 90:
                continue
            annotations = []
            if annotated:
                path = folder / "labels" / f"{tile_id}.json"
                raw = json.loads(path.read_bytes())
                if raw["tile_id"] != tile_id or raw["bbox_format"] != "xyxy":
                    raise ValueError(f"Unexpected label format in {path}")
                width, height = raw["width"], raw["height"]
                for ann in raw["annotations"]:
                    x1, y1, x2, y2 = ann["bbox"]
                    x1, x2 = max(0.0, x1), min(width, x2)
                    y1, y2 = max(0.0, y1), min(height, y2)
                    if x1 < x2 and y1 < y2:
                        annotations.append((x1 / width, y1 / height, x2 / width, y2 / height, ann["class_id"]))
            if annotations or not require_boxes:
                self.samples.append((tile_id, annotations))
        if not self.samples:
            raise ValueError(f"No tiles in {folder} for {subset}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        tile_id, ann = self.samples[index]
        path = self.folder / "images" / f"{tile_id}.tif"
        annotations = torch.tensor(ann, dtype=torch.float32).reshape(-1, 5)
        with Image.open(path) as source:
            width, height = source.size
            image = source.convert("RGB")
        if self.windows:
            boxes = annotations[:, :4] * self.size
            variants = [image, *(image.crop(region) for region in crops(width, height))]
            pixels = [torch.from_numpy(np.array(
                variant.resize((self.size, self.size), Image.Resampling.BILINEAR), dtype=np.uint8)).permute(2, 0, 1)
                for variant in variants]
            return torch.stack(pixels), (boxes, annotations[:, 4].long()), (tile_id, width, height)
        if self.zoom and len(annotations) and random.random() < 0.45:
            image, annotations = zoom_to_label(image, annotations)
        image = image.resize((self.size, self.size), Image.Resampling.BILINEAR)
        boxes = annotations[:, :4] * self.size
        if self.augment and random.random() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            boxes[:, [0, 2]] = self.size - boxes[:, [2, 0]]
        if self.augment and random.random() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            boxes[:, [1, 3]] = self.size - boxes[:, [3, 1]]
        if self.zoom and random.random() < 0.5:
            image = image.transpose(Image.Transpose.TRANSPOSE)
            boxes = boxes[:, [1, 0, 3, 2]]
        rgb = torch.from_numpy(np.array(image, dtype=np.uint8)).permute(2, 0, 1)
        return rgb, (boxes, annotations[:, 4].long()), (tile_id, width, height)


def collate(batch):
    images, targets, info = zip(*batch)
    stacked = torch.stack(images)
    if stacked.ndim == 4:
        stacked = stacked.contiguous(memory_format=torch.channels_last)
    return stacked, targets, info


def batches(dataset, batch_size, workers, *, sampler=None):
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler,
                      num_workers=workers, pin_memory=torch.cuda.is_available(),
                      persistent_workers=workers > 0, collate_fn=collate)


def move(images, targets, device):
    return (images.to(device, non_blocking=True),
            [(boxes.to(device, non_blocking=True), labels.to(device, non_blocking=True))
             for boxes, labels in targets])


def new_model(device):
    return Detector().to(device, memory_format=torch.channels_last)


def atomic_save(payload, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    torch.save(payload, temp)
    temp.replace(path)


def load_model(checkpoint, device):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = new_model(device)
    model.load_state_dict(state["model"])
    model.eval()
    return model, state


def choose_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train(args):
    device = choose_device()
    if device.type != "cuda" and not args.allow_cpu:
        raise RuntimeError("CUDA unavailable. Check the project Python environment.")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(4)
    model = new_model(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    start = 0
    if args.resume:
        resume = torch.load(args.resume, map_location="cpu", weights_only=True)
        if resume["stage"] != "A" or resume["size"] != args.size:
            raise ValueError("Resume requires a Set A checkpoint with matching image size.")
        model.load_state_dict(resume["model"])
        optimizer.load_state_dict(resume["optimizer"])
        scaler.load_state_dict(resume["scaler"])
        start = int(resume["steps"])
    if start >= args.steps:
        raise ValueError("Requested total steps must exceed checkpoint steps.")

    data = Tiles(args.data / "dataset_A", args.size, subset="train", annotated=True,
                 augment=not args.smoke, require_boxes=True, zoom=args.refine and not args.smoke)
    if args.smoke:
        data.samples = data.samples[:max(2, args.batch)]
    class_totals = np.zeros(30, dtype=np.int64)
    tile_class_totals = np.zeros(30, dtype=np.int64)
    tile_classes = []
    for _, annotations in data.samples:
        ids = [int(ann[-1]) for ann in annotations]
        np.add.at(class_totals, ids, 1)
        unique = set(ids)
        np.add.at(tile_class_totals, list(unique), 1)
        tile_classes.append(unique)
    tile_frequency = np.maximum(tile_class_totals, 1) / len(data)
    tile_weights = [max(min(4.0, math.sqrt(0.18 / tile_frequency[c])) for c in group)
                    for group in tile_classes]
    class_weights = np.clip((max(class_totals.max(), 1) / np.maximum(class_totals, 1)) ** 0.28, 1, 7)
    class_weights = torch.as_tensor(class_weights, dtype=torch.float32, device=device)
    generator = torch.Generator().manual_seed(args.seed + start)
    sampler = WeightedRandomSampler(tile_weights, (args.steps - start) * args.batch,
                                    replacement=True, generator=generator)
    loader = batches(data, args.batch, args.workers, sampler=sampler)
    model.train()
    begin = time.perf_counter()
    print(f"Set A | device={device} | size={args.size} | tiles={len(data)} | start={start} | steps={args.steps}", flush=True)
    summary = [0.0, 0.0, 0.0]
    for step, (images, targets, _) in enumerate(loader, start + 1):
        images, targets = move(images, targets, device)
        phase_start = start if args.refine else 0
        progress = (step - phase_start) / (args.steps - phase_start)
        warmup = 70 if args.refine else 60
        rate = args.lr * min((step - phase_start) / warmup, 1) * (0.15 + 0.85 * (1 + math.cos(math.pi * progress)) / 2)
        for group in optimizer.param_groups:
            group["lr"] = rate
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            output = model(images)
            terms = loss_terms(model, output, targets, class_weights, refine=args.refine)
        loss = sum(terms)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        scaler.step(optimizer)
        scaler.update()
        for index, value in enumerate(torch.stack(terms).detach().cpu().tolist()):
            summary[index] += value
        if step % args.log_every == 0 or step == args.steps:
            count = step - max(start, (step - 1) // args.log_every * args.log_every)
            print(f"step={step} obj={summary[0]/count:.4f} box={summary[1]/count:.4f} "
                  f"cls={summary[2]/count:.4f} images/s={(step-start)*args.batch/(time.perf_counter()-begin):.2f}",
                  flush=True)
            summary = [0.0, 0.0, 0.0]
        if step % args.save_every == 0 or step == args.steps:
            payload = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                       "scaler": scaler.state_dict(), "size": args.size, "active": 30,
                       "previous_active": 0, "stage": "A", "steps": step, "seed": args.seed,
                       "refined_training": args.refine}
            atomic_save(payload, args.output)
            print(f"saved {args.output}", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--seed", type=int, default=49)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.0015)
    parser.add_argument("--save-every", type=int, default=400)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--refine", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
