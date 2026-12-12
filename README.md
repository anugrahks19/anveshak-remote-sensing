<div align="center">

# Anveshak — Open-World & Incremental Aerial Object Detector

### Techfest IIT Bombay · Remote Sensing Challenge (Round 1)

*Team Git Going — Anugrah K S, Niveditha V S, and Dhiya Binoy*

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.7.1_CUDA_12.6-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![TorchVision](https://img.shields.io/badge/TorchVision-0.22.1-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/vision/)
[![NumPy](https://img.shields.io/badge/NumPy-2.4-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)

**A 100% scratch-trained (`weights=None`) ResNet-18 GroupNorm + 4-level FPN aerial object detector supporting frozen-localizer incremental class enrollment and open-set unknown object discovery.**

</div>

---

## Overview

**Anveshak** is an end-to-end remote-sensing object detection system engineered for the **Techfest IIT Bombay Remote Sensing Challenge**. Operating strictly from random weight initialization (zero pretrained weights), Anveshak decouples **class-agnostic spatial localization** from **cosine-normalized class prototypes**. This enables the model to enroll newly introduced aerial object categories in minutes without forgetting base classes, while simultaneously flagging high-objectness, low-similarity proposals as potential **unknown** objects.

### Submission Artifacts & Documentation
- [10-Page Judge Review Deck (`Anveshak_Judge_Review.pdf`)](Anveshak_Judge_Review.pdf) — Detector architecture, training/inference flow, held-out results, and technical appendix.
- [7-Slide Methodology Deck (`Anveshak_Round_1_Methodology.pptx`)](Anveshak_Round_1_Methodology.pptx) — Round 1 presentation.
- [Detailed Source & Reproduction Guide (`code/README.md`)](code/README.md) — Exact CLI flags and training workflow.
- [Verified Checkpoint (`artifacts/checkpoint.pth`)](artifacts/checkpoint.pth) & [Validated Predictions (`artifacts/predictions.csv`)](artifacts/predictions.csv) — **273,161 validated rows across 1,636 tiles (0 errors)**; SHA-256 checksums recorded in [`artifacts/validation_result.txt`](artifacts/validation_result.txt) and [`artifacts/config.json`](artifacts/config.json).

---

## Problems Solved

| Remote-Sensing & Open-World Challenge | How Anveshak Solves It |
| :--- | :--- |
| **Strict no-pretraining constraint:** Standard detectors rely on ImageNet/COCO backbones and collapse on small batch sizes with BatchNorm. | Uses a **scratch-initialized ResNet-18 with GroupNorm (16 groups)** and a 4-level Feature Pyramid Network (`strides 4, 8, 16, 32`) stable at batch size 4 (`640×640`). |
| **Catastrophic forgetting during incremental class enrollment (Set A → Set B):** Fine-tuning all weights on new classes degrades earlier detections. | **Freezes the class-agnostic localizer and backbone** during Stage B enrollment, fitting only new cosine-normalized class prototype rows from matched proposals (~144 seconds). |
| **Open-world unknown object detection:** Closed-set classifiers force unfamiliar aerial objects into known classes or suppress them entirely. | Combines an independent **proposal-quality / objectness score** with **embedding novelty** and a calibrated inference policy to flag up to 10 high-quality unknown alerts per tile. |
| **Reproducibility & auditability:** Competition pipelines often drift between training runs and exported CSVs. | Stores the calibrated inference policy directly inside the checkpoint and verifies both `checkpoint.pth` and `predictions.csv` with SHA-256 digests. |

---

## Key Differentiators & Technical Moats

- **Zero Pretrained Parameters (`weights=None`):** Entire backbone, FPN, localization head, and 50-slot cosine prototype classifier are trained strictly from random initialization (seed `49`, `11,400` base + refinement steps).
- **Decoupled Class-Agnostic Localizer & Prototype Bank:** Geometry (`4`-channel GIoU box regression) and `objectness` are completely class-independent; classification happens via scaled cosine similarity (`12 * norm(feat) @ norm(W)^T + b`) over fixed `NUM_CLASSES = 50` slots (`40` active after Stage B).
- **Separated Calibration Partition:** Inference thresholds (`known_quality=0.30`, `known_confidence=0.32`, `unknown_quality=0.56`, `nms=0.46`, `unknown_cap=10`) are selected via held-out masked-class policy calibration (`compare-ranking`) without leaking training tiles.

---

## Model Architecture

```mermaid
flowchart TD
    IMG["Input Aerial Tile (640×640 RGB)\nNormalized: x / 127.5 - 1.0"] --> STEM["ResNet-18 Stem (GroupNorm-16, weights=None)"]
    STEM --> S1["Stage 1 (C2, stride 4)"]
    S1 --> S2["Stage 2 (C3, stride 8)"]
    S2 --> S3["Stage 3 (C4, stride 16)"]
    S3 --> S4["Stage 4 (C5, stride 32)"]

    S1 & S2 & S3 & S4 --> FPN["4-Level Feature Pyramid Network\n(64-channel unified features)"]
    FPN --> HEAD["Shared Detection Head\n(3×3 Conv + GroupNorm-16 + SiLU)"]

    HEAD --> OBJ["Objectness / Proposal Quality Head\n(1-channel)"]
    HEAD --> GEO["Class-Agnostic Box Geometry Head\n(4-channel GIoU)"]
    HEAD --> EMB["64-D L2-Normalized Embedding Head"]

    EMB --> COS["Scaled Cosine Similarity\n12 · (f̂ · Ŵᵀ) + b\n(50 Class Slots: 30 Set A + 10 Set B + 10 Spare)"]
    OBJ & GEO & COS --> POLICY["Calibrated Open-World Policy\n(NMS 0.46, Known Conf 0.32, Unknown Cap 10)"]
    POLICY --> OUT["Validated Predictions CSV\n(Known Classes + Unknown Flags)"]
```

---

## Training, Incremental Enrollment & Inference Data Flow

```mermaid
flowchart LR
    A["Stage 1: Set A Base Train\n(6,000 steps, scratch init, seed 49)"] --> B["Stage 2: Set A Refinement\n(11,400 steps, lr=0.0007, quality loss)"]
    B --> C["Stage 3: Set B Enrollment\n(Freeze localizer, 260 steps on matched proposals)"]
    C --> D["Stage 4: Policy Calibration\n(Held-out masked-class audit via compare-ranking)"]
    D --> E["Stage 5: Deterministic Export\n(run.py export → 273,161 rows across 1,636 tiles)"]
    E --> F["Stage 6: Validation & Hashing\n(validate_predictions.py → 0 errors + SHA-256)"]
```

---

## Tech Stack

| Component | Technologies |
| :--- | :--- |
| **Deep Learning** | PyTorch `2.7.1+cu126`, TorchVision `0.22.1+cu126` |
| **Backbone & Detection** | Custom `ResNet-18` (GroupNorm), `FeaturePyramidNetwork`, `generalized_box_iou_loss` |
| **Data & Imaging** | Python 3.11, NumPy `2.4.6`, Pillow `13.0.0` |
| **Automation & Packaging** | PowerShell (`round1.ps1`), CLI orchestration (`run.py`, `train.py`, `package_round1.py`) |

---

## Repository Structure

```text
anveshak-remote-sensing/
├── Anveshak_Judge_Review.pdf           # 10-page technical review deck
├── Anveshak_Round_1_Methodology.pptx   # 7-slide methodology presentation
├── artifacts/
│   ├── checkpoint.pth                  # Final calibrated model checkpoint
│   ├── config.json                     # Full hyperparameters, policy & fold metrics
│   ├── predictions.csv                 # Validated Round 1 predictions (273,161 rows)
│   └── validation_result.txt           # Validator output & SHA-256 digests
└── code/
    ├── detector.py                     # ResNet-18 GN + FPN + cosine prototype detector
    ├── train.py                        # Set A scratch training & quality refinement
    ├── run.py                          # Enrollment, policy calibration, audit & CSV export CLI
    ├── quality_probe.py                # Proposal quality analysis utilities
    ├── views.py / sample.py            # Dataset views & preview helpers
    ├── package_round1.py / round1.ps1  # Submission packaging & baseline runner
    ├── requirements.txt                # Pinned Python/CUDA dependencies
    └── README.md                       # Granular code-level documentation
```

---

## Getting Started

### 1. Environment Setup (Python 3.11 + CUDA 12.6)

```bash
cd code
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# Linux / macOS
# source .venv/bin/activate

python -m pip install -r requirements.txt
```

### 2. Train, Enroll & Calibrate

Replace `PATH_TO_RELEASE` with the organizer's dataset directory (`dataset_A/`, `dataset_B/`, `test/`, `class_list.csv`, `validate_predictions.py`):

```bash
# 1. Base training from scratch (Set A)
python train.py --data PATH_TO_RELEASE --output set_a_initial.pth --size 640 --batch 4 --steps 6000 --seed 49

# 2. Quality-refinement stage
python train.py --data PATH_TO_RELEASE --resume set_a_initial.pth --output set_a.pth --refine --size 640 --batch 4 --steps 11400 --lr 0.0007 --seed 49

# 3. Incremental Set B enrollment (frozen localizer)
python run.py enroll --start set_a.pth --new PATH_TO_RELEASE/dataset_B --old PATH_TO_RELEASE/dataset_A --stage B --output set_b.pth --batch 4 --steps 260 --matched-proposals

# 4. Calibrate open-world inference policy
python run.py compare-ranking --checkpoint set_b.pth --dataset-a PATH_TO_RELEASE/dataset_A --dataset-b PATH_TO_RELEASE/dataset_B --output checkpoint.pth --report ranking_calibration.json --batch 4
```

### 3. Export & Validate Predictions

```bash
python run.py export --checkpoint ../artifacts/checkpoint.pth --images PATH_TO_RELEASE/test --classes PATH_TO_RELEASE/class_list.csv --output reproduced.csv --batch 4
python PATH_TO_RELEASE/validate_predictions.py reproduced.csv --tiles PATH_TO_RELEASE/test/tiles.csv --classes PATH_TO_RELEASE/class_list.csv
```
