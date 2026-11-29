# Anveshak Round 1 source

This package contains the scratch-trained ResNet-18/FPN detector, Set A training, Set B class enrollment, policy calibration, and CSV export. Run the following commands from this `code/` directory.

## Setup

Use Python 3.11. The dependency file pins the CUDA 12.6 PyTorch build used by the project. Create and activate a virtual environment, then install the dependencies.

```sh
python -m venv .venv
# PowerShell uses .\.venv\Scripts\Activate.ps1
# Bash uses source .venv/bin/activate
python -m pip install -r requirements.txt
```

Replace `PATH_TO_RELEASE` with the local path to the organizer's unmodified release. It must contain `dataset_A/`, `dataset_B/`, and `test/`, each with its own tile manifest and images. The training sets also contain labels. Keep `class_list.csv` and `validate_predictions.py` at the root of the release.

## Train and calibrate

The selected pipeline used seed 49, 640-pixel model inputs, and batches of four. Train Set A from random initialization, resume with the refinement losses, then fit the incoming class rows from matched proposals while keeping the detector's localizer fixed.

```sh
python train.py --data PATH_TO_RELEASE --output set_a_initial.pth --size 640 --batch 4 --steps 6000 --seed 49
python train.py --data PATH_TO_RELEASE --resume set_a_initial.pth --output set_a.pth --refine --size 640 --batch 4 --steps 11400 --lr 0.0007 --seed 49
python run.py enroll --start set_a.pth --new PATH_TO_RELEASE/dataset_B --old PATH_TO_RELEASE/dataset_A --stage B --output set_b.pth --batch 4 --steps 260 --matched-proposals
python run.py compare-ranking --checkpoint set_b.pth --dataset-a PATH_TO_RELEASE/dataset_A --dataset-b PATH_TO_RELEASE/dataset_B --output checkpoint.pth --report ranking_calibration.json --batch 4
```

Training and calibration use separate partitions of released labelled tiles. Use the saved checkpoint for a byte-for-byte export comparison. Fresh training can vary across hardware and software environments. `round1.ps1` is the original baseline runner with its own defaults. The commands above describe the selected run.

## Export and validate

To reproduce the selected prediction CSV, use the verified checkpoint from your team's submission package in place of `PATH_TO_CHECKPOINT`. The exporter loads the policy stored in that checkpoint.

```sh
python run.py export --checkpoint PATH_TO_CHECKPOINT --images PATH_TO_RELEASE/test --classes PATH_TO_RELEASE/class_list.csv --output reproduced.csv --batch 4
python PATH_TO_RELEASE/validate_predictions.py reproduced.csv --tiles PATH_TO_RELEASE/test/tiles.csv --classes PATH_TO_RELEASE/class_list.csv
```

The checkpoint, organizer data, and generated predictions are kept separately. `python run.py --help` lists audit and calibration commands. `python sample.py --help` lists the optional development-image preview command.
