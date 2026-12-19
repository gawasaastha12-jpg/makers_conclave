# Microplastics Detector (YOLOv5s)

## Overview

This repository contains a single-class (`microplastic`) YOLOv5s object detector trained on microscope images of water samples as a first draft for Makers Conclave 2026. The full platform is in [github.com/gawasaastha12-jpg/microscan](https://github.com/gawasaastha12-jpg/microscan).

## Results

`results/results.csv` counts epochs from `0` (`0` to `99` across 100 training epochs). Under this 0-based convention, the best checkpoint (`results/best.pt`) is from **epoch 30** (the 31st of 100 epochs) and the final epoch is **epoch 99** (the 100th of 100 epochs).

| Split / Run | Images | Instances | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|---:|---:|---:|---:|
| Validation (`results/best.pt`, best: epoch 30, 31st of 100) | 241 | 1752 | 0.799 | 0.682 | 0.737 | 0.351 |
| Validation (final: epoch 99, 100th of 100, `results/results.csv`) | 241 | 1752 | 0.809 | 0.629 | 0.685 | 0.319 |
| Test (`results/best.pt`, `results/test_eval.txt`) | 55 (1 background-only) | 77 | 0.648 | 0.688 | 0.645 | 0.445 |
| Original run (June 2026, files lost, not re-verifiable) | — | — | 0.798 | 0.668 | 0.740 | 0.347 |

Notes on these numbers:
- `results/best.pt` was selected on validation performance at epoch 30 (31st of 100 epochs; `results/results.csv` recorded P 0.801, R 0.682, mAP@0.5 0.738, mAP@0.5:0.95 0.351, while the final checkpoint evaluation on validation logged P 0.799, R 0.682, mAP@0.5 0.737, mAP@0.5:0.95 0.351), so the validation figures are slightly optimistic.
- Validation mAP@0.5 fell from 0.738 at epoch 30 to 0.685 at epoch 99 (mAP@0.5:0.95 fell from 0.351 to 0.319).
- Test accuracy metrics were identical across all runs in `results/test_eval.txt` (`55` images, `77` instances, P `0.648`, R `0.688`, mAP@0.5 `0.645`, mAP@0.5:0.95 `0.445`).
- Test speed (`results/test_eval.txt`, batch size 32, 640x640, `NVIDIA GeForce RTX 5050 Laptop GPU`) across three timed runs after one warm-up run gave a median inference time of **44.9 ms** per image (range **44.7–49.3 ms**; pre-process median 3.6 ms, range 2.1–4.6 ms; NMS median 14.9 ms, range 13.5–28.9 ms). An earlier run on 17 Dec 2026 recorded 12.7 ms inference per image (3.5 ms pre-process, 4.5 ms NMS) at batch 32.
- Model summary from `results/test_eval.txt`: YOLOv5s, 157 layers, 7,012,822 parameters, 15.8 GFLOPs, trained with SGD (`results/opt.yaml`) from COCO-pretrained `yolov5s.pt` weights for 100 epochs (epochs `0`–`99`, 0.941 hours).

## Dataset

- **Not included in this repository:** The dataset images and labels are not included because the original dataset's licence could not be verified. The weights and logs in `results/` were trained on that data, whose licence is unverified.
- **Provenance:** I downloaded the images from Kaggle in June 2026, did not record the Kaggle page, author, or licence, and cannot verify them now. The data was exported through Roboflow (workspace `aastha-gawas`; link in `README.dataset.txt`: [https://universe.roboflow.com/aastha-gawas/microplastic-in-water-dataset-ttrfw-jihsc](https://universe.roboflow.com/aastha-gawas/microplastic-in-water-dataset-ttrfw-jihsc)), `v2`, `2026-06-14`, `1,149` images, resized to `640x640` (stretch), no augmentation.
- **Dimensions:** Pre-export sizes are known only for the `781` images where an unresized copy was kept (`573` of `577` in `train/` and all `204` in `valid/` at `563x537`, plus `4` in `train/` at `353x336`), and not for the other `train`/`valid` images or the `test` images; all `1,149` images in the Roboflow YOLOv5 export are `640x640` (stretched).
- **Class & expected split sizes:** Single class `microplastic` (`nc: 1` in `data.yaml`). Expected split sizes when placed locally: `853` train / `241` validation (`1,752` instances) / `55` test (`77` labelled boxes, `1` background-only image).
- **Labels & split origin:** I do not know who made the labels or the `853 / 241 / 55` split, and I did not check the labels.
- **Overlap checks:** Checks run across the local `train/images`, `valid/images`, and `test/images` splits found `0` overlapping filenames and `0` byte-identical (SHA-256) images across splits. Near-duplicates were not checked.

## Reproduce

### Environment & Installation

`yolov5/` is vendored in this repository, so do not clone `ultralytics/yolov5` separately. The vendored YOLOv5 has one local patch in `yolov5/train.py` (`intersect_dicts`), added so training runs with the installed `ultralytics` (`8.4.244`) / Python `3.14` setup; it does not change losses, optimizer, data loading, or augmentation.

Environment used for training and test evaluation:
- Python `3.14.5`
- PyTorch `2.12.0.dev20260408+cu128` (CUDA 12.8)
- GPU: `NVIDIA GeForce RTX 5050 Laptop GPU` (8151 MiB)

Install the YOLOv5 dependencies from the repository root (does not require dataset folders):

```bash
pip install -r yolov5/requirements.txt
```

Install CUDA-compatible PyTorch if not already present (for CUDA 12.8; does not require dataset folders):

```bash
pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128
```

### Data Layout Required Locally

Before running training or evaluation, obtain the dataset images yourself and place them under `train/images`, `valid/images`, and `test/images` with YOLO labels in the matching `train/labels`, `valid/labels`, and `test/labels` folders, exactly as `data.yaml` expects:
- `train/images` & `train/labels`: `853` images
- `valid/images` & `valid/labels`: `241` images
- `test/images` & `test/labels`: `55` images (`77` labelled boxes)

### Training (requires local dataset folders)

Exact training command corresponding to `results/opt.yaml` (run from `yolov5/`; requires `train/` and `valid/` locally):

```bash
cd yolov5
python train.py --img 640 --batch 8 --epochs 100 --data ../data.yaml --weights yolov5s.pt --device 0 --workers 0
```

### Test Evaluation (requires local `test/` folder)

Run from `yolov5/` (requires `test/images` and `test/labels` locally; warm-up and timed runs saved in `results/test_eval.txt`):

```bash
cd yolov5
python val.py --weights ../results/best.pt --data ../data.yaml --task test --img 640 --name test_eval
```

Note: YOLOv5's `plot_images` helper raises an `AttributeError` (`'numpy.ndarray' object has no attribute 'save'`) in this environment when saving batch preview images; it is a known YOLOv5/numpy issue and does not affect the evaluation metrics.

### Inference (works with `results/best.pt` alone; no training dataset needed)

Run from `yolov5/` using the saved checkpoint `../results/best.pt`:

On your own images or a folder (or `../test/images` if you have placed the test split locally):

```bash
cd yolov5
python detect.py --weights ../results/best.pt --source path/to/images --device 0 --conf 0.25
```

On a webcam:

```bash
cd yolov5
python detect.py --weights ../results/best.pt --source 0 --device 0 --conf 0.25
```

## Limitations

- The test set is tiny (55 images, 77 labelled particles), so the test metrics are noisy and no confidence intervals are reported.
- Single class (`microplastic`) and a single dataset only; there is no breakdown by particle type, polymer, or size.
- Evaluated only on this dataset's held-out test split, not on images captured from my own microscope.
- Inference speed was measured at batch size 32 on an `NVIDIA GeForce RTX 5050 Laptop GPU` (median 44.9 ms inference per image, range 44.7–49.3 ms across three post-warmup runs; earlier 17 Dec reading: 12.7 ms), not on a Raspberry Pi or other edge hardware.

## History

- **14 Jun 2026 (`7339a2f`):** Initial commit included the dataset images and labels (`train/`, `valid/`, `test/`). Original June 2026 training run weights and logs were later lost and cannot be re-verified.
- **17 Dec 2026:** Retrained from scratch with the same dataset and settings (100 epochs, epochs `0`–`99` in `results/results.csv`, 640 px, batch 8, `yolov5s.pt` COCO weights; 0.941 hours), saving `results/best.pt`, `results/opt.yaml`, and `results/results.csv`.
- **19 Dec 2026:** Updated `data.yaml` to use a relative `path: ..`, ran warm-up plus three timed test evaluations into `results/test_eval.txt`, and removed the `train/`, `valid/`, and `test/` dataset folders from git tracking (via `git rm --cached` and `.gitignore`) because the dataset's original licence is unverified.

## Licences

- **YOLOv5 (`yolov5/`):** GNU Affero General Public License v3.0 (`AGPL-3.0`, Ultralytics; see `yolov5/LICENSE`).
- **Dataset & trained weights:** The original dataset's licence is unverified, so the image and label folders are not distributed in this repository. The weights and logs in `results/` were trained on that data, whose licence is unverified; if you are the original dataset author and have concerns, please contact me.

## Project Report

- [MicroScan Project Report](https://docs.google.com/document/d/1YICHpZUZ90TJFjja58du1akAM4Q8CbHgED9xokDwOm4/edit?usp=sharing)
