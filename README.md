# Microplastics Detector (YOLOv5s)

## Overview

This repository contains a single-class (`microplastic`) YOLOv5s object detector trained on microscope images of water samples as a first draft for Makers Conclave 2026. The full platform is in [github.com/gawasaastha12-jpg/microscan](https://github.com/gawasaastha12-jpg/microscan).

## Results

| Split / Run | Images | Instances | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|---:|---:|---:|---:|
| Validation (`results/best.pt`, best epoch 30 of 100) | 241 | 1752 | 0.799 | 0.682 | 0.737 | 0.351 |
| Validation (final epoch 100, `results/results.csv`) | 241 | 1752 | 0.809 | 0.629 | 0.685 | 0.319 |
| Test (`results/best.pt`, `results/test_eval.txt`) | 55 (1 background-only) | 77 | 0.648 | 0.688 | 0.645 | 0.445 |
| Original run (June 2026, files lost, not re-verifiable) | — | — | 0.798 | 0.668 | 0.740 | 0.347 |

Notes on these numbers:
- `results/best.pt` was selected on validation performance (epoch 30 in `results/results.csv`, where the training log recorded P 0.801, R 0.682, mAP@0.5 0.738, mAP@0.5:0.95 0.351, and the final checkpoint evaluation on validation logged P 0.799, R 0.682, mAP@0.5 0.737, mAP@0.5:0.95 0.351), so the validation figures are slightly optimistic.
- Validation mAP@0.5 fell from 0.738 (epoch 30) to 0.685 by epoch 100 (mAP@0.5:0.95 fell from 0.351 to 0.319), showing overfitting after epoch 30.
- Test evaluation (`results/test_eval.txt`, batch size 32, 640x640, `NVIDIA GeForce RTX 5050 Laptop GPU`) measured 6.8 ms pre-process, 50.9 ms inference, and 12.5 ms NMS per image.
- Model summary from `results/test_eval.txt`: YOLOv5s, 157 layers, 7,012,822 parameters, 15.8 GFLOPs, trained with SGD (`results/opt.yaml`) from COCO-pretrained `yolov5s.pt` weights for 100 epochs (0.941 hours).

## Dataset

Copied from `README.dataset.txt`:
- **Source:** [Microplastic in Water Dataset (Roboflow Universe)](https://universe.roboflow.com/aastha-gawas/microplastic-in-water-dataset-ttrfw-jihsc)
- **Export date:** `2026-06-14 10:08am`
- **Licence:** `CC BY 4.0`
- **Class:** `microplastic` (`nc: 1` in `data.yaml`)
- **Splits:**
  - Train: 853 images
  - Validation: 241 images (1752 labelled instances)
  - Test: 55 images (77 labelled particles, 1 background-only image)

## Reproduce

### Environment & Installation

`yolov5/` is vendored in this repository, so do not clone `ultralytics/yolov5` separately.

Environment used for training and test evaluation:
- Python `3.14.5`
- PyTorch `2.12.0.dev20260408+cu128` (CUDA 12.8)
- GPU: `NVIDIA GeForce RTX 5050 Laptop GPU` (8151 MiB)

Install the YOLOv5 dependencies from the repository root:

```bash
pip install -r yolov5/requirements.txt
```

Install CUDA-compatible PyTorch if not already present (for CUDA 12.8):

```bash
pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128
```

### Training

Exact training command corresponding to `results/opt.yaml` (run from `yolov5/`):

```bash
cd yolov5
python train.py --img 640 --batch 8 --epochs 100 --data ../data.yaml --weights yolov5s.pt --device 0 --workers 0
```

### Test Evaluation

Run from `yolov5/` (full console output saved in `results/test_eval.txt`):

```bash
cd yolov5
python val.py --weights ../results/best.pt --data ../data.yaml --task test --img 640 --name test_eval
```

Note: YOLOv5's `plot_images` helper raises an `AttributeError` (`'numpy.ndarray' object has no attribute 'save'`) in this environment when saving batch preview images; it is a known YOLOv5/numpy issue and does not affect the evaluation metrics.

### Inference

Run from `yolov5/` using the saved checkpoint `../results/best.pt`:

On the test images:

```bash
cd yolov5
python detect.py --weights ../results/best.pt --source ../test/images --device 0 --conf 0.25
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
- Inference speed was measured at batch size 32 on a laptop GPU (`NVIDIA GeForce RTX 5050 Laptop GPU`), not on a Raspberry Pi or other edge hardware.

## History

- **June 2026:** Original training run documented in the initial README; the original weights and run files were later lost and cannot be re-verified.
- **17 Dec 2026:** Retrained from scratch with the same dataset and settings (100 epochs, 640 px, batch 8, `yolov5s.pt` COCO weights; 0.941 hours), saving `results/best.pt`, `results/opt.yaml`, and `results/results.csv`.
- **19 Dec 2026:** Updated `data.yaml` to use a relative `path: ..` and saved the re-run test evaluation to `results/test_eval.txt`.

## Licences

- **YOLOv5 (`yolov5/`):** GNU Affero General Public License v3.0 (`AGPL-3.0`, Ultralytics; see `yolov5/LICENSE`).
- **Dataset:** Creative Commons Attribution 4.0 (`CC BY 4.0`; see `README.dataset.txt`).

## Project Report

- [MicroScan Project Report](https://docs.google.com/document/d/1YICHpZUZ90TJFjja58du1akAM4Q8CbHgED9xokDwOm4/edit?usp=sharing)
