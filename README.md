# 🔬 Microplastic Detection using YOLOv5

A custom-trained YOLOv5 object detection model to detect microplastics in water samples using microscope imagery.

---

## 📌 Project Overview

Microplastics are a growing environmental threat found in water bodies worldwide. This project uses deep learning (YOLOv5) to automatically detect and localize microplastic particles in microscope images, enabling faster and more scalable water quality analysis.

---

## 📊 Model Performance

| Metric        | Value  |
|---------------|--------|
| mAP@0.5       | 0.740  |
| mAP@0.5:0.95  | 0.347  |
| Precision     | 0.798  |
| Recall        | 0.668  |
| Training Time | ~15 min |
| GPU           | NVIDIA GeForce RTX 5050 Laptop GPU |

---

## 🗂️ Dataset

- **Source:** Roboflow Universe
- **Format:** YOLOv5 PyTorch
- **Classes:** `microplastic`
- **Split:**
  - Train: 853 images
  - Validation: 241 images
  - Test: available

---

## 🛠️ Setup

### Prerequisites
- Python 3.10–3.13
- NVIDIA GPU with CUDA 12.8
- PyTorch (nightly, cu128)

### Installation

```bash
git clone https://github.com/ultralytics/yolov5
cd yolov5
pip install -r requirements.txt
```

Install CUDA-compatible PyTorch:

```bash
pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128
```

---

## 🚀 Training

```bash
python train.py \
  --img 640 \
  --batch 8 \
  --epochs 100 \
  --data ../data.yaml \
  --weights yolov5s.pt \
  --device 0 \
  --noplots \
  --workers 0
```

---

## 🔍 Inference

### On images or a folder:
```bash
python detect.py \
  --weights runs/train/exp4/weights/best.pt \
  --source test/images \
  --device 0 \
  --conf 0.25
```

### On webcam (live detection):
```bash
python detect.py \
  --weights runs/train/exp4/weights/best.pt \
  --source 0 \
  --device 0 \
  --conf 0.25
```

> Press **Q** to quit the webcam window, or **Ctrl+C** in the terminal.

---



## 🧠 Model Details

| Parameter     | Value       |
|---------------|-------------|
| Architecture  | YOLOv5s     |
| Input Size    | 640×640     |
| Classes       | 1 (microplastic) |
| Parameters    | 7.01M       |
| GFLOPs        | 15.8        |
| Optimizer     | SGD         |
| Pretrained on | COCO        |

---
## ⚠️ Notes

- The model was trained on **microscope images** of microplastics.
- Webcam detection works best when pointed at microscope slides or printed reference images.
- For best results, use images with similar lighting and magnification to the training data.

---

## 📌 Built With

- [YOLOv5](https://github.com/ultralytics/yolov5) by Ultralytics
- [Roboflow](https://roboflow.com) for dataset
- PyTorch + CUDA 12.8

---

## 👩‍💻 Author

**Aastha**  
Makers Conclave 2026
