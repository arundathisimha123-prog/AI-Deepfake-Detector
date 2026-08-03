# DeepFake Sentinel 🛡️

Advanced Agentic AI platform for forensic image analysis using PyTorch and OpenCV.

## Features
- **End-to-End Pipeline**: Perception (OpenCV) -> Inference (PyTorch) -> Explainability UI.
- **Deep Learning**: Transfer learning with ResNet18 and EfficientNet backbones.
- **Explainability**: OpenCV-based structural heatmap highlighting focal areas.
- **Modern UI**: Drag-and-drop web app featuring glassmorphism and real-time trust scoring.
- **Dynamic Training Script**: `train.py` handles custom dataset augmentations.

## Directory Structure
```
project_root/
  ├── app.py                   # Flask Main Backend
  ├── train.py                 # PyTorch Training Script
  ├── requirements.txt         # Dependencies
  ├── templates/
  │   └── index.html           # Frontend UI
  ├── static/                  # CSS & JS
  ├── models/                  # Pretrained model weights
  ├── uploads/                 # Temporary user uploads
  ├── dataset/                 # Put your dataset here
  │   ├── train/ real/ & fake/
  │   └── test/ real/ & fake/
  └── docs/                    # Presentational Materials
```

## Setup & Run

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **(Optional) Train Models**
   Prepare your images inside the `dataset/train/real/` and `dataset/train/fake/` directories.
   ```bash
   python train.py
   ```
   *Note: If models aren't trained, the application will instantiate untrained weights in demo-mode.*

3. **Launch the Server**
   ```bash
   python app.py
   ```
   The platform will be live at `http://127.0.0.1:5000`

## Authors
Developed for AI Hackathon Presentation.
