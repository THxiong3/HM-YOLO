# HM-YOLO

HM-YOLO is a detection-only implementation for dense UAV small-object detection. It is built on the YOLOv8s-P2 detector and implements the architecture described in the accompanying HM-YOLO paper.

## Architecture

| Component | Role |
| --- | --- |
| HSE | Enhances gradient, divergence-like, and curl-like structural responses in the P2/P3 backbone features. |
| CRPAN | Rebalances the feature-pyramid channels and improves P2/P3-oriented multi-scale propagation. |
| MSIDM | Recovers adjacent-scale increments and applies task-aware feature decoupling before detection. Its YAML flags select the variant. |
| Four-scale head | Detects objects from P2, P3, P4, and P5 features. |

The released model definition is [hm-yolo-s.yaml](ultralytics/cfg/models/hm-yolo/hm-yolo-s.yaml). It uses direct-task MSIDM (`[3, True, False, True]`) on P2 and P3.

## Installation

Create an environment with a PyTorch build suitable for your CUDA or CPU setup, then install HM-YOLO:

```bash
git clone <your-hm-yolo-repository-url>
cd HM-YOLO
pip install -r requirements.txt
pip install -e .
```

## Experimental environment

The experiments reported for HM-YOLO were run on a single NVIDIA GeForce RTX 4090 GPU. Before installing `requirements.txt`, choose a PyTorch and torchvision build compatible with your CUDA driver. Other CUDA-capable NVIDIA GPUs and CPU-only PyTorch builds are also supported, subject to available memory and performance requirements.

## Data preparation

Datasets must be in YOLO detection format: an `images/` directory and matching normalized `labels/` text files.

- Update `path` in [visdrone.yaml](ultralytics/cfg/datasets/visdrone.yaml) for VisDrone2019-DET.
- Update `path` in [AITOD.yaml](ultralytics/cfg/datasets/AITOD.yaml) for AI-TOD.
- For another dataset, copy either YAML file and set `path`, `train`, `val`, and `names`.

## Training and validation

```bash
# Train on VisDrone
python train.py --mode train --data ultralytics/cfg/datasets/visdrone.yaml \
  --epochs 300 --batch 16 --imgsz 640 --device 0

# Validate a checkpoint
python train.py --mode val --data ultralytics/cfg/datasets/visdrone.yaml \
  --weights runs/hm-yolo/exp/weights/best.pt --batch 16 --imgsz 640 --device 0
```

You may optionally initialize from a compatible YOLOv8 checkpoint with `--weights`. Dataset files, pretrained weights, experiment outputs, and unrelated Mamba-YOLO code are intentionally not included in this repository.

## Inference

```python
from hm_yolo import YOLO

model = YOLO("runs/hm-yolo/exp/weights/best.pt")
results = model("path/to/image.jpg")
```

## Repository layout

```text
hm_yolo/                         # Public Python API
train.py                          # Portable train/validation entry point
ultralytics/
  cfg/models/hm-yolo/             # HM-YOLO-S architecture
  cfg/datasets/                   # VisDrone and AI-TOD templates
  nn/modules/hse.py               # Hodge Structural Enhancement
  nn/modules/msidm.py             # Möbius scale-specific increment decoupling
  nn/modules/fusion_compare.py    # Adjacent-scale ablations from the paper
```

## License and acknowledgements

HM-YOLO is released under [AGPL-3.0](LICENSE). It is a derivative work of the Ultralytics YOLOv8 codebase; see [NOTICE](NOTICE) for attribution. The source tree intentionally retains only the detection runtime and HM-YOLO-specific modules needed for training, validation, and inference.

The final paper information and BibTeX will be updated after publication.
