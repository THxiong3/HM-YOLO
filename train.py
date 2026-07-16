"""Portable training and validation entry point for HM-YOLO."""

import argparse
from pathlib import Path

from hm_yolo import YOLO


ROOT = Path(__file__).resolve().parent


def resolve_path(path):
    """Resolve relative paths from the repository root while preserving absolute paths."""
    return str(path if path.is_absolute() else ROOT / path)


def parse_args():
    parser = argparse.ArgumentParser(description="Train or validate HM-YOLO.")
    parser.add_argument("--mode", choices=("train", "val"), default="train")
    parser.add_argument("--model", type=Path, default=Path("ultralytics/cfg/models/hm-yolo/hm-yolo-s.yaml"))
    parser.add_argument("--data", type=Path, default=Path("ultralytics/cfg/datasets/visdrone.yaml"))
    parser.add_argument("--weights", type=Path, help="Optional compatible pretrained .pt checkpoint.")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default=None, help="CUDA device(s), e.g. 0 or 0,1; omit for auto selection.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--project", type=Path, default=Path("runs/hm-yolo"))
    parser.add_argument("--name", default="exp")
    return parser.parse_args()


def main():
    args = parse_args()
    model = YOLO(resolve_path(args.model))
    if args.weights:
        model.load(resolve_path(args.weights))

    common = {
        "data": resolve_path(args.data),
        "batch": args.batch,
        "imgsz": args.imgsz,
        "device": args.device,
        "workers": args.workers,
        "project": resolve_path(args.project),
        "name": args.name,
    }
    if args.mode == "train":
        model.train(epochs=args.epochs, **common)
    else:
        model.val(**common)


if __name__ == "__main__":
    main()
