"""
Fine-tune a pretrained YOLOv8n model on the converted hard-hat dataset
(produced by prepare_data.py) to detect "helmet", "head" (no helmet),
and "person".

Usage:
    python train_detector.py                          # defaults below
    python train_detector.py --epochs 30 --imgsz 416
    python train_detector.py --data dataset/data.yaml --weights yolov8n.pt --device cpu
"""

import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="dataset/data.yaml", help="Path to data.yaml produced by prepare_data.py")
    parser.add_argument("--weights", default="yolov8n.pt", help="Pretrained weights to start from (default: yolov8n.pt)")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs (default: 20)")
    parser.add_argument("--imgsz", type=int, default=416, help="Training image size (default: 416, matches dataset)")
    parser.add_argument("--batch", type=int, default=16, help="Batch size (default: 16)")
    parser.add_argument("--device", default="cpu", help="Device to train on, e.g. 'cpu' or '0' for first GPU (default: cpu)")
    parser.add_argument("--project", default="runs/detect", help="Output project directory (default: runs/detect)")
    parser.add_argument("--name", default="hardhat", help="Run name, results saved to <project>/<name> (default: hardhat)")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience in epochs (default: 10)")
    args = parser.parse_args()

    # Resolve to an absolute path: Ultralytics silently prefixes relative
    # `project` paths with its own global runs_dir setting, which produces
    # a confusing nested runs/detect/runs/detect/... layout otherwise.
    project_dir = str(Path(args.project).resolve())

    model = YOLO(args.weights)

    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=project_dir,
        name=args.name,
        patience=args.patience,
    )

    metrics = model.val()
    print("\nValidation metrics:")
    print(f"  mAP50:    {metrics.box.map50:.4f}")
    print(f"  mAP50-95: {metrics.box.map:.4f}")

    best_weights = Path(project_dir) / args.name / "weights" / "best.pt"
    print(f"\nBest weights saved to: {best_weights}")


if __name__ == "__main__":
    main()