"""
Run the fine-tuned hard-hat detector on an image and save/show the result
with bounding boxes drawn around detected people, helmets, and heads
(no helmet), each labeled with its confidence score.

Usage:
    python detect.py path/to/image.jpg
    python detect.py path/to/image.jpg --weights runs/detect/hardhat/weights/best.pt
    python detect.py path/to/image.jpg --conf 0.4 --show
"""

import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image", help="Path to the input image")
    parser.add_argument("--weights", default="runs/detect/hardhat/weights/best.pt", help="Path to trained model weights (default matches train_detector.py's default --project/--name)")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (default: 0.25)")
    parser.add_argument("--output", default=None, help="Output image path (default: <image_stem>_detected.png next to the input)")
    parser.add_argument("--show", action="store_true", help="Also open a window showing the result")
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        raise SystemExit(f"Image not found: {image_path}")

    weights_path = Path(args.weights)
    if not weights_path.exists():
        raise SystemExit(
            f"Weights not found: {weights_path}\n"
            "Train a model first with train_detector.py, or pass --weights to point at your own .pt file."
        )

    model = YOLO(str(weights_path))
    results = model.predict(source=str(image_path), conf=args.conf, verbose=False)
    result = results[0]

    output_path = Path(args.output) if args.output else image_path.with_name(f"{image_path.stem}_detected.png")
    annotated = result.plot()  # BGR numpy array with boxes + confidence-labeled classes drawn

    import cv2

    cv2.imwrite(str(output_path), annotated)
    print(f"Saved annotated image to: {output_path}")

    names = result.names
    print(f"Detections ({len(result.boxes)}):")
    for box in result.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        xyxy = [round(v, 1) for v in box.xyxy[0].tolist()]
        print(f"  {names[cls_id]}: {conf:.2f}  bbox={xyxy}")

    if args.show:
        cv2.imshow("Detections", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()