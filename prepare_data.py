"""
Convert the Hard Hat Detection (Kaggle: andrewmvd/hard-hat-detection) PASCAL VOC
XML annotations into YOLO format, and split into train/val sets.

Dataset layout expected (as downloaded from Kaggle):
    archive/
        images/hard_hat_workers<N>.png
        annotations/hard_hat_workers<N>.xml

Output layout produced:
    dataset/
        images/train/*.png
        images/val/*.png
        labels/train/*.txt
        labels/val/*.txt
        data.yaml

Classes found in this dataset: "helmet", "head" (person without a helmet),
and "person" (rare - only ~3% of images have a person box). All three are
converted; data.yaml records the mapping.

Usage:
    python prepare_data.py                      # full dataset, 80/20 split
    python prepare_data.py --subset 800          # random 800-image subset (for a quick pipeline test)
    python prepare_data.py --val-split 0.2 --seed 42
"""

import argparse
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

CLASSES = ["helmet", "head", "person"]
CLASS_TO_ID = {name: i for i, name in enumerate(CLASSES)}


def parse_annotation(xml_path: Path):
    """Return (image_filename, img_w, img_h, list of (class_id, xmin, ymin, xmax, ymax))."""
    root = ET.parse(xml_path).getroot()
    filename = root.find("filename").text
    size = root.find("size")
    img_w = int(size.find("width").text)
    img_h = int(size.find("height").text)

    boxes = []
    for obj in root.findall("object"):
        name = obj.find("name").text
        if name not in CLASS_TO_ID:
            print(f"  [warn] unknown class '{name}' in {xml_path.name}, skipping box")
            continue
        bnd = obj.find("bndbox")
        xmin = float(bnd.find("xmin").text)
        ymin = float(bnd.find("ymin").text)
        xmax = float(bnd.find("xmax").text)
        ymax = float(bnd.find("ymax").text)
        # clip to image bounds defensively
        xmin = max(0.0, min(xmin, img_w))
        ymin = max(0.0, min(ymin, img_h))
        xmax = max(0.0, min(xmax, img_w))
        ymax = max(0.0, min(ymax, img_h))
        if xmax <= xmin or ymax <= ymin:
            print(f"  [warn] degenerate box in {xml_path.name}, skipping")
            continue
        boxes.append((CLASS_TO_ID[name], xmin, ymin, xmax, ymax))

    return filename, img_w, img_h, boxes


def voc_box_to_yolo_line(class_id, xmin, ymin, xmax, ymax, img_w, img_h):
    x_center = (xmin + xmax) / 2.0 / img_w
    y_center = (ymin + ymax) / 2.0 / img_h
    width = (xmax - xmin) / img_w
    height = (ymax - ymin) / img_h
    return f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="archive", help="Folder containing images/ and annotations/ (default: archive)")
    parser.add_argument("--output-dir", default="dataset", help="Output folder for YOLO-formatted dataset (default: dataset)")
    parser.add_argument("--subset", type=int, default=None, help="If set, randomly sample this many images instead of using the full dataset")
    parser.add_argument("--val-split", type=float, default=0.2, help="Fraction of images to use for validation (default: 0.2)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for shuffling/splitting (default: 42)")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    images_dir = data_dir / "images"
    annotations_dir = data_dir / "annotations"
    output_dir = Path(args.output_dir)

    xml_files = sorted(annotations_dir.glob("*.xml"))
    if not xml_files:
        raise SystemExit(f"No XML files found in {annotations_dir}")
    print(f"Found {len(xml_files)} annotation files in {annotations_dir}")

    rng = random.Random(args.seed)
    rng.shuffle(xml_files)

    if args.subset is not None:
        xml_files = xml_files[: args.subset]
        print(f"Using a random subset of {len(xml_files)} images (seed={args.seed})")

    n_val = int(len(xml_files) * args.val_split)
    val_files = xml_files[:n_val]
    train_files = xml_files[n_val:]
    print(f"Split: {len(train_files)} train / {len(val_files)} val")

    # reset output dirs
    if output_dir.exists():
        shutil.rmtree(output_dir)
    for split in ("train", "val"):
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    class_counts = {name: 0 for name in CLASSES}
    missing_images = 0

    for split, files in (("train", train_files), ("val", val_files)):
        for xml_path in files:
            filename, img_w, img_h, boxes = parse_annotation(xml_path)
            src_image = images_dir / filename
            if not src_image.exists():
                print(f"  [warn] image not found for {xml_path.name}: {src_image}")
                missing_images += 1
                continue

            dst_image = output_dir / "images" / split / filename
            shutil.copy2(src_image, dst_image)

            label_path = output_dir / "labels" / split / (Path(filename).stem + ".txt")
            lines = []
            for class_id, xmin, ymin, xmax, ymax in boxes:
                lines.append(voc_box_to_yolo_line(class_id, xmin, ymin, xmax, ymax, img_w, img_h))
                class_counts[CLASSES[class_id]] += 1
            label_path.write_text("\n".join(lines), encoding="utf-8")

    if missing_images:
        print(f"[warn] {missing_images} annotation(s) had no matching image file")

    # write data.yaml for ultralytics
    data_yaml = output_dir / "data.yaml"
    yaml_lines = [
        f"path: {output_dir.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        f"nc: {len(CLASSES)}",
        f"names: {CLASSES}",
    ]
    data_yaml.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    print("\nDone.")
    print(f"Box counts per class: {class_counts}")
    print(f"Wrote {data_yaml}")


if __name__ == "__main__":
    main()