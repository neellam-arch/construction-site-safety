"""
Convert the "Construction Site Safety Image Dataset" (Kaggle: snehilsanyal/
construction-site-safety-image-dataset-roboflow) into a clean YOLO dataset
covering hardhat, mask, and safety-vest compliance (plus person).

The source is already in YOLO format (Roboflow export) with 10 classes:
    Hardhat, Mask, NO-Hardhat, NO-Mask, NO-Safety Vest, Person,
    Safety Cone, Safety Vest, machinery, vehicle

This script keeps the 7 PPE-relevant classes and drops Safety Cone,
machinery, and vehicle (site hazards/equipment, not worker PPE), remapping
class indices to a compact 0..6 range. The source's own train/valid/test
split is reused: valid+test are merged into a single val split.

Dataset layout expected (as downloaded from Kaggle):
    archive/css-data/
        train/images/*.jpg, train/labels/*.txt
        valid/images/*.jpg, valid/labels/*.txt
        test/images/*.jpg,  test/labels/*.txt

Output layout produced:
    dataset_ppe/
        images/train/*.jpg
        images/val/*.jpg
        labels/train/*.txt
        labels/val/*.txt
        data.yaml

Usage:
    python prepare_ppe_data.py                  # full dataset
    python prepare_ppe_data.py --subset 800      # random 800-image subset (quick pipeline test)
"""

import argparse
import random
import shutil
from pathlib import Path

SOURCE_CLASSES = [
    "Hardhat",
    "Mask",
    "NO-Hardhat",
    "NO-Mask",
    "NO-Safety Vest",
    "Person",
    "Safety Cone",
    "Safety Vest",
    "machinery",
    "vehicle",
]

# New compact class order. Classes not listed here (Safety Cone, machinery,
# vehicle) are dropped.
KEPT_CLASSES = [
    "Hardhat",
    "NO-Hardhat",
    "Mask",
    "NO-Mask",
    "Safety Vest",
    "NO-Safety Vest",
    "Person",
]

SOURCE_ID_TO_NEW_ID = {
    SOURCE_CLASSES.index(name): new_id for new_id, name in enumerate(KEPT_CLASSES)
}


def remap_label_file(src_path: Path) -> list[str]:
    """Return remapped YOLO lines, dropping boxes for classes we don't keep."""
    lines = []
    for line in src_path.read_text().splitlines():
        if not line.strip():
            continue
        parts = line.split()
        src_id = int(parts[0])
        if src_id not in SOURCE_ID_TO_NEW_ID:
            continue
        parts[0] = str(SOURCE_ID_TO_NEW_ID[src_id])
        lines.append(" ".join(parts))
    return lines


def collect_pairs(data_dir: Path, split: str) -> list[tuple[Path, Path]]:
    images_dir = data_dir / split / "images"
    labels_dir = data_dir / split / "labels"
    pairs = []
    for img_path in sorted(images_dir.iterdir()):
        if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        label_path = labels_dir / (img_path.stem + ".txt")
        if not label_path.exists():
            print(f"  [warn] no label for {img_path.name}, skipping")
            continue
        pairs.append((img_path, label_path))
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="archive/css-data", help="Folder with train/valid/test subfolders (default: archive/css-data)")
    parser.add_argument("--output-dir", default="dataset_ppe", help="Output folder for the cleaned YOLO dataset (default: dataset_ppe)")
    parser.add_argument("--subset", type=int, default=None, help="If set, randomly sample this many images from train (val is kept as-is, capped proportionally)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for subset sampling (default: 42)")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)

    train_pairs = collect_pairs(data_dir, "train")
    val_pairs = collect_pairs(data_dir, "valid") + collect_pairs(data_dir, "test")
    print(f"Found {len(train_pairs)} train images, {len(val_pairs)} val images (valid+test)")

    rng = random.Random(args.seed)
    if args.subset is not None:
        rng.shuffle(train_pairs)
        train_pairs = train_pairs[: args.subset]
        # keep a proportional slice of val too, so a subset run stays quick
        val_target = max(1, int(args.subset * 0.2))
        rng.shuffle(val_pairs)
        val_pairs = val_pairs[:val_target]
        print(f"Using a subset: {len(train_pairs)} train / {len(val_pairs)} val (seed={args.seed})")

    if output_dir.exists():
        shutil.rmtree(output_dir)
    for split in ("train", "val"):
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    class_counts = {name: 0 for name in KEPT_CLASSES}

    for split, pairs in (("train", train_pairs), ("val", val_pairs)):
        for img_path, label_path in pairs:
            dst_image = output_dir / "images" / split / img_path.name
            shutil.copy2(img_path, dst_image)

            lines = remap_label_file(label_path)
            for line in lines:
                class_counts[KEPT_CLASSES[int(line.split()[0])]] += 1

            dst_label = output_dir / "labels" / split / (img_path.stem + ".txt")
            dst_label.write_text("\n".join(lines), encoding="utf-8")

    data_yaml = output_dir / "data.yaml"
    yaml_lines = [
        f"path: {output_dir.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        f"nc: {len(KEPT_CLASSES)}",
        f"names: {KEPT_CLASSES}",
    ]
    data_yaml.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    print("\nDone.")
    print(f"Box counts per class: {class_counts}")
    print(f"Wrote {data_yaml}")


if __name__ == "__main__":
    main()
