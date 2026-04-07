"""
STEP 1: Run this first.
Downloads TrashNet and splits into train/val/test.

Usage:
    python prepare_dataset.py --data_dir ./data

If you downloaded TrashNet manually from Kaggle, place it so the
structure looks like:
    data/raw/cardboard/  (images...)
    data/raw/glass/
    data/raw/metal/
    data/raw/paper/
    data/raw/plastic/
    data/raw/trash/

Then run this script and it will create:
    data/train/
    data/val/
    data/test/
"""

import os
import shutil
import random
import argparse
from pathlib import Path

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
SPLIT_RATIOS = {"train": 0.80, "val": 0.10, "test": 0.10}
SEED = 42


def split_dataset(raw_dir: Path, out_dir: Path):
    random.seed(SEED)

    for cls in CLASSES:
        cls_dir = raw_dir / cls
        if not cls_dir.exists():
            print(f"[WARN] Missing class folder: {cls_dir}")
            continue

        images = sorted([
            f for f in cls_dir.iterdir()
            if f.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ])
        random.shuffle(images)

        n = len(images)
        n_train = int(n * SPLIT_RATIOS["train"])
        n_val   = int(n * SPLIT_RATIOS["val"])

        splits = {
            "train": images[:n_train],
            "val":   images[n_train:n_train + n_val],
            "test":  images[n_train + n_val:],
        }

        for split_name, split_images in splits.items():
            dest = out_dir / split_name / cls
            dest.mkdir(parents=True, exist_ok=True)
            for img_path in split_images:
                shutil.copy2(img_path, dest / img_path.name)

        print(
            f"  {cls:12s}  total={n:4d}  "
            f"train={len(splits['train'])}  "
            f"val={len(splits['val'])}  "
            f"test={len(splits['test'])}"
        )

    print("\nDataset split complete!")
    print(f"Output: {out_dir.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="./data", help="Root data directory")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    raw_dir  = data_dir / "raw"
    out_dir  = data_dir

    if not raw_dir.exists():
        print(f"""
ERROR: Raw data folder not found at '{raw_dir}'

Steps to fix:
  1. Go to https://www.kaggle.com/datasets/fedesoriano/trashnet-dataset
  2. Download and unzip TrashNet
  3. Place the 6 class folders inside:  {raw_dir}/
     e.g.  {raw_dir}/cardboard/
           {raw_dir}/glass/
           ... etc.
  4. Re-run this script.
""")
        exit(1)

    print(f"Splitting dataset from: {raw_dir}")
    split_dataset(raw_dir, out_dir)