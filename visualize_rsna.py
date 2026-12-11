"""Visualize an RSNA Screening Mammography DICOM scan.

Usage:
    python visualize_rsna.py                      # first scan in train.csv
    python visualize_rsna.py --image_id 1459541791
    python visualize_rsna.py --random --save out.png
"""

import argparse
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydicom
from pydicom.pixels import apply_voi_lut

ROOT = "/scratch/engin_root/engin1/noahgard/rsna"


def load_dicom(path):
    ds = pydicom.dcmread(path)
    img = apply_voi_lut(ds.pixel_array, ds).astype(np.float32)
    if ds.PhotometricInterpretation == "MONOCHROME1":
        img = img.max() - img
    img = (img - img.min()) / max(img.max() - img.min(), 1e-8)
    return img, ds


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=ROOT)
    p.add_argument("--image_id", type=int, default=None)
    p.add_argument("--random", action="store_true", help="pick a random scan")
    p.add_argument("--save", default=None, help="save figure to this path instead of showing")
    args = p.parse_args()

    df = pd.read_csv(os.path.join(args.root, "train.csv"))
    if args.image_id is not None:
        row = df[df.image_id == args.image_id].iloc[0]
    elif args.random:
        row = df.sample(1).iloc[0]
    else:
        row = df.iloc[0]

    path = os.path.join(args.root, "train_images", str(row.patient_id), f"{row.image_id}.dcm")
    img, _ = load_dicom(path)

    plt.figure(figsize=(6, 8))
    plt.imshow(img, cmap="gray")
    plt.title(
        f"patient {row.patient_id} | image {row.image_id}\n"
        f"{row.laterality} {row.view} | age {row.age} | cancer={row.cancer} | density={row.density}"
    )
    plt.axis("off")
    plt.tight_layout()

    if args.save:
        plt.savefig(args.save, dpi=150)
        print(f"Saved {args.save}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
