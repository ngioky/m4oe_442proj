"""Load paired CC and MLO views from the RSNA mammography training set."""

import hashlib
import io
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
from PIL import Image
from pydicom.pixels import apply_voi_lut
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


def _three_channels(image):
    return image.expand(3, -1, -1)


def _read_dicom(path):
    ds = pydicom.dcmread(path)
    image = apply_voi_lut(ds.pixel_array, ds).astype(np.float32)
    if image.ndim != 2 or ds.PhotometricInterpretation not in ("MONOCHROME1", "MONOCHROME2"):
        raise ValueError(f"Expected a single grayscale image: {path}")
    if not np.isfinite(image).all():
        raise ValueError(f"Non-finite pixel values in {path}")
    if ds.PhotometricInterpretation == "MONOCHROME1":
        image = image.max() - image
    image = (image - image.min()) / max(image.max() - image.min(), 1e-8)
    return Image.fromarray(image)


class _ImagesToPreprocess(Dataset):
    def __init__(self, images_dir, images):
        self.images_dir = images_dir
        self.images = images
        self.resize = transforms.Compose([transforms.ToTensor(), transforms.Resize((224, 224))])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        patient_id, image_id = self.images[index]
        path = self.images_dir / str(patient_id) / f"{image_id}.dcm"
        return self.resize(_read_dicom(path)).squeeze(0)


def _atomic_write(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".rsna-", delete=False) as file:
            temporary = Path(file.name)
            write(file)
            file.flush()
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class RSNADataset(Dataset):
    """Return ((CC, MLO), (density, BI-RADS), patient_id) per breast.

    Density A-D is encoded as 0-3; BI-RADS retains its original integer value.
    Pairs missing either view or label are excluded. When a view is repeated,
    its first image in the CSV is used. Label counts are available in
    ``density_counts`` and ``birads_counts``.

    Images are cached under ``cache_dir`` as resized 224 x 224 float32 arrays.
    The first initialization preprocesses missing images and can be resumed.
    Cached metadata and images can be used without the original data directory.
    A custom transform receives a resized floating-point PIL image in [0, 1].
    The default produces a normalized 3 x 224 x 224 tensor. Use a separate
    cache directory if the source images change.
    """

    def __init__(self, data_dir="data/RSNA", transform=None, split='train', random_state=442,
                 cache_dir="RSNA", cache_workers=4):
        if cache_workers < 0:
            raise ValueError("cache_workers must be non-negative")
        root = Path(data_dir).resolve()
        self.images_dir = root / "train_images"
        source_id = hashlib.sha256(os.fsencode(str(root))).hexdigest()[:16]
        self.cache_dir = Path(cache_dir) / "v1" / source_id
        self.transform = transform if transform is not None else transforms.Compose([
            transforms.ToTensor(),
            transforms.Lambda(_three_channels),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

        source_csv = root / "train.csv"
        cached_csv = self.cache_dir / "train.csv"
        if source_csv.exists():
            csv_data = source_csv.read_bytes()
            if cached_csv.exists() and cached_csv.read_bytes() != csv_data:
                raise ValueError(
                    f"RSNA metadata changed since caching; use a different cache_dir: {cached_csv}"
                )
        elif cached_csv.exists():
            csv_data = cached_csv.read_bytes()
        else:
            raise FileNotFoundError(f"RSNA metadata not found: {source_csv}")

        data = pd.read_csv(io.BytesIO(csv_data))
        required = {"patient_id", "image_id", "laterality", "view", "density", "BIRADS"}
        missing = required - set(data.columns)
        if missing:
            raise ValueError(f"Missing columns in RSNA labels: {sorted(missing)}")

        keys = ["patient_id", "laterality"]
        data = data.dropna(subset=keys)
        groups = data.groupby(keys, sort=False)
        conflicting = groups[["density", "BIRADS"]].nunique().gt(1)
        if conflicting.any().any():
            raise ValueError("Conflicting density or BI-RADS labels for a patient and breast")
        labels = groups[["density", "BIRADS"]].first().dropna()
        if not labels["density"].isin(["A", "B", "C", "D"]).all():
            raise ValueError("RSNA density must be A, B, C, or D")
        if not ((labels["BIRADS"] >= 0) & (labels["BIRADS"] % 1 == 0)).all():
            raise ValueError("RSNA BI-RADS values must be non-negative integers")

        views = data[data["view"].isin(["CC", "MLO"])].dropna(subset=["image_id"])
        views = views.drop_duplicates(subset=keys + ["view"], keep="first")
        views = views.pivot(index=keys, columns="view", values="image_id")
        views = views.reindex(columns=["CC", "MLO"]).dropna()
        self.df = labels.join(views, how="inner").reset_index()
        self.df["density"] = self.df["density"].map({"A": 0, "B": 1, "C": 2, "D": 3}).astype(int)
        self.df["BIRADS"] = self.df["BIRADS"].astype(int)
        self.density_counts = self.df["density"].value_counts().sort_index().to_dict()
        self.birads_counts = self.df["BIRADS"].value_counts().sort_index().to_dict()
        if not cached_csv.exists():
            _atomic_write(cached_csv, lambda file: file.write(csv_data))
        self._prepare_cache(cache_workers)

    def _cache_path(self, patient_id, image_id):
        return self.cache_dir / "images" / str(patient_id) / f"{image_id}.npy"

    def _prepare_cache(self, cache_workers):
        images = [
            (int(row.patient_id), int(image_id))
            for row in self.df.itertuples(index=False)
            for image_id in (row.CC, row.MLO)
        ]
        images = list(dict.fromkeys(images))
        missing = [image for image in images if not self._cache_path(*image).is_file()]
        if not missing:
            print(f"RSNA cache ready: {len(images)} images in {self.cache_dir}", flush=True)
            return

        print(
            f"Preprocessing {len(missing)} of {len(images)} RSNA images into {self.cache_dir} "
            f"using {cache_workers} workers; existing images will be reused.",
            flush=True,
        )
        loader = DataLoader(
            _ImagesToPreprocess(self.images_dir, missing),
            batch_size=None,
            num_workers=cache_workers,
        )
        for index, (image_ids, image) in enumerate(zip(missing, loader), 1):
            _atomic_write(self._cache_path(*image_ids), lambda file: np.save(file, image.numpy()))
            if index % 100 == 0 or index == len(missing):
                print(f"RSNA preprocessing: {index}/{len(missing)} images", flush=True)
        print("RSNA preprocessing complete.", flush=True)

    def __len__(self):
        return len(self.df)

    def _load_image(self, patient_id, image_id):
        path = self._cache_path(patient_id, image_id)
        image = np.load(path, allow_pickle=False)
        if image.shape != (224, 224) or image.dtype != np.float32:
            raise ValueError(f"Invalid cached RSNA image: {path}")
        return self.transform(Image.fromarray(image))

    def __getitem__(self, index):
        row = self.df.iloc[index]
        patient_id = int(row["patient_id"])
        view1 = self._load_image(patient_id, int(row["CC"]))
        view2 = self._load_image(patient_id, int(row["MLO"]))
        return (view1, view2), (int(row["density"]), int(row["BIRADS"])), patient_id
