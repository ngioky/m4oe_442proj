"""Load labeled GAMMA fundus images for three-class glaucoma grading."""

import argparse
from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class GlaucomaDataset_complete(Dataset):
    """Return (fundus tensor, grade, sample ID) for the labeled training set.

    Grades are 0: non-glaucoma, 1: early, and 2: mid/advanced.
    """

    classes = ("non", "early", "mid_advanced")

    def __init__(self, data_dir="data/GAMMA", transform=None, split='train', random_state=442):
        root = Path(data_dir) / "grading" / "Glaucoma_grading" / ("training" if split == 'train' else 'testing')
        root2 = Path(data_dir) / "grading" / "Glaucoma_grading"
        self.images_dir = root / "multi-modality_images"
        self.transform = transform if transform is not None else transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])
        self.df = pd.read_excel(root2 / "training" /"glaucoma_grading_training_GT.xlsx", dtype={"data": str})
        required = ["data", *self.classes]
        missing = set(required) - set(self.df.columns)
        if missing:
            raise ValueError(f"Missing columns in GAMMA labels: {sorted(missing)}")
        if self.df.empty:
            raise ValueError("GAMMA labels are empty")
        ids = self.df["data"].str.strip()
        if ids.isna().any() or not ids.str.fullmatch(r"\d{1,4}").all():
            raise ValueError("GAMMA sample IDs must be one to four digits")
        self.df["data"] = ids.str.zfill(4)
        labels = self.df[list(self.classes)]
        if not labels.isin([0, 1]).all().all() or not labels.sum(axis=1).eq(1).all():
            raise ValueError("Each GAMMA sample must have exactly one 0/1 grade")
        self.df["grade"] = labels.to_numpy().argmax(axis=1)
        self.num_classes = len(self.classes)
        self.split = split

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        sample_id = row["data"]
        if(self.split == 'test'):
            sample_id = "0" + str(index + 101);
            path = self.images_dir / (sample_id) / f"{sample_id}.jpg"
            with Image.open(path) as image:
                fundus = self.transform(image.convert("RGB"))
            return fundus, 0, sample_id
        path = self.images_dir / sample_id / f"{sample_id}.jpg"
        with Image.open(path) as image:
            fundus = self.transform(image.convert("RGB"))
        return fundus, int(row["grade"]), sample_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/GAMMA", help="Downloaded GAMMA root")
    args = parser.parse_args()
    dataset = GlaucomaDataset_complete(args.data_dir)
    image, grade, sample_id = dataset[0]
    print(f"Loaded {len(dataset)} labeled samples")
    print(f"First sample: {sample_id}, grade: {dataset.classes[grade]}, shape: {tuple(image.shape)}")
