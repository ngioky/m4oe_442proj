"""Load labeled GAMMA fundus images for three-class glaucoma grading."""

import argparse
from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from numpy import linspace
import numpy as np


class GlaucomaDataset_full(Dataset):
    """Return (fundus tensor, grade, sample ID) for the labeled training set.

    Grades are 0: non-glaucoma, 1: early, and 2: mid/advanced.
    
    Now we're changing it to include both glaucoma grading and optical cup segmentation
    Also we're adding OCT segmentation, we'll start with 8 slices.
    """

    classes = ("non", "early", "mid_advanced")

    def __init__(self, data_dir="data/GAMMA", transform=None, split='train', random_state=442):
        #root = Path(data_dir) / "grading" / "Glaucoma_grading" / ("training" if split == 'train' else 'testing')
        root = Path(data_dir) / "grading" / "Glaucoma_grading" / "training"
        root2 = Path(data_dir) / "grading" / "Glaucoma_grading"
        self.images_dir = root / "multi-modality_images"
        self.optical_cups_dir = Path(data_dir) / "mask_DC" / "train"
        self.transform = transform if transform is not None else transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])
        self.dfall = pd.read_excel(root2 / "training" / "glaucoma_grading_training_GT.xlsx", dtype={"data": str})
        #if train split, set the self.df to the first 70% of the data and if test split, set it ot the last 30%
        if split == 'train':
            self.df = self.dfall.iloc[:int(0.7 * len(self.dfall))].copy()
        else:
            self.df = self.dfall.iloc[int(0.7 * len(self.dfall)):].copy()
        required = ["data", *self.classes]

        ids = self.df["data"].str.strip()

        self.df["data"] = ids.str.zfill(4)
        labels = self.df[list(self.classes)]

        self.df["grade"] = labels.to_numpy().argmax(axis=1)
        self.num_classes = len(self.classes)
        self.num_classes2 = 3
        self.split = split
        self.OCT_path = Path(data_dir) / "grading" / "Glaucoma_grading" / "training" / "multi-modality_images"
        self.df2 = pd.read_excel(Path(data_dir) / "fovea_localization_training_GT.xlsx", dtype={"data": str})

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        fovearow = self.df2.iloc[index]
        sample_id = row["data"]
        funduspath = self.images_dir / sample_id / f"{sample_id}.jpg"
        

        #foveacoord = (int(fovearow["Fovea_X"]), int(fovearow["Fovea_Y"]))
        OCT_slices_paths = [self.OCT_path / sample_id / sample_id / f"{i}_image.jpg" for i in linspace(0, 255, 8, dtype=int)]
        optical_cup_image_path = self.optical_cups_dir / f"{sample_id}.png"

        OCT_slices = []
        for path in OCT_slices_paths:
            with Image.open(path) as image:
                OCT_slices.append(self.transform(image.convert("RGB")))
        with Image.open(optical_cup_image_path) as image:
            mask = np.array(image.convert("L").resize((224, 224), Image.Resampling.NEAREST))
        if not np.isin(mask, [0, 128, 255]).all():
            raise ValueError(f"Unexpected mask values for {sample_id}: {np.unique(mask)}")
        optical_cups = np.select(
            [mask == 0, mask == 128, mask == 255], [0, 1, 2]
        ).astype(np.int64)
        with Image.open(funduspath) as image:
            fundus = self.transform(image.convert("RGB"))
        return (fundus, OCT_slices), (int(row["grade"]), optical_cups), sample_id

    # def calculate_class_distribution(self):
    #     class_counts = np.zeros(self.num_classes2)
        
    #     for index in range(100):
    #         sample_id = self.df.iloc[index]["data"]
    #         optical_cup_image_path = self.optical_cups_dir / f"{sample_id}.png"
    #         if optical_cup_image_path.exists():
    #             class_counts[int(self.df.iloc[index]["grade"])] += 1



    #     return class_counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/GAMMA", help="Downloaded GAMMA root")
    args = parser.parse_args()
    dataset = GlaucomaDataset_full(args.data_dir)
    (image, OCT_slices), (grade, optical_cups), sample_id = dataset[0]
    print(f"Loaded {len(dataset)} labeled samples")
    print(f"First sample: {sample_id}, grade: {dataset.classes[grade]}, optical cups: {optical_cups}, OCT slices: {len(OCT_slices)}, shape: {tuple(image.shape)}")
