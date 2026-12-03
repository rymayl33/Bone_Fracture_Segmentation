from pathlib import Path
import csv

import numpy as np
import torch
from torch.utils.data import Dataset

from fxr.datasets.packaging import _load_xray_image
from fxr.datasets.preprocessing import (
    per_image_minmax,
    _square_padding,
    _pad_spatial,
    _resize_image_area,
)


class UnlabeledFractureDataset(Dataset):

    def __init__(self, manifest_path):
        self.manifest_path = Path(manifest_path)

        with self.manifest_path.open() as f:
            self.samples = list(csv.DictReader(f))

        if not self.samples:
            raise ValueError("Unlabeled dataset is empty")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        image_path = Path(sample["image"])

        image = _load_xray_image(
            image_path,
            context=sample["sample_id"],
        )

        image = per_image_minmax(image)

        pad_before, pad_after = _square_padding(
            image.shape[-2:]
        )

        image = _pad_spatial(
            image,
            pad_before,
            pad_after,
        )

        image = _resize_image_area(
            image,
            (256, 256),
        )

        image = torch.from_numpy(
            np.ascontiguousarray(image)
        ).float()

        return {
            "image": image,
            "sample_id": sample["sample_id"],
        }
