"""Canonical USC/UCLA/Boston data loading for RIDE."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset, random_split
from torchvision import transforms


class PathLossMapDataset(Dataset):
    """Two-channel building/TX input with a normalized path-loss target."""

    def __init__(self, root, transform=transforms.ToTensor()):
        self.root = Path(root)
        self.transform = transform
        self.map_paths = sorted((self.root / "map").glob("*.png"))
        self.tx_paths = sorted((self.root / "Tx").glob("*.png"))
        self.power_paths = sorted((self.root / "pmap").glob("*.png"))
        counts = {len(self.map_paths), len(self.tx_paths), len(self.power_paths)}
        if len(counts) != 1 or not self.map_paths:
            raise ValueError(
                f"Expected equally sized non-empty map/Tx/pmap folders under {self.root}"
            )

    def __len__(self):
        return len(self.map_paths)

    def __getitem__(self, index):
        size = (256, 256)
        building = np.asarray(Image.open(self.map_paths[index]).resize(size, Image.LANCZOS))
        transmitter = np.asarray(Image.open(self.tx_paths[index]).resize(size, Image.LANCZOS))
        target = np.asarray(Image.open(self.power_paths[index]).resize(size, Image.LANCZOS))
        inputs = np.stack([building, transmitter], axis=2)
        if target.ndim == 2:
            target = target[:, :, None]
        return [
            self.transform(inputs).to(torch.float32),
            self.transform(target).to(torch.float32),
        ]


# Backward-compatible class name used by the released experiment code.
PMnet_usc = PathLossMapDataset


def _split_dataset(dataset, train_ratio, test_ratio, seed=42):
    total = len(dataset)
    train_size = int(total * train_ratio)
    test_size = int(total * test_ratio)
    val_size = total - train_size - test_size
    generator = torch.Generator().manual_seed(int(seed))
    return random_split(
        dataset, [train_size, test_size, val_size], generator=generator
    )


def _limit_subset(dataset, limit_samples, seed=None):
    limit = min(int(limit_samples), len(dataset))
    if seed is None:
        indices = list(range(limit))
    else:
        generator = torch.Generator().manual_seed(int(seed))
        indices = torch.randperm(len(dataset), generator=generator)[:limit].tolist()
    return Subset(dataset, indices)


def _make_loaders(train_dataset, test_dataset, val_dataset, batch_size, num_workers):
    kwargs = {
        "batch_size": int(batch_size),
        "num_workers": int(num_workers),
        "persistent_workers": int(num_workers) > 0,
        "pin_memory": True,
    }
    return (
        DataLoader(train_dataset, shuffle=True, **kwargs),
        DataLoader(test_dataset, shuffle=False, **kwargs),
        DataLoader(val_dataset, shuffle=False, **kwargs),
    )


def get_loader(
    dir_dataset,
    train_ratio,
    test_ratio,
    batch_size,
    num_workers,
    limit_samples=None,
    limit_sample_seed=None,
):
    dataset = PathLossMapDataset(dir_dataset)
    train, test, val = _split_dataset(dataset, train_ratio, test_ratio, seed=42)
    if limit_samples is not None:
        train = _limit_subset(train, limit_samples, seed=limit_sample_seed)
    return _make_loaders(train, test, val, batch_size, num_workers)
