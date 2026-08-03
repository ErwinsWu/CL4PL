import hashlib
import os
import re

import numpy as np
import torch
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset, random_split
from collections import defaultdict
from torchvision import transforms
from scipy import ndimage
from scipy.spatial import cKDTree


class PMnet_usc(Dataset):
    def __init__(self, dir_dataset="USC/", transform=transforms.ToTensor()):
        self.dir_dataset = dir_dataset
        self.transform = transform
        self.map_files = [f for f in os.listdir(self.dir_dataset + "map/") if f.endswith(".png")]
        self.tx_files = [f for f in os.listdir(self.dir_dataset + "Tx/") if f.endswith(".png")]
        self.power_files = [f for f in os.listdir(self.dir_dataset + "pmap/") if f.endswith(".png")]

        self.map_paths = [os.path.join(self.dir_dataset + "map/", f) for f in self.map_files]
        self.tx_paths = [os.path.join(self.dir_dataset + "Tx/", f) for f in self.tx_files]
        self.power_paths = [os.path.join(self.dir_dataset + "pmap/", f) for f in self.power_files]

    def __len__(self):
        return len(self.map_paths)

    def __getitem__(self, idx):
        target_size = (256, 256)

        image_map = np.array(Image.open(self.map_paths[idx]).resize(target_size, Image.LANCZOS))
        image_tx = np.array(Image.open(self.tx_paths[idx]).resize(target_size, Image.LANCZOS))
        image_power = np.array(Image.open(self.power_paths[idx]).resize(target_size, Image.LANCZOS))

        inputs = np.stack([image_map, image_tx], axis=2)

        if self.transform:
            inputs = self.transform(inputs).type(torch.float32)
            if image_power.ndim == 2:
                image_power = image_power[:, :, np.newaxis]
            power = self.transform(image_power).type(torch.float32)

        return [inputs, power]


def _png_key(path):
    name = os.path.basename(path)
    if "_bdtr_" in name:
        name = name.split("_bdtr_", 1)[1]
    if name.endswith("_mask.png"):
        name = name[:-9] + ".png"
    return name



def _extract_group_id(key):
    return re.sub(r'_f\d+_ss_z\d+\.png$', '', key)

def _read_grayscale(path, target_size):
    image = Image.open(path).convert("L").resize(target_size, Image.LANCZOS)
    return np.asarray(image, dtype=np.float32) / 255.0


class SpectrumNetSparseDataset(Dataset):
    """Sparse RSS radio-map reconstruction dataset.

    Input channels are:
      0. sparse sampled power
      1. binary sparse observation mask
      2. build map
      3. terrain map

    Target is the full power map. The mask is generated from the full power map
    and does not use any on-disk mask folder.
    """

    def __init__(
        self,
        scene_dir,
        sparse_rate=0.003,
        sample_count=None,
        target_size=(256, 256),
        seed=42,
        deterministic_sparse=True,
        input_mode="sparse4",
        build_binary=False,
    ):
        self.scene_dir = scene_dir
        self.sparse_rate = float(sparse_rate)
        self.sample_count = None if sample_count is None else int(sample_count)
        self.target_size = tuple(target_size)
        self.seed = int(seed)
        self.deterministic_sparse = bool(deterministic_sparse)
        self.input_mode = input_mode
        self.build_binary = bool(build_binary)
        if self.input_mode not in ("sparse4", "paper3", "paper4_interp", "paper5_interp_mask", "paper4_idw", "paper5_idw_mask"):
            raise ValueError(f"Unsupported SpectrumNet input_mode: {self.input_mode}")

        terrain_dir = os.path.join(scene_dir, "terrain")
        build_dir = os.path.join(scene_dir, "build")
        power_dir = os.path.join(scene_dir, "power")
        for required in (terrain_dir, build_dir, power_dir):
            if not os.path.isdir(required):
                raise FileNotFoundError(f"SpectrumNet directory missing: {required}")

        terrain = {_png_key(os.path.join(terrain_dir, f)): os.path.join(terrain_dir, f)
                   for f in os.listdir(terrain_dir) if f.endswith(".png")}
        build = {_png_key(os.path.join(build_dir, f)): os.path.join(build_dir, f)
                 for f in os.listdir(build_dir) if f.endswith(".png")}
        power = {_png_key(os.path.join(power_dir, f)): os.path.join(power_dir, f)
                 for f in os.listdir(power_dir) if f.endswith(".png")}

        common = sorted(set(terrain) & set(build) & set(power))
        if not common:
            raise RuntimeError(f"No matched terrain/build/power PNG triplets found under {scene_dir}")

        self.samples = [(terrain[key], build[key], power[key], key) for key in common]
        self.group_ids = [_extract_group_id(key) for key in common]

    def __len__(self):
        return len(self.samples)

    def _rng_for(self, key, idx):
        if not self.deterministic_sparse:
            return np.random.default_rng()
        payload = f"{self.seed}:{idx}:{key}".encode("utf-8")
        digest = hashlib.sha1(payload).digest()
        sample_seed = int.from_bytes(digest[:8], "little", signed=False)
        return np.random.default_rng(sample_seed)

    def _make_sparse(self, power, key, idx):
        height, width = power.shape
        total = height * width
        if self.sample_count is None:
            k = max(1, int(round(total * self.sparse_rate)))
        else:
            k = max(1, min(int(self.sample_count), total))
        rng = self._rng_for(key, idx)
        flat_idx = rng.choice(total, size=min(k, total), replace=False)

        mask = np.zeros(total, dtype=np.float32)
        mask[flat_idx] = 1.0
        mask = mask.reshape(height, width)
        sparse_power = power * mask
        return sparse_power, mask

    def _make_interpolation(self, sparse_power, mask):
        if np.any(mask > 0):
            _, indices = ndimage.distance_transform_edt(mask <= 0, return_indices=True)
            return sparse_power[tuple(indices)].astype(np.float32)
        return np.zeros_like(sparse_power, dtype=np.float32)

    def _make_idw_interpolation(self, sparse_power, mask, k=8, power=2.0):
        yy, xx = np.nonzero(mask > 0)
        if yy.size == 0:
            return np.zeros_like(sparse_power, dtype=np.float32)
        points = np.column_stack([yy, xx]).astype(np.float32)
        values = sparse_power[yy, xx].astype(np.float32)
        height, width = sparse_power.shape
        grid_y, grid_x = np.mgrid[0:height, 0:width]
        query = np.column_stack([grid_y.ravel(), grid_x.ravel()]).astype(np.float32)
        kk = min(int(k), len(values))
        dist, idx = cKDTree(points).query(query, k=kk)
        dist = np.asarray(dist, dtype=np.float32)
        idx = np.asarray(idx)
        if kk == 1:
            pred = values[idx]
        else:
            zero = dist <= 1e-6
            weights = 1.0 / np.maximum(dist, 1e-6) ** float(power)
            pred = np.sum(weights * values[idx], axis=1) / np.sum(weights, axis=1)
            if np.any(zero):
                first_zero = np.argmax(zero, axis=1)
                rows = np.where(np.any(zero, axis=1))[0]
                pred[rows] = values[idx[rows, first_zero[rows]]]
        return pred.reshape(height, width).astype(np.float32)

    def __getitem__(self, idx):
        terrain_path, build_path, power_path, key = self.samples[idx]
        terrain = _read_grayscale(terrain_path, self.target_size)
        build = _read_grayscale(build_path, self.target_size)
        if self.build_binary:
            build = (build > 0.0).astype(np.float32)
        power = _read_grayscale(power_path, self.target_size)
        sparse_power, mask = self._make_sparse(power, key, idx)

        if self.input_mode == "paper3":
            inputs = np.stack([sparse_power, terrain, build], axis=0)
        elif self.input_mode == "paper4_interp":
            interp_power = self._make_interpolation(sparse_power, mask)
            inputs = np.stack([interp_power, sparse_power, terrain, build], axis=0)
        elif self.input_mode == "paper5_interp_mask":
            interp_power = self._make_interpolation(sparse_power, mask)
            inputs = np.stack([interp_power, sparse_power, mask, terrain, build], axis=0)
        elif self.input_mode == "paper4_idw":
            interp_power = self._make_idw_interpolation(sparse_power, mask)
            inputs = np.stack([interp_power, sparse_power, terrain, build], axis=0)
        elif self.input_mode == "paper5_idw_mask":
            interp_power = self._make_idw_interpolation(sparse_power, mask)
            inputs = np.stack([interp_power, sparse_power, mask, terrain, build], axis=0)
        else:
            inputs = np.stack([sparse_power, mask, build, terrain], axis=0)
        target = power[np.newaxis, :, :]
        return torch.from_numpy(inputs).float(), torch.from_numpy(target).float()


def _split_dataset(data, train_ratio, test_ratio, seed=42, group_ids=None):
    """Split dataset into train/test/val.

    When group_ids is provided, performs group-level splitting so that all
    samples with the same group_id go to the same split. This prevents
    spatial data leakage where different freq/zoom variants of the same
    spatial location appear in both train and test sets.
    """
    if group_ids is not None:
        return _split_dataset_by_groups(data, group_ids, train_ratio, test_ratio, seed)

    dataset_size = len(data)
    train_size = int(dataset_size * train_ratio)
    test_size = int(dataset_size * test_ratio)
    val_size = dataset_size - train_size - test_size
    generator = torch.Generator()
    generator.manual_seed(seed)
    return random_split(data, [train_size, test_size, val_size], generator=generator)


def _split_dataset_by_groups(data, group_ids, train_ratio, test_ratio, seed=42):
    """Split dataset at the group level.

    All samples sharing the same group_id are assigned to the same split.
    Groups are shuffled and assigned sequentially until each split reaches
    its target size.
    """
    groups = defaultdict(list)
    for idx, gid in enumerate(group_ids):
        groups[gid].append(idx)

    group_keys = list(groups.keys())
    gen = torch.Generator()
    gen.manual_seed(seed)
    perm = torch.randperm(len(group_keys), generator=gen).tolist()

    total = len(data)
    train_target = int(total * train_ratio)
    test_target = int(total * test_ratio)

    train_indices, test_indices, val_indices = [], [], []
    current = 0
    for perm_idx in perm:
        gk = group_keys[perm_idx]
        indices = groups[gk]
        if current < train_target:
            train_indices.extend(indices)
        elif current < train_target + test_target:
            test_indices.extend(indices)
        else:
            val_indices.extend(indices)
        current += len(indices)

    return (
        Subset(data, train_indices),
        Subset(data, test_indices),
        Subset(data, val_indices),
    )


def _make_loaders(train_dataset, test_dataset, val_dataset, batch_size, num_workers, shuffle_test=True):
    loader_kwargs = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        persistent_workers=True if num_workers > 0 else False,
        pin_memory=True,
    )
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    test_loader = DataLoader(test_dataset, shuffle=shuffle_test, **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=shuffle_test, **loader_kwargs)
    return train_loader, test_loader, val_loader


def _limit_subset(dataset, limit_samples, seed=None):
    from torch.utils.data import Subset

    limit = min(int(limit_samples), len(dataset))
    if seed is None:
        indices = range(limit)
    else:
        generator = torch.Generator()
        generator.manual_seed(int(seed))
        indices = torch.randperm(len(dataset), generator=generator)[:limit].tolist()
    return Subset(dataset, indices)


def get_loader(dir_dataset, train_ratio, test_ratio, batch_size, num_workers, limit_samples=None, limit_sample_seed=None):
    data = PMnet_usc(dir_dataset)
    train_dataset, test_dataset, val_dataset = _split_dataset(data, train_ratio, test_ratio)

    if limit_samples is not None:
        train_dataset = _limit_subset(train_dataset, limit_samples, seed=limit_sample_seed)

    return _make_loaders(train_dataset, test_dataset, val_dataset, batch_size, num_workers)


def get_spectrumnet_loader(
    dir_dataset,
    train_ratio,
    test_ratio,
    batch_size,
    num_workers,
    limit_samples=None,
    sparse_rate=0.003,
    sample_count=None,
    target_size=256,
    seed=42,
    deterministic_sparse=True,
    input_mode="sparse4",
    build_binary=False,
    group_split=False,
    limit_sample_seed=None,
):
    data = SpectrumNetSparseDataset(
        dir_dataset,
        sparse_rate=sparse_rate,
        sample_count=sample_count,
        target_size=(target_size, target_size),
        seed=seed,
        deterministic_sparse=deterministic_sparse,
        input_mode=input_mode,
        build_binary=build_binary,
    )
    group_ids = data.group_ids if group_split else None
    train_dataset, test_dataset, val_dataset = _split_dataset(
        data, train_ratio, test_ratio, seed=seed, group_ids=group_ids,
    )

    if limit_samples is not None:
        train_dataset = _limit_subset(train_dataset, limit_samples, seed=limit_sample_seed)

    return _make_loaders(train_dataset, test_dataset, val_dataset, batch_size, num_workers, shuffle_test=False)


def get_loader_from_multiple_datasets(list_dir_datasets, train_ratio, test_ratio, batch_size, num_workers):
    all_train_datasets = []
    all_test_datasets = []
    all_val_datasets = []

    for dir_dataset in list_dir_datasets:
        data = PMnet_usc(dir_dataset)
        train_dataset, test_dataset, val_dataset = _split_dataset(data, train_ratio, test_ratio)
        all_train_datasets.append(train_dataset)
        all_test_datasets.append(test_dataset)
        all_val_datasets.append(val_dataset)

    if not all_train_datasets:
        raise RuntimeError("No datasets found to create loaders.")

    return _make_loaders(
        ConcatDataset(all_train_datasets),
        ConcatDataset(all_test_datasets),
        ConcatDataset(all_val_datasets),
        batch_size,
        num_workers,
    )


def get_spectrumnet_loader_from_multiple_scenes(
    list_scene_dirs,
    train_ratio,
    test_ratio,
    batch_size,
    num_workers,
    limit_samples=None,
    sparse_rate=0.003,
    sample_count=None,
    target_size=256,
    seed=42,
    input_mode="sparse4",
    build_binary=False,
    group_split=False,
    limit_sample_seed=None,
):
    all_train_datasets = []
    all_test_datasets = []
    all_val_datasets = []
    generator = torch.Generator()
    generator.manual_seed(seed if limit_sample_seed is None else int(limit_sample_seed))

    for scene_dir in list_scene_dirs:
        data = SpectrumNetSparseDataset(
            scene_dir,
            sparse_rate=sparse_rate,
            sample_count=sample_count,
            target_size=(target_size, target_size),
            seed=seed,
            deterministic_sparse=True,
            input_mode=input_mode,
            build_binary=build_binary,
        )
        group_ids = data.group_ids if group_split else None
        train_dataset, test_dataset, val_dataset = _split_dataset(
            data, train_ratio, test_ratio, seed=seed, group_ids=group_ids,
        )
        all_train_datasets.append(train_dataset)
        all_test_datasets.append(test_dataset)
        all_val_datasets.append(val_dataset)

    if limit_samples is not None:
        from torch.utils.data import Subset
        limit_samples = int(limit_samples)
        scene_count = max(len(all_train_datasets), 1)
        base = limit_samples // scene_count
        remainder = limit_samples % scene_count
        limited_train_datasets = []
        for idx, train_dataset in enumerate(all_train_datasets):
            quota = base + (1 if idx < remainder else 0)
            quota = min(quota, len(train_dataset))
            perm = torch.randperm(len(train_dataset), generator=generator)[:quota].tolist()
            limited_train_datasets.append(Subset(train_dataset, perm))
        train_dataset = ConcatDataset(limited_train_datasets)
    else:
        train_dataset = ConcatDataset(all_train_datasets)

    return _make_loaders(
        train_dataset,
        ConcatDataset(all_test_datasets),
        ConcatDataset(all_val_datasets),
        batch_size,
        num_workers,
        shuffle_test=False,
    )


def show_tensor_image(tensor, index):
    if tensor.is_cuda:
        tensor = tensor.cpu()
    img = tensor[index]
    print(f"Shape: {img.shape}")
    print(f"Min value: {img.min().item():.4f}")
    print(f"Max value: {img.max().item():.4f}")
    print(f"Mean value: {img.mean().item():.4f}")


if __name__ == "__main__":
    train_loader, _test_loader, _val_loader = get_loader(
        dir_dataset="USC/",
        train_ratio=0.8,
        test_ratio=0.1,
        batch_size=16,
        num_workers=0,
    )
    for data in train_loader:
        show_tensor_image(data[0], 0)
        show_tensor_image(data[1], 0)
        break
