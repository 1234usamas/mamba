from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from mamba_crack.light import correct_underwater_light


@dataclass(frozen=True)
class Split:
    train: list[Path]
    val: list[Path]
    test: list[Path]


def split_images(root: Path, seed: int, train_fraction: float, val_fraction: float) -> Split:
    images = sorted((root / "images").glob("*"))
    images = [path for path in images if path.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    if not images:
        raise FileNotFoundError(f"No images found in {root / 'images'}")
    generator = random.Random(seed)
    generator.shuffle(images)
    train_end = int(len(images) * train_fraction)
    val_end = train_end + int(len(images) * val_fraction)
    return Split(images[:train_end], images[train_end:val_end], images[val_end:])


def load_rgb(path: Path, image_size: int, light_config: dict | None = None) -> np.ndarray:
    image = Image.open(path).convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
    values = np.asarray(image, dtype=np.float32) / 255.0
    return correct_underwater_light(values, light_config)


def denormalize_image(image: np.ndarray, mean: list[float], std: list[float]) -> np.ndarray:
    mean_array = np.asarray(mean, dtype=np.float32).reshape(3, 1, 1)
    std_array = np.asarray(std, dtype=np.float32).reshape(3, 1, 1)
    return np.clip(image * std_array + mean_array, 0.0, 1.0)


def compute_stats(paths: list[Path], image_size: int, light_config: dict | None = None) -> tuple[list[float], list[float]]:
    channel_sum = np.zeros(3, dtype=np.float64)
    channel_squared_sum = np.zeros(3, dtype=np.float64)
    pixel_count = 0
    for path in paths:
        values = load_rgb(path, image_size, light_config)
        channel_sum += values.sum(axis=(0, 1))
        channel_squared_sum += (values**2).sum(axis=(0, 1))
        pixel_count += values.shape[0] * values.shape[1]
    mean = channel_sum / pixel_count
    variance = np.maximum(channel_squared_sum / pixel_count - mean**2, 1e-8)
    return mean.tolist(), np.sqrt(variance).tolist()


class CrackDataset(Dataset):
    def __init__(
        self,
        image_paths: list[Path],
        root: Path,
        image_size: int,
        mean: list[float],
        std: list[float],
        training: bool,
        rotation: bool,
        gain_min: float,
        gain_max: float,
        light_config: dict | None = None,
        flip: bool = False,
    ) -> None:
        self.image_paths = image_paths
        self.root = root
        self.image_size = image_size
        self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
        self.training = training
        self.rotation = rotation
        self.flip = flip
        self.gain_min = gain_min
        self.gain_max = gain_max
        self.light_config = light_config or {"enabled": False}

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        image_path = self.image_paths[index]
        label_path = self.root / "labels" / f"{image_path.stem}.png"
        image = load_rgb(image_path, self.image_size, self.light_config)
        label = np.asarray(
            Image.open(label_path).convert("L").resize((self.image_size, self.image_size), Image.Resampling.NEAREST),
            dtype=np.float32,
        )
        if self.training and self.rotation:
            turns = random.choice((0, 1, 2, 3))
            if turns:
                image = np.rot90(image, turns).copy()
                label = np.rot90(label, turns).copy()
        if self.training and self.flip:
            if random.random() < 0.5:
                image = np.flip(image, axis=1).copy()
                label = np.flip(label, axis=1).copy()
            if random.random() < 0.5:
                image = np.flip(image, axis=0).copy()
                label = np.flip(label, axis=0).copy()
        if self.training:
            image = np.clip(image * random.uniform(self.gain_min, self.gain_max), 0.0, 1.0)
        image_tensor = torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32)).permute(2, 0, 1)
        image_tensor = (image_tensor - self.mean) / self.std
        label_tensor = torch.from_numpy((np.ascontiguousarray(label) > 127).astype(np.float32)).unsqueeze(0)
        return image_tensor, label_tensor, image_path.stem


def make_loaders(config: dict) -> tuple[dict[str, DataLoader], Split, tuple[list[float], list[float]]]:
    data_config = config["data"]
    root = Path(data_config["root"])
    split = split_images(root, config["seed"], data_config["train_fraction"], data_config["val_fraction"])
    light_config = config.get("light", {"enabled": False})
    if data_config.get("compute_stats", True):
        mean, std = compute_stats(split.train, data_config["image_size"], light_config)
    else:
        mean, std = data_config["mean"], data_config["std"]
    config["data"]["mean"], config["data"]["std"] = mean, std
    augmentation = config["augmentation"]
    common = dict(
        root=root,
        image_size=data_config["image_size"],
        mean=mean,
        std=std,
        rotation=augmentation.get("rotation", True),
        flip=augmentation.get("flip", False),
        gain_min=augmentation["gain_min"],
        gain_max=augmentation["gain_max"],
        light_config=light_config,
    )
    datasets = {
        "train": CrackDataset(split.train, training=True, **common),
        "val": CrackDataset(split.val, training=False, **common),
        "test": CrackDataset(split.test, training=False, **common),
    }
    loaders = {
        name: DataLoader(
            dataset,
            batch_size=config["training"]["batch_size"],
            shuffle=name == "train",
            num_workers=data_config["num_workers"],
            pin_memory=torch.cuda.is_available(),
        )
        for name, dataset in datasets.items()
    }
    return loaders, split, (mean, std)