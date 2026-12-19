from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset

from .config import Config
from .utils import fingerprint


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    import random
    random.seed(worker_seed)


def fixed_indices(length: int, size: int, seed: int) -> list[int]:
    return torch.randperm(length, generator=torch.Generator().manual_seed(seed))[:min(size, length)].tolist()


@dataclass
class DataBundle:
    train: DataLoader
    train_eval: DataLoader
    train_full: DataLoader
    test: DataLoader
    probe: DataLoader
    calibration: DataLoader
    metadata: dict


def build_data(config: Config) -> DataBundle:
    if config.dataset == "fake":
        # Local RNG and fixed seeds: the dataset is identical for every training seed.
        generator = torch.Generator().manual_seed(314159)
        train_clean = TensorDataset(torch.randn(config.fake_train_size, 3, 32, 32, generator=generator),
                                   torch.randint(10, (config.fake_train_size,), generator=generator))
        test = TensorDataset(torch.randn(config.fake_test_size, 3, 32, 32, generator=generator),
                             torch.randint(10, (config.fake_test_size,), generator=generator))
        train_augmented = train_clean
        classes = 10
        preprocessing = "fixed-gaussian-smoke-v1"
    else:
        from torchvision import datasets, transforms

        classes = 10 if config.dataset == "cifar10" else 100
        mean, std = ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)) if classes == 10 else (
            (0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
        clean_transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
        augmented_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(),
            transforms.ToTensor(), transforms.Normalize(mean, std),
        ])
        dataset_class = datasets.CIFAR10 if classes == 10 else datasets.CIFAR100
        train_augmented = dataset_class(config.data_dir, train=True, download=config.download,
                                        transform=augmented_transform)
        train_clean = dataset_class(config.data_dir, train=True, download=False, transform=clean_transform)
        test = dataset_class(config.data_dir, train=False, download=config.download, transform=clean_transform)
        preprocessing = {"mean": mean, "std": std, "augment": "crop32-pad4-flip0.5"}

    probe_indices = fixed_indices(len(train_clean), config.measurement.subset_size, config.measurement.subset_seed)
    eval_indices = fixed_indices(len(train_clean), config.train_eval_size, config.measurement.subset_seed + 1)

    def loader(dataset: Dataset, batch_size: int, shuffle: bool = False, seed: int = 0) -> DataLoader:
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                          num_workers=config.workers, pin_memory=config.device.startswith("cuda"),
                          worker_init_fn=seed_worker, generator=torch.Generator().manual_seed(seed),
                          persistent_workers=False, drop_last=False)

    metadata = {
        "dataset": config.dataset, "classes": classes,
        "train_size": len(train_clean), "test_size": len(test), "preprocessing": preprocessing,
        "probe_indices": probe_indices, "probe_indices_sha256": fingerprint(probe_indices),
        "train_eval_indices_sha256": fingerprint(eval_indices),
    }
    return DataBundle(
        train=loader(train_augmented, config.batch_size, True, config.seed),
        train_eval=loader(Subset(train_clean, eval_indices), config.eval_batch_size),
        train_full=loader(train_clean, config.eval_batch_size),
        test=loader(test, config.eval_batch_size),
        probe=loader(Subset(train_clean, probe_indices), config.measurement.batch_size),
        calibration=loader(train_clean, config.batch_size), metadata=metadata,
    )
