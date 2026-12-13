import json
import os

import numpy as np
import torch
from torch.utils.data import Dataset

from .utils import flip_equator, flip_meridian


class PackedHEALPixDataset(Dataset):
    """
    Same samples as PreprocessedHEALPixDataset, read from the two arrays written
    by src/pack_healpix_dataset.py (maps.npy, targets.npy).

    in_memory=True loads everything into RAM (100k x 20 x 768 float16 ~ 3 GB);
    otherwise the maps are memory-mapped from disk.
    """
    def __init__(self, path, normalization_factor=1, max_tx=4, surface=False,
                 augment=False, normalize=True, in_memory=True):
        self.folder = path
        mmap = None if in_memory else "r"
        self.maps = np.load(os.path.join(path, "maps.npy"), mmap_mode=mmap)
        self.targets = np.load(os.path.join(path, "targets.npy"))
        meta_path = os.path.join(path, "metadata.json")
        self.metadata = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
        self.len = len(self.maps)
        self.normalization_factor = normalization_factor
        self.max_tx = max_tx
        self.surface = surface
        self.augment = augment
        self.normalize = normalize  # kept for config compatibility (unused, as before)

    def __len__(self):
        return self.len

    def __getitem__(self, idx):
        healpix_np = np.asarray(self.maps[idx], dtype=np.float32)
        t = self.targets[idx]
        n_tx = int(np.count_nonzero(np.linalg.norm(t.reshape(-1, 3), axis=1) > 1e-6))
        centers = t.reshape(-1, 3)[:n_tx].copy() / self.normalization_factor

        if self.augment:
            # Nest-aware mirror flips (see datasets/utils.py)
            if np.random.rand() < 0.5:
                healpix_np = flip_equator(healpix_np)
                centers[:, 2] *= -1
            if np.random.rand() < 0.5:
                healpix_np = flip_meridian(healpix_np)
                centers[:, 1] *= -1

        if self.surface:
            centers = centers / np.linalg.norm(centers, axis=1, keepdims=True)
        out = np.zeros(self.max_tx * 3, dtype=np.float32)
        flat = centers.ravel()[: self.max_tx * 3]
        out[: len(flat)] = flat
        return torch.from_numpy(np.ascontiguousarray(healpix_np)), torch.from_numpy(out)
