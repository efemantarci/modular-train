import torch
from torch.utils.data import Dataset
import json
import os
import pandas as pd
import h5py
import numpy as np
from .utils import compute_healpix_dataset_stats, flip_equator, flip_meridian


class PreprocessedHEALPixKMeansDataset(Dataset):
    """
    Dataset class that combines preprocessed HEALPix data with K-means clustering results.

    This dataset loads:
    - HEALPix maps: temporal-spatial radio signal data from individual H5 files
    - K-means data: clustering results and ground truth from a single consolidated H5 file

    The K-means file contains:
        - centroids: (N, 2, 3) normalized K-means cluster centers (directions)
        - hit_counts: (N, 2) number of hits per transmitter (log-scaled: log(1+x))
        - tx_centers: (N, 2, 3) raw ground truth transmitter positions
        - tx_directions: (N, 2, 3) normalized ground truth directions
        - tx_distances: (N, 2) scalar distances from origin

    NOTE: Hit counts are log-scaled (log(1+x)) for training stability, as raw counts
    can be in the thousands, causing extremely large MSE losses.

    Args:
        healpix_path (str): Path to folder containing individual HEALPix H5 files ({idx}.h5)
        kmeans_path (str): Path to the consolidated K-means H5 file (e.g., dataset_complete_v2.h5)
        normalization_factor (float): Factor to normalize target coordinates
        surface (bool): Whether to project targets onto unit sphere
        augment (bool): Whether to apply data augmentation (flips)
        normalize (bool): Whether to normalize HEALPix maps
        return_targets (dict): Dict specifying which targets to return
            Example: {'kmeans_directions': True, 'hit_counts': True, 'tx_positions': True}
    """
    def __init__(
        self,
        healpix_path,
        kmeans_path,
        normalization_factor=1,
        surface=False,
        augment=False,
        normalize=True,
        return_targets=None
    ):
        self.healpix_folder = healpix_path
        self.kmeans_path = kmeans_path
        self.normalization_factor = normalization_factor
        self.surface = surface
        self.augment = augment
        self.normalize = normalize

        # Default: return all targets
        if return_targets is None:
            self.return_targets = {
                'kmeans_directions': True,
                'hit_counts': True,
                'tx_positions': True,
                'tx_directions': True,
                'tx_distances': True
            }
        else:
            self.return_targets = return_targets

        # Load config for backward compatibility (if needed)
        self.df = pd.read_csv(f"{healpix_path}/config.csv")

        # Count HEALPix files
        self.len = sum(1 for f in os.listdir(healpix_path) if f.endswith('.h5'))

        # Load K-means data into memory for fast access
        print(f"Loading K-means data from {kmeans_path}...")
        with h5py.File(kmeans_path, 'r') as f:
            self.kmeans_centroids = torch.tensor(f['centroids'][:], dtype=torch.float32)  # (N, 2, 3)
            self.hit_counts = torch.tensor(f['hit_counts'][:], dtype=torch.float32)       # (N, 2)
            self.tx_centers = torch.tensor(f['tx_centers'][:], dtype=torch.float32)       # (N, 2, 3)
            self.tx_directions = torch.tensor(f['tx_directions'][:], dtype=torch.float32) # (N, 2, 3)
            self.tx_distances = torch.tensor(f['tx_distances'][:], dtype=torch.float32)   # (N, 2)

        print(f"Loaded {len(self.kmeans_centroids)} samples from K-means file")

        # Verify dataset sizes match
        if len(self.kmeans_centroids) != self.len:
            print(f"WARNING: K-means data size ({len(self.kmeans_centroids)}) != HEALPix files ({self.len})")
            self.len = min(len(self.kmeans_centroids), self.len)
            print(f"Using minimum: {self.len} samples")

        # Load HEALPix normalization metadata
        metadata_path = os.path.join(healpix_path, "metadata.json")
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r') as f:
                self.metadata = json.load(f)
            if "means" not in self.metadata or "stds" not in self.metadata:
                print("Normalization statistics not found. Computing...")
                means, stds = compute_healpix_dataset_stats(healpix_path)
                self.metadata["means"] = means.tolist()
                self.metadata["stds"] = stds.tolist()
                with open(metadata_path, 'w') as f:
                    json.dump(self.metadata, f)
            self.mean = torch.tensor(self.metadata["means"])
            self.std = torch.tensor(self.metadata["stds"])

        else:
            self.metadata = {}
            print("Normalization statistics not found. Computing...")
            means, stds = compute_healpix_dataset_stats(healpix_path)
            self.metadata["means"] = means.tolist()
            self.metadata["stds"] = stds.tolist()
            with open(metadata_path, 'w') as f:
                json.dump(self.metadata, f)
            self.mean = torch.tensor(self.metadata["means"])
            self.std = torch.tensor(self.metadata["stds"])

    def __len__(self):
        return self.len

    def __getitem__(self, idx):
        # Load HEALPix map
        with h5py.File(os.path.join(self.healpix_folder, f"{idx}.h5"), 'r') as hf:
            healpix_map = torch.tensor(hf['healpix_map'][:], dtype=torch.float32)

        # Get K-means targets (clone to avoid modifying cached data)
        kmeans_dirs = self.kmeans_centroids[idx].clone()     # (2, 3)
        hit_counts = self.hit_counts[idx].clone()            # (2,)
        tx_centers = self.tx_centers[idx].clone()            # (2, 3)
        tx_dirs = self.tx_directions[idx].clone()            # (2, 3)
        tx_dists = self.tx_distances[idx].clone()            # (2,)

        # Apply augmentation if enabled
        if self.augment:
            healpix_np = healpix_map.numpy()

            # Random equator flip (50% chance)
            if np.random.rand() < 0.5:
                for time_bin in range(healpix_np.shape[0]):
                    healpix_np[time_bin] = flip_equator(healpix_np[time_bin])
                # Flip z-coordinates for all directional targets
                kmeans_dirs[:, 2] *= -1
                tx_centers[:, 2] *= -1
                tx_dirs[:, 2] *= -1

            # Random meridian flip (50% chance)
            if np.random.rand() < 0.5:
                for time_bin in range(healpix_np.shape[0]):
                    healpix_np[time_bin] = flip_meridian(healpix_np[time_bin])
                # Flip y-coordinates for all directional targets
                kmeans_dirs[:, 1] *= -1
                tx_centers[:, 1] *= -1
                tx_dirs[:, 1] *= -1

            healpix_map = torch.from_numpy(healpix_np)

        # Apply normalization factor to position targets
        tx_centers_normalized = tx_centers / self.normalization_factor

        # Project to unit sphere if requested
        if self.surface:
            norm = torch.linalg.norm(tx_centers_normalized, dim=1, keepdim=True)
            tx_centers_normalized = tx_centers_normalized / (norm + 1e-8)

        # Build output targets dictionary
        targets = {}

        if self.return_targets.get('kmeans_directions', False):
            targets['kmeans_directions'] = kmeans_dirs.flatten()  # (6,)

        if self.return_targets.get('hit_counts', False):
            # Normalize hit counts (log scale for better training stability)
            # Add 1 to avoid log(0), then normalize to reasonable range
            hit_counts_normalized = torch.log1p(hit_counts)  # log(1 + x)
            targets['hit_counts'] = hit_counts_normalized  # (2,)

        if self.return_targets.get('tx_positions', False):
            targets['tx_positions'] = tx_centers_normalized.flatten()  # (6,)

        if self.return_targets.get('tx_directions', False):
            targets['tx_directions'] = tx_dirs.flatten()  # (6,)

        if self.return_targets.get('tx_distances', False):
            targets['tx_distances'] = tx_dists / self.normalization_factor  # (2,)
        
        # Apply standardization
        if self.normalize and self.mean is not None and self.std is not None:
            healpix_map = (healpix_map - self.mean) / (self.std + 1e-8)  # Add epsilon to avoid division by zero

        # If only one target type, return it directly for backward compatibility
        if len(targets) == 1:
            return healpix_map, list(targets.values())[0]

        # Otherwise return all targets
        return healpix_map, targets
