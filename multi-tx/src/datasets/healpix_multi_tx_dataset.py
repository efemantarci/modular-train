import torch
from torch.utils.data import Dataset
import json
import os
import pandas as pd
import h5py
import numpy as np
from .utils import compute_healpix_dataset_stats, flip_equator, flip_meridian


class PreprocessedHEALPixDataset(Dataset):
    """
    Dataset class for loading preprocessed HEALPix data.
    Loads pre-computed HEALPix maps from HDF5 files, which is much faster
    than computing them on-the-fly.
    
    Args:
        path (str): Path to the folder containing the preprocessed dataset.
        normalization_factor (float): Factor to normalize target coordinates.
    """
    def __init__(self, path, normalization_factor=1, max_tx=4, surface=False, augment=False, normalize=True):
        self.folder = path
        self.df = pd.read_csv(f"{path}/config.csv")
        # Count actual files (exclude config.csv and metadata.json)
        self.len = sum(1 for f in os.listdir(path) if f.endswith('.h5'))
        
        self.normalization_factor = normalization_factor
        self.surface = surface
        self.augment = augment
        self.normalize = normalize
        self.max_tx = max_tx
        
        # Load metadata if available
        metadata_path = os.path.join(path, "metadata.json")
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r') as f:
                self.metadata = json.load(f)
            # print(f"Loaded HEALPix metadata: {self.metadata}")
            if "means" not in self.metadata or "stds" not in self.metadata:
                print("Normalization statistics not found. Computing...")
                means, stds = compute_healpix_dataset_stats(path)
                self.metadata["means"] = means.tolist()
                self.metadata["stds"] = stds.tolist()
                with open(metadata_path, 'w') as f:
                    json.dump(self.metadata, f)
            self.mean = torch.tensor(self.metadata["means"])
            self.std = torch.tensor(self.metadata["stds"])
        else:
            self.metadata = {}
            print("Normalization statistics not found. Computing...")
            means, stds = compute_healpix_dataset_stats(path)
            self.metadata["means"] = means.tolist()
            self.metadata["stds"] = stds.tolist()
            with open(metadata_path, 'w') as f:
                json.dump(self.metadata, f)
            self.mean = torch.tensor(self.metadata["means"])
            self.std = torch.tensor(self.metadata["stds"])
    def __len__(self):
        return self.len
    
    def __getitem__(self, idx):
        # Load preprocessed HEALPix map
        with h5py.File(os.path.join(self.folder, f"{idx}.h5"), 'r') as hf:
            healpix_map = torch.tensor(hf['healpix_map'][:], dtype=torch.float32)
        
        # Process targets
        row = self.df.iloc[idx]
        sorted_centers = torch.tensor(json.loads(row["tx_centers"]))
        sorted_centers = sorted_centers / self.normalization_factor
        if self.augment:
            # Convert to numpy for Healpy operations
            healpix_np = healpix_map.numpy()
            
            # Random equator flip (50% chance)
            if np.random.rand() < 0.5:
                for time_bin in range(healpix_np.shape[0]):
                    healpix_np[time_bin] = flip_equator(healpix_np[time_bin])
                sorted_centers[:, 2] *= -1  # Invert z-coordinate
            
            # Random meridian flip (50% chance)
            if np.random.rand() < 0.5:
                for time_bin in range(healpix_np.shape[0]):
                    healpix_np[time_bin] = flip_meridian(healpix_np[time_bin])
                sorted_centers[:, 1] *= -1  # Invert y-coordinate
            
            # Convert back to torch tensor
            healpix_map = torch.from_numpy(healpix_np)

        if self.surface:
            norm = torch.linalg.norm(sorted_centers, dim=1)
            sorted_centers = sorted_centers / norm[:,None]
        sorted_centers = sorted_centers.flatten()
        # Add padding
        if sorted_centers.shape[0] < self.max_tx * 3:
            padding = torch.zeros(self.max_tx * 3 - sorted_centers.shape[0])
            sorted_centers = torch.cat([sorted_centers, padding], dim=0)
        return healpix_map, sorted_centers
    