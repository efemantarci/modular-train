import torch
from .preprocessed_healpix_dataset import PreprocessedHEALPixDataset


class PreprocessedHEALPixCenterDistanceDataset(PreprocessedHEALPixDataset):
    """
    Dataset class that returns transmitter positions as factorized centers and distances.

    Output format: [center1_x, center1_y, center1_z, dist1, center2_x, center2_y, center2_z, dist2, ...]
    where:
    - center_i: unit vector (direction) for transmitter i
    - dist_i: scalar distance from origin for transmitter i

    Final transmitter position: center_i * dist_i

    Args:
        path (str): Path to the folder containing the preprocessed dataset.
        normalization_factor (float): Factor to normalize distances (NOT applied to centers).
        augment (bool): Apply random flips for data augmentation.
        normalize (bool): Apply standardization to input HEALPix maps.
    """
    def __init__(self, path, normalization_factor=1, augment=False, normalize=True):
        # Don't use surface projection since we need actual coordinates
        super().__init__(path, normalization_factor, surface=False, augment=augment, normalize=normalize)

    def __getitem__(self, idx):
        # Load HEALPix map and coordinates
        healpix_map, sorted_centers_flat = super().__getitem__(idx)

        # Reshape coordinates to [n_tx, 3]
        sorted_centers = sorted_centers_flat.reshape(-1, 3)

        # Compute centers (unit vectors) and distances for each transmitter
        distances = torch.linalg.norm(sorted_centers, dim=1, keepdim=True)  # [n_tx, 1]

        # Avoid division by zero
        safe_distances = torch.where(distances > 1e-8, distances, torch.ones_like(distances))
        centers = sorted_centers / safe_distances  # [n_tx, 3] normalized to unit sphere

        # Interleave centers and distances: [cx, cy, cz, d, cx, cy, cz, d, ...]
        output = torch.cat([centers, distances], dim=1)  # [n_tx, 4]
        output = output.flatten()  # [n_tx * 4]

        return healpix_map, output