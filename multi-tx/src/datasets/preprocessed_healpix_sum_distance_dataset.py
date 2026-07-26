import torch
from .preprocessed_healpix_dataset import PreprocessedHEALPixDataset


class PreprocessedHEALPixSumDistanceDataset(PreprocessedHEALPixDataset):
    """
    Dataset class that returns the sum of all transmitter distances to origin.
    Input: tx_centers = [[3,4,0],[4,3,0]]
    Output: sum of distances = [5 + 5 = 10] -> single scalar value

    The sum distance is normalized by normalization_factor to keep values in a reasonable range.
    With range 15-45, recommended normalization_factor = 30 (puts range roughly in [0.5, 1.5])
    """
    def __init__(self, path, normalization_factor=1, surface=False, augment=False, normalize=True):
        super().__init__(path, normalization_factor, surface, augment, normalize)

    def __getitem__(self, idx):
        healpix_map, sorted_centers = super().__getitem__(idx)
        # Convert flattened coordinates back to [point_count, 3] shape
        sorted_centers = sorted_centers.reshape(-1, 3)

        # Calculate distances to origin for each transmitter
        # Note: sorted_centers are already normalized by self.normalization_factor
        distances = torch.linalg.norm(sorted_centers, dim=1)  # Shape: [point_count]

        # Sum all distances (already in normalized space)
        sum_distance = torch.sum(distances)  # Shape: scalar

        return healpix_map, sum_distance