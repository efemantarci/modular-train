import torch
from .preprocessed_healpix_dataset import PreprocessedHEALPixDataset


class PreprocessedHEALPixDistanceDataset(PreprocessedHEALPixDataset):
    """
    Dataset class that returns distances to origin instead of coordinates.
    Output shape: [batch_size, point_count] instead of [batch_size, 3*point_count]
    """
    def __init__(self, path, normalization_factor=1, surface=False, augment=False, normalize=True):
        super().__init__(path, normalization_factor, surface, augment, normalize)
    
    def __getitem__(self, idx):
        healpix_map, sorted_centers = super().__getitem__(idx)
        # Convert flattened coordinates back to [point_count, 3] shape
        sorted_centers = sorted_centers.reshape(-1, 3)
        
        # Calculate distances to origin
        distances = torch.linalg.norm(sorted_centers, dim=1)  # Shape: [point_count]
        distances = torch.sort(distances)[0]
        
        return healpix_map, distances
