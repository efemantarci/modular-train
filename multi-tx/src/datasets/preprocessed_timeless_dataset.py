import torch
from .preprocessed_healpix_dataset import PreprocessedHEALPixDataset


class PreprocessedTimelessDataset(PreprocessedHEALPixDataset):
    def __getitem__(self, idx):
        healpix_map, sorted_centers = super().__getitem__(idx)
        return torch.sum(healpix_map,dim=0), sorted_centers
