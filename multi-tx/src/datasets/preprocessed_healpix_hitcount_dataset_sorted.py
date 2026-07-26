import torch
from .preprocessed_healpix_hitcount_dataset import PreprocessedHEALPixHitCountDataset


class PreprocessedHEALPixHitCountDatasetSorted(PreprocessedHEALPixHitCountDataset):
    def __getitem__(self, idx):
        healpix_map, target = super().__getitem__(idx)
        target = torch.sort(target)[0]
        return healpix_map, target
