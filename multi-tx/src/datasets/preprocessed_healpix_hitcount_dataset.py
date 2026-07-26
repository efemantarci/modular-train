import torch
import json
from .preprocessed_healpix_dataset import PreprocessedHEALPixDataset


class PreprocessedHEALPixHitCountDataset(PreprocessedHEALPixDataset):
    def __init__(self, path, normalization_factor=1, surface=False, augment=False, normalize=True):
        super().__init__(path, normalization_factor, surface, augment, normalize)

        # Compute target normalization statistics
        all_targets = []
        for i in range(len(self.df)):
            target = json.loads(self.df.iloc[i]["total_hits"])
            all_targets.append(target)

        all_targets = torch.tensor(all_targets, dtype=torch.float32)
        self.target_min = torch.min(all_targets)
        self.target_max = torch.max(all_targets)
        self.target_range = self.target_max - self.target_min

        print(f"Hit count target range: [{self.target_min:.2f}, {self.target_max:.2f}]")

    def __getitem__(self, idx):
        healpix_map, _ = super().__getitem__(idx)
        target = torch.tensor(json.loads(self.df.iloc[idx]["total_hits"]), dtype=torch.float32)

        # Normalize target to [0, 1] range
        if self.target_range > 0:
            target = (target - self.target_min) / self.target_range

        return healpix_map, target
