import torch
import pandas as pd
import h5py
import os
import json
import numpy as np
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# ==========================================
# CONFIGURATION
# ==========================================
BASE_PATH = "/comp04-storage/efe-mantaroglu/uniform_train"
CONFIG_FILE = f"{BASE_PATH}/config.csv"
TEMP_H5 = "kmeans_results_incremental.h5"
FINAL_H5 = "dataset_complete_v2.h5"

# ==========================================
# PART 1: HELPER FUNCTIONS & CLASSES
# ==========================================

def fast_kmeans(X, k=2, num_iters=10):
    """ Standard Euclidean K-Means """
    if X.size(0) < k:
        return torch.zeros((k, 3), device=X.device)
        
    indices = torch.randperm(X.size(0))[:k]
    centroids = X[indices]
    
    for _ in range(num_iters):
        distances = torch.cdist(X, centroids)
        labels = torch.argmin(distances, dim=1)
        
        new_centroids = torch.zeros_like(centroids)
        for i in range(k):
            mask = labels == i
            if mask.any():
                new_centroids[i] = X[mask].mean(dim=0)
            else:
                new_centroids[i] = centroids[i]
                
        if torch.allclose(centroids, new_centroids, atol=1e-4):
            break
        centroids = new_centroids
        
    return centroids

class PointCloudDataset(Dataset):
    def __init__(self, path, config_len):
        self.path = path
        self.config_len = config_len

    def __getitem__(self, index):
        file_path = f"{self.path}/{index}.csv"
        try:
            df = pd.read_csv(file_path)
            values = df.values
            data = torch.tensor(values[:, :3], dtype=torch.float32)
            
            # Hit counts per transmitter. Raw CSV columns are x,y,z,time,tx_index:
            # column 3 is the hit time, not the transmitter index (the old code
            # read column 3, so counts[0] was the total and counts[1] ~ 0).
            if "tx_index" in df.columns or values.shape[1] > 4:
                tx_indices = (df["tx_index"].values if "tx_index" in df.columns else values[:, 4]).astype(int)
                counts = torch.tensor([np.sum(tx_indices == 0), np.sum(tx_indices == 1)], dtype=torch.float32)
            else:
                counts = torch.tensor([0.0, 0.0], dtype=torch.float32)
            return index, data, counts
        except:
            return index, torch.zeros((0, 3)), torch.zeros((2,))

    def __len__(self):
        return self.config_len

def append_to_hdf5(filename, new_centroids, new_counts, new_indices):
    with h5py.File(filename, 'a') as f:
        if 'centroids' not in f:
            f.create_dataset('centroids', data=new_centroids, maxshape=(None, 2, 3), chunks=True)
            f.create_dataset('hit_counts', data=new_counts, maxshape=(None, 2), chunks=True)
            f.create_dataset('file_indices', data=new_indices, maxshape=(None,), chunks=True)
        else:
            n = new_centroids.shape[0]
            f['centroids'].resize((f['centroids'].shape[0] + n), axis=0)
            f['hit_counts'].resize((f['hit_counts'].shape[0] + n), axis=0)
            f['file_indices'].resize((f['file_indices'].shape[0] + n), axis=0)
            f['centroids'][-n:] = new_centroids
            f['hit_counts'][-n:] = new_counts
            f['file_indices'][-n:] = new_indices

# ==========================================
# PART 2: EXECUTION STEPS
# ==========================================

def run_processing_step():
    print(f"--- STEP 1: Processing Point Clouds ---")
    if os.path.exists(TEMP_H5): os.remove(TEMP_H5)
    
    config = pd.read_csv(CONFIG_FILE)
    dataset = PointCloudDataset(BASE_PATH, len(config))
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=8, pin_memory=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cent_buf, count_buf, idx_buf = [], [], []

    for file_idx, data, counts in tqdm(loader, total=len(config)):
        X = data.squeeze(0).to(device)
        centroids = fast_kmeans(X, k=2)
        
        cent_buf.append(centroids.cpu().numpy())
        count_buf.append(counts.squeeze(0).numpy())
        idx_buf.append(file_idx.item())

        if len(cent_buf) >= 1000:
            append_to_hdf5(TEMP_H5, np.array(cent_buf), np.array(count_buf), np.array(idx_buf))
            cent_buf, count_buf, idx_buf = [], [], []

    if cent_buf:
        append_to_hdf5(TEMP_H5, np.array(cent_buf), np.array(count_buf), np.array(idx_buf))
    print("Step 1 Complete.")

def finalize_and_clean_step():
    print(f"--- STEP 2: Creating Final Dataset ---")
    if not os.path.exists(TEMP_H5): return

    # 1. Load Ground Truth (Tx Centers)
    print("Parsing Tx Centers from config...")
    config = pd.read_csv(CONFIG_FILE)
    total_files = len(config)
    
    # Parse JSON: "[x,y,z], [x,y,z]" -> (N, 2, 3)
    tx_centers_raw = np.array([json.loads(x) for x in config['tx_centers']], dtype=np.float32)

    # 2. Decompose Ground Truth
    # A. Distances (Norms) -> Shape (N, 2)
    tx_distances = np.linalg.norm(tx_centers_raw, axis=2)
    
    # B. Directions (Unit Vectors) -> Shape (N, 2, 3)
    # Avoid div by zero
    safe_dists = tx_distances.copy()
    safe_dists[safe_dists == 0] = 1.0
    # Expand dims for broadcasting: (N, 2) -> (N, 2, 1)
    tx_directions = tx_centers_raw / safe_dists[:, :, np.newaxis]

    with h5py.File(TEMP_H5, 'r') as f_src, h5py.File(FINAL_H5, 'w') as f_dst:
        # Create 5 Datasets
        d_cent = f_dst.create_dataset('centroids', shape=(total_files, 2, 3), dtype='float32')
        d_hits = f_dst.create_dataset('hit_counts', shape=(total_files, 2), dtype='float32')
        
        d_tx_raw = f_dst.create_dataset('tx_centers', shape=(total_files, 2, 3), dtype='float32')
        d_tx_dir = f_dst.create_dataset('tx_directions', shape=(total_files, 2, 3), dtype='float32')
        d_tx_dist = f_dst.create_dataset('tx_distances', shape=(total_files, 2), dtype='float32')

        print("Aligning and Normalizing calculated centroids...")
        src_idx = f_src['file_indices'][:]
        src_cent = f_src['centroids'][:]
        src_count = f_src['hit_counts'][:]

        valid = src_idx < total_files
        idx_clean = src_idx[valid]
        
        # Normalize Calculated Centroids
        raw_centroids = src_cent[valid]
        c_norms = np.linalg.norm(raw_centroids, axis=2, keepdims=True)
        c_norms[c_norms == 0] = 1.0
        norm_centroids = raw_centroids / c_norms

        # Prepare Sorted Arrays
        final_cent = np.zeros((total_files, 2, 3), dtype=np.float32)
        final_hits = np.zeros((total_files, 2), dtype=np.float32)
        
        final_cent[idx_clean] = norm_centroids
        final_hits[idx_clean] = src_count[valid]

        # Save Everything
        d_cent[:] = final_cent       # Normalized K-Means
        d_hits[:] = final_hits       # Raw Counts
        d_tx_raw[:] = tx_centers_raw # Raw GT
        d_tx_dir[:] = tx_directions  # Normalized GT
        d_tx_dist[:] = tx_distances  # Scalar GT Distances

    print(f"--- DONE! Saved to {FINAL_H5} ---")
    print("Keys available:")
    print("  ['centroids']     (N, 2, 3) -> Normalized")
    print("  ['hit_counts']    (N, 2)    -> Raw")
    print("  ['tx_centers']    (N, 2, 3) -> Raw Coordinates")
    print("  ['tx_directions'] (N, 2, 3) -> Unit Vectors")
    print("  ['tx_distances']  (N, 2)    -> Scalar Distances")

if __name__ == "__main__":
    run_processing_step()
    finalize_and_clean_step()