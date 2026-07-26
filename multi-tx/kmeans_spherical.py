import torch
import pandas as pd
import h5py
import os
import numpy as np
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# ==========================================
# CONFIGURATION
# ==========================================
BASE_PATH = "/comp04-storage/efe-mantaroglu/uniform_test"  # Change to uniform_train if needed
CONFIG_FILE = f"{BASE_PATH}/config.csv"
TEMP_H5 = "kmeans_results_incremental.h5"
FINAL_H5 = "kmeans_results_sorted_normalized.h5"

# ==========================================
# PART 1: HELPER FUNCTIONS & CLASSES
# ==========================================

def fast_kmeans(X, k=2, num_iters=10):
    """
    Spherical K-Means.
    Assumes X is already centered or raw points on a sphere.
    """
    if X.size(0) < k:
        return torch.zeros((k, 3)).to(X.device)

    # 1. Normalize Input Data to Unit Sphere (Length 1.0)
    # This is critical for Spherical K-Means (Cosine Similarity)
    X_norms = torch.norm(X, dim=1, keepdim=True)
    X_norms[X_norms == 0] = 1.0
    X_unit = X / X_norms

    # Initialize centroids randomly from the data
    indices = torch.randperm(X.size(0))[:k]
    centroids = X_unit[indices] # These are already unit length

    for _ in range(num_iters):
        # 2. Calculate Cosine Similarity
        # Since A and B are unit vectors, Cosine Sim = Dot Product
        # Shape: (N, 3) @ (3, K) -> (N, K)
        cosine_sim = torch.mm(X_unit, centroids.T)

        # We want the CLOSEST angle, which means HIGHEST cosine similarity
        labels = torch.argmax(cosine_sim, dim=1)

        new_centroids = torch.zeros_like(centroids)
        for i in range(k):
            mask = labels == i
            if mask.any():
                # Take vector sum of points in cluster
                cluster_sum = X_unit[mask].sum(dim=0)
                
                # 3. NORMALIZE IMMEDIATELY (Project back to sphere)
                # This ensures the centroid stays on the "surface"
                norm = torch.norm(cluster_sum)
                if norm > 0:
                    new_centroids[i] = cluster_sum / norm
                else:
                    new_centroids[i] = centroids[i] # Keep old if empty/zero
            else:
                new_centroids[i] = centroids[i]

        # Check convergence
        if torch.allclose(centroids, new_centroids, atol=1e-4):
            break
        centroids = new_centroids

    # Optional: Scale back to original radius (5.0) if you want specific physical coordinates
    # But usually, keeping them unit length (1.0) is safer for downstream tasks.
    return centroids

class PointCloudDataset(Dataset):
    def __init__(self, path, config_len):
        self.path = path
        self.config_len = config_len

    def __len__(self):
        return self.config_len

    def __getitem__(self, index):
        file_path = f"{self.path}/{index}.csv"
        try:
            df = pd.read_csv(file_path)
            data = torch.tensor(df.values[:, :3], dtype=torch.float32)
            return index, data
        except Exception as e:
            return index, torch.zeros((0, 3), dtype=torch.float32)

def append_to_hdf5(filename, new_data, new_indices):
    """Appends batch data to the incremental HDF5 file"""
    with h5py.File(filename, 'a') as f:
        if 'centroids' not in f:
            f.create_dataset('centroids', data=new_data, maxshape=(None, 2, 3), chunks=True)
            f.create_dataset('file_indices', data=new_indices, maxshape=(None,), chunks=True)
        else:
            n_current = f['centroids'].shape[0]
            n_new = new_data.shape[0]
            
            f['centroids'].resize((n_current + n_new), axis=0)
            f['file_indices'].resize((n_current + n_new), axis=0)
            
            f['centroids'][-n_new:] = new_data
            f['file_indices'][-n_new:] = new_indices

# ==========================================
# PART 2: MAIN PROCESSING STEPS
# ==========================================

def run_processing_step():
    print(f"--- STEP 1: Starting GPU K-Means Processing ---")
    
    # Clean up previous run
    if os.path.exists(TEMP_H5):
        os.remove(TEMP_H5)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on: {device}")

    config = pd.read_csv(CONFIG_FILE)
    total_files = len(config)
    
    dataset = PointCloudDataset(BASE_PATH, total_files)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=8, pin_memory=True)

    centroid_buffer = []
    index_buffer = []
    BUFFER_SIZE = 1000

    for file_idx, data_batch in tqdm(loader, total=total_files, desc="Processing Files"):
        X = data_batch.squeeze(0).to(device)
        centroids = fast_kmeans(X, k=2)
        
        centroid_buffer.append(centroids.cpu().numpy())
        index_buffer.append(file_idx.item())

        if len(centroid_buffer) >= BUFFER_SIZE:
            data_chunk = np.array(centroid_buffer)
            idx_chunk = np.array(index_buffer)
            append_to_hdf5(TEMP_H5, data_chunk, idx_chunk)
            centroid_buffer = []
            index_buffer = []

    if centroid_buffer:
        data_chunk = np.array(centroid_buffer)
        idx_chunk = np.array(index_buffer)
        append_to_hdf5(TEMP_H5, data_chunk, idx_chunk)
    
    print(f"Step 1 Complete. Raw results saved to {TEMP_H5}\n")

def finalize_and_clean_step():
    print(f"--- STEP 2: Sorting, Normalizing, and Finalizing ---")
    
    if not os.path.exists(TEMP_H5):
        print(f"Error: {TEMP_H5} not found. Did Step 1 fail?")
        return

    config = pd.read_csv(CONFIG_FILE)
    total_files = len(config)
    print(f"Total expected files: {total_files}")

    with h5py.File(TEMP_H5, 'r') as f_src, h5py.File(FINAL_H5, 'w') as f_dst:
        # Create final dataset
        dst_shape = (total_files, 2, 3)
        dset = f_dst.create_dataset('centroids', shape=dst_shape, dtype='float32')

        # Read all raw data into memory (safe for centroid data size)
        print("Reading raw data into memory...")
        src_indices = f_src['file_indices'][:] 
        src_centroids = f_src['centroids'][:]

        print("Normalizing and sorting...")
        
        # Filter valid indices
        valid_mask = src_indices < total_files
        clean_indices = src_indices[valid_mask]
        clean_data = src_centroids[valid_mask]

        # --- NORMALIZATION ---
        norms = np.linalg.norm(clean_data, axis=2, keepdims=True)
        norms[norms == 0] = 1.0 # Safety for [0,0,0] vectors
        clean_data_normalized = clean_data / norms
        # ---------------------

        # Sort into final array
        sorted_centroids = np.zeros(dst_shape, dtype=np.float32)
        sorted_centroids[clean_indices] = clean_data_normalized

        dset[:] = sorted_centroids
        
        # Verification
        if len(clean_indices) > 0:
            example_idx = clean_indices[0]
            norm_vec = sorted_centroids[example_idx][0]
            print(f"Verification (Index {example_idx}): Norm = {np.linalg.norm(norm_vec):.4f}")

    print(f"--- DONE! Final file ready: {FINAL_H5} ---")
    print(f"You can access index 25 via: f['centroids'][25]")

# ==========================================
# EXECUTION
# ==========================================
if __name__ == "__main__":
    # Run Step 1: Processing
    run_processing_step()
    
    # Run Step 2: Post-processing
    finalize_and_clean_step()