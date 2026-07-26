import pandas as pd
import torch
import h5py
import json
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

# --- Configuration ---
original_path = "/comp04-storage/efe-mantaroglu/uniform_test"
original_config = f"{original_path}/config.csv"
h5_path = "kmeans_uniform_test.h5" # Make sure this matches your final file name

def calculate_errors_and_plot():
    # 1. Load Data
    print("Loading config...")
    df = pd.read_csv(original_config)
    num_files = len(df)
    
    all_distances = []

    print(f"Processing {num_files} files...")
    
    with h5py.File(h5_path, "r") as f:
        # Pre-load centroids to memory if possible for speed (~2.4MB for 100k files)
        # If too large, access f["centroids"][i] inside loop
        centroids_all = f["centroids"][:] 
        
        for i in tqdm(range(num_files)):
            # --- A. Get Prediction ---
            # Shape: (2, 3)
            pred = torch.tensor(centroids_all[i])
            
            # --- B. Get Target ---
            # Parse string "[x,y,z],[x,y,z]" -> Tensor
            target = torch.tensor(json.loads(df.iloc[i]["tx_centers"]))
            
            # Normalize target to be on unit sphere (Fair comparison)
            target = target / torch.norm(target, dim=1, keepdim=True)

            # --- C. Matching (Permutation Invariance) ---
            # We have 2 predictions (p0, p1) and 2 targets (t0, t1).
            # We must check which matching minimizes total distance.
            
            # Option 1: p0->t0, p1->t1
            d1_opt1 = torch.dist(pred[0], target[0])
            d2_opt1 = torch.dist(pred[1], target[1])
            sum_opt1 = d1_opt1 + d2_opt1
            
            # Option 2: p0->t1, p1->t0
            d1_opt2 = torch.dist(pred[0], target[1])
            d2_opt2 = torch.dist(pred[1], target[0])
            sum_opt2 = d1_opt2 + d2_opt2
            
            # Select the best permutation
            if sum_opt1 < sum_opt2:
                all_distances.extend([d1_opt1.item(), d2_opt1.item()])
            else:
                all_distances.extend([d1_opt2.item(), d2_opt2.item()])

    # --- D. Analysis & Plotting ---
    distances_np = np.array(all_distances)
    
    mean_err = np.mean(distances_np)
    max_err = np.max(distances_np)
    
    print("\n--- Results ---")
    print(f"Total Centroids Evaluated: {len(distances_np)}")
    print(f"Mean Euclidean Distance:   {mean_err:.4f}")
    print(f"Max Euclidean Distance:    {max_err:.4f}")
    
    # Plot Histogram
    plt.figure(figsize=(10, 6))
    plt.hist(distances_np, bins=100, color='skyblue', edgecolor='black', alpha=0.7)
    plt.title(f"Histogram of K-Means Centroid Errors\n(Mean Error: {mean_err:.4f})")
    plt.xlabel("Euclidean Distance (on Unit Sphere)")
    plt.ylabel("Count")
    plt.grid(True, linestyle='--', alpha=0.5)
    
    # Save the plot
    plt.savefig("kmeans_error_histogram.png")
    print("Histogram saved to 'kmeans_error_histogram.png'")
    
    # Optional: Show plot if in a notebook/supported environment
    # plt.show()

if __name__ == "__main__":
    calculate_errors_and_plot()