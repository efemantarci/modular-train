import pandas as pd
import numpy as np
import ast
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

# Read the 3D position prediction results
df = pd.read_csv('small_detr.csv')

# Parse the lists
predicted_centers = df['predicted_centers'].apply(ast.literal_eval)
real_centers = df['real_centers'].apply(ast.literal_eval)

# Convert to numpy arrays
y_pred = np.array(predicted_centers.tolist())  # Shape: (n_samples, K, 3)
y_true = np.array(real_centers.tolist())       # Shape: (n_samples, K, 3)

K = y_pred.shape[1]  # Number of transmitters

# Calculate Euclidean distance (L2 distance) per TX
def euclidean_distance_3d(pred, true):
    """Calculate euclidean distance between two 3D positions"""
    return np.sqrt(np.sum((pred - true)**2, axis=-1))

# Perform optimal matching using Hungarian algorithm for each scene
matched_pred = []
matched_true = []
skipped_scenes = 0

for i in range(len(y_pred)):
    E = y_pred[i]  # Predicted positions (K, 3)
    T = y_true[i]  # True positions (K, 3)

    # Check for valid data
    if not (np.all(np.isfinite(E)) and np.all(np.isfinite(T))):
        skipped_scenes += 1
        continue

    # Compute cost matrix (Euclidean distance between all pairs)
    cost = cdist(E, T, metric='euclidean')

    # Find optimal matching using Hungarian algorithm
    row_ind, col_ind = linear_sum_assignment(cost)

    # Store matched pairs
    matched_pred.extend(E[row_ind])
    matched_true.extend(T[col_ind])

# Convert to numpy arrays
matched_pred = np.array(matched_pred)  # Shape: (N_total, 3)
matched_true = np.array(matched_true)  # Shape: (N_total, 3)

print(f"Processed {len(y_pred)} scenes, skipped {skipped_scenes} scenes with invalid data")
print(f"Total matched transmitter pairs: {len(matched_pred)}")
print()

# Calculate overall metrics with matched pairs
distances_all = euclidean_distance_3d(matched_pred, matched_true)
mean_distance_overall = np.mean(distances_all)

# Calculate overall MAPE (using distance from origin as reference)
true_magnitude_all = np.sqrt(np.sum(matched_true**2, axis=-1))
mape_overall = np.mean(distances_all / (true_magnitude_all + 1e-10)) * 100

# Calculate per-TX metrics (approximate, since matching changes order)
# We'll calculate this by reshaping back and averaging
num_valid_scenes = len(matched_pred) // K
matched_pred_per_scene = matched_pred[:num_valid_scenes * K].reshape(num_valid_scenes, K, 3)
matched_true_per_scene = matched_true[:num_valid_scenes * K].reshape(num_valid_scenes, K, 3)

mean_distance_per_tx = []
mape_per_tx = []

for k in range(K):
    distances_k = euclidean_distance_3d(matched_pred_per_scene[:, k, :], matched_true_per_scene[:, k, :])
    mean_dist = np.mean(distances_k)

    true_magnitude_k = np.sqrt(np.sum(matched_true_per_scene[:, k, :]**2, axis=-1))
    mape_k = np.mean(distances_k / (true_magnitude_k + 1e-10)) * 100

    mean_distance_per_tx.append(mean_dist)
    mape_per_tx.append(mape_k)

# Print results
print("=" * 70)
print("3D DIRECT POSITION PREDICTION METRICS")
print("=" * 70)
print("\nPosition Error Metrics:")
for k in range(K):
    print(f"  TX{k} - Mean Distance: {mean_distance_per_tx[k]:.4f} m | MAPE: {mape_per_tx[k]:.2f}%")
print(f"  Overall - Mean Distance: {mean_distance_overall:.4f} m | MAPE: {mape_overall:.2f}%")
print("=" * 70)

# For comparison with the notebook's AngleNN + SizeNN approach
print("\nCOMPARISON TO ANGLENN + SIZENN APPROACH:")
print("(From everything_v5_2tx.ipynb)")
print("  AngleNN + SizeNN MAPE: 3.99% (2-Tx)")
print("  AngleNN only MAPE: 5.06% (2-Tx)")
print("  RAW (KMeans centers) MAPE: 12.86% (2-Tx)")
print()
print(f"Your Direct 3D Model MAPE: {mape_overall:.2f}%")
print("=" * 70)

# Calculate improvement percentage
anglenn_sizenn_mape = 3.99
if mape_overall < anglenn_sizenn_mape:
    improvement = ((anglenn_sizenn_mape - mape_overall) / anglenn_sizenn_mape) * 100
    print(f"\n[+] Your model is {improvement:.2f}% better than AngleNN+SizeNN")
else:
    degradation = ((mape_overall - anglenn_sizenn_mape) / anglenn_sizenn_mape) * 100
    print(f"\n[-] Your model is {degradation:.2f}% worse than AngleNN+SizeNN")
print("=" * 70)
