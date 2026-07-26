import pandas as pd
import numpy as np
import json

# Load reference entry
df = pd.read_csv("class_multi_tx.csv")
entry = df.iloc[1296]
real_centers = np.array(json.loads(entry["real_centers"]))

def canonicalize_centers(arr: np.ndarray) -> np.ndarray:
    """Return a canonical ordering of center coordinates.

    Steps:
    - Ensure array is a 2D float array
    - Sort values within each row (so [x,y] and [y,x] are treated equal)
    - Sort rows lexicographically so row order doesn't matter
    """
    if arr is None:
        return arr
    arr = np.asarray(arr, dtype=float)
    if arr.ndim == 1:
        # Single center -> make it a 2D array with one row
        arr = arr.reshape(1, -1)
    # sort values within rows (returns a new array)
    row_sorted = np.sort(arr, axis=1)
    # lexicographically sort rows for deterministic ordering
    if row_sorted.shape[0] > 1:
        # np.lexsort expects keys; provide columns in reverse order
        order = np.lexsort(row_sorted.T[::-1])
        row_sorted = row_sorted[order]
    return row_sorted

real_canon = canonicalize_centers(real_centers)

dataset_df = pd.read_csv("/comp04-storage/efe-mantaroglu/old_team_2_3_4_tx/config.csv")
for (idx, row) in dataset_df.iterrows():
    other_centers = np.array(json.loads(row["tx_centers"]))
    other_canon = canonicalize_centers(other_centers)
    if other_canon.shape[0] != real_canon.shape[0]:
        continue
    if np.allclose(other_canon, real_canon):
        print(f"Found matching config at index {idx}")
        print(row)

print('real_canon:')
print(real_canon)