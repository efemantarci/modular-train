"""
Pack a preprocessed HEALPix folder (one <i>.h5 per scene + config.csv) into
two .npy files that load in seconds:

    maps.npy     float16 [N, time_bins, npix]
    targets.npy  float32 [N, max_tx * 3]   (zero padded)

Reading 100k small .h5 files is the slow part of training on Colab when the
data sits on Google Drive; one large file copied once to the local disk
(/content) avoids that.

Usage:
    python src/pack_healpix_dataset.py /path/to/soft_uniform_train_8 /content/uniform_train_8_packed --max_tx 2
"""
import argparse
import json
import os

import h5py
import numpy as np
import pandas as pd
from tqdm import tqdm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--max_tx", type=int, default=4)
    args = ap.parse_args()

    df = pd.read_csv(os.path.join(args.src, "config.csv"))
    n = sum(1 for f in os.listdir(args.src) if f.endswith(".h5"))
    with h5py.File(os.path.join(args.src, "0.h5"), "r") as hf:
        shape = hf["healpix_map"].shape
    os.makedirs(args.dst, exist_ok=True)

    maps = np.lib.format.open_memmap(os.path.join(args.dst, "maps.npy"), mode="w+",
                                     dtype=np.float16, shape=(n,) + tuple(shape))
    targets = np.zeros((n, args.max_tx * 3), dtype=np.float32)
    for i in tqdm(range(n)):
        with h5py.File(os.path.join(args.src, f"{i}.h5"), "r") as hf:
            m = hf["healpix_map"][:]
        maps[i] = m.astype(np.float16)
        c = np.asarray(json.loads(df["tx_centers"].iloc[i]), dtype=np.float32).ravel()
        targets[i, :len(c)] = c
    maps.flush()
    np.save(os.path.join(args.dst, "targets.npy"), targets)
    meta = {"source": os.path.abspath(args.src), "n": n, "shape": list(shape), "max_tx": args.max_tx}
    with open(os.path.join(args.dst, "metadata.json"), "w") as f:
        json.dump(meta, f)
    print(f"packed {n} scenes -> {args.dst} ({maps.nbytes / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
