import functools
import torch
from torch.utils.data import Dataset
import json
import os
import pandas as pd
import h5py
import numpy as np
import healpy as hp
from scipy.spatial.transform import Rotation as R
from tqdm import tqdm


def compute_healpix_dataset_stats(dataset_path):
    total_sum = 0.0
    total_sq_sum = 0.0
    total_pixels = 0
    n_features = None

    # Iterate through all HDF5 files in the dataset
    for filename in tqdm(os.listdir(dataset_path)):
        if filename.endswith('.h5'):
            idx = int(filename.split('.')[0])
            with h5py.File(os.path.join(dataset_path, filename), 'r') as hf:
                healpix_map = torch.tensor(hf['healpix_map'][:], dtype=torch.float32)
            
            if n_features is None:
                n_features = healpix_map.shape[1]
            
            total_sum += healpix_map.sum(dim=0)
            total_sq_sum += (healpix_map ** 2).sum(dim=0)
            total_pixels += healpix_map.shape[0]
    
    # Compute mean and std
    mean = total_sum / total_pixels
    std = torch.sqrt((total_sq_sum / total_pixels) - mean ** 2)
    return mean, std


@functools.lru_cache(maxsize=None)
def _flip_index(npix, kind, nest):
    """Pixel permutation for a mirror flip, computed once per (npix, kind, nest)."""
    nside = hp.npix2nside(npix)
    pixels = np.arange(npix)
    theta, phi = hp.pix2ang(nside, pixels, nest=nest)
    if kind == "equator":
        new_pix = hp.ang2pix(nside, np.pi - theta, phi, nest=nest)
    elif kind == "meridian":
        new_pix = hp.ang2pix(nside, theta, (2 * np.pi - phi) % (2 * np.pi), nest=nest)
    else:
        raise ValueError(kind)
    # A mirror flip maps pixel centres onto pixel centres: must be a permutation
    assert len(np.unique(new_pix)) == npix, "flip is not a pixel permutation"
    return new_pix


def flip_equator(map_in, nest=True):
    """Flip HEALPix map(s) over the equator (z -> -z).

    Works on a single map [npix] or a stack [..., npix]. The maps produced by
    the preprocessing scripts are in NESTED ordering, so nest defaults to True.
    (The previous version used RING pixel indices on nested maps, which
    scrambled the map instead of mirroring it.)
    """
    return map_in[..., _flip_index(map_in.shape[-1], "equator", nest)]


def flip_meridian(map_in, nest=True):
    """Flip HEALPix map(s) over the x-z plane (y -> -y). See flip_equator."""
    return map_in[..., _flip_index(map_in.shape[-1], "meridian", nest)]
