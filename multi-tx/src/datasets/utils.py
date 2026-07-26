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


def flip_equator(map_in):
    """Flip HEALPix map over the equator (invert z-axis)."""
    nside = hp.npix2nside(len(map_in))
    pixels = np.arange(len(map_in))
    theta, phi = hp.pix2ang(nside, pixels)
    theta_flipped = np.pi - theta  # Invert polar angle
    new_pix = hp.ang2pix(nside, theta_flipped, phi)
    return map_in[new_pix]


def flip_meridian(map_in):
    """Flip HEALPix map over the prime meridian (invert y-axis)."""
    nside = hp.npix2nside(len(map_in))
    pixels = np.arange(len(map_in))
    theta, phi = hp.pix2ang(nside, pixels)
    phi_flipped = (2 * np.pi - phi) % (2 * np.pi)  # Reflect azimuthal angle
    new_pix = hp.ang2pix(nside, theta, phi_flipped)
    return map_in[new_pix]

