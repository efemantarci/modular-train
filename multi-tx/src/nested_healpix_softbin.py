import os
import torch
import numpy as np
import pandas as pd
import h5py
import healpy as hp
import json
from tqdm import tqdm
import argparse
import shutil
from multiprocessing import Pool, cpu_count

def process_file(args):
    """Process a single file to HEALPix format"""
    idx, input_dir, output_dir, time_bins, nside, time_limit = args
    
    try:
        # Load hit data
        hit_data = pd.read_csv(os.path.join(input_dir, f"{idx}.csv")).values
        hit_tensor = torch.tensor(hit_data, dtype=torch.float32)
        hit_tensor = hit_tensor[hit_tensor[:, 3] < time_limit]
        
        # Create density map [time_bins, npix]
        npix = hp.nside2npix(nside)
        density_map = torch.zeros((time_bins, npix), dtype=torch.float32)
        
        if len(hit_tensor) > 0:  # Only process if there are hits
            # Extract components
            xyz = hit_tensor[:, :3]
            t = hit_tensor[:, 3]
            
            # Convert to HEALPix indices
            # First normalize directions
            directions = xyz / torch.norm(xyz, dim=1, keepdim=True)
            
            # Convert to theta, phi
            theta = torch.acos(directions[:, 2]).numpy()
            phi = torch.atan2(directions[:, 1], directions[:, 0]).numpy()
            
            # Convert to HEALPix indices
            pix_indices = hp.ang2pix(nside, theta, phi, nest=True)
            
            # Bin by time
            time_idx = (t / time_limit * time_bins).long().clamp(0, time_bins-1)
            
            # Accumulate hits in the HEALPix map
            for i in range(len(hit_tensor)):
                density_map[time_idx[i], pix_indices[i]] += 1.0
        
        # Save as HDF5 file
        with h5py.File(os.path.join(output_dir, f"{idx}.h5"), 'w') as hf:
            hf.create_dataset('healpix_map', data=density_map.numpy(), compression="gzip", compression_opts=9)
        
        return idx, True
        
    except Exception as e:
        print(f"Error processing file {idx}: {e}")
        return idx, False

def preprocess_healpix_data(input_dir, output_dir, time_bins=20, nside=32, time_limit=0.5, num_workers=None):
    """
    Preprocess raw hit data into HEALPix maps and save them.
    
    Args:
        input_dir: Directory containing raw data (csv files and config.csv)
        output_dir: Directory to save preprocessed data
        time_bins: Number of time bins
        nside: HEALPix resolution parameter
        time_limit: Maximum time to consider
        num_workers: Number of worker processes (defaults to CPU count)
    """
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Read configuration file
    df = pd.read_csv(f"{input_dir}/config.csv")
    
    # Copy configuration file to output directory
    shutil.copy2(f"{input_dir}/config.csv", f"{output_dir}/config.csv")
    
    # Save metadata about the preprocessing
    metadata = {
        "time_bins": time_bins,
        "nside": nside,
        "npix": hp.nside2npix(nside),
        "time_limit": time_limit
    }
    
    with open(f"{output_dir}/metadata.json", 'w') as f:
        json.dump(metadata, f)
    
    # Process all files in parallel
    if num_workers is None:
        num_workers = max(1, cpu_count() - 1)  # Leave one CPU free
    
    num_files = len(df)
    print(f"Processing {num_files} files using {num_workers} workers...")
    
    # Create argument list for all files
    args_list = [(idx, input_dir, output_dir, time_bins, nside, time_limit) 
                for idx in range(num_files)]
    
    # Process files in parallel
    with Pool(num_workers) as pool:
        results = list(tqdm(pool.imap(process_file, args_list), total=num_files))
    
    # Count successful conversions
    successful = sum(1 for _, success in results if success)
    print(f"Preprocessing complete. Successfully processed {successful}/{num_files} files.")
    print(f"Files saved to {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Preprocess raw data into HEALPix maps')
    parser.add_argument('--input_dir', type=str, required=True, help='Directory containing raw data')
    parser.add_argument('--output_dir', type=str, required=True, help='Directory to save preprocessed data')
    parser.add_argument('--time_bins', type=int, default=20, help='Number of time bins')
    parser.add_argument('--nside', type=int, default=32, help='HEALPix resolution parameter')
    parser.add_argument('--time_limit', type=float, default=0.5, help='Maximum time to consider')
    parser.add_argument('--num_workers', type=int, default=None, help='Number of worker processes')
    
    args = parser.parse_args()
    
    preprocess_healpix_data(
        args.input_dir, 
        args.output_dir, 
        args.time_bins, 
        args.nside, 
        args.time_limit,
        args.num_workers
    )
