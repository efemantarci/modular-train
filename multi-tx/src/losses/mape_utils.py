"""
MAPE (Mean Absolute Percentage Error) utilities for HEALPix transmitter localization.

MAPE is calculated as:
    MAPE = mean(|pred - true| / |true|) * 100

For 3D position predictions, we use Euclidean distance from origin as the reference magnitude.
"""

import torch
import numpy as np


def compute_euclidean_distance(positions):
    """
    Compute Euclidean distance from origin for 3D positions.

    Args:
        positions: torch.Tensor of shape (..., 3) - 3D coordinates

    Returns:
        torch.Tensor of shape (...) - distances from origin
    """
    return torch.linalg.norm(positions, dim=-1)


def compute_mape(predictions, targets):
    """
    Compute Mean Absolute Percentage Error for 3D position predictions.

    Formula: MAPE = mean(|pred - true| / |true|) * 100
    where |pred - true| is Euclidean distance between prediction and target
    and |true| is the magnitude of the target from origin

    Args:
        predictions: torch.Tensor of shape (n_points, 3) - predicted 3D positions
        targets: torch.Tensor of shape (n_points, 3) - target 3D positions

    Returns:
        float: MAPE percentage (0-100)
    """
    # Compute Euclidean distance between prediction and target (error magnitude)
    error_distances = torch.linalg.norm(predictions - targets, dim=-1)  # [n_points]

    # Compute magnitude of target positions from origin
    target_magnitude = compute_euclidean_distance(targets)  # [n_points]

    # Avoid division by zero
    target_magnitude = torch.clamp(target_magnitude, min=1e-10)

    # MAPE = mean(|error| / |reference_magnitude|) * 100
    mape = torch.mean(error_distances / target_magnitude) * 100.0

    return mape.item()


def compute_mape_per_transmitter(predictions, targets):
    """
    Compute MAPE for each transmitter separately.

    Args:
        predictions: torch.Tensor of shape (n_tx, 3) - predicted 3D positions per TX
        targets: torch.Tensor of shape (n_tx, 3) - target 3D positions per TX

    Returns:
        list: MAPE percentage for each transmitter
    """
    mapes = []
    for i in range(predictions.shape[0]):
        mape = compute_mape(predictions[i:i+1], targets[i:i+1])
        mapes.append(mape)
    return mapes


def compute_mape_batch(predictions, targets, n_transmitters):
    """
    Compute MAPE across a batch of samples with multiple transmitters each.

    Args:
        predictions: torch.Tensor of shape (batch_size, n_tx * 3) - predicted positions
        targets: torch.Tensor of shape (batch_size, n_tx * 3) - target positions
        n_transmitters: int - number of transmitters per sample

    Returns:
        tuple: (overall_mape, mape_per_tx_list)
            - overall_mape: float, MAPE across all transmitters and samples
            - mape_per_tx_list: list of floats, average MAPE per transmitter
    """
    batch_size = predictions.shape[0]

    # Reshape to (batch_size, n_tx, 3)
    pred_reshaped = predictions.view(batch_size, n_transmitters, 3)
    target_reshaped = targets.view(batch_size, n_transmitters, 3)

    # Flatten to (batch_size * n_tx, 3) for overall MAPE
    pred_flat = pred_reshaped.view(-1, 3)
    target_flat = target_reshaped.view(-1, 3)

    overall_mape = compute_mape(pred_flat, target_flat)

    # Compute MAPE per transmitter
    mape_per_tx = []
    for tx_idx in range(n_transmitters):
        pred_tx = pred_reshaped[:, tx_idx, :]  # (batch_size, 3)
        target_tx = target_reshaped[:, tx_idx, :]  # (batch_size, 3)
        mape_tx = compute_mape(pred_tx, target_tx)
        mape_per_tx.append(mape_tx)

    return overall_mape, mape_per_tx
