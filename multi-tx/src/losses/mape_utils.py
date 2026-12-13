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


def compute_matched_mape(predicted_centers, real_centers, zero_threshold=1e-6):
    """
    MAPE for variable-count samples: zero-padded targets are dropped, the
    remaining targets are matched to predictions with the Hungarian algorithm,
    and the error is measured on the matched pairs only.

    A target whose matched prediction was zeroed (e.g. by a confidence
    threshold) contributes |0 - t| / |t| = 100%, so missed transmitters are
    penalised instead of silently ignored.

    Returns:
        (overall_mape, per_target_mapes): overall MAPE in percent (nan if the
        sample has no real targets) and a list of per-target MAPEs ordered by
        target index.
    """
    from scipy.optimize import linear_sum_assignment

    real_mask = torch.linalg.norm(real_centers, dim=-1) > zero_threshold
    targets = real_centers[real_mask]
    if targets.shape[0] == 0:
        return float("nan"), []
    cost = torch.cdist(predicted_centers.float(), targets.float(), p=2)
    row_ind, col_ind = linear_sum_assignment(cost.detach().cpu().numpy())
    per_target = [float("nan")] * targets.shape[0]
    for r, c in zip(row_ind, col_ind):
        err = torch.linalg.norm(predicted_centers[r] - targets[c])
        per_target[c] = (err / torch.linalg.norm(targets[c])).item() * 100.0
    # Targets left unmatched (fewer predictions than targets) count as 100% error
    per_target = [100.0 if v != v else v for v in per_target]
    return sum(per_target) / len(per_target), per_target
