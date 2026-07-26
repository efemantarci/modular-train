"""
Loss functions based on the Sinkhorn algorithm (src/losses/sinkhorn.py).

These losses provide differentiable optimal transport matching for permutation-invariant
learning. They wrap the underlying sinkhorn() function and apply it to transmitter
localization problems.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .sinkhorn import sinkhorn


class SinkhornLoss(nn.Module):
    """
    Loss based on Sinkhorn distance (entropy-regularized optimal transport).

    Uses the sinkhorn algorithm to compute a smooth, differentiable distance between
    predicted and target point clouds. This provides better gradients than discrete
    Hungarian matching, especially for deep learning applications.

    Args:
        p (int): Which norm to use in cost computation (usually 2 for Euclidean). Default: 2
        eps (float): Entropy regularization parameter (1/blur). Smaller values approximate
                    true OT more closely but are slower and potentially less stable.
                    Typical range: 0.001 - 0.1. Default: 0.01
        max_iters (int): Maximum number of Sinkhorn iterations. Default: 100
        stop_thresh (float): Convergence threshold for early stopping. Default: 1e-5
        symmetric (bool): If True, compute bidirectional distance. Default: True
        normalization_factor (float): Scale coordinates before loss computation. Default: 1.0
        verbose (bool): Print Sinkhorn iteration progress. Default: False
    """

    def __init__(self, p=2, eps=0.01, max_iters=100, stop_thresh=1e-5,
                 symmetric=True, normalization_factor=1.0, verbose=False):
        super().__init__()
        self.p = int(p)
        self.eps = eps
        self.max_iters = max_iters
        self.stop_thresh = stop_thresh
        self.symmetric = symmetric
        self.normalization_factor = normalization_factor
        self.verbose = verbose

    def forward(self, y_pred, y_true):
        """
        Compute Sinkhorn loss between predictions and targets.

        Args:
            y_pred: Predictions, shape [batch_size, num_points*3] or [batch_size, num_points, 3]
            y_true: Targets, shape [batch_size, num_points*3] or [batch_size, num_points, 3]

        Returns:
            Mean Sinkhorn loss over batch
        """
        # Handle 1D or 2D inputs
        if y_pred.dim() == 1:
            y_pred = y_pred.unsqueeze(0)
        if y_true.dim() == 1:
            y_true = y_true.unsqueeze(0)

        batch_size = y_pred.shape[0]

        # Reshape to [batch_size, n_points, 3]
        if y_pred.dim() == 2:
            output_dim = y_pred.shape[1]
            if output_dim % 3 != 0:
                raise ValueError(f"Input dimension ({output_dim}) must be divisible by 3.")
            n_points = output_dim // 3
            y_pred = y_pred.view(batch_size, n_points, 3)
            y_true = y_true.view(batch_size, n_points, 3)

        # Apply normalization
        if self.normalization_factor != 1.0:
            y_pred = y_pred * self.normalization_factor
            y_true = y_true * self.normalization_factor

        # Compute Sinkhorn distance for each batch item
        total_loss = 0
        for i in range(batch_size):
            distance, _, _ = sinkhorn(
                y_pred[i], y_true[i],
                p=self.p,
                eps=self.eps,
                max_iters=self.max_iters,
                stop_thresh=self.stop_thresh,
                verbose=self.verbose
            )
            total_loss += distance

            # Bidirectional if symmetric
            if self.symmetric:
                distance_reverse, _, _ = sinkhorn(
                    y_true[i], y_pred[i],
                    p=self.p,
                    eps=self.eps,
                    max_iters=self.max_iters,
                    stop_thresh=self.stop_thresh,
                    verbose=self.verbose
                )
                total_loss += distance_reverse

        # Average over batch and symmetry factor
        divisor = batch_size * (2 if self.symmetric else 1)
        return total_loss / divisor


class SinkhornMatchingLoss(nn.Module):
    """
    Loss that uses Sinkhorn to find soft matching, then applies a secondary loss.

    Combines the benefits of:
    1. Differentiable optimal transport (Sinkhorn) for matching
    2. Task-specific loss functions on matched points

    The Sinkhorn algorithm returns soft correspondences which can be used to:
    - Apply Euclidean distance loss on matched points
    - Compute angular losses for directional predictions
    - Apply asymmetric losses where predictions and targets differ

    Args:
        p (int): Norm for cost computation. Default: 2
        eps (float): Entropy regularization. Default: 0.01
        max_iters (int): Maximum Sinkhorn iterations. Default: 100
        stop_thresh (float): Convergence threshold. Default: 1e-5
        loss_fn (str): Secondary loss: 'mse', 'l1', or 'distance'. Default: 'distance'
        normalization_factor (float): Scale coordinates. Default: 1.0
        verbose (bool): Print progress. Default: False
    """

    def __init__(self, p=2, eps=0.01, max_iters=100, stop_thresh=1e-5,
                 loss_fn='distance', normalization_factor=1.0, verbose=False):
        super().__init__()
        self.p = int(p)
        self.eps = eps
        self.max_iters = max_iters
        self.stop_thresh = stop_thresh
        self.normalization_factor = normalization_factor
        self.verbose = verbose

        if loss_fn not in ['mse', 'l1', 'distance']:
            raise ValueError(f"loss_fn must be 'mse', 'l1', or 'distance', got {loss_fn}")
        self.loss_fn = loss_fn

    def forward(self, y_pred, y_true):
        """
        Compute loss with Sinkhorn-based matching.

        Uses Sinkhorn to find correspondences, then applies secondary loss function.

        Args:
            y_pred: Predictions, shape [batch_size, num_points*3]
            y_true: Targets, shape [batch_size, num_points*3]

        Returns:
            Mean loss over batch
        """
        if y_pred.dim() == 1:
            y_pred = y_pred.unsqueeze(0)
        if y_true.dim() == 1:
            y_true = y_true.unsqueeze(0)

        batch_size = y_pred.shape[0]

        # Reshape to [batch_size, n_points, 3]
        output_dim = y_pred.shape[1]
        if output_dim % 3 != 0:
            raise ValueError(f"Input dimension ({output_dim}) must be divisible by 3.")
        n_points = output_dim // 3

        y_pred_reshaped = y_pred.view(batch_size, n_points, 3)
        y_true_reshaped = y_true.view(batch_size, n_points, 3)

        # Apply normalization
        if self.normalization_factor != 1.0:
            y_pred_reshaped = y_pred_reshaped * self.normalization_factor
            y_true_reshaped = y_true_reshaped * self.normalization_factor

        total_loss = 0
        for i in range(batch_size):
            # Get Sinkhorn correspondences
            _, corr_pred_to_true, corr_true_to_pred = sinkhorn(
                y_pred_reshaped[i], y_true_reshaped[i],
                p=self.p,
                eps=self.eps,
                max_iters=self.max_iters,
                stop_thresh=self.stop_thresh,
                verbose=self.verbose
            )

            # Match predictions to targets
            matched_pred = y_pred_reshaped[i]
            matched_true = y_true_reshaped[i][corr_pred_to_true]

            # Apply secondary loss
            if self.loss_fn == 'mse':
                loss = torch.nn.functional.mse_loss(matched_pred, matched_true)
            elif self.loss_fn == 'l1':
                loss = torch.nn.functional.l1_loss(matched_pred, matched_true)
            elif self.loss_fn == 'distance':
                # Compute Euclidean distance
                loss = torch.norm(matched_pred - matched_true, p=2, dim=1).mean()

            total_loss += loss

        return total_loss / batch_size


class SinkhornChamferLoss(nn.Module):
    """
    Combines Sinkhorn distance with bidirectional matching (Chamfer-like).

    Uses Sinkhorn to compute both x→y and y→x correspondences, then applies
    distance-based losses on both directions. Similar to Chamfer loss but
    with differentiable soft matching instead of hard nearest-neighbor.

    Args:
        p (int): Norm for cost computation. Default: 2
        eps (float): Entropy regularization. Default: 0.01
        max_iters (int): Maximum Sinkhorn iterations. Default: 100
        stop_thresh (float): Convergence threshold. Default: 1e-5
        normalization_factor (float): Scale coordinates. Default: 1.0
        verbose (bool): Print progress. Default: False
    """

    def __init__(self, p=2, eps=0.01, max_iters=100, stop_thresh=1e-5,
                 normalization_factor=1.0, verbose=False):
        super().__init__()
        self.p = int(p)
        self.eps = eps
        self.max_iters = max_iters
        self.stop_thresh = stop_thresh
        self.normalization_factor = normalization_factor
        self.verbose = verbose

    def forward(self, y_pred, y_true):
        """
        Compute bidirectional Sinkhorn loss.

        Args:
            y_pred: Predictions, shape [batch_size, num_points*3]
            y_true: Targets, shape [batch_size, num_points*3]

        Returns:
            Mean bidirectional loss over batch
        """
        if y_pred.dim() == 1:
            y_pred = y_pred.unsqueeze(0)
        if y_true.dim() == 1:
            y_true = y_true.unsqueeze(0)

        batch_size = y_pred.shape[0]

        # Reshape to [batch_size, n_points, 3]
        output_dim = y_pred.shape[1]
        if output_dim % 3 != 0:
            raise ValueError(f"Input dimension ({output_dim}) must be divisible by 3.")
        n_points = output_dim // 3

        y_pred_reshaped = y_pred.view(batch_size, n_points, 3)
        y_true_reshaped = y_true.view(batch_size, n_points, 3)

        # Apply normalization
        if self.normalization_factor != 1.0:
            y_pred_reshaped = y_pred_reshaped * self.normalization_factor
            y_true_reshaped = y_true_reshaped * self.normalization_factor

        total_loss = 0
        for i in range(batch_size):
            # Forward direction: pred → true
            dist_forward, corr_p2t, _ = sinkhorn(
                y_pred_reshaped[i], y_true_reshaped[i],
                p=self.p,
                eps=self.eps,
                max_iters=self.max_iters,
                stop_thresh=self.stop_thresh,
                verbose=self.verbose
            )

            # Backward direction: true → pred
            dist_backward, corr_t2p, _ = sinkhorn(
                y_true_reshaped[i], y_pred_reshaped[i],
                p=self.p,
                eps=self.eps,
                max_iters=self.max_iters,
                stop_thresh=self.stop_thresh,
                verbose=self.verbose
            )

            # Combine bidirectional losses
            loss = dist_forward + dist_backward
            total_loss += loss

        return total_loss / batch_size


class SinkhornChamferLossFlexible(nn.Module):
    """
    Flexible version of SinkhornChamferLoss that handles variable-sized point clouds.

    Works when predictions and targets have different numbers of points.
    Useful when model outputs 3 transmitters but data has 4, or vice versa.

    Uses the Sinkhorn algorithm to match points optimally in both directions,
    with automatic weighting to handle size mismatch.

    Args:
        p (int): Norm for cost computation. Default: 2
        eps (float): Entropy regularization. Default: 0.01
        max_iters (int): Maximum Sinkhorn iterations. Default: 100
        stop_thresh (float): Convergence threshold. Default: 1e-5
        normalization_factor (float): Scale coordinates. Default: 1.0
        verbose (bool): Print progress. Default: False
    """

    def __init__(self, p=2, eps=0.01, max_iters=100, stop_thresh=1e-5,
                 normalization_factor=1.0, verbose=False):
        super().__init__()
        self.p = int(p)
        self.eps = eps
        self.max_iters = max_iters
        self.stop_thresh = stop_thresh
        self.normalization_factor = normalization_factor
        self.verbose = verbose

    def forward(self, y_pred, y_true):
        """
        Compute bidirectional Sinkhorn loss with flexible point counts.

        Args:
            y_pred: Predictions, shape [batch_size, num_pred_points*3]
            y_true: Targets, shape [batch_size, num_true_points*3]

        Returns:
            Mean bidirectional loss over batch
        """
        if y_pred.dim() == 1:
            y_pred = y_pred.unsqueeze(0)
        if y_true.dim() == 1:
            y_true = y_true.unsqueeze(0)

        batch_size = y_pred.shape[0]

        # Reshape to [batch_size, n_pred_points, 3] and [batch_size, n_true_points, 3]
        pred_dim = y_pred.shape[1]
        true_dim = y_true.shape[1]

        if pred_dim % 3 != 0:
            raise ValueError(f"Prediction dimension ({pred_dim}) must be divisible by 3.")
        if true_dim % 3 != 0:
            raise ValueError(f"Target dimension ({true_dim}) must be divisible by 3.")

        n_pred_points = pred_dim // 3
        n_true_points = true_dim // 3

        y_pred_reshaped = y_pred.view(batch_size, n_pred_points, 3)
        y_true_reshaped = y_true.view(batch_size, n_true_points, 3)

        # Apply normalization
        if self.normalization_factor != 1.0:
            y_pred_reshaped = y_pred_reshaped * self.normalization_factor
            y_true_reshaped = y_true_reshaped * self.normalization_factor

        total_loss = 0
        for i in range(batch_size):
            # Forward direction: pred → true
            dist_forward, _, _ = sinkhorn(
                y_pred_reshaped[i], y_true_reshaped[i],
                p=self.p,
                eps=self.eps,
                max_iters=self.max_iters,
                stop_thresh=self.stop_thresh,
                verbose=self.verbose
            )

            # Backward direction: true → pred
            dist_backward, _, _ = sinkhorn(
                y_true_reshaped[i], y_pred_reshaped[i],
                p=self.p,
                eps=self.eps,
                max_iters=self.max_iters,
                stop_thresh=self.stop_thresh,
                verbose=self.verbose
            )

            # Combine bidirectional losses
            loss = dist_forward + dist_backward
            total_loss += loss

        return total_loss / batch_size


class SinkhornConfidenceLoss(nn.Module):
    """
    Hybrid loss combining Sinkhorn optimal transport on coordinates with BCE for confidence.

    Model outputs 4D predictions: [x, y, z, confidence] where confidence ∈ [0, 1]
    indicates whether a transmitter exists at that slot.

    Loss combines:
    1. Sinkhorn distance on xyz coordinates (differentiable optimal transport matching)
    2. Binary cross-entropy on confidence (1 for real transmitters, 0 for padding)
    3. Heavy penalty for false positive transmitters (high confidence on padded slots)

    This provides:
    - Differentiable gradients through soft optimal transport matching
    - Better gradient signal than Chamfer distance
    - Explicit learning of transmitter existence
    - Spatial regularization for order-invariant multi-transmitter learning

    Args:
        p (int): Norm for Sinkhorn cost computation (usually 2 for Euclidean). Default: 2
        eps (float): Entropy regularization for Sinkhorn (1/blur). Smaller values approximate
                    true OT more closely but are slower. Typical range: 0.001 - 0.1. Default: 0.01
        max_iters (int): Maximum number of Sinkhorn iterations. Default: 100
        stop_thresh (float): Convergence threshold for Sinkhorn. Default: 1e-5
        symmetric (bool): If True, compute bidirectional Sinkhorn distance. Default: True
        normalization_factor (float): Scale coordinates before loss computation. Default: 1.0
        zero_threshold (float): Magnitude threshold to detect padding in targets. Default: 1e-6
        confidence_weight (float): Weight for confidence loss vs Sinkhorn loss. Default: 1.0
        false_positive_weight (float): Extra penalty for spurious transmitter predictions. Default: 2.0
        verbose (bool): Print Sinkhorn iteration progress. Default: False
    """

    def __init__(self, p=2, eps=0.01, max_iters=100, stop_thresh=1e-5,
                 symmetric=True, normalization_factor=1.0, zero_threshold=1e-6,
                 confidence_weight=1.0, false_positive_weight=2.0, verbose=False):
        super().__init__()
        self.p = int(p)
        self.eps = eps
        self.max_iters = max_iters
        self.stop_thresh = stop_thresh
        self.symmetric = symmetric
        self.normalization_factor = normalization_factor
        self.zero_threshold = zero_threshold
        self.confidence_weight = confidence_weight
        self.false_positive_weight = false_positive_weight
        self.verbose = verbose

    def forward(self, y_pred, y_true):
        """
        Compute hybrid Sinkhorn + confidence loss.

        Args:
            y_pred: [batch_size, max_tx * 4] - predictions with confidence
            y_true: [batch_size, max_tx * 3] - targets (positions only)

        Returns:
            Combined loss: sinkhorn_distance + confidence_weight * confidence_loss
        """
        # Handle 1D inputs
        if y_pred.dim() == 1:
            y_pred = y_pred.unsqueeze(0)
        if y_true.dim() == 1:
            y_true = y_true.unsqueeze(0)

        batch_size = y_pred.shape[0]
        max_tx = y_pred.shape[1] // 4

        # Reshape predictions: [batch, max_tx, 4]
        pred_points = y_pred.view(batch_size, max_tx, 4)
        pred_xyz = pred_points[..., :3]
        pred_confidence = pred_points[..., 3]  # [batch, max_tx]

        # Reshape targets: [batch, max_tx, 3]
        target_points = y_true.view(batch_size, max_tx, 3)

        total_sinkhorn_loss = 0.0
        total_confidence_loss = 0.0

        for batch_idx in range(batch_size):
            # Extract xyz for this sample
            p_pred_xyz = pred_xyz[batch_idx]  # [max_tx, 3]
            p_target = target_points[batch_idx]  # [max_tx, 3]

            # === SINKHORN LOSS (on xyz only) ===
            # Apply normalization
            denorm_pred_xyz = p_pred_xyz * self.normalization_factor
            denorm_target = p_target * self.normalization_factor

            # Identify valid targets (actual transmitters)
            target_norms = torch.linalg.norm(denorm_target, dim=1)
            valid_target_mask = target_norms > self.zero_threshold
            num_valid = valid_target_mask.sum().item()

            if num_valid > 0:
                # Create balanced weights for Sinkhorn
                # Predictions: uniform weight for all predictions
                w_pred = torch.ones(max_tx, device=denorm_pred_xyz.device) / max_tx

                # Targets: distribute weight only among valid targets
                w_target = torch.zeros(max_tx, device=denorm_target.device)
                w_target[valid_target_mask] = 1.0 / num_valid

                # Rebalance if needed to ensure equal sums
                sum_pred = w_pred.sum()
                sum_target = w_target.sum()
                if sum_pred > 0 and sum_target > 0:
                    w_target = w_target * (sum_pred / sum_target)

                # Compute Sinkhorn distance with balanced weights
                distance_forward, _, _ = sinkhorn(
                    denorm_pred_xyz, denorm_target,
                    w_x=w_pred,
                    w_y=w_target,
                    p=self.p,
                    eps=self.eps,
                    max_iters=self.max_iters,
                    stop_thresh=self.stop_thresh,
                    verbose=self.verbose
                )
                total_sinkhorn_loss += distance_forward

                # Bidirectional if symmetric
                if self.symmetric:
                    distance_reverse, _, _ = sinkhorn(
                        denorm_target, denorm_pred_xyz,
                        w_x=w_target,
                        w_y=w_pred,
                        p=self.p,
                        eps=self.eps,
                        max_iters=self.max_iters,
                        stop_thresh=self.stop_thresh,
                        verbose=self.verbose
                    )
                    total_sinkhorn_loss += distance_reverse

            # === CONFIDENCE LOSS (BCE with false positive penalty) ===
            # Generate confidence targets: 1 for valid transmitters, 0 for padded
            confidence_target = valid_target_mask.float()  # [max_tx]

            # BCE loss
            bce_loss = F.binary_cross_entropy_with_logits(
                pred_confidence[batch_idx], confidence_target, reduction='mean'
            )

            # Extra penalty for false positives (high confidence on padded slots)
            false_positive_mask = ~valid_target_mask
            if false_positive_mask.any():
                false_positive_penalty = torch.mean(
                    torch.clamp(pred_confidence[batch_idx][false_positive_mask], min=0) ** 2
                ) * self.false_positive_weight
                bce_loss = bce_loss + false_positive_penalty

            total_confidence_loss += bce_loss

        # Normalize by batch size
        # For Sinkhorn: account for symmetric factor
        sinkhorn_divisor = batch_size * (2 if self.symmetric else 1)
        avg_sinkhorn = total_sinkhorn_loss / sinkhorn_divisor

        avg_confidence = total_confidence_loss / batch_size

        # Combined loss
        combined_loss = avg_sinkhorn + self.confidence_weight * avg_confidence

        return combined_loss
