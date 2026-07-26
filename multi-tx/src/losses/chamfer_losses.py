import torch
import torch.nn as nn
import torch.nn.functional as F
from .utils import match_points


class ChamferLoss():
    def __init__(self, normalization_factor=1):
        self.normalization_factor = normalization_factor
        
    def __call__(self, y_pred, y_true):
        if y_pred.dim() == 1:
            y_pred = y_pred.unsqueeze(0)
        if y_true.dim() == 1:
            y_true = y_true.unsqueeze(0)

        batch_size = y_pred.shape[0]
        n_points = y_pred.shape[1] // 3

        # Reshaping for matching
        pred_points = y_pred.view(batch_size, n_points, 3)
        target_points = y_true.view(batch_size, n_points, 3)

        total_loss = 0
        for batch_index in range(batch_size):
            p_pred = pred_points[batch_index] * self.normalization_factor
            p_target = target_points[batch_index] * self.normalization_factor
            
            # For each predicted point, find the nearest target point
            dist_matrix = torch.cdist(p_pred, p_target, p=2)
            
            # Forward matching: for each pred point, find closest target point
            min_dist_pred_to_target, _ = torch.min(dist_matrix, dim=1)
            
            # Backward matching: for each target point, find closest pred point
            min_dist_target_to_pred, _ = torch.min(dist_matrix, dim=0)
            
            # Chamfer distance is the sum of both directions
            batch_loss = torch.mean(min_dist_pred_to_target) + torch.mean(min_dist_target_to_pred)
            total_loss += batch_loss

        return total_loss / batch_size
    

class ChamferL2(torch.nn.Module):
    def __init__(self, eps=1e-8):
        super().__init__()
        self.eps = eps
    def forward(self, y_pred, y_true):
        if y_pred.dim() == 1:
            y_pred = y_pred.unsqueeze(0)
        if y_true.dim() == 1:
            y_true = y_true.unsqueeze(0)

        batch_size = y_pred.shape[0]
        n_points = y_pred.shape[1] // 3

        # Reshaping for matching
        pred_points = y_pred.view(batch_size, n_points, 3)
        target_points = y_true.view(batch_size, n_points, 3)
        pred_points_norm = F.normalize(pred_points, p=2, dim=2, eps=self.eps)

        # y_true is assumed normalized, use directly
        target_points_norm = target_points

        # Calculate pairwise Euclidean (Chord) distances
        dist_matrix = torch.cdist(pred_points_norm, target_points_norm, p=2)

        # Find minimum distances
        min_dist_pred_to_target, _ = torch.min(dist_matrix, dim=2) # (batch_size, n_points_pred)
        min_dist_target_to_pred, _ = torch.min(dist_matrix, dim=1) # (batch_size, n_points_target)

        # Calculate mean squared distances for each direction
        loss_pred = torch.mean(min_dist_pred_to_target**2, dim=1) # (batch_size,)
        loss_target = torch.mean(min_dist_target_to_pred**2, dim=1) # (batch_size,)

        # Combine and average over batch
        chamfer_loss = torch.mean(loss_pred + loss_target)

        return chamfer_loss


class ConfidenceChamferLoss():
    """
    Chamfer loss with confidence scores for transmitter existence.

    Model outputs 4D predictions: [x, y, z, confidence] where confidence ∈ [0, 1]
    indicates whether a transmitter exists at that slot.

    Loss combines:
    1. Chamfer distance on xyz coordinates (only for valid targets)
    2. Binary cross-entropy on confidence (1 for real transmitters, 0 for padding)
    3. Heavy penalty for false positive transmitters (high confidence on padded slots)

    Args:
        normalization_factor (float): Factor to normalize coordinates
        zero_threshold (float): Magnitude threshold to detect padding
        confidence_weight (float): Weight for confidence loss vs Chamfer loss
        false_positive_weight (float): Extra penalty for predicting transmitter when none exists
    """
    def __init__(self, normalization_factor=1, zero_threshold=1e-6,
                 confidence_weight=1.0, false_positive_weight=2.0):
        self.normalization_factor = normalization_factor
        self.zero_threshold = zero_threshold
        self.confidence_weight = confidence_weight
        self.false_positive_weight = false_positive_weight

    def __call__(self, y_pred, y_true):
        """
        Args:
            y_pred: [batch_size, max_tx * 4] - predictions with confidence
            y_true: [batch_size, max_tx * 3] - targets (positions only)
        """
        if y_pred.dim() == 1:
            y_pred = y_pred.unsqueeze(0)
        if y_true.dim() == 1:
            y_true = y_true.unsqueeze(0)

        batch_size = y_pred.shape[0]
        max_tx = y_pred.shape[1] // 4

        # Reshape predictions: [batch, max_tx, 4]
        pred_points = y_pred.view(batch_size, max_tx, 4)  # [..., 3] = xyz, [..., 3] = confidence
        pred_xyz = pred_points[..., :3]
        pred_confidence = pred_points[..., 3]  # [batch, max_tx]

        # Reshape targets: [batch, max_tx, 3]
        target_points = y_true.view(batch_size, max_tx, 3)

        total_chamfer_loss = 0.0
        total_confidence_loss = 0.0
        valid_samples = 0

        for batch_idx in range(batch_size):
            p_pred_xyz = pred_xyz[batch_idx] * self.normalization_factor
            p_target = target_points[batch_idx] * self.normalization_factor

            # Identify valid targets (actual transmitters)
            target_norms = torch.linalg.norm(p_target, dim=1)
            valid_target_mask = target_norms > self.zero_threshold
            valid_targets = p_target[valid_target_mask]
            num_valid = valid_targets.shape[0]

            # Generate confidence targets: 1 for valid, 0 for padded
            confidence_target = valid_target_mask.float()  # [max_tx]

            # === CHAMFER LOSS (on xyz only, for valid transmitters) ===
            if num_valid > 0:
                dist_matrix = torch.cdist(p_pred_xyz, valid_targets, p=2)

                # Forward: each pred to closest valid target
                min_dist_pred_to_target, _ = torch.min(dist_matrix, dim=1)

                # Backward: each valid target to closest pred
                min_dist_target_to_pred, _ = torch.min(dist_matrix, dim=0)

                # Chamfer = mean of both directions
                chamfer_loss = torch.mean(min_dist_pred_to_target) + torch.mean(min_dist_target_to_pred)
                total_chamfer_loss += chamfer_loss
                valid_samples += 1

            # === CONFIDENCE LOSS (BCE with heavy penalty for false positives) ===
            # BCE: penalize wrong confidence predictions
            bce_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                pred_confidence[batch_idx], confidence_target, reduction='mean'
            )

            # Extra penalty for false positives (high confidence on padded slots)
            false_positive_mask = ~valid_target_mask  # Slots with no transmitter
            if false_positive_mask.any():
                false_positive_penalty = torch.mean(
                    torch.clamp(pred_confidence[batch_idx][false_positive_mask], min=0) ** 2
                ) * self.false_positive_weight
                bce_loss = bce_loss + false_positive_penalty

            total_confidence_loss += bce_loss

        # Avoid division by zero
        if valid_samples == 0:
            valid_samples = batch_size

        avg_chamfer = total_chamfer_loss / valid_samples
        avg_confidence = total_confidence_loss / batch_size

        # Combined loss: Chamfer + weighted confidence loss
        combined_loss = avg_chamfer + self.confidence_weight * avg_confidence

        return combined_loss


class MaskedChamferLoss():
    """
    Chamfer loss adapted for variable transmitter counts.

    This loss handles datasets where samples have different numbers of transmitters.
    Transmitters are detected as non-zero entries; padding (zero vectors) is ignored.

    The loss only computes Chamfer distance between actual transmitter predictions
    and targets, ignoring padded slots.

    Args:
        normalization_factor (float): Factor to normalize coordinates
        zero_threshold (float): Magnitude threshold below which a point is considered padding
    """
    def __init__(self, normalization_factor=1, zero_threshold=1e-6):
        self.normalization_factor = normalization_factor
        self.zero_threshold = zero_threshold

    def __call__(self, y_pred, y_true):
        if y_pred.dim() == 1:
            y_pred = y_pred.unsqueeze(0)
        if y_true.dim() == 1:
            y_true = y_true.unsqueeze(0)

        batch_size = y_pred.shape[0]
        n_points = y_pred.shape[1] // 3

        # Reshaping for matching
        pred_points = y_pred.view(batch_size, n_points, 3)
        target_points = y_true.view(batch_size, n_points, 3)

        total_loss = 0
        for batch_index in range(batch_size):
            p_pred = pred_points[batch_index] * self.normalization_factor
            p_target = target_points[batch_index] * self.normalization_factor

            # Identify non-padding targets (actual transmitters)
            target_norms = torch.linalg.norm(p_target, dim=1)
            valid_target_mask = target_norms > self.zero_threshold
            valid_targets = p_target[valid_target_mask]

            # If no valid targets, skip this sample
            if valid_targets.shape[0] == 0:
                continue

            # All predictions are used (model predicts for all slots)
            # Chamfer loss matches to actual transmitters
            dist_matrix = torch.cdist(p_pred, valid_targets, p=2)

            # Forward matching: for each pred point, find closest valid target
            min_dist_pred_to_target, _ = torch.min(dist_matrix, dim=1)

            # Backward matching: for each valid target, find closest pred point
            min_dist_target_to_pred, _ = torch.min(dist_matrix, dim=0)

            # Chamfer distance is the sum of both directions
            batch_loss = torch.mean(min_dist_pred_to_target) + torch.mean(min_dist_target_to_pred)
            total_loss += batch_loss

        # Avoid division by zero if all samples are empty
        valid_samples = sum(1 for i in range(batch_size)
                           if torch.linalg.norm(target_points[i], dim=1).max() > self.zero_threshold)
        if valid_samples == 0:
            return torch.tensor(0.0, device=y_pred.device)

        return total_loss / valid_samples


class PerTXBalancedConfidenceChamferLoss():
    """
    Chamfer loss with per-transmitter balanced weighting for confidence scores.

    Applies different weights to each transmitter slot to balance performance across
    all transmitters. This addresses the problem where the model learns to predict
    well for early slots but poorly for later slots.

    Model outputs 4D predictions: [x, y, z, confidence] where confidence ∈ [0, 1]
    indicates whether a transmitter exists at that slot.

    Loss combines:
    1. Weighted Chamfer distance on xyz coordinates (weight per slot)
    2. Binary cross-entropy on confidence (1 for real transmitters, 0 for padding)
    3. Heavy penalty for false positive transmitters (high confidence on padded slots)

    Args:
        normalization_factor (float): Factor to normalize coordinates
        zero_threshold (float): Magnitude threshold to detect padding
        confidence_weight (float): Weight for confidence loss vs Chamfer loss
        false_positive_weight (float): Extra penalty for predicting transmitter when none exists
        per_tx_weights (list or None): Weight multipliers for each TX slot
            Example: [1.0, 1.5, 2.0, 3.0] for 4 TXs weights TX3 3x more than TX0
            If None, all TXs weighted equally (1.0)
    """
    def __init__(self, normalization_factor=1, zero_threshold=1e-6,
                 confidence_weight=1.0, false_positive_weight=1.0,
                 per_tx_weights=None):
        self.normalization_factor = normalization_factor
        self.zero_threshold = zero_threshold
        self.confidence_weight = confidence_weight
        self.false_positive_weight = false_positive_weight
        self.per_tx_weights = per_tx_weights

    def __call__(self, y_pred, y_true):
        """
        Args:
            y_pred: [batch_size, max_tx * 4] - predictions with confidence
            y_true: [batch_size, max_tx * 3] - targets (positions only)
        """
        if y_pred.dim() == 1:
            y_pred = y_pred.unsqueeze(0)
        if y_true.dim() == 1:
            y_true = y_true.unsqueeze(0)

        batch_size = y_pred.shape[0]
        max_tx = y_pred.shape[1] // 4

        # Reshape predictions: [batch, max_tx, 4]
        pred_points = y_pred.view(batch_size, max_tx, 4)
        pred_xyz = pred_points[..., :3]
        pred_confidence = pred_points[..., 3]

        # Reshape targets: [batch, max_tx, 3]
        target_points = y_true.view(batch_size, max_tx, 3)

        # Set default weights if not provided
        if self.per_tx_weights is None:
            weights = [1.0] * max_tx
        else:
            weights = self.per_tx_weights
            if len(weights) != max_tx:
                raise ValueError(f"per_tx_weights must have {max_tx} elements, got {len(weights)}")

        total_chamfer_loss = 0.0
        total_confidence_loss = 0.0
        valid_samples = 0

        for batch_idx in range(batch_size):
            p_pred_xyz = pred_xyz[batch_idx] * self.normalization_factor
            p_target = target_points[batch_idx] * self.normalization_factor

            # Identify valid targets (actual transmitters)
            target_norms = torch.linalg.norm(p_target, dim=1)
            valid_target_mask = target_norms > self.zero_threshold
            valid_targets = p_target[valid_target_mask]
            num_valid = valid_targets.shape[0]

            # Generate confidence targets: 1 for valid, 0 for padded
            confidence_target = valid_target_mask.float()

            # === WEIGHTED CHAMFER LOSS (per-TX weighted) ===
            if num_valid > 0:
                dist_matrix = torch.cdist(p_pred_xyz, valid_targets, p=2)

                # Forward: each pred to closest valid target
                min_dist_pred_to_target, _ = torch.min(dist_matrix, dim=1)

                # Backward: each valid target to closest pred
                min_dist_target_to_pred, _ = torch.min(dist_matrix, dim=0)

                # Apply per-TX weights to forward direction
                weighted_forward = min_dist_pred_to_target * torch.tensor(weights, device=p_pred_xyz.device)

                # Chamfer = weighted mean of both directions
                chamfer_loss = torch.mean(weighted_forward) + torch.mean(min_dist_target_to_pred)
                total_chamfer_loss += chamfer_loss
                valid_samples += 1

            # === WEIGHTED CONFIDENCE LOSS (per-TX weighted) ===
            bce_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                pred_confidence[batch_idx], confidence_target, reduction='none'
            )

            # Apply per-TX weights to BCE loss
            weighted_bce = bce_loss * torch.tensor(weights, device=p_pred_xyz.device)
            bce_loss_weighted = torch.mean(weighted_bce)

            # Extra penalty for false positives (high confidence on padded slots)
            false_positive_mask = ~valid_target_mask
            if false_positive_mask.any():
                false_positive_penalty = torch.mean(
                    torch.clamp(pred_confidence[batch_idx][false_positive_mask], min=0) ** 2
                ) * self.false_positive_weight
                bce_loss_weighted = bce_loss_weighted + false_positive_penalty

            total_confidence_loss += bce_loss_weighted

        # Avoid division by zero
        if valid_samples == 0:
            valid_samples = batch_size

        avg_chamfer = total_chamfer_loss / valid_samples
        avg_confidence = total_confidence_loss / batch_size

        # Combined loss: weighted Chamfer + weighted confidence loss
        combined_loss = avg_chamfer + self.confidence_weight * avg_confidence

        return combined_loss


class DETRClassChamferLoss():
    """
    DETR-style loss combining class prediction + coordinate regression.

    Model outputs 5D predictions: [class_logit, x, y, z] where class_logit ∈ (-∞, +∞)
    indicates whether a transmitter exists (1 for real, 0 for padding).

    Loss combines:
    1. Focal loss on class logits (handles class imbalance)
    2. Chamfer distance on xyz coordinates (only for valid targets)

    Focal loss heavily penalizes hard negatives (confidently wrong predictions on padding).

    Args:
        normalization_factor (float): Factor to normalize coordinates
        zero_threshold (float): Magnitude threshold to detect padding
        focal_alpha (float): Focal loss alpha parameter (weighting of positive class)
        focal_gamma (float): Focal loss gamma parameter (focusing parameter)
        class_weight (float): Weight for class loss vs Chamfer loss
    """
    def __init__(self, normalization_factor=1, zero_threshold=1e-6,
                 focal_alpha=0.25, focal_gamma=2.0, class_weight=1.0):
        self.normalization_factor = normalization_factor
        self.zero_threshold = zero_threshold
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.class_weight = class_weight

    def _focal_loss(self, inputs, targets, alpha=0.25, gamma=2.0):
        """
        Focal loss to handle class imbalance.

        Args:
            inputs: [N] - raw logits
            targets: [N] - binary targets (0 or 1)
            alpha: weighting of positive class
            gamma: focusing parameter
        """
        # Compute sigmoid probabilities
        probs = torch.sigmoid(inputs)

        # Compute cross entropy
        ce_loss = torch.nn.functional.binary_cross_entropy_with_logits(
            inputs, targets, reduction='none'
        )

        # Compute focal loss weights
        p_t = probs * targets + (1 - probs) * (1 - targets)
        focal_weight = (1 - p_t) ** gamma

        # Apply alpha weighting
        alpha_weight = alpha * targets + (1 - alpha) * (1 - targets)

        # Focal loss = alpha * focal_weight * ce_loss
        focal = alpha_weight * focal_weight * ce_loss

        return torch.mean(focal)

    def __call__(self, y_pred, y_true):
        """
        Args:
            y_pred: [batch_size, max_tx * 5] - predictions with class logits
                    Format: [class_logit, x, y, z, class_logit, x, y, z, ...]
            y_true: [batch_size, max_tx * 3] - targets (positions only)
        """
        if y_pred.dim() == 1:
            y_pred = y_pred.unsqueeze(0)
        if y_true.dim() == 1:
            y_true = y_true.unsqueeze(0)

        batch_size = y_pred.shape[0]
        max_tx = y_pred.shape[1] // 5

        # Reshape predictions: [batch, max_tx, 5]
        pred_points = y_pred.view(batch_size, max_tx, 5)
        pred_class = pred_points[..., 0]  # [batch, max_tx] - class logits
        pred_xyz = pred_points[..., 1:4]  # [batch, max_tx, 3]

        # Reshape targets: [batch, max_tx, 3]
        target_points = y_true.view(batch_size, max_tx, 3)

        total_chamfer_loss = 0.0
        total_class_loss = 0.0
        valid_samples = 0

        for batch_idx in range(batch_size):
            p_pred_xyz = pred_xyz[batch_idx] * self.normalization_factor
            p_target = target_points[batch_idx] * self.normalization_factor

            # Identify valid targets (actual transmitters)
            target_norms = torch.linalg.norm(p_target, dim=1)
            valid_target_mask = target_norms > self.zero_threshold
            valid_targets = p_target[valid_target_mask]
            num_valid = valid_targets.shape[0]

            # Generate class targets: 1 for valid, 0 for padded
            class_target = valid_target_mask.float()  # [max_tx]

            # === CHAMFER LOSS (on xyz only, for valid transmitters) ===
            if num_valid > 0:
                dist_matrix = torch.cdist(p_pred_xyz, valid_targets, p=2)

                # Forward: each pred to closest valid target
                min_dist_pred_to_target, _ = torch.min(dist_matrix, dim=1)

                # Backward: each valid target to closest pred
                min_dist_target_to_pred, _ = torch.min(dist_matrix, dim=0)

                # Chamfer = mean of both directions
                chamfer_loss = torch.mean(min_dist_pred_to_target) + torch.mean(min_dist_target_to_pred)
                total_chamfer_loss += chamfer_loss
                valid_samples += 1

            # === CLASS LOSS (Focal loss) ===
            class_loss = self._focal_loss(
                pred_class[batch_idx],
                class_target,
                alpha=self.focal_alpha,
                gamma=self.focal_gamma
            )
            total_class_loss += class_loss

        # Avoid division by zero
        if valid_samples == 0:
            valid_samples = batch_size

        avg_chamfer = total_chamfer_loss / valid_samples
        avg_class = total_class_loss / batch_size

        # Combined loss: Chamfer + weighted class loss
        combined_loss = avg_chamfer + self.class_weight * avg_class

        return combined_loss

import torch
import torch.nn as nn

class StableDisentangledChamferLoss(nn.Module):
    """
    Numerically stable Chamfer Loss that separates Direction (Angle) from Radius (Distance).
    
    Fixes:
    - Reshapes input from [B, N*3] to [B, N, 3] automatically.
    - Uses Chordal Distance to avoid NaN gradients from acos().
    """
    def __init__(self, radius_weight=1.0, eps=1e-8):
        super().__init__()
        self.radius_weight = radius_weight
        self.eps = eps

    def forward(self, pred, target):
        # --- 1. RESHAPE INPUTS ---
        # Handle 1D input (single sample, shape [N*3]) by adding batch dimension
        if pred.dim() == 1:
            pred = pred.unsqueeze(0)
        if target.dim() == 1:
            target = target.unsqueeze(0)

        # Model outputs flat [Batch, N*3], but we need [Batch, N, 3]
        if pred.dim() == 2:
            batch_size = pred.shape[0]
            n_points = pred.shape[1] // 3
            pred = pred.view(batch_size, n_points, 3)

        if target.dim() == 2:
            batch_size = target.shape[0]
            n_points = target.shape[1] // 3
            target = target.view(batch_size, n_points, 3)

        # --- 2. DECOMPOSE (Direction vs Radius) ---
        # Clamp radius to epsilon to strictly avoid div-by-zero
        pred_r = torch.norm(pred, dim=-1, keepdim=True).clamp(min=self.eps)
        pred_dir = pred / pred_r
        
        target_r = torch.norm(target, dim=-1, keepdim=True).clamp(min=self.eps)
        target_dir = target / target_r
        
        # --- 3. COMPUTE COST MATRIX ---
        # Shapes: [B, N, 1, 3] vs [B, 1, M, 3]
        
        # A. Direction Cost (Chordal Distance: ||u - v||^2)
        diff_dir = pred_dir.unsqueeze(2) - target_dir.unsqueeze(1)
        cost_dir = torch.sum(diff_dir ** 2, dim=-1) # Shape: [Batch, N, M]
        
        # B. Radius Cost (MSE)
        diff_r = pred_r.unsqueeze(2) - target_r.unsqueeze(1)
        cost_r = diff_r ** 2 
        
        # C. Combined Cost
        total_cost_matrix = cost_dir + (self.radius_weight * cost_r.squeeze(-1))
        
        # --- 4. CHAMFER MATCHING ---
        # "For every prediction, what is the closest target?"
        # total_cost_matrix is [Batch, N, M], so dim=2 is valid now.
        min_dist_pred, _ = torch.min(total_cost_matrix, dim=2) 
        
        # "For every target, what is the closest prediction?"
        min_dist_target, _ = torch.min(total_cost_matrix, dim=1) 
        
        # --- 5. FINAL LOSS ---
        loss = torch.mean(min_dist_pred) + torch.mean(min_dist_target)
        
        return loss