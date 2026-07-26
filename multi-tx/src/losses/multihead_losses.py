import torch
import torch.nn as nn
import torch.nn.functional as F
from .utils import match_points


class MultiHeadLoss:
    """
    Multi-head loss for models with multiple prediction heads.

    CRITICAL: Performs Hungarian matching ONCE based on positions, then applies
    those matched indices to ALL heads. This ensures consistency - if query 0
    predicts transmitter 1, then ALL properties (position, direction, distance, etc.)
    from query 0 are matched to transmitter 1's ground truth.

    Combines multiple loss functions with configurable weights for different targets:
        - tx_positions: 3D Cartesian coordinates (matched MSE or distance)
        - tx_directions: Unit vectors (cosine similarity)
        - tx_distances: Scalar distances (MSE or L1)
        - kmeans_directions: K-means cluster centers (cosine similarity)
        - hit_counts: Hit counts (MSE or L1)

    Args:
        loss_weights: Dict of loss weights for each head
            Example: {'tx_positions': 1.0, 'hit_counts': 0.1, ...}
        normalization_factor: Factor to denormalize coordinates for matching
        position_loss_type: Type of loss for positions ('mse', 'l1', 'euclidean')
        direction_loss_type: Type of loss for directions ('cosine', 'mse')
        distance_loss_type: Type of loss for distances ('mse', 'l1')
        use_matching: Whether to use Hungarian matching
        matching_key: Which prediction to use for matching ('tx_positions', 'tx_directions')
    """
    def __init__(
        self,
        loss_weights=None,
        normalization_factor=1,
        position_loss_type='euclidean',
        direction_loss_type='cosine',
        distance_loss_type='mse',
        use_matching=True,
        matching_key='tx_positions'
    ):
        # Default weights (all equal)
        if loss_weights is None:
            self.loss_weights = {
                'tx_positions': 1.0,
                'tx_directions': 1.0,
                'tx_distances': 1.0,
                'kmeans_directions': 1.0,
                'hit_counts': 1.0
            }
        else:
            self.loss_weights = loss_weights

        self.normalization_factor = normalization_factor
        self.position_loss_type = position_loss_type
        self.direction_loss_type = direction_loss_type
        self.distance_loss_type = distance_loss_type
        self.use_matching = use_matching
        self.matching_key = matching_key  # Which prediction to use for matching

        self.mse_loss = nn.MSELoss(reduction='none')
        self.l1_loss = nn.L1Loss(reduction='none')

    def _perform_matching(self, predictions, targets):
        """
        Perform Hungarian matching ONCE based on the primary key (usually positions).

        Returns:
            List of (row_ind, col_ind) tuples for each batch sample
        """
        # Determine which prediction to use for matching
        if self.matching_key in predictions and self.matching_key in targets:
            pred = predictions[self.matching_key]
            target = targets[self.matching_key]
        else:
            # Fallback: use first available prediction
            first_key = next(iter(predictions.keys()))
            pred = predictions[first_key]
            target = targets[first_key]
            print(f"Warning: matching_key '{self.matching_key}' not found. Using '{first_key}' for matching.")

        if pred.dim() == 1:
            pred = pred.unsqueeze(0)
        if target.dim() == 1:
            target = target.unsqueeze(0)

        batch_size = pred.shape[0]

        # Handle different shapes (3D positions vs 1D scalars)
        if pred.shape[1] % 3 == 0:
            # 3D positions: [B, num_queries * 3] -> [B, num_queries, 3]
            n_points = pred.shape[1] // 3
            pred_points = pred.view(batch_size, n_points, 3)
            target_points = target.view(batch_size, n_points, 3)
        else:
            # Scalars: [B, num_queries] -> [B, num_queries, 1]
            pred_points = pred.unsqueeze(-1)
            target_points = target.unsqueeze(-1)

        # Compute matching indices for each batch sample
        matching_indices = []
        for batch_idx in range(batch_size):
            pred_batch = pred_points[batch_idx]
            target_batch = target_points[batch_idx]

            # Denormalize for matching (if positions)
            if self.matching_key in ['tx_positions', 'tx_directions']:
                denorm_pred = pred_batch * self.normalization_factor
                denorm_target = target_batch * self.normalization_factor
            else:
                denorm_pred = pred_batch
                denorm_target = target_batch

            # Perform Hungarian matching
            row_ind, col_ind = match_points(denorm_pred, denorm_target)
            matching_indices.append((row_ind, col_ind))

        return matching_indices

    def _compute_position_loss_with_indices(self, pred, target, matching_indices):
        """
        Compute loss for 3D position predictions using pre-computed matching indices.

        Args:
            pred: [B, num_queries * 3]
            target: [B, num_queries * 3]
            matching_indices: List of (row_ind, col_ind) tuples
        """
        if pred.dim() == 1:
            pred = pred.unsqueeze(0)
        if target.dim() == 1:
            target = target.unsqueeze(0)

        batch_size = pred.shape[0]
        n_points = pred.shape[1] // 3

        pred_points = pred.view(batch_size, n_points, 3)
        target_points = target.view(batch_size, n_points, 3)

        total_loss = 0
        for batch_idx in range(batch_size):
            pred_batch = pred_points[batch_idx]
            target_batch = target_points[batch_idx]

            # Apply pre-computed matching
            if self.use_matching and matching_indices is not None:
                row_ind, col_ind = matching_indices[batch_idx]
                pred_batch = pred_batch[row_ind]
                target_batch = target_batch[col_ind]

            # Compute loss based on type
            if self.position_loss_type == 'mse':
                batch_loss = self.mse_loss(pred_batch, target_batch).mean()
            elif self.position_loss_type == 'l1':
                batch_loss = self.l1_loss(pred_batch, target_batch).mean()
            elif self.position_loss_type == 'euclidean':
                # Mean Euclidean distance
                batch_loss = torch.mean(torch.linalg.norm(pred_batch - target_batch, dim=1))
            else:
                raise ValueError(f"Unknown position_loss_type: {self.position_loss_type}")

            total_loss += batch_loss

        return total_loss / batch_size

    def _compute_direction_loss_with_indices(self, pred, target, matching_indices):
        """
        Compute loss for directional predictions using pre-computed matching indices.

        Args:
            pred: [B, num_queries * 3] (should be normalized)
            target: [B, num_queries * 3] (should be normalized)
            matching_indices: List of (row_ind, col_ind) tuples
        """
        if pred.dim() == 1:
            pred = pred.unsqueeze(0)
        if target.dim() == 1:
            target = target.unsqueeze(0)

        batch_size = pred.shape[0]
        n_points = pred.shape[1] // 3

        pred_points = pred.view(batch_size, n_points, 3)
        target_points = target.view(batch_size, n_points, 3)

        total_loss = 0
        for batch_idx in range(batch_size):
            pred_batch = pred_points[batch_idx]
            target_batch = target_points[batch_idx]

            # Apply pre-computed matching
            if self.use_matching and matching_indices is not None:
                row_ind, col_ind = matching_indices[batch_idx]
                pred_batch = pred_batch[row_ind]
                target_batch = target_batch[col_ind]

            # Normalize to ensure unit vectors
            pred_batch = F.normalize(pred_batch, p=2, dim=-1)
            target_batch = F.normalize(target_batch, p=2, dim=-1)

            if self.direction_loss_type == 'cosine':
                # Cosine similarity loss (angular distance)
                dot_product = torch.sum(pred_batch * target_batch, dim=1)
                dot_product = torch.clamp(dot_product, -1.0, 1.0)  # Numerical stability
                batch_loss = torch.mean(1.0 - dot_product)
            elif self.direction_loss_type == 'mse':
                # MSE on normalized vectors
                batch_loss = self.mse_loss(pred_batch, target_batch).mean()
            else:
                raise ValueError(f"Unknown direction_loss_type: {self.direction_loss_type}")

            total_loss += batch_loss

        return total_loss / batch_size

    def _compute_scalar_loss_with_indices(self, pred, target, matching_indices):
        """
        Compute loss for scalar predictions using pre-computed matching indices.

        Args:
            pred: [B, num_queries]
            target: [B, num_queries]
            matching_indices: List of (row_ind, col_ind) tuples
        """
        if pred.dim() == 1:
            pred = pred.unsqueeze(0)
        if target.dim() == 1:
            target = target.unsqueeze(0)

        batch_size = pred.shape[0]

        total_loss = 0
        for batch_idx in range(batch_size):
            pred_batch = pred[batch_idx]
            target_batch = target[batch_idx]

            # Apply pre-computed matching
            if self.use_matching and matching_indices is not None:
                row_ind, col_ind = matching_indices[batch_idx]
                pred_batch = pred_batch[row_ind]
                target_batch = target_batch[col_ind]

            # Compute loss
            if self.distance_loss_type == 'mse':
                batch_loss = self.mse_loss(pred_batch, target_batch).mean()
            elif self.distance_loss_type == 'l1':
                batch_loss = self.l1_loss(pred_batch, target_batch).mean()
            else:
                raise ValueError(f"Unknown distance_loss_type: {self.distance_loss_type}")

            total_loss += batch_loss

        return total_loss / batch_size

    def __call__(self, predictions, targets):
        """
        Compute combined multi-head loss with consistent matching across all heads.

        CRITICAL: Performs matching ONCE, then applies those indices to all heads.

        Args:
            predictions: Dict of predictions from model
                {'tx_positions': [B, 6], 'hit_counts': [B, 2], ...}
            targets: Dict of ground truth targets
                {'tx_positions': [B, 6], 'hit_counts': [B, 2], ...}

        Returns:
            Dictionary containing:
                - 'total': Combined weighted loss
                - Individual loss for each head (for logging)
        """
        losses = {}
        total_loss = 0

        # Step 1: Perform matching ONCE based on primary key (e.g., positions)
        matching_indices = None
        if self.use_matching:
            matching_indices = self._perform_matching(predictions, targets)

        # Step 2: Compute losses for all heads using the SAME matching indices

        # Position loss
        if 'tx_positions' in predictions and 'tx_positions' in targets:
            weight = self.loss_weights.get('tx_positions', 0.0)
            if weight > 0:
                loss = self._compute_position_loss_with_indices(
                    predictions['tx_positions'],
                    targets['tx_positions'],
                    matching_indices
                )
                losses['tx_positions'] = loss
                total_loss += weight * loss

        # Direction loss (ground truth)
        if 'tx_directions' in predictions and 'tx_directions' in targets:
            weight = self.loss_weights.get('tx_directions', 0.0)
            if weight > 0:
                loss = self._compute_direction_loss_with_indices(
                    predictions['tx_directions'],
                    targets['tx_directions'],
                    matching_indices
                )
                losses['tx_directions'] = loss
                total_loss += weight * loss

        # Distance loss
        if 'tx_distances' in predictions and 'tx_distances' in targets:
            weight = self.loss_weights.get('tx_distances', 0.0)
            if weight > 0:
                loss = self._compute_scalar_loss_with_indices(
                    predictions['tx_distances'],
                    targets['tx_distances'],
                    matching_indices
                )
                losses['tx_distances'] = loss
                total_loss += weight * loss

        # K-means direction loss
        if 'kmeans_directions' in predictions and 'kmeans_directions' in targets:
            weight = self.loss_weights.get('kmeans_directions', 0.0)
            if weight > 0:
                loss = self._compute_direction_loss_with_indices(
                    predictions['kmeans_directions'],
                    targets['kmeans_directions'],
                    matching_indices
                )
                losses['kmeans_directions'] = loss
                total_loss += weight * loss

        # Hit count loss
        if 'hit_counts' in predictions and 'hit_counts' in targets:
            weight = self.loss_weights.get('hit_counts', 0.0)
            if weight > 0:
                loss = self._compute_scalar_loss_with_indices(
                    predictions['hit_counts'],
                    targets['hit_counts'],
                    matching_indices
                )
                losses['hit_counts'] = loss
                total_loss += weight * loss

        losses['total'] = total_loss
        return losses
