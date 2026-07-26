import torch
import numpy as np
from losses import match_points, MatchedDistance
from losses.mape_utils import compute_mape


class MultiHeadTester:
    """
    Tester for multi-head models that predict multiple target types.

    Evaluates each prediction head separately and computes comprehensive metrics:
        - Position metrics: MSE, matched MSE, MAPE
        - Direction metrics: Angular error (degrees)
        - Distance metrics: MAE, RMSE
        - Hit count metrics: MAE, RMSE

    Args:
        normalization_factor: Factor to denormalize coordinates
        num_queries: Number of transmitters being predicted
        evaluate_heads: Dict specifying which heads to evaluate
            Example: {'tx_positions': True, 'hit_counts': True, ...}
    """
    def __init__(self, normalization_factor=1, num_queries=2, evaluate_heads=None):
        self.normalization_factor = normalization_factor
        self.num_queries = num_queries
        self.criterion = None  # Will be set later if needed

        # Default: evaluate all heads
        if evaluate_heads is None:
            self.evaluate_heads = {
                'tx_positions': True,
                'tx_directions': True,
                'tx_distances': True,
                'kmeans_directions': True,
                'hit_counts': True
            }
        else:
            self.evaluate_heads = evaluate_heads

    def set_criterion(self, criterion):
        """Set the loss criterion (for compatibility with training pipeline)."""
        self.criterion = criterion

    def _compute_position_metrics(self, pred, target):
        """
        Compute position prediction metrics.

        Returns:
            dict with: euclidean_mse, matched_mse, mape, matched_pred, matched_target
        """
        # Reshape to [num_queries, 3]
        pred_points = pred.view(-1, 3)
        target_points = target.view(-1, 3)

        # Euclidean MSE (direct order)
        euclidean_mse = torch.nn.MSELoss()(pred_points, target_points).item()

        # Matched MSE (after Hungarian matching)
        row_ind, col_ind = match_points(pred_points, target_points)
        matched_pred = pred_points[row_ind]
        matched_target = target_points[col_ind]

        matched_mse = torch.nn.MSELoss()(matched_pred, matched_target).item()

        # MAPE
        mape = compute_mape(matched_pred, matched_target)

        return {
            'euclidean_mse': euclidean_mse,
            'matched_mse': matched_mse,
            'mape': mape,
            'matched_pred': matched_pred,
            'matched_target': matched_target
        }

    def _compute_direction_metrics(self, pred, target):
        """
        Compute directional prediction metrics (angular error).

        Returns:
            dict with: angular_error_deg, matched_pred, matched_target
        """
        # Reshape to [num_queries, 3]
        pred_dirs = pred.view(-1, 3)
        target_dirs = target.view(-1, 3)

        # Normalize to unit vectors
        pred_dirs = pred_dirs / (torch.linalg.norm(pred_dirs, dim=1, keepdim=True) + 1e-8)
        target_dirs = target_dirs / (torch.linalg.norm(target_dirs, dim=1, keepdim=True) + 1e-8)

        # Match based on cosine similarity
        row_ind, col_ind = match_points(pred_dirs, target_dirs)
        matched_pred = pred_dirs[row_ind]
        matched_target = target_dirs[col_ind]

        # Compute angular error
        dot_product = torch.sum(matched_pred * matched_target, dim=1)
        dot_product = torch.clamp(dot_product, -1.0, 1.0)
        angles_rad = torch.acos(dot_product)
        angular_error_deg = torch.mean(angles_rad).item() * 180.0 / np.pi

        return {
            'angular_error_deg': angular_error_deg,
            'matched_pred': matched_pred,
            'matched_target': matched_target
        }

    def _compute_scalar_metrics(self, pred, target):
        """
        Compute scalar prediction metrics (distances, hit counts).

        Returns:
            dict with: mae, rmse, matched_pred, matched_target
        """
        # Simple matching for scalars (based on value proximity)
        if pred.numel() > 1:
            cost_matrix = torch.abs(pred.unsqueeze(1) - target.unsqueeze(0))
            from scipy.optimize import linear_sum_assignment
            row_ind, col_ind = linear_sum_assignment(cost_matrix.cpu().detach().numpy())
            matched_pred = pred[row_ind]
            matched_target = target[col_ind]
        else:
            matched_pred = pred
            matched_target = target

        # MAE and RMSE
        mae = torch.mean(torch.abs(matched_pred - matched_target)).item()
        rmse = torch.sqrt(torch.mean((matched_pred - matched_target) ** 2)).item()

        return {
            'mae': mae,
            'rmse': rmse,
            'matched_pred': matched_pred,
            'matched_target': matched_target
        }

    def calculate_batch_metrics(self, predictions, targets, indices=None):
        """
        Calculate metrics for a batch of multi-head predictions.

        Args:
            predictions: Dict of predictions from model
                {'tx_positions': [B, 6], 'hit_counts': [B, 2], ...}
            targets: Dict of ground truth targets
                {'tx_positions': [B, 6], 'hit_counts': [B, 2], ...}
            indices: Optional list of sample indices for logging

        Returns:
            Tuple of (loss, metrics, batch_results, avg_mape, avg_mape_per_tx)
        """
        # Determine batch size from first available prediction
        batch_size = next(iter(predictions.values())).size(0) if predictions else 0

        if indices is None:
            indices = range(batch_size)

        # Initialize accumulators for each head
        metrics_accum = {}
        batch_results = []
        total_loss = 0.0

        for i, idx in enumerate(indices):
            sample_metrics = {'index': idx}

            # Extract single sample from batch
            pred_sample = {k: v[i] for k, v in predictions.items()}
            target_sample = {k: v[i] for k, v in targets.items()}

            # Compute loss if criterion is set
            if self.criterion is not None:
                loss_dict = self.criterion(
                    {k: v.unsqueeze(0) for k, v in pred_sample.items()},
                    {k: v.unsqueeze(0) for k, v in target_sample.items()}
                )
                total_loss += loss_dict['total'].item()
                sample_metrics['loss'] = loss_dict['total'].item()

            # ===== Position Metrics =====
            if self.evaluate_heads.get('tx_positions', False) and 'tx_positions' in pred_sample:
                pred_pos = pred_sample['tx_positions'] * self.normalization_factor
                target_pos = target_sample['tx_positions'] * self.normalization_factor
                pos_metrics = self._compute_position_metrics(pred_pos, target_pos)

                sample_metrics['pos_euclidean_mse'] = pos_metrics['euclidean_mse']
                sample_metrics['pos_matched_mse'] = pos_metrics['matched_mse']
                sample_metrics['pos_mape'] = pos_metrics['mape']
                sample_metrics['predicted_positions'] = pos_metrics['matched_pred'].cpu().numpy().tolist()
                sample_metrics['target_positions'] = pos_metrics['matched_target'].cpu().numpy().tolist()

                # Accumulate
                for key in ['pos_euclidean_mse', 'pos_matched_mse', 'pos_mape']:
                    metrics_accum[key] = metrics_accum.get(key, 0.0) + sample_metrics[key]

            # ===== Direction Metrics (Ground Truth) =====
            if self.evaluate_heads.get('tx_directions', False) and 'tx_directions' in pred_sample:
                dir_metrics = self._compute_direction_metrics(
                    pred_sample['tx_directions'],
                    target_sample['tx_directions']
                )

                sample_metrics['dir_angular_error'] = dir_metrics['angular_error_deg']
                sample_metrics['predicted_directions'] = dir_metrics['matched_pred'].cpu().numpy().tolist()
                sample_metrics['target_directions'] = dir_metrics['matched_target'].cpu().numpy().tolist()

                metrics_accum['dir_angular_error'] = metrics_accum.get('dir_angular_error', 0.0) + dir_metrics['angular_error_deg']

            # ===== Distance Metrics =====
            if self.evaluate_heads.get('tx_distances', False) and 'tx_distances' in pred_sample:
                pred_dist = pred_sample['tx_distances'] * self.normalization_factor
                target_dist = target_sample['tx_distances'] * self.normalization_factor
                dist_metrics = self._compute_scalar_metrics(pred_dist, target_dist)

                sample_metrics['dist_mae'] = dist_metrics['mae']
                sample_metrics['dist_rmse'] = dist_metrics['rmse']
                sample_metrics['predicted_distances'] = dist_metrics['matched_pred'].cpu().numpy().tolist()
                sample_metrics['target_distances'] = dist_metrics['matched_target'].cpu().numpy().tolist()

                for key in ['dist_mae', 'dist_rmse']:
                    metrics_accum[key] = metrics_accum.get(key, 0.0) + sample_metrics[key]

            # ===== K-means Direction Metrics =====
            if self.evaluate_heads.get('kmeans_directions', False) and 'kmeans_directions' in pred_sample:
                kmeans_metrics = self._compute_direction_metrics(
                    pred_sample['kmeans_directions'],
                    target_sample['kmeans_directions']
                )

                sample_metrics['kmeans_angular_error'] = kmeans_metrics['angular_error_deg']
                sample_metrics['predicted_kmeans_dirs'] = kmeans_metrics['matched_pred'].cpu().numpy().tolist()
                sample_metrics['target_kmeans_dirs'] = kmeans_metrics['matched_target'].cpu().numpy().tolist()

                metrics_accum['kmeans_angular_error'] = metrics_accum.get('kmeans_angular_error', 0.0) + kmeans_metrics['angular_error_deg']

            # ===== Hit Count Metrics =====
            if self.evaluate_heads.get('hit_counts', False) and 'hit_counts' in pred_sample:
                hitcount_metrics = self._compute_scalar_metrics(
                    pred_sample['hit_counts'],
                    target_sample['hit_counts']
                )

                sample_metrics['hitcount_mae'] = hitcount_metrics['mae']
                sample_metrics['hitcount_rmse'] = hitcount_metrics['rmse']
                sample_metrics['predicted_hitcounts'] = hitcount_metrics['matched_pred'].cpu().numpy().tolist()
                sample_metrics['target_hitcounts'] = hitcount_metrics['matched_target'].cpu().numpy().tolist()

                for key in ['hitcount_mae', 'hitcount_rmse']:
                    metrics_accum[key] = metrics_accum.get(key, 0.0) + sample_metrics[key]

            batch_results.append(sample_metrics)

        # Average metrics
        avg_metrics = {k: v / batch_size for k, v in metrics_accum.items()}
        avg_loss = total_loss / batch_size if self.criterion is not None else 0.0

        # For backward compatibility with training pipeline
        avg_mape = avg_metrics.get('pos_mape', None)
        avg_mape_per_tx = None  # Could be computed if needed

        return avg_loss, avg_metrics, batch_results, avg_mape, avg_mape_per_tx

    def get_log_dict(self, val_loss, metrics, mape=None, mape_per_tx=None):
        """
        Returns a dictionary of metrics suitable for wandb.log()

        Args:
            val_loss: Average validation loss
            metrics: Dictionary of averaged metrics from calculate_batch_metrics
            mape: Legacy parameter (optional)
            mape_per_tx: Legacy parameter (optional)

        Returns:
            dict: Metrics dictionary with all validation metrics
        """
        log_dict = {"val_loss": val_loss}

        # Add all computed metrics
        log_dict.update(metrics)

        # Add legacy MAPE if provided
        if mape is not None:
            log_dict["mape"] = mape
        if mape_per_tx is not None:
            for tx_idx, mape_val in enumerate(mape_per_tx):
                log_dict[f"mape_tx{tx_idx}"] = mape_val

        return log_dict
