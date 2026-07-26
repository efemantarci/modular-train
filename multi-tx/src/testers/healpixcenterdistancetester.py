import torch
from losses import match_points
from losses.mape_utils import compute_mape
from scipy.optimize import linear_sum_assignment


class HEALPixCenterDistanceTester():
    """
    Tester for factorized center-distance models with wandb logging support.

    Evaluates predictions in factorized form [cx, cy, cz, d] and also
    reconstructs full positions for final error metrics.

    Logs separate metrics for:
    - Angular error (direction/center accuracy)
    - Distance error (distance magnitude accuracy)
    - Position error (overall 3D position error)

    Args:
        normalization_factor (float): Factor to denormalize distances
    """
    def __init__(self, normalization_factor=1):
        self.normalization_factor = normalization_factor
        self.criterion = None

    def set_criterion(self, criterion):
        self.criterion = criterion

    def get_log_dict(self, val_loss, angular_error, distance_error, position_error, mape=None, mape_per_tx=None):
        """
        Returns a dictionary of metrics suitable for wandb.log()

        Args:
            val_loss: Average validation loss across batch
            angular_error: Average angular error in degrees
            distance_error: Average distance magnitude error
            position_error: Average 3D Euclidean position error
            mape: Optional MAPE percentage
            mape_per_tx: Optional list of MAPE per transmitter

        Returns:
            dict: Metrics dictionary with separate error components
        """
        log_dict = {
            "val_loss": val_loss,
            "angular_error_deg": angular_error,
            "distance_error": distance_error,
            "position_error": position_error,
        }

        # Add MAPE if available
        if mape is not None:
            log_dict["mape"] = mape

        # Add per-transmitter MAPE if available
        if mape_per_tx is not None:
            for tx_idx, mape_val in enumerate(mape_per_tx):
                log_dict[f"mape_tx{tx_idx}"] = mape_val

        return log_dict

    def calculate_batch_metrics(self, predictions, targets, indices=None):
        batch_size = predictions.size(0)
        batch_loss = torch.tensor(0.0)
        batch_results = []
        batch_angular_error = 0.0
        batch_distance_error = 0.0
        batch_position_error = 0.0
        batch_mape = 0.0
        batch_mape_per_tx = None

        if indices is None:
            indices = range(batch_size)

        for i, idx in enumerate(indices):
            target = targets[i]
            prediction = predictions[i]

            # Calculate loss
            loss = self.criterion(prediction, target)
            batch_loss += loss.item()

            # Reshape to [n_tx, 4]
            n_tx = len(target) // 4
            pred_reshaped = prediction.view(n_tx, 4)
            target_reshaped = target.view(n_tx, 4)

            # Initialize per-tx MAPE accumulator on first batch
            if batch_mape_per_tx is None:
                batch_mape_per_tx = [0.0] * n_tx

            # Separate centers and distances
            pred_centers = pred_reshaped[:, :3]  # [n_tx, 3]
            pred_distances = pred_reshaped[:, 3]  # [n_tx]
            target_centers = target_reshaped[:, :3]  # [n_tx, 3]
            target_distances = target_reshaped[:, 3]  # [n_tx]

            # Denormalize full positions for matching and metrics
            pred_positions = pred_centers * pred_distances.unsqueeze(1) * self.normalization_factor
            target_positions = target_centers * target_distances.unsqueeze(1) * self.normalization_factor

            # Find optimal matching on denormalized positions
            row_ind, col_ind = match_points(pred_positions, target_positions)

            # Get matched predictions and targets
            matched_pred_centers = pred_centers[row_ind]
            matched_target_centers = target_centers[col_ind]
            matched_pred_distances = pred_distances[row_ind]
            matched_target_distances = target_distances[col_ind]
            matched_pred_positions = pred_positions[row_ind]
            matched_target_positions = target_positions[col_ind]

            # Calculate MAPE on full matched positions
            mape = compute_mape(matched_pred_positions, matched_target_positions)
            batch_mape += mape

            # Calculate per-transmitter MAPE on matched positions
            for tx_idx in range(n_tx):
                mape_tx = compute_mape(
                    matched_pred_positions[tx_idx:tx_idx+1],
                    matched_target_positions[tx_idx:tx_idx+1]
                )
                batch_mape_per_tx[tx_idx] += mape_tx

            # Calculate angular error (in degrees)
            cos_similarity = torch.sum(matched_pred_centers * matched_target_centers, dim=1)
            cos_similarity = torch.clamp(cos_similarity, -1.0, 1.0)
            angular_errors_rad = torch.acos(cos_similarity)
            angular_errors_deg = angular_errors_rad * 180.0 / torch.pi
            mean_angular_error = torch.mean(angular_errors_deg).item()

            # Calculate distance error (absolute)
            distance_errors = torch.abs(matched_pred_distances - matched_target_distances) * self.normalization_factor
            mean_distance_error = torch.mean(distance_errors).item()

            # Calculate position error (Euclidean distance in 3D)
            position_errors = torch.linalg.norm(matched_pred_positions - matched_target_positions, dim=1)
            mean_position_error = torch.mean(position_errors).item()

            batch_angular_error += mean_angular_error
            batch_distance_error += mean_distance_error
            batch_position_error += mean_position_error

            # Log results
            data_log = {
                "index": idx,
                "real_centers": (matched_target_centers.cpu().numpy()).tolist(),
                "predicted_centers": (matched_pred_centers.cpu().numpy()).tolist(),
                "real_distances": (matched_target_distances * self.normalization_factor).cpu().numpy().tolist(),
                "predicted_distances": (matched_pred_distances * self.normalization_factor).cpu().numpy().tolist(),
                "real_positions": matched_target_positions.cpu().numpy().tolist(),
                "predicted_positions": matched_pred_positions.cpu().numpy().tolist(),
                "loss": loss.item(),
                "angular_error_deg": mean_angular_error,
                "distance_error": mean_distance_error,
                "position_error": mean_position_error,
                "mape": mape
            }

            batch_results.append(data_log)

        # Average MAPE values
        avg_mape = batch_mape / batch_size
        avg_mape_per_tx = None
        if batch_mape_per_tx is not None:
            avg_mape_per_tx = [m / batch_size for m in batch_mape_per_tx]

        # Return averaged metrics
        return (batch_loss / batch_size,
                (batch_angular_error / batch_size, batch_distance_error / batch_size, batch_position_error / batch_size),
                batch_results,
                avg_mape,
                avg_mape_per_tx)
    