import torch
from losses import match_points, MatchedDistance
from losses.mape_utils import compute_mape
from scipy.optimize import linear_sum_assignment


class FixedHEALPixTesterWithIndexes():
    """
    FIXED VERSION: Tester for HEALPix models with proper point matching

    MAIN CHANGES:
    1. Perform matching ONLY ONCE (not twice)
    2. Use the same matched pairs for all calculations
    3. Calculate loss on normalized data (as used during training)
    4. Calculate evaluation metrics on denormalized data
    5. Ensure amortized_mse corresponds to the saved coordinates
    6. Provide wandb-compatible logging via get_log_dict()
    """
    def __init__(self, normalization_factor=1):
        self.normalization_factor = normalization_factor
        self.criterion = None
        self.num_transmitters = None

    def set_criterion(self, criterion):
        self.criterion = criterion

    def get_log_dict(self, val_loss, euclidean_mse, amortized_mse, mape=None, mape_per_tx=None):
        """
        Returns a dictionary of metrics suitable for wandb.log()

        Args:
            val_loss: Average validation loss across batch
            euclidean_mse: Average Euclidean MSE (before matching)
            amortized_mse: Average amortized MSE (after matching)
            mape: Optional MAPE percentage
            mape_per_tx: Optional list of MAPE per transmitter

        Returns:
            dict: Metrics dictionary with validation metrics
        """
        log_dict = {
            "val_loss": val_loss,
            "euclidean_mse": euclidean_mse,
            "amortized_mse": amortized_mse,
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
        batch_euclidian_mse = 0.0
        batch_amortized_mse = 0.0
        batch_mape = 0.0
        batch_mape_per_tx = None

        # If indices are not provided, use range(batch_size)
        if indices is None:
            indices = range(batch_size)

        # Try to infer number of transmitters from first sample if not set
        if self.num_transmitters is None and batch_size > 0:
            self.num_transmitters = predictions[0].shape[0] // 3
            batch_mape_per_tx = [0.0] * self.num_transmitters
        elif batch_mape_per_tx is None and self.num_transmitters is not None:
            batch_mape_per_tx = [0.0] * self.num_transmitters

        for i, idx in enumerate(indices):
            target = targets[i]
            prediction = predictions[i]

            # CHANGE 1: Calculate loss on NORMALIZED data (as used during training)
            # This is important if your criterion expects normalized inputs
            loss = self.criterion(prediction, target)
            batch_loss += loss.item()

            # CHANGE 2: Denormalize ONCE for all evaluation metrics
            target_denorm = target * self.normalization_factor
            prediction_denorm = prediction * self.normalization_factor
            target_denorm = target_denorm.to(dtype=prediction_denorm.dtype)

            # Reshape points
            real_centers = target_denorm.view(-1, 3)
            predicted_centers = prediction_denorm.view(-1, 3)

            # Calculate euclidean MSE BEFORE matching (direct order)
            euclidean_mse = torch.nn.MSELoss()(predicted_centers, real_centers)
            batch_euclidian_mse += euclidean_mse.item()

            # CHANGE 3: Perform optimal matching ONCE
            # Match once and use the same pairs for all metrics
            row_ind, col_ind = match_points(predicted_centers, real_centers)
            matched_predictions = predicted_centers[row_ind]
            matched_targets = real_centers[col_ind]

            # CHANGE 4: Calculate amortized_mse AFTER matching (using the SAME matched pairs we save)
            # OLD: amortized_mse = MatchedDistance()(target, prediction)  # Did its own matching
            # NEW: Calculate MSE (Mean Squared Error) directly on the matched pairs we're saving to CSV
            # MSE = mean of squared Euclidean distances (in meters²)
            squared_distances = torch.sum((matched_predictions - matched_targets) ** 2, dim=1)
            amortized_mse = torch.mean(squared_distances)
            batch_amortized_mse += amortized_mse.item()

            # Calculate MAPE on MATCHED pairs (same pairs saved to CSV)
            mape = compute_mape(matched_predictions, matched_targets)
            batch_mape += mape

            # Calculate per-transmitter MAPE if we have multiple transmitters
            if self.num_transmitters is not None and self.num_transmitters > 1:
                for tx_idx in range(self.num_transmitters):
                    mape_tx = compute_mape(
                        matched_predictions[tx_idx:tx_idx+1],
                        matched_targets[tx_idx:tx_idx+1]
                    )
                    batch_mape_per_tx[tx_idx] += mape_tx

            # CHANGE 5: Log results with the SAME matched pairs used for amortized_mse
            # Now amortized_mse is guaranteed to match the saved coordinates
            data_log = {
                "index": idx,
                "real_centers": matched_targets.cpu().numpy().tolist(),
                "predicted_centers": matched_predictions.cpu().numpy().tolist(),
                "loss": loss.item(),
                "euclidean_mse": euclidean_mse.item(),  # MSE before matching (direct order, meters²)
                "amortized_mse": amortized_mse.item(),   # MSE after matching (same pairs as saved, meters²)
                "mape": mape
            }

            batch_results.append(data_log)

        # Average MAPE values
        avg_mape = batch_mape / batch_size
        avg_mape_per_tx = None
        if batch_mape_per_tx is not None:
            avg_mape_per_tx = [m / batch_size for m in batch_mape_per_tx]

        return batch_loss / batch_size, (batch_euclidian_mse / batch_size, batch_amortized_mse / batch_size), batch_results, avg_mape, avg_mape_per_tx