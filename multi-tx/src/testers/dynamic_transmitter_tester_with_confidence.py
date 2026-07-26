import torch
from losses import match_points, MatchedDistance
from losses.mape_utils import compute_mape
from scipy.optimize import linear_sum_assignment


class DynamicTransmitterTesterWithConfidence():
    """
    Tester for models predicting variable number of transmitters with confidence scores.

    Handles 4D predictions: [x, y, z, confidence]
    - Confidence > 0.5 is interpreted as "transmitter exists"
    - Confidence ≤ 0.5 is interpreted as "no transmitter"

    Automatically detects the number of actual transmitters in each sample and logs
    MAPE separately for 2_tx, 3_tx, and 4_tx samples.

    Provides:
    - Euclidean MSE (before matching)
    - Amortized MSE (after optimal matching)
    - MAPE overall and per transmitter count
    - Confidence accuracy (how many correct existence predictions)
    - Per-sample detailed results with matching
    """
    def __init__(self, normalization_factor=1, zero_threshold=1e-6, confidence_threshold=0.5):
        self.normalization_factor = normalization_factor
        self.zero_threshold = zero_threshold
        self.confidence_threshold = confidence_threshold
        self.criterion = None

    def set_criterion(self, criterion):
        self.criterion = criterion

    def _count_actual_transmitters(self, target):
        """
        Count the number of actual transmitters in a sample.

        Identifies non-zero (non-padded) transmitter entries by computing
        the norm of each 3D coordinate vector.

        Args:
            target: torch.Tensor of shape [max_tx * 3] - flattened target coordinates

        Returns:
            int: Number of actual transmitters (non-padded entries)
        """
        max_tx = target.shape[0] // 3
        target_reshaped = target.view(max_tx, 3)
        norms = torch.linalg.norm(target_reshaped, dim=1)
        num_tx = torch.sum(norms > self.zero_threshold).item()
        return int(num_tx)

    def _apply_confidence_threshold(self, predictions):
        """
        Apply confidence threshold to filter out low-confidence transmitter predictions.

        Args:
            predictions: torch.Tensor of shape [max_tx * 4] - flattened predictions

        Returns:
            torch.Tensor of shape [max_tx * 3] - xyz only for high-confidence predictions,
                                                   zero-padded for low-confidence
        """
        max_tx = predictions.shape[0] // 4
        pred_reshaped = predictions.view(max_tx, 4)
        xyz = pred_reshaped[:, :3]
        confidence = pred_reshaped[:, 3]

        # Zero out predictions with low confidence
        mask = (torch.sigmoid(confidence) > self.confidence_threshold).float()
        xyz_filtered = xyz * mask.unsqueeze(1)

        return xyz_filtered.view(-1)

    def get_log_dict(self, val_loss, euclidean_mse, amortized_mse, mape_dict=None, confidence_accuracy=None, mape=None, mape_per_tx=None):
        """
        Returns a dictionary of metrics suitable for wandb.log()

        Args:
            val_loss: Average validation loss across batch
            euclidean_mse: Average Euclidean MSE (before matching)
            amortized_mse: Average amortized MSE (after matching)
            mape_dict: Optional dict with MAPE metrics by transmitter count
            confidence_accuracy: Optional confidence accuracy metric
            mape: Optional scalar MAPE (for backwards compatibility)
            mape_per_tx: Optional list of MAPE per transmitter (for backwards compatibility)

        Returns:
            dict: Metrics dictionary with validation metrics
        """
        log_dict = {
            "val_loss": val_loss,
            "euclidean_mse": euclidean_mse,
            "amortized_mse": amortized_mse,
        }

        # Handle new-style mape_dict
        if mape_dict is not None:
            if "overall" in mape_dict:
                log_dict["mape_overall"] = mape_dict["overall"]
            if "per_tx" in mape_dict:
                for tx_idx, mape_val in enumerate(mape_dict["per_tx"]):
                    log_dict[f"mape_tx{tx_idx}"] = mape_val
            if "by_count" in mape_dict:
                for tx_count, mape_val in mape_dict["by_count"].items():
                    log_dict[f"mape_{tx_count}_tx"] = mape_val

        # Handle old-style mape and mape_per_tx (backwards compatibility)
        if mape is not None:
            log_dict["mape"] = mape
        if mape_per_tx is not None:
            for tx_idx, mape_val in enumerate(mape_per_tx):
                log_dict[f"mape_tx{tx_idx}"] = mape_val

        if confidence_accuracy is not None:
            log_dict["confidence_accuracy"] = confidence_accuracy

        return log_dict

    def calculate_batch_metrics(self, predictions, targets, indices=None):
        """
        Calculate metrics for a batch of predictions with confidence scores.

        Args:
            predictions: torch.Tensor of shape [batch_size, max_tx * 4] - with confidence
            targets: torch.Tensor of shape [batch_size, max_tx * 3] - positions only

        Returns:
            tuple: (avg_loss, (euclidean_mse, amortized_mse), batch_results, mape_dict, conf_accuracy)
        """
        batch_size = predictions.size(0)
        batch_loss = torch.tensor(0.0)
        batch_results = []
        batch_euclidian_mse = 0.0
        batch_amortized_mse = 0.0

        if indices is None:
            indices = range(batch_size)

        # Track metrics by transmitter count
        mape_by_count = {}
        all_mapes = []
        all_mapes_per_tx = [[] for _ in range(4)]

        # Track confidence accuracy
        total_confidence_predictions = 0
        correct_confidence_predictions = 0

        for i, idx in enumerate(indices):
            target = targets[i]
            prediction = predictions[i]

            # Denormalize for evaluation
            target = target * self.normalization_factor
            prediction = prediction * self.normalization_factor
            target = target.to(dtype=prediction.dtype)

            # Count actual transmitters in this sample
            num_tx = self._count_actual_transmitters(target)

            # Calculate loss (with full 4D predictions)
            loss = self.criterion(prediction, target)
            batch_loss += loss.item()

            # For MSE and matching, use only xyz (filter by confidence)
            prediction_xyz = self._apply_confidence_threshold(prediction)

            # Calculate euclidean MSE (direct order, before matching)
            euclidean_mse = torch.nn.MSELoss()(target, prediction_xyz)
            batch_euclidian_mse += euclidean_mse.item()

            # Calculate amortized MSE (with optimal matching)
            amortized_mse = MatchedDistance()(target, prediction_xyz)
            batch_amortized_mse += amortized_mse.item()

            # Reshape points for visualization
            real_centers = target.view(-1, 3)
            predicted_centers = prediction_xyz.view(-1, 3)

            # Calculate MAPE
            mape = compute_mape(predicted_centers, real_centers)
            all_mapes.append(mape)

            # Track MAPE by transmitter count
            tx_count_key = f"{num_tx}_tx"
            if tx_count_key not in mape_by_count:
                mape_by_count[tx_count_key] = []
            mape_by_count[tx_count_key].append(mape)

            # Get matching indices
            row_ind, col_ind = match_points(predicted_centers, real_centers)
            matched_predictions = predicted_centers[row_ind]
            matched_targets = real_centers[col_ind]

            # Per-transmitter MAPE
            for tx_idx in range(min(4, real_centers.shape[0])):
                if tx_idx < real_centers.shape[0]:
                    mape_tx = compute_mape(
                        predicted_centers[tx_idx:tx_idx+1],
                        real_centers[tx_idx:tx_idx+1]
                    )
                    all_mapes_per_tx[tx_idx].append(mape_tx)

            # Calculate confidence accuracy
            max_tx = prediction.shape[0] // 4
            pred_reshaped = prediction.view(max_tx, 4)
            confidence_raw = pred_reshaped[:, 3]
            confidence_probs = torch.sigmoid(confidence_raw)

            # True confidence targets: 1 for actual tx, 0 for padding
            target_norms = torch.linalg.norm(target.view(max_tx, 3), dim=1)
            true_existence = (target_norms > self.zero_threshold).float()

            # Count correct predictions
            pred_existence = (confidence_probs > self.confidence_threshold).float()
            correct_confidence_predictions += torch.sum(pred_existence == true_existence).item()
            total_confidence_predictions += max_tx

            # Log results
            data_log = {
                "index": idx,
                "num_transmitters": num_tx,
                "real_centers": matched_targets.cpu().numpy().tolist(),
                "predicted_centers": matched_predictions.cpu().numpy().tolist(),
                "loss": loss.item(),
                "euclidean_mse": euclidean_mse.item(),
                "amortized_mse": amortized_mse.item(),
                "mape": mape,
                "confidence_accuracy": torch.sum(pred_existence == true_existence).item() / max_tx
            }

            batch_results.append(data_log)

        # Compute averages
        avg_loss = batch_loss / batch_size
        avg_euclidean_mse = batch_euclidian_mse / batch_size
        avg_amortized_mse = batch_amortized_mse / batch_size
        avg_overall_mape = sum(all_mapes) / len(all_mapes) if all_mapes else 0.0
        avg_confidence_accuracy = correct_confidence_predictions / total_confidence_predictions if total_confidence_predictions > 0 else 0.0

        # Compute average MAPE by transmitter count
        avg_mape_by_count = {}
        for tx_count_key, mapes in mape_by_count.items():
            avg_mape_by_count[tx_count_key] = sum(mapes) / len(mapes) if mapes else 0.0

        # Compute average per-transmitter MAPE
        avg_mape_per_tx = []
        for tx_idx in range(4):
            if all_mapes_per_tx[tx_idx]:
                avg_mape_per_tx.append(sum(all_mapes_per_tx[tx_idx]) / len(all_mapes_per_tx[tx_idx]))
            else:
                avg_mape_per_tx.append(0.0)

        # Build MAPE dict for logging
        mape_dict = {
            "overall": avg_overall_mape,
            "per_tx": avg_mape_per_tx,
            "by_count": avg_mape_by_count
        }

        return avg_loss, (avg_euclidean_mse, avg_amortized_mse), batch_results, mape_dict, avg_confidence_accuracy
