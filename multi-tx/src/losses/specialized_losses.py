import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from .utils import match_points


try:
    from geomloss import SamplesLoss
    HAS_GEOMLOSS = True
except ImportError:
    HAS_GEOMLOSS = False

class GeomLossSinkhorn:
    """
    Computes the Sinkhorn divergence between two sets of points using GeomLoss.

    This loss provides a differentiable approximation of the Earth Mover's Distance (EMD),
    often leading to better results than Chamfer distance for point cloud comparison
    by considering the global structure and providing smoother gradients.

    Args:
        p (int): Power of the Euclidean distance cost function (usually p=2 for squared Euclidean).
                 Defaults to 2.
        blur (float): The Sinkhorn regularization strength (ε). Smaller values approximate EMD
                      more closely but are slower and potentially less stable. Larger values
                      lead to faster, stabler computations but a coarser approximation.
                      A good starting point is often around 0.01 to 0.1. Defaults to 0.05.
        scaling (float): Scaling parameter for the Sinkhorn iterations. Affects convergence
                         speed and stability. The default (0.7) is often robust. Defaults to 0.7.
        backend (str): Computation backend ('auto', 'pytorch', 'keops'). 'keops' can be faster
                       for very large point clouds if installed, otherwise 'pytorch' or 'auto'.
                       Defaults to "auto".
        normalization_factor (float): Optional factor to scale the coordinates before computing
                                      the loss, similar to the ChamferLoss implementation.
                                      Defaults to 1.0 (no scaling).
    """
    def __init__(self, p=2, blur=0.05, scaling=0.7, backend="auto", normalization_factor=1.0):
        self.p = p
        self.blur = blur
        self.scaling = scaling
        self.backend = backend
        self.normalization_factor = normalization_factor

        # Instantiate the geomloss SamplesLoss for Sinkhorn divergence
        self.sinkhorn_loss = SamplesLoss(
            loss="sinkhorn",    # Use Sinkhorn divergence
            p=self.p,           # Cost function exponent (usually 2)
            blur=self.blur,     # Regularization strength (epsilon)
            scaling=self.scaling, # Sinkhorn scaling parameter
            backend=self.backend # Computation backend
        )
        # Optional: Print configuration for verification
        # print(f"Initialized GeomLoss Sinkhorn: p={p}, blur={blur}, scaling={scaling}, backend={backend}, norm_factor={normalization_factor}")

    def __call__(self, y_pred, y_true):
        # Ensure inputs are at least 2D (have a batch dimension)
        if y_pred.dim() == 1:
            y_pred = y_pred.unsqueeze(0)
        if y_true.dim() == 1:
            y_true = y_true.unsqueeze(0)

        batch_size = y_pred.shape[0]
        output_dim = y_pred.shape[1]

        # Infer the number of points (assuming last dimension is 3 for x,y,z)
        if output_dim % 3 != 0:
            raise ValueError(f"Input dimension ({output_dim}) must be divisible by 3.")
        n_points = output_dim // 3

        # Reshape to (Batch, N_points, 3) - required by SamplesLoss
        pred_points = y_pred.view(batch_size, n_points, 3)
        target_points = y_true.view(batch_size, n_points, 3)

        # Apply optional normalization factor to coordinates
        if self.normalization_factor != 1.0:
             pred_points = pred_points * self.normalization_factor
             target_points = target_points * self.normalization_factor

        # Calculate Sinkhorn divergence using geomloss
        # SamplesLoss handles batching automatically when input is (B, N, D)
        # It returns a tensor of losses, one for each item in the batch, shape (B,)
        loss_values_per_sample = self.sinkhorn_loss(pred_points, target_points)

        # Compute the mean loss over the batch
        final_loss = loss_values_per_sample.mean()

        return final_loss


class MSEMax():
    def __init__(self):
        self.loss = torch.nn.MSELoss()
    def __call__(self, y_pred, y_true):
        loss1 = self.loss(y_pred, y_true)
        first = y_true[:3]
        second = y_true[3:]
        y_true_reversed = torch.cat((second, first))
        loss2 = self.loss(y_pred, y_true_reversed)
        return max(loss1, loss2)

class DistanceAwareLoss():
    def __init__(self, ordering_penalty=0.1):
        self.ordering_penalty = ordering_penalty

    def __call__(self, y_pred, y_true):
        if y_pred.dim() == 1:
            y_pred = y_pred.unsqueeze(0)
        if y_true.dim() == 1:
            y_true = y_true.unsqueeze(0)

        # Split predictions
        dir1_true = y_true[:, :3]   # normalized x1,y1,z1
        dir2_true = y_true[:, 3:6]  # normalized x2,y2,z2
        dist1_true = y_true[:, 6]   # distance scalar 1
        dist2_true = y_true[:, 7]   # distance scalar 2

        dir1_pred = y_pred[:, :3]
        dir2_pred = y_pred[:, 3:6]
        dist1_pred = y_pred[:, 6]
        dist2_pred = y_pred[:, 7]

        # Normalize predicted directions
        dir1_pred = dir1_pred / dir1_pred.norm(dim=1, keepdim=True)
        dir2_pred = dir2_pred / dir2_pred.norm(dim=1, keepdim=True)

        # Direction loss using dot product between unit vectors
        dir_loss1 = 1 - torch.sum(dir1_true * dir1_pred, dim=1)
        dir_loss2 = 1 - torch.sum(dir2_true * dir2_pred, dim=1)

        # Distance loss
        dist_loss = torch.mean((dist1_true - dist1_pred)**2 + 
                               (dist2_true - dist2_pred)**2)

        # Ordering penalty
        ordering_violation = torch.clamp(dist1_pred - dist2_pred, min=0)

        # Final loss
        return (torch.mean(dir_loss1 + dir_loss2) + 
                dist_loss + 
                self.ordering_penalty * torch.mean(ordering_violation))




class MatchedCenterDistanceLoss:
    """
    Loss function for factorized center-distance predictions.

    Computes loss on centers (directional) and distances (scalar) separately,
    with optimal matching using Hungarian algorithm.

    Loss = angular_loss(centers) + distance_loss(distances)

    where:
    - angular_loss: measures angular error between unit vectors (in radians)
    - distance_loss: MSE on scalar distances

    Args:
        normalization_factor (float): Factor to denormalize distances for loss computation
        angular_weight (float): Weight for angular loss component. Default: 1.0
        distance_weight (float): Weight for distance loss component. Default: 1.0
    """
    def __init__(self, normalization_factor=1, angular_weight=1.0, distance_weight=1.0):
        self.normalization_factor = normalization_factor
        self.angular_weight = angular_weight
        self.distance_weight = distance_weight

    def __call__(self, y_pred, y_true):
        if y_pred.dim() == 1:
            y_pred = y_pred.unsqueeze(0)
        if y_true.dim() == 1:
            y_true = y_true.unsqueeze(0)

        batch_size = y_pred.shape[0]
        n_points = y_pred.shape[1] // 4  # Each point has 4 values: cx, cy, cz, d

        # Reshape to [batch, n_points, 4]
        pred_points = y_pred.view(batch_size, n_points, 4)
        target_points = y_true.view(batch_size, n_points, 4)

        total_loss = 0

        for batch_index in range(batch_size):
            # Separate centers and distances
            pred_centers = pred_points[batch_index, :, :3]  # [n_points, 3]
            pred_distances = pred_points[batch_index, :, 3]  # [n_points]
            target_centers = target_points[batch_index, :, :3]  # [n_points, 3]
            target_distances = target_points[batch_index, :, 3]  # [n_points]

            # Reconstruct full positions for matching
            # (matching based on final positions, not just centers or distances)
            pred_positions = pred_centers * pred_distances.unsqueeze(1) * self.normalization_factor
            target_positions = target_centers * target_distances.unsqueeze(1) * self.normalization_factor

            # Use Hungarian algorithm to find optimal matching
            try:
                row_index, col_index = match_points(pred_positions, target_positions)
            except ValueError as e:
                # Save debug info to file
                import datetime
                debug_file = f"/tmp/loss_debug_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
                with open(debug_file, 'w') as f:
                    f.write(f"=== Hungarian matching failed at batch {batch_index} ===\n")
                    f.write(f"Error: {e}\n\n")
                    f.write(f"pred_centers:\n{pred_centers}\n\n")
                    f.write(f"pred_distances:\n{pred_distances}\n\n")
                    f.write(f"pred_positions:\n{pred_positions}\n\n")
                    f.write(f"target_centers:\n{target_centers}\n\n")
                    f.write(f"target_distances:\n{target_distances}\n\n")
                    f.write(f"target_positions:\n{target_positions}\n\n")
                    f.write(f"pred_positions has NaN: {torch.isnan(pred_positions).any()}\n")
                    f.write(f"pred_positions has Inf: {torch.isinf(pred_positions).any()}\n")
                    f.write(f"target_positions has NaN: {torch.isnan(target_positions).any()}\n")
                    f.write(f"target_positions has Inf: {torch.isinf(target_positions).any()}\n")
                print(f"\n!!! Debug info saved to {debug_file} !!!", flush=True)
                raise

            # Get matched predictions and targets
            matched_pred_centers = pred_centers[row_index]
            matched_target_centers = target_centers[col_index]
            matched_pred_distances = pred_distances[row_index]
            matched_target_distances = target_distances[col_index]

            # Angular loss: use angular distance between unit vectors
            # cos(angle) = dot product of unit vectors
            cos_similarity = torch.sum(matched_pred_centers * matched_target_centers, dim=1)
            cos_similarity = torch.clamp(cos_similarity, -1.0, 1.0)
            angular_distances = torch.acos(cos_similarity)  # In radians
            angular_loss = torch.mean(angular_distances)

            # Distance loss: MSE on distances
            distance_loss = torch.nn.functional.mse_loss(matched_pred_distances, matched_target_distances)

            # Combined loss
            batch_loss = self.angular_weight * angular_loss + self.distance_weight * distance_loss
            total_loss += batch_loss

        return total_loss / batch_size


class MatchedCenterThenDistanceLoss:
    """
    Loss function for factorized center-distance predictions.

    Strategy:
    1. Match transmitters based on normalized center directions (most important)
    2. Compute separate losses for centers and distances
    3. Combine with weights (centers weighted higher by default)

    Center loss: 1 - cosine_similarity (bounded, stable, range [0, 2])
    Distance loss: MSE or Huber loss on scalar distances

    Args:
        normalization_factor (float): Factor to denormalize distances for matching
        center_weight (float): Weight for center/direction loss. Default: 10.0
        distance_weight (float): Weight for distance loss. Default: 1.0
        use_huber (bool): Use Huber loss for distances (more robust). Default: False
        huber_delta (float): Delta parameter for Huber loss. Default: 1.0
    """
    def __init__(self, normalization_factor=1, center_weight=10.0, distance_weight=1.0,
                 use_huber=False, huber_delta=1.0):
        self.normalization_factor = normalization_factor
        self.center_weight = center_weight
        self.distance_weight = distance_weight
        self.use_huber = use_huber
        self.huber_delta = huber_delta

        if use_huber:
            self.distance_loss_fn = torch.nn.HuberLoss(delta=huber_delta)
        else:
            self.distance_loss_fn = torch.nn.MSELoss()

    def __call__(self, y_pred, y_true):
        if y_pred.dim() == 1:
            y_pred = y_pred.unsqueeze(0)
        if y_true.dim() == 1:
            y_true = y_true.unsqueeze(0)

        batch_size = y_pred.shape[0]
        n_points = y_pred.shape[1] // 4  # Each point has 4 values: cx, cy, cz, d

        # Reshape to [batch, n_points, 4]
        pred_points = y_pred.view(batch_size, n_points, 4)
        target_points = y_true.view(batch_size, n_points, 4)

        total_loss = 0

        for batch_index in range(batch_size):
            # Separate centers and distances
            pred_centers = pred_points[batch_index, :, :3]  # [n_points, 3]
            pred_distances = pred_points[batch_index, :, 3]  # [n_points]
            target_centers = target_points[batch_index, :, :3]  # [n_points, 3]
            target_distances = target_points[batch_index, :, 3]  # [n_points]

            # Match based on centers only (normalized direction)
            # Both pred_centers and target_centers should already be normalized
            # Use angular distance for matching cost
            cos_similarity_matrix = torch.matmul(pred_centers, target_centers.t())
            cos_similarity_matrix = torch.clamp(cos_similarity_matrix, -1.0, 1.0)

            # Cost matrix: angular distance (smaller is better)
            # Using 1 - cos_similarity as cost (range [0, 2])
            cost_matrix = 1.0 - cos_similarity_matrix

            # Hungarian matching
            cost_np = cost_matrix.detach().cpu().numpy()
            row_index, col_index = linear_sum_assignment(cost_np)

            # Get matched predictions and targets
            matched_pred_centers = pred_centers[row_index]
            matched_target_centers = target_centers[col_index]
            matched_pred_distances = pred_distances[row_index]
            matched_target_distances = target_distances[col_index]

            # Center loss: 1 - cosine similarity (stable, bounded)
            cos_sim = torch.sum(matched_pred_centers * matched_target_centers, dim=1)
            cos_sim = torch.clamp(cos_sim, -0.9999, 0.9999)  # Prevent edge cases
            center_loss = torch.mean(1.0 - cos_sim)  # Range [0, 2]

            # Distance loss: MSE or Huber
            distance_loss = self.distance_loss_fn(matched_pred_distances, matched_target_distances)

            # Combined weighted loss
            batch_loss = self.center_weight * center_loss + self.distance_weight * distance_loss
            total_loss += batch_loss

        return total_loss / batch_size