import torch
import torch.nn as nn
from .utils import match_points


class MSEMinRaw():
    def __init__(self, normalization_factor = 1):
        self.loss = torch.nn.MSELoss(reduction="none")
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
            denormalized_pred = pred_points[batch_index] * self.normalization_factor
            denormalized_target = target_points[batch_index] * self.normalization_factor
            # Matching with denormalized points. Actually I don't know if this is needed
            row_index, col_index = match_points(denormalized_pred, denormalized_target)
            
            matched_pred = pred_points[batch_index][row_index]
            matched_target = target_points[batch_index][col_index]
            matched_pred = matched_pred.view(-1)
            matched_target = matched_target.view(-1)
            batch_loss = self.loss(matched_pred, matched_target).mean()
            total_loss += batch_loss

        return total_loss / batch_size
    

class MatchedDistance():
    def __init__(self, normalization_factor = 1):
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
            denormalized_pred = pred_points[batch_index] * self.normalization_factor
            denormalized_target = target_points[batch_index] * self.normalization_factor
            # Matching with denormalized points. Actually I don't know if this is needed
            row_index, col_index = match_points(denormalized_pred, denormalized_target)
            
            matched_pred = pred_points[batch_index][row_index]
            matched_target = target_points[batch_index][col_index]

            
            batch_loss = torch.mean(torch.linalg.norm(matched_pred - matched_target, dim=1))
            total_loss += batch_loss

        return total_loss / batch_size


class MatchedDistanceMAE():
    def __init__(self, normalization_factor = 1):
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
            denormalized_pred = pred_points[batch_index] * self.normalization_factor
            denormalized_target = target_points[batch_index] * self.normalization_factor
            # Matching with denormalized points. Actually I don't know if this is needed
            row_index, col_index = match_points(denormalized_pred, denormalized_target)
            
            matched_pred = pred_points[batch_index][row_index]
            matched_target = target_points[batch_index][col_index]

            
            l1_distances = torch.sum(torch.abs(matched_pred - matched_target), dim=1)
            batch_loss = torch.mean(l1_distances)
            total_loss += batch_loss

        return total_loss / batch_size
    

class MatchedDistanceSquared():
    def __init__(self, normalization_factor = 1):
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
            denormalized_pred = pred_points[batch_index] * self.normalization_factor
            denormalized_target = target_points[batch_index] * self.normalization_factor
            # Matching with denormalized points. Actually I don't know if this is needed
            row_index, col_index = match_points(denormalized_pred, denormalized_target)
            
            matched_pred = pred_points[batch_index][row_index]
            matched_target = target_points[batch_index][col_index]

            
            batch_loss = torch.mean(torch.linalg.norm(matched_pred - matched_target, dim=1) ** 2)
            total_loss += batch_loss

        return total_loss / batch_size
    

class HuberMinDistance():
    # Huber loss with minimum of two losses
    def __init__(self, normalization_factor=1, delta=1.0):
        self.normalization_factor = normalization_factor
        self.delta = delta
        
    def __call__(self, y_pred, y_true):
        if y_pred.dim() == 1:
            y_pred = y_pred.unsqueeze(0)
        if y_true.dim() == 1:
            y_true = y_true.unsqueeze(0)

        batch_size = y_pred.shape[0]
        n_points = y_pred.shape[1] // 3

        pred_points = y_pred.view(batch_size, n_points, 3)
        target_points = y_true.view(batch_size, n_points, 3)

        total_loss = 0
        for batch_index in range(batch_size):
            denormalized_pred = pred_points[batch_index] * self.normalization_factor
            denormalized_target = target_points[batch_index] * self.normalization_factor
            row_index, col_index = match_points(denormalized_pred, denormalized_target)
            
            matched_pred = pred_points[batch_index][row_index]
            matched_target = target_points[batch_index][col_index]
            
            # Huber loss implementation
            diff = torch.mean(matched_pred - matched_target)
            abs_diff = torch.abs(diff)
            quadratic = torch.min(abs_diff, torch.tensor(self.delta, device=diff.device))
            linear = abs_diff - quadratic
            batch_loss = (0.5 * quadratic.pow(2) + self.delta * linear).mean()
            total_loss += batch_loss

        return total_loss / batch_size

class MSEMin():
    def __init__(self):
        self.loss = torch.nn.MSELoss(reduction="none")
    def __call__(self, y_pred, y_true):
        if y_pred.dim() == 1:
            y_pred = y_pred.unsqueeze(0)
        if y_true.dim() == 1:
            y_true = y_true.unsqueeze(0)

        dir1_true = y_true[:, :3]  # normalized x1,y1,z1
        dir2_true = y_true[:, 3:6]
        dist1_true = y_true[:, 6]
        dist2_true = y_true[:, 7]
        dir1_pred = y_pred[:, :3]
        dir2_pred = y_pred[:, 3:6]
        dist1_pred = y_pred[:, 6]
        dist2_pred = y_pred[:, 7]
        loss1 = self.loss(torch.cat((dir1_pred, dir2_pred, dist1_pred.unsqueeze(1), dist2_pred.unsqueeze(1)), dim=1),
                  torch.cat((dir1_true, dir2_true, dist1_true.unsqueeze(1), dist2_true.unsqueeze(1)), dim=1))
        loss2 = self.loss(torch.cat((dir2_pred, dir1_pred, dist1_pred.unsqueeze(1), dist2_pred.unsqueeze(1)), dim=1),
                  torch.cat((dir2_true, dir1_true, dist1_true.unsqueeze(1), dist2_true.unsqueeze(1)), dim=1))
        return torch.min(loss1.mean(dim=1), loss2.mean(dim=1)).mean()


class MSEMean():
    def __init__(self):
        self.loss = torch.nn.MSELoss(reduction="none")
    def __call__(self, y_pred, y_true):
        if y_pred.dim() == 1:
            y_pred = y_pred.unsqueeze(0)
        if y_true.dim() == 1:
            y_true = y_true.unsqueeze(0)

        dir1_true = y_true[:, :3]   # normalized x1,y1,z1
        dir2_true = y_true[:, 3:6]
        dist1_true = y_true[:, 6]
        dist2_true = y_true[:, 7]
        dir1_pred = y_pred[:, :3]
        dir2_pred = y_pred[:, 3:6]
        dist1_pred = y_pred[:, 6]
        dist2_pred = y_pred[:, 7]
        loss1 = self.loss(torch.cat((dir1_pred, dir2_pred, dist1_pred.unsqueeze(1), dist2_pred.unsqueeze(1)), dim=1),
                  torch.cat((dir1_true, dir2_true, dist1_true.unsqueeze(1), dist2_true.unsqueeze(1)), dim=1))
        loss2 = self.loss(torch.cat((dir2_pred, dir1_pred, dist1_pred.unsqueeze(1), dist2_pred.unsqueeze(1)), dim=1),
                  torch.cat((dir2_true, dir1_true, dist1_true.unsqueeze(1), dist2_true.unsqueeze(1)), dim=1))
        # Add these two losses and take the mean
        return (loss1.mean(dim=1) + loss2.mean(dim=1)).mean()
    
class HuberMinRaw():
    # Huber loss with minimum of two losses
    def __init__(self, normalization_factor=1, delta=1.0):
        self.normalization_factor = normalization_factor
        self.delta = delta
        
    def __call__(self, y_pred, y_true):
        if y_pred.dim() == 1:
            y_pred = y_pred.unsqueeze(0)
        if y_true.dim() == 1:
            y_true = y_true.unsqueeze(0)

        batch_size = y_pred.shape[0]
        
        # Safety check: ensure tensors can be properly reshaped
        if y_pred.shape[1] % 3 != 0 or y_true.shape[1] % 3 != 0:
            # Direct element-wise Huber loss if shapes don't align for 3D points
            diff = y_pred - y_true
            abs_diff = torch.abs(diff)
            quadratic = torch.min(abs_diff, torch.tensor(self.delta, device=y_pred.device))
            linear = abs_diff - quadratic
            return (0.5 * quadratic.pow(2) + self.delta * linear).mean()
            
        n_points = y_pred.shape[1] // 3

        # Reshaping for matching
        try:
            pred_points = y_pred.view(batch_size, n_points, 3)
            target_points = y_true.view(batch_size, n_points, 3)
        except RuntimeError:
            # Fallback to direct loss calculation if reshaping fails
            diff = y_pred - y_true
            abs_diff = torch.abs(diff)
            quadratic = torch.min(abs_diff, torch.tensor(self.delta, device=y_pred.device))
            linear = abs_diff - quadratic
            return (0.5 * quadratic.pow(2) + self.delta * linear).mean()

        total_loss = 0
        for batch_index in range(batch_size):
            denormalized_pred = pred_points[batch_index] * self.normalization_factor
            denormalized_target = target_points[batch_index] * self.normalization_factor
            row_index, col_index = match_points(denormalized_pred, denormalized_target)
            
            matched_pred = pred_points[batch_index][row_index].view(-1)
            matched_target = target_points[batch_index][col_index].view(-1)
            
            # Huber loss implementation
            diff = matched_pred - matched_target
            abs_diff = torch.abs(diff)
            quadratic = torch.min(abs_diff, torch.tensor(self.delta, device=diff.device))
            linear = abs_diff - quadratic
            batch_loss = (0.5 * quadratic.pow(2) + self.delta * linear).mean()
            total_loss += batch_loss

        return total_loss / batch_size


class CosineLoss():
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
            denormalized_pred = pred_points[batch_index]
            denormalized_target = target_points[batch_index]
            row_index, col_index = match_points(denormalized_pred, denormalized_target)
            
            matched_pred = pred_points[batch_index][row_index]
            matched_target = target_points[batch_index][col_index]
            
            dot_product = torch.sum(matched_pred * matched_target, dim=1)
            dot_product = torch.clamp(dot_product, -1, 1)
            angles = torch.acos(dot_product)
            batch_loss = torch.mean(angles)
            total_loss += batch_loss

        return total_loss / batch_size


class CosineMin():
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
            denormalized_pred = pred_points[batch_index]
            denormalized_target = target_points[batch_index]
            row_index, col_index = match_points(denormalized_pred, denormalized_target)
            
            matched_pred = pred_points[batch_index][row_index]
            matched_target = target_points[batch_index][col_index]

            matched_pred = matched_pred / matched_pred.norm(dim=1, keepdim=True)
            matched_target = matched_target / matched_target.norm(dim=1, keepdim=True)
            
            dot_product = torch.sum(matched_pred * matched_target, dim=1)
            dot_product = torch.clamp(dot_product, -1, 1)
            angles = torch.acos(dot_product)
            batch_loss = torch.mean(angles)
            total_loss += batch_loss

        return total_loss / batch_size

import torch
import torch.nn as nn
from geomloss import SamplesLoss


