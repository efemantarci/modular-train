import torch
import torch.nn as nn

class StableDisentangledChamferLoss(nn.Module):
    """
    The 'Gold Standard' Loss for Spherical Regression.
    
    Why this is best:
    1. Tunneling Prevention: Forces the model to learn 'Radius=1' separately from 'Angle'.
       This prevents the model from predicting (0,0,0) when uncertain.
    2. Numerical Stability: Uses Chordal Distance instead of Cosine/Acos.
       It will never produce NaNs, even if vectors align perfectly.
    
    Args:
        radius_weight (float): How much to penalize altitude errors vs angle errors.
                               Default 1.0 is usually balanced.
        eps (float): Tiny value to prevent division by zero.
    """
    def __init__(self, radius_weight=1.0, eps=1e-8):
        super().__init__()
        self.radius_weight = radius_weight
        self.eps = eps

    def forward(self, pred, target):
        """
        Args:
            pred:   [Batch, Num_Queries * 3] or [Batch, Num_Queries, 3] (Cartesian x,y,z)
            target: [Batch, Num_Targets * 3] or [Batch, Num_Targets, 3] (Cartesian x,y,z)
        """
        # Handle flattened input [B, N*3] -> [B, N, 3]
        if pred.dim() == 2:
            pred = pred.view(pred.shape[0], -1, 3)
        if target.dim() == 2:
            target = target.view(target.shape[0], -1, 3)

        # 1. Decompose into Direction (Unit Vector) and Radius (Norm)
        # We clamp radius to epsilon to strictly avoid div-by-zero
        pred_r = torch.norm(pred, dim=-1, keepdim=True).clamp(min=self.eps)
        pred_dir = pred / pred_r
        
        target_r = torch.norm(target, dim=-1, keepdim=True).clamp(min=self.eps)
        target_dir = target / target_r
        
        # 2. Compute Pairwise Cost Matrix (Batch-wise Broadcasting)
        # We want to compare every prediction to every target.
        # Shapes: [B, N, 1, 3] vs [B, 1, M, 3]
        
        # A. Direction Cost (Chordal Distance on Sphere)
        # Formula: ||u - v||^2 = 2 - 2(u.v)
        # This behaves exactly like angular distance but is numerically safe.
        diff_dir = pred_dir.unsqueeze(2) - target_dir.unsqueeze(1)
        cost_dir = torch.sum(diff_dir ** 2, dim=-1) # Shape: [Batch, N, M]
        
        # B. Radius Cost (MSE)
        # Penalizes being off the surface (e.g. underground or in space)
        diff_r = pred_r.unsqueeze(2) - target_r.unsqueeze(1)
        cost_r = diff_r ** 2 
        
        # C. Combined Cost
        # Shape: [Batch, N, M]
        total_cost_matrix = cost_dir + (self.radius_weight * cost_r.squeeze(-1))
        
        # 3. Chamfer Matching
        # "For every prediction, what is the closest target?" (Precision)
        min_dist_pred, _ = torch.min(total_cost_matrix, dim=2) # [Batch, N]
        
        # "For every target, what is the closest prediction?" (Recall)
        min_dist_target, _ = torch.min(total_cost_matrix, dim=1) # [Batch, M]
        
        # 4. Final Average
        loss = torch.mean(min_dist_pred) + torch.mean(min_dist_target)
        
        return loss