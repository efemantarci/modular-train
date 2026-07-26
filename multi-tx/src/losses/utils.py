import torch
from scipy.optimize import linear_sum_assignment


def match_points(pred_points, target_points):
    """
    Optimal point matching with Hungarian matching
    """
    cost_matrix = torch.cdist(pred_points, target_points, p=2)  # Euclidean distance
    row_ind, col_ind = linear_sum_assignment(cost_matrix.cpu().detach().numpy())
    return row_ind, col_ind
