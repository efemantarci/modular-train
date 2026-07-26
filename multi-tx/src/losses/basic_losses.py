import torch


class MSE():
    def __init__(self):
        self.loss = torch.nn.MSELoss()

    def __call__(self, y_pred, y_true):
        return self.loss(y_pred, y_true)


class SmoothL1Loss(MSE):
    def __init__(self):
        self.loss = torch.nn.SmoothL1Loss()


class SortedMSE():
    def __init__(self):
        self.loss = torch.nn.MSELoss()

    def __call__(self, y_pred, y_true):
        # Check for NaN/Inf before processing
        if torch.isnan(y_pred).any() or torch.isinf(y_pred).any():
            print(f"Warning: NaN/Inf in y_pred: {y_pred}")
            return torch.tensor(float('nan'), requires_grad=True)

        if torch.isnan(y_true).any() or torch.isinf(y_true).any():
            print(f"Warning: NaN/Inf in y_true: {y_true}")
            return torch.tensor(float('nan'), requires_grad=True)

        # Sort both predictions and targets in ascending order
        y_pred_sorted = torch.sort(y_pred, dim=-1)[0]
        y_true_sorted = torch.sort(y_true, dim=-1)[0]

        loss_val = self.loss(y_pred_sorted, y_true_sorted)

        if torch.isnan(loss_val):
            print(f"NaN loss detected!")
            print(f"y_pred_sorted: {y_pred_sorted}")
            print(f"y_true_sorted: {y_true_sorted}")

        return loss_val


class SortedMAE():
    def __init__(self):
        self.loss = torch.nn.L1Loss()

    def __call__(self, y_pred, y_true):
        # Sort both predictions and targets in ascending order
        y_pred_sorted = torch.sort(y_pred, dim=-1)[0]
        y_true_sorted = torch.sort(y_true, dim=-1)[0]

        return self.loss(y_pred_sorted, y_true_sorted)


class OrderInvariantMSE():
    """
    Order-invariant MSE loss for n-element predictions using Hungarian algorithm.
    Finds the optimal assignment between predicted and true values that minimizes MSE.
    Works for any number of transmitters (2, 3, 4, ..., n).
    """
    def __init__(self):
        self.loss = torch.nn.MSELoss()

    def __call__(self, y_pred, y_true):
        from scipy.optimize import linear_sum_assignment

        if y_pred.dim() == 1:
            y_pred = y_pred.unsqueeze(0)
        if y_true.dim() == 1:
            y_true = y_true.unsqueeze(0)

        batch_size = y_pred.shape[0]
        n_items = y_pred.shape[1]

        total_loss = 0.0

        for b in range(batch_size):
            pred_b = y_pred[b]  # [n_items]
            true_b = y_true[b]  # [n_items]

            # Create cost matrix for Hungarian algorithm
            # cost[i,j] = (pred[i] - true[j])^2
            pred_expanded = pred_b.unsqueeze(1)  # [n_items, 1]
            true_expanded = true_b.unsqueeze(0)  # [1, n_items]
            cost_matrix = (pred_expanded - true_expanded) ** 2  # [n_items, n_items]

            # Use Hungarian algorithm to find optimal assignment
            cost_np = cost_matrix.detach().cpu().numpy()
            row_ind, col_ind = linear_sum_assignment(cost_np)

            # Calculate loss for optimal assignment
            optimal_loss = cost_matrix[row_ind, col_ind].sum()
            total_loss += optimal_loss

        return total_loss / batch_size


class OrderInvariantSmoothL1(OrderInvariantMSE):
    """
    Order-invariant SmoothL1 loss for n-element predictions using Hungarian algorithm.
    Finds the optimal assignment between predicted and true values that minimizes SmoothL1Loss.
    Works for any number of transmitters (2, 3, 4, ..., n).
    """
    def __init__(self):
        self.loss = torch.nn.SmoothL1Loss()
