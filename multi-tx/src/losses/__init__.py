from .basic_losses import (
    MSE, SmoothL1Loss, SortedMSE, SortedMAE,
    OrderInvariantMSE, OrderInvariantSmoothL1
)
from .matched_losses import (
    MSEMinRaw, MatchedDistance, MatchedDistanceMAE, MatchedDistanceSquared,
    HuberMinDistance, MSEMin, MSEMean, HuberMinRaw, CosineLoss, CosineMin
)
from .chamfer_losses import ChamferLoss, ChamferL2, MaskedChamferLoss, ConfidenceChamferLoss, PerTXBalancedConfidenceChamferLoss, DETRClassChamferLoss, StableDisentangledChamferLoss
from .specialized_losses import (
    MSEMax, DistanceAwareLoss,
    MatchedCenterDistanceLoss, MatchedCenterThenDistanceLoss, GeomLossSinkhorn
)
from .sinkhorn_losses import (
    SinkhornLoss, SinkhornMatchingLoss, SinkhornChamferLoss, SinkhornChamferLossFlexible, SinkhornConfidenceLoss
)
from .multihead_losses import MultiHeadLoss
from .utils import match_points

__all__ = [
    # Basic losses
    'MSE', 'SmoothL1Loss', 'SortedMSE', 'SortedMAE',
    'OrderInvariantMSE', 'OrderInvariantSmoothL1',
    # Matched losses
    'MSEMinRaw', 'MatchedDistance', 'MatchedDistanceMAE', 'MatchedDistanceSquared',
    'HuberMinDistance', 'MSEMin', 'MSEMean', 'HuberMinRaw', 'CosineLoss', 'CosineMin',
    # Chamfer losses
    'ChamferLoss', 'ChamferL2', 'MaskedChamferLoss', 'ConfidenceChamferLoss', 'PerTXBalancedConfidenceChamferLoss', 'DETRClassChamferLoss', 'StableDisentangledChamferLoss',
    # Specialized losses
    'MSEMax', 'DistanceAwareLoss',
    'MatchedCenterDistanceLoss', 'MatchedCenterThenDistanceLoss', 'GeomLossSinkhorn',
    # Sinkhorn losses
    'SinkhornLoss', 'SinkhornMatchingLoss', 'SinkhornChamferLoss', 'SinkhornChamferLossFlexible', 'SinkhornConfidenceLoss',
    # Multi-head losses
    'MultiHeadLoss',
    # Heatmap losses
    'heatmaps_to_coords', 'MatchedHeatmapLoss', 'MSEHeatmap', 'BCEHeatmap',
    'HEALPixProbabilityMapLoss', 'HEALPixWeightedMSE',
    # Utils
    'match_points',
]
