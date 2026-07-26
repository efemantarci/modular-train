# Multi-Head System Architecture Summary

## Overview

The multi-head system enables a single DETR model to predict multiple properties of transmitters simultaneously using auxiliary supervision from K-means clustering and hit count statistics.

## Key Components

### 1. Dataset: `PreprocessedHEALPixKMeansDataset`
- **Input**: HEALPix maps from individual H5 files + consolidated K-means H5 file
- **Output**: Dictionary of targets for each head
- **Features**: Data augmentation preserves all target types

### 2. Model: `TemporalDETRHEALPixMultiHead`
- **Shared Encoder**: Spherical CNN + DETR decoder (rotation equivariant)
- **Multiple Heads**: 5 separate prediction heads for different properties
- **Output**: Dictionary of predictions `{'tx_positions': [...], 'hit_counts': [...], ...}`

### 3. Loss: `MultiHeadLoss`
- **Critical Feature**: Performs matching ONCE, applies to ALL heads
- **Prevents**: Inconsistent query-target assignments across heads
- **Configurable**: Weights, loss types, and matching key

### 4. Tester: `MultiHeadTester`
- **Evaluation**: Comprehensive metrics for each head
- **Matching**: Uses same consistent matching logic as loss
- **Output**: Dictionary of metrics for W&B logging

### 5. Trainer: `modular_trainer_multihead.py`
- **Dedicated**: Specifically for multi-head models
- **Handles**: Dictionary I/O, individual head loss logging
- **Backward Compatible**: Original trainer untouched

## Critical Fix: Consistent Matching

### The Problem

**Original Issue:** Each head performed matching independently:
```python
# Position head matches:
Query 0 → Transmitter 1
Query 1 → Transmitter 0

# Direction head matches:
Query 0 → Transmitter 0  # ❌ INCONSISTENT!
Query 1 → Transmitter 1
```

This violates the fundamental DETR assumption: **Each query predicts ALL properties of ONE object**.

### The Solution

**Fixed Approach:** Match once, apply to all:

```python
# Step 1: Perform matching ONCE based on positions
matching_indices = hungarian_match(pred_positions, target_positions)
# Result: Query 0 → TX1, Query 1 → TX0

# Step 2: Apply SAME matching to ALL heads
position_loss = loss(pred_pos[indices], target_pos[indices])
direction_loss = loss(pred_dir[indices], target_dir[indices])  # ✓ Same matching
distance_loss = loss(pred_dist[indices], target_dist[indices])  # ✓ Same matching
hit_count_loss = loss(pred_hits[indices], target_hits[indices]) # ✓ Same matching
```

### Implementation

```python
class MultiHeadLoss:
    def __call__(self, predictions, targets):
        # Step 1: Match ONCE
        if self.use_matching:
            matching_indices = self._perform_matching(predictions, targets)

        # Step 2: Compute all losses with SAME indices
        losses = {}
        if 'tx_positions' in predictions:
            losses['tx_positions'] = self._compute_position_loss_with_indices(
                predictions['tx_positions'],
                targets['tx_positions'],
                matching_indices  # ← Same indices!
            )

        if 'tx_directions' in predictions:
            losses['tx_directions'] = self._compute_direction_loss_with_indices(
                predictions['tx_directions'],
                targets['tx_directions'],
                matching_indices  # ← Same indices!
            )

        # ... same for all other heads

        losses['total'] = weighted_sum(losses)
        return losses
```

## Configuration

### Basic (Recommended)

```yaml
# multihead_kmeans_simple.yaml
model:
  class: models.TemporalDETRHEALPixMultiHead
  args:
    prediction_heads:
      tx_positions: True
      kmeans_directions: True
      hit_counts: True

loss:
  class: losses.MultiHeadLoss
  args:
    matching_key: "tx_positions"  # Match based on positions
    loss_weights:
      tx_positions: 1.0
      kmeans_directions: 0.3
      hit_counts: 0.1
```

### Advanced (All Heads)

```yaml
# multihead_kmeans_full.yaml
model:
  args:
    prediction_heads:
      tx_positions: True
      tx_directions: True
      tx_distances: True
      kmeans_directions: True
      hit_counts: True

loss:
  args:
    matching_key: "tx_positions"
    loss_weights:
      tx_positions: 1.0
      tx_directions: 0.5
      tx_distances: 0.3
      kmeans_directions: 0.2
      hit_counts: 0.1
```

### Factorized (Direction + Distance)

```yaml
# multihead_kmeans_factorized.yaml
model:
  args:
    prediction_heads:
      tx_directions: True
      tx_distances: True
      kmeans_directions: True
      hit_counts: True

loss:
  args:
    matching_key: "tx_directions"  # Match based on directions (not positions)
    loss_weights:
      tx_directions: 1.0
      tx_distances: 1.0
      kmeans_directions: 0.3
      hit_counts: 0.1
```

## Data Flow

```
HEALPix Maps [B, T, npix]
        ↓
    Shared Encoder (Spherical CNN + Transformer)
        ↓
    DETR Queries [B, num_queries, hidden_dim]
        ↓
    ┌─────────┬──────────┬──────────┬───────────┬──────────┐
    │Position │Direction │ Distance │  K-means  │Hit Count │
    │  Head   │   Head   │   Head   │   Head    │   Head   │
    └─────────┴──────────┴──────────┴───────────┴──────────┘
        ↓
    Predictions Dict
    {'tx_positions': [B, 6], 'tx_directions': [B, 6], ...}
        ↓
    MultiHeadLoss (Match ONCE, compute all losses)
        ↓
    {'total': loss, 'tx_positions': pos_loss, ...}
```

## Training Workflow

```bash
# 1. Generate K-means targets
python kmeans.py

# 2. Train with multi-head trainer
python src/modular_trainer_multihead.py --config-name multihead_kmeans_simple

# 3. Monitor W&B for metrics:
#    - val_loss (total weighted loss)
#    - pos_matched_mse, pos_mape (position metrics)
#    - dir_angular_error (direction metrics)
#    - dist_mae, dist_rmse (distance metrics)
#    - kmeans_angular_error (k-means metrics)
#    - hitcount_mae, hitcount_rmse (hit count metrics)
```

## Why This Works

### 1. Multi-Task Learning
- Shared encoder learns richer representations from multiple related tasks
- Position, direction, and distance are correlated → helps learning

### 2. Auxiliary Supervision
- K-means provides approximate cluster centers (rough guidance)
- Hit counts indicate relative importance of transmitters
- Both guide the model without requiring perfect accuracy

### 3. Consistent Matching
- Ensures each query is semantically consistent across all heads
- Prevents contradictory assignments that confuse training
- Maintains DETR's set prediction invariance

## Verification

To verify consistent matching is working:

```python
# In your training code, add logging:
print("Matching indices (first batch):", matching_indices[0])
# Output: (array([0, 1]), array([1, 0]))  # Query 0 → TX1, Query 1 → TX0

# This same matching applies to ALL heads for this batch
```

## Performance Expectations

Based on multi-task learning theory:

- **Best case**: 10-30% improvement over single-task (positions only)
- **Typical case**: 5-15% improvement with well-tuned weights
- **Worst case**: No improvement if auxiliary tasks are noisy or irrelevant

**Key**: Start with simple config, monitor individual head metrics, adjust weights.

## Summary

The multi-head system provides:
1. ✅ **Flexibility**: Enable/disable heads as needed
2. ✅ **Consistency**: Single matching ensures semantic coherence
3. ✅ **Modularity**: Separate trainer, no changes to existing code
4. ✅ **Monitoring**: Comprehensive metrics for all prediction heads
5. ✅ **Auxiliary Learning**: K-means and hit counts guide position learning

**Critical takeaway**: Matching ONCE and applying to ALL heads is essential for correct multi-head DETR training.
