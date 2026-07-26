# Multi-Head Model Guide

This guide explains how to use the multi-head prediction system for transmitter localization.

## Overview

The multi-head system extends the base `TemporalDETRHEALPix` model to predict multiple targets simultaneously:

1. **tx_positions**: 3D Cartesian coordinates (num_queries × 3)
2. **tx_directions**: Unit vectors pointing to transmitters (num_queries × 3)
3. **tx_distances**: Scalar distances from origin (num_queries × 1)
4. **kmeans_directions**: K-means cluster centers from point cloud (num_queries × 3)
5. **hit_counts**: Number of hits per transmitter (num_queries × 1)

## Architecture

```
Input: HEALPix Maps [B, T, npix]
    ↓
Shared Encoder (Spherical CNN + DETR Decoder)
    ↓
Learned Queries [B, num_queries, hidden_dim]
    ↓
┌─────────────┬──────────────┬──────────────┬──────────────┬──────────────┐
│   Position  │  Direction   │   Distance   │    K-means   │  Hit Count   │
│     Head    │     Head     │     Head     │     Head     │     Head     │
└─────────────┴──────────────┴──────────────┴──────────────┴──────────────┘
```

**Key Benefits:**
- **Shared representations**: All heads benefit from the same learned features
- **Auxiliary supervision**: Multiple targets provide richer training signal
- **Flexible**: Enable/disable heads based on your needs
- **Multi-task learning**: Model learns better representations from multiple related tasks

## Files Created

### Core Components
1. **Dataset**: `src/datasets/preprocessed_healpix_kmeans_dataset.py`
   - `PreprocessedHEALPixKMeansDataset`: Combines HEALPix maps with K-means targets

2. **Model**: `src/models/temporal_detr_healpix_multihead.py`
   - `TemporalDETRHEALPixMultiHead`: Multi-head DETR architecture

3. **Loss**: `src/losses/multihead_losses.py`
   - `MultiHeadLoss`: Weighted combination of losses for each head

4. **Tester**: `src/testers/multihead_tester.py`
   - `MultiHeadTester`: Evaluation metrics for all prediction heads

### Configuration Files
1. **multihead_kmeans_full.yaml**: All heads enabled (kitchen sink approach)
2. **multihead_kmeans_simple.yaml**: Positions + K-means + hit counts (recommended)
3. **multihead_kmeans_factorized.yaml**: Separate direction/distance prediction

## Usage

### 1. Prepare K-means Dataset

First, run the K-means clustering script to generate auxiliary targets:

```bash
python kmeans.py
```

This creates `dataset_complete_v2.h5` containing:
- Normalized K-means cluster centers
- Hit counts per transmitter
- Ground truth positions, directions, and distances

### 2. Choose a Configuration

Start with the **simple** config for best results:

```bash
# Training with dedicated multi-head trainer
python src/modular_trainer_multihead.py --config-name multihead_kmeans_simple

# Or with SLURM
sbatch train.sh
```

**Important**: Use `modular_trainer_multihead.py` instead of `modular_trainer_regression.py` for multi-head models. The dedicated multi-head trainer properly handles:
- Dictionary outputs from multi-head models
- Dictionary losses from MultiHeadLoss
- Dictionary metrics from MultiHeadTester
- Logging of individual head losses during training

### 3. Configuration Options

#### Enable/Disable Prediction Heads

In your config, specify which heads to use:

```yaml
model:
  class: models.TemporalDETRHEALPixMultiHead
  args:
    prediction_heads:
      tx_positions: True        # Enable position prediction
      tx_directions: False      # Disable direction prediction
      kmeans_directions: True   # Enable K-means auxiliary head
      hit_counts: True          # Enable hit count auxiliary head
```

#### Adjust Loss Weights

Balance the contribution of each head:

```yaml
loss:
  class: losses.MultiHeadLoss
  args:
    loss_weights:
      tx_positions: 1.0         # Primary target (highest weight)
      kmeans_directions: 0.3    # Auxiliary (moderate weight)
      hit_counts: 0.1           # Auxiliary (low weight)
```

**Guidelines:**
- Set primary target weight to 1.0
- Use 0.1-0.5 for auxiliary supervision
- Set to 0.0 to disable a head in the loss (but still compute it)

#### Select Loss Types

Choose appropriate losses for each head type:

```yaml
loss:
  class: losses.MultiHeadLoss
  args:
    position_loss_type: "euclidean"  # Options: 'mse', 'l1', 'euclidean'
    direction_loss_type: "cosine"    # Options: 'cosine', 'mse'
    distance_loss_type: "mse"        # Options: 'mse', 'l1'
```

**Recommendations:**
- **Positions**: `euclidean` (direct distance in 3D)
- **Directions**: `cosine` (angular similarity)
- **Distances/Counts**: `mse` or `l1` (scalar regression)

### 4. Dataset Target Selection

Match the dataset targets to enabled model heads:

```yaml
train_dataset:
  class: datasets.PreprocessedHEALPixKMeansDataset
  args:
    return_targets:
      kmeans_directions: True   # Load if using kmeans_directions head
      hit_counts: True          # Load if using hit_counts head
      tx_positions: True        # Load if using tx_positions head
      tx_directions: False      # Don't load if not needed
      tx_distances: False       # Don't load if not needed
```

**Important**: Only load targets that you're actually using to save memory.

## Training Strategies

### Strategy 1: Auxiliary Supervision (Recommended)

Use K-means and hit counts as auxiliary supervision for position prediction:

```yaml
# Enable: positions (main) + kmeans + hit counts (auxiliary)
prediction_heads:
  tx_positions: True
  kmeans_directions: True
  hit_counts: True

loss_weights:
  tx_positions: 1.0       # Primary
  kmeans_directions: 0.3  # Auxiliary
  hit_counts: 0.1         # Auxiliary
```

**Why this works:**
- K-means provides approximate cluster centers (rough guidance)
- Hit counts indicate relative importance of transmitters
- Both help the model learn better position representations

### Strategy 2: Factorized Prediction

Separate direction and distance learning (like `FullDETRHEALPixCenterDistance`):

```yaml
# Enable: directions + distances + auxiliary
prediction_heads:
  tx_directions: True
  tx_distances: True
  kmeans_directions: True
  hit_counts: True

loss_weights:
  tx_directions: 1.0
  tx_distances: 1.0
  kmeans_directions: 0.3
  hit_counts: 0.1
```

**Reconstruction:**
```python
positions = predictions['tx_directions'] * predictions['tx_distances'].unsqueeze(-1)
```

### Strategy 3: Full Multi-Task

Predict everything (might help, might hurt - experiment!):

```yaml
prediction_heads:
  tx_positions: True
  tx_directions: True
  tx_distances: True
  kmeans_directions: True
  hit_counts: True

loss_weights:
  tx_positions: 1.0
  tx_directions: 0.5
  tx_distances: 0.3
  kmeans_directions: 0.2
  hit_counts: 0.1
```

## Evaluation Metrics

The `MultiHeadTester` computes separate metrics for each head:

### Position Metrics
- `pos_euclidean_mse`: MSE before matching
- `pos_matched_mse`: MSE after Hungarian matching
- `pos_mape`: Mean Absolute Percentage Error

### Direction Metrics
- `dir_angular_error`: Angular error in degrees
- `kmeans_angular_error`: Angular error for K-means predictions

### Scalar Metrics
- `dist_mae`: Distance prediction MAE
- `dist_rmse`: Distance prediction RMSE
- `hitcount_mae`: Hit count MAE
- `hitcount_rmse`: Hit count RMSE

All metrics are logged to W&B automatically.

## Example Results Interpretation

```python
# Wandb logs will show:
{
  'val_loss': 0.156,              # Total weighted loss
  'pos_euclidean_mse': 0.234,     # Position MSE (unmatched)
  'pos_matched_mse': 0.178,       # Position MSE (matched)
  'pos_mape': 8.5,                # Position MAPE %
  'dir_angular_error': 12.3,      # Direction error (degrees)
  'dist_mae': 0.089,              # Distance error
  'kmeans_angular_error': 15.7,   # K-means angular error
  'hitcount_mae': 23.4            # Hit count error
}
```

## Critical Implementation Details

### Consistent Matching Across Heads

**IMPORTANT**: The `MultiHeadLoss` performs Hungarian matching **ONCE** and applies those indices to **ALL** heads. This ensures consistency across predictions.

**Why this matters:**
- Each DETR query predicts ALL properties of a single transmitter
- If query 0 predicts transmitter 1's position, it must also predict transmitter 1's direction, distance, hit count, etc.
- Independent matching per head would cause inconsistencies

**Example (WRONG - old approach):**
```
Position matching: Query 0 → Transmitter 1, Query 1 → Transmitter 0
Direction matching: Query 0 → Transmitter 0, Query 1 → Transmitter 1
```
This is inconsistent! Query 0 can't predict both transmitters.

**Example (CORRECT - current approach):**
```
Perform matching ONCE based on positions:
  Query 0 → Transmitter 1, Query 1 → Transmitter 0

Apply same matching to ALL heads:
  - Position: Query 0 → TX1 position, Query 1 → TX0 position
  - Direction: Query 0 → TX1 direction, Query 1 → TX0 direction
  - Distance: Query 0 → TX1 distance, Query 1 → TX0 distance
  - Hit counts: Query 0 → TX1 hits, Query 1 → TX0 hits
```

**Configuration:**
Use the `matching_key` parameter to specify which prediction to use for matching:
```yaml
loss:
  args:
    matching_key: "tx_positions"  # Perform matching based on positions
```

Options:
- `"tx_positions"`: Match based on 3D position Euclidean distance (recommended for most cases)
- `"tx_directions"`: Match based on directional similarity (for factorized models)
- Any other prediction key in your model output

## Troubleshooting

### Issue: One head dominates training
**Solution**: Reduce weight of the dominating head in `loss_weights`

### Issue: Auxiliary heads not helping
**Solution**: Try different weight combinations, or disable unhelpful heads

### Issue: Model overfits quickly
**Solution**:
- Increase dropout
- Reduce hidden_dim
- Reduce number of enabled heads

### Issue: Loss doesn't decrease
**Solution**:
- Check that dataset return_targets matches model prediction_heads
- Verify loss_weights are not all zero
- Ensure normalization_factor is consistent

## Advanced: Custom Prediction Heads

To add a new prediction head:

1. **Add head to model** (`temporal_detr_healpix_multihead.py`):
```python
if self.prediction_heads.get('my_custom_head', False):
    self.custom_head = nn.Sequential(...)
```

2. **Add forward computation**:
```python
if self.prediction_heads.get('my_custom_head', False):
    predictions['my_custom_head'] = self.custom_head(decoded)
```

3. **Add loss computation** (`multihead_losses.py`):
```python
if 'my_custom_head' in predictions:
    loss = self._compute_custom_loss(predictions['my_custom_head'], ...)
    losses['my_custom_head'] = loss
    total_loss += self.loss_weights.get('my_custom_head', 0.0) * loss
```

4. **Add evaluation** (`multihead_tester.py`):
```python
if self.evaluate_heads.get('my_custom_head', False):
    metrics = self._compute_custom_metrics(...)
    sample_metrics['custom_metric'] = metrics
```

## Summary

The multi-head system provides a flexible framework for multi-task learning. Start with the **simple** configuration (positions + K-means + hit counts) and adjust based on your results.

**Quick Start:**
```bash
# First, generate K-means targets
python kmeans.py

# Then train with multi-head trainer
python src/modular_trainer_multihead.py --config-name multihead_kmeans_simple
```

**Monitor Training:**
Check W&B for all metrics - pay attention to both total loss and individual head metrics. The trainer logs:
- `val_loss`: Total weighted validation loss
- `pos_matched_mse`, `pos_mape`: Position prediction metrics
- `dir_angular_error`, `kmeans_angular_error`: Directional metrics
- `dist_mae`, `dist_rmse`: Distance metrics
- `hitcount_mae`, `hitcount_rmse`: Hit count metrics
- Individual head training losses (e.g., `train_tx_positions_loss`)

**Iterate:**
Experiment with different loss weights and enabled heads to find the best combination for your data.
