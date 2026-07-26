# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a deep learning project for multi-transmitter localization using HEALPix spherical maps. The system predicts 3D positions of radio transmitters from temporal-spatial HEALPix data using transformer-based architectures (DETR variants).

## Project Structure

The codebase follows a modular architecture with separate packages for each component:

```
src/
├── models/              # Neural network architectures
│   ├── __init__.py
│   ├── positional_encoding.py
│   ├── temporal_3d_transformer.py
│   ├── simple_detr_healpix.py
│   ├── multi_value_detr_healpix.py
│   ├── full_detr_healpix.py
│   ├── full_detr_healpix_center_distance.py
│   ├── temporal_detr_healpix.py
│   ├── temporal_full_detr_healpix.py
│   └── spherical_unet.py
├── datasets/            # Dataset loaders
│   ├── __init__.py
│   ├── utils.py
│   ├── preprocessed_healpix_dataset.py
│   ├── preprocessed_healpix_distance_dataset.py
│   ├── preprocessed_healpix_sum_distance_dataset.py
│   ├── preprocessed_healpix_hitcount_dataset.py
│   ├── preprocessed_healpix_hitcount_dataset_sorted.py
│   ├── preprocessed_timeless_dataset.py
│   └── preprocessed_healpix_center_distance_dataset.py
├── losses/              # Loss functions
│   ├── __init__.py
│   ├── utils.py
│   ├── basic_losses.py
│   ├── matched_losses.py
│   ├── chamfer_losses.py
│   ├── specialized_losses.py
│   ├── sinkhorn.py               # Sinkhorn algorithm (PyKeOps-based)
│   ├── sinkhorn_losses.py        # Sinkhorn loss wrappers
│   └── heatmap_losses.py
├── testers/             # Testing and evaluation
│   ├── __init__.py
│   ├── healpixtesterwithindexes.py
│   ├── healpixcenterdistancetester.py
│   └── fixedhealpixtesterwithindexes.py
├── spherical.py         # Spherical convolution operations
├── modular_trainer_regression.py
└── modular_tester_regression.py
```

### Configuration

Models, datasets, losses, and testers are configured via YAML files in `configs/`. The format uses dot notation to reference classes:

```yaml
model:
  class: models.TemporalDETRHEALPix
  args:
    nside: 8
    time_bins: 20

dataset:
  class: datasets.PreprocessedHEALPixDataset
  args:
    path: /path/to/data

loss:
  class: losses.ChamferLoss

tester:
  class: testers.HEALPixTesterWithIndexes
```

The `instantiate_class()` function in the trainer/tester scripts dynamically imports and instantiates these classes.

## Running Commands

### Training
```bash
# Training with SLURM (recommended for cluster)
sbatch train.sh

# Direct training (requires config path argument)
python src/modular_trainer_regression.py
```

The training script uses Hydra configuration from `configs/` directory. Default config is loaded from `configs/config.yaml` or as specified.

### Testing
```bash
# Testing with SLURM
sbatch test.sh

# Direct testing
python src/modular_tester_regression.py
```

### Key Configuration Parameters
Training is configured via YAML files in `configs/`. Important parameters:
- `wandb_path`: Resume from W&B checkpoint (optional)
- `resume: true`: Resume training with optimizer state (otherwise just loads model weights)
- `epochs`, `batch_size`, `learning_rate`: Standard hyperparameters
- `normalization_factor`: Scales target coordinates (important for loss computation)

## Architecture Overview

### Data Flow
1. **Input**: HEALPix maps `[batch, time_bins, npix]` where `npix = 12 * nside^2`
2. **Processing**: Spherical CNNs → Transformer encoder/decoder → Coordinate predictions
3. **Output**: Flattened 3D coordinates `[batch, num_queries * 3]` or factorized `[batch, num_queries * 4]`

### Key Model Architectures

**TemporalDETRHEALPix** (Main Architecture):
- Per-timestep spherical CNN processing (rotation equivariant)
- Spatio-temporal positional encoding
- DETR decoder with learnable queries (one per transmitter)
- Supports multi-transmitter prediction with permutation invariance

**FullDETRHEALPix**:
- Adds Transformer encoder for richer feature processing
- BatchNorm after spherical convolutions

**FullDETRHEALPixCenterDistance**:
- Factorized prediction: unit vector (direction) + scalar distance
- Helps separate directional learning from distance estimation
- Uses LayerNorm instead of BatchNorm for stability

**SphericalUNet**:
- U-Net architecture for probability map prediction
- Encoder-decoder with skip connections
- Outputs per-pixel probabilities instead of coordinates

### Spherical Convolutions

The `spherical.py` module implements rotation-equivariant operations:
- `sphericalConv`: Convolution on HEALPix sphere (considers 8 neighbors + center)
- `sphericalDown`: Average pooling (reduces nside by 2)
- `sphericalUp`: Upsampling via repeat-interleave

These operations preserve HEALPix nested indexing structure and are critical for handling spherical geometry.

### Loss Functions

**Permutation-Invariant Losses** (in `losses/`):
- `MSEMinRaw`: Hungarian matching on 3D positions, then MSE
- `MatchedDistance`: Hungarian matching, then mean Euclidean distance
- `ChamferLoss`: Bidirectional nearest-neighbor distances
- `ChamferL2`: Chamfer distance on unit sphere (chord distance)
- `SphericalChamferLoss`: Angular distances on sphere
- `GeomLossSinkhorn`: Optimal transport loss (requires geomloss)

**Sinkhorn Losses** (Differentiable optimal transport):
- `SinkhornLoss`: Pure optimal transport distance (fully differentiable)
- `SinkhornMatchingLoss`: Sinkhorn matching + task-specific loss (MSE/L1/cosine)
- See `SINKHORN_INTEGRATION.md` for detailed usage guide

**Factorized Losses**:
- `MatchedCenterDistanceLoss`: Separate angular and distance losses
- `MatchedCenterThenDistanceLoss`: Match on centers first, then compute losses

**Heatmap Losses**:
- `MSEHeatmap`, `BCEHeatmap`: For probability map prediction
- `HEALPixWeightedMSE`: Weights foreground pixels higher

### Dataset Classes

Located in `src/datasets/`:

- **Base Dataset** (`preprocessed_healpix_dataset.py`):
  - `PreprocessedHEALPixDataset`: Base class loading HDF5 preprocessed maps
  - Supports data augmentation (equator/meridian flips)
  - Computes/loads normalization statistics from `metadata.json`

- **Specialized Datasets**:
  - `PreprocessedHEALPixCenterDistanceDataset`: Returns factorized `[cx, cy, cz, d]` format
  - `PreprocessedHEALPixDistanceDataset`: Returns only distances to origin
  - `PreprocessedHEALPixSumDistanceDataset`: Returns sum of all transmitter distances
  - `PreprocessedHEALPixHitCountDataset`: Returns hit count targets
  - `PreprocessedTimelessDataset`: Sums over time dimension

- **Utilities** (`utils.py`):
  - `compute_healpix_dataset_stats()`: Computes normalization statistics
  - `flip_equator()`, `flip_meridian()`: Data augmentation functions

### Modular Training Pipeline

The `modular_trainer_regression.py` uses Hydra for configuration:

1. **Configuration Loading**: Uses `@hydra.main` decorator
2. **Class Instantiation**: `instantiate_class()` dynamically loads model/loss/dataset classes from config strings
3. **W&B Integration**: Automatic checkpoint loading from `wandb_path`
4. **Training Loop**:
   - Mixed precision training (commented out but available)
   - Gradient clipping (configurable `gradient_clip_norm`)
   - Multiple LR schedulers: cosine, plateau, warm restarts
   - Early stopping based on validation loss
   - Best checkpoint saved as `ckpt_best.pth`

### Testing Pipeline

The `modular_tester_regression.py`:
- Downloads model from W&B run
- Updates config with test dataset path
- Computes three metrics: loss, euclidean_mse (direct order), amortized_mse (after matching)
- Saves detailed results to CSV with per-sample predictions

### Testers

Located in `src/testers/`:

- `HEALPixTesterWithIndexes` (`healpixtesterwithindexes.py`): Standard tester with Hungarian matching for evaluation
- `FixedHEALPixTesterWithIndexes` (`fixedhealpixtesterwithindexes.py`): Ensures consistent matching between metrics and saved results
- `HEALPixCenterDistanceTester` (`healpixcenterdistancetester.py`): For factorized models, computes angular error, distance error, and position error separately

## Adding New Components

### Adding a New Model
1. Create a new file in `src/models/` (e.g., `my_new_model.py`)
2. Import the model class in `src/models/__init__.py`
3. Add to `__all__` list in `__init__.py`
4. Reference in config as `models.MyNewModel`

### Adding a New Dataset
1. Create a new file in `src/datasets/` (e.g., `my_dataset.py`)
2. Import from base classes if needed: `from .preprocessed_healpix_dataset import PreprocessedHEALPixDataset`
3. Import in `src/datasets/__init__.py` and add to `__all__`
4. Reference in config as `datasets.MyDataset`

### Adding a New Loss Function
1. Determine category: basic, matched, chamfer, specialized, or heatmap
2. Add to appropriate file in `src/losses/` (or create new file)
3. Import in `src/losses/__init__.py` and add to `__all__`
4. Reference in config as `losses.MyLoss`

### Adding a New Tester
1. Create a new file in `src/testers/` (e.g., `my_tester.py`)
2. Import `match_points` from `losses` if needed for Hungarian matching
3. Import in `src/testers/__init__.py` and add to `__all__`
4. Reference in config as `testers.MyTester`

## Important Notes

### HEALPix Conventions
- Always use **nested indexing** (`nest=True`) when using pooling layers
- `nside` must be a power of 2 (typically 8, 16, 32)
- Number of pixels: `npix = 12 * nside^2`

### Normalization
- Coordinates are normalized during training by `normalization_factor`
- Loss computation typically uses normalized space
- Evaluation metrics use denormalized (actual) coordinates
- Dataset automatically computes mean/std from training data (stored in `metadata.json`)

### Matching Strategy
For multi-transmitter problems:
1. Use Hungarian algorithm (`scipy.optimize.linear_sum_assignment`) for optimal assignment
2. Match in denormalized space for correct distance-based costs
3. Apply same matching to both predictions and targets for all metrics
4. Factorized models can match on centers only (directional) or full positions

### Model Selection
- **Few transmitters (2-3)**: `TemporalDETRHEALPix` or `FullDETRHEALPix`
- **Need direction/distance separation**: `FullDETRHEALPixCenterDistance`
- **Probability map output**: `SphericalUNet`
- **Overfitting issues**: Reduce `hidden_dim`, increase `dropout`, use simpler architecture

### Loss Function Selection
- **Stable training**: `ChamferLoss` or `MatchedDistance` (Euclidean)
- **Spherical geometry**: `SphericalChamferLoss` or `CosineMin`
- **Optimal transport**: `GeomLossSinkhorn` (slower but better gradients)
- **Factorized models**: `MatchedCenterDistanceLoss` or `MatchedCenterThenDistanceLoss`