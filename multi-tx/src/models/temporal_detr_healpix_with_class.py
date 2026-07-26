import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalDETRHEALPixWithClass(nn.Module):
    """
    DETR-style TemporalDETRHEALPix with explicit class prediction for transmitter existence.

    Extends TemporalDETRHEALPix to predict 5D output: [class_logit, x, y, z]
    where class_logit ∈ (-∞, +∞) indicates transmitter existence (1 = exists, 0 = padding).

    Follows the DETR paradigm:
    - Fixed set of learnable queries (one per potential transmitter)
    - Each query predicts: class + position
    - Class imbalance handled via focal loss
    - Unmatched slots naturally predict class=0 (no transmitter)

    Key features:
    1. Rotation Equivariant: Per-timestep spherical CNN processing preserves SO(3) symmetry
    2. Spatio-Temporal Modeling: DETR attends to all space-time positions jointly
    3. Class Prediction: Explicitly predicts transmitter existence (DETR-style)
    4. Multi-transmitter: DETR decoder with learnable queries for permutation invariance

    Architecture:
        Input [B, T, npix]
        → Per-timestep SphericalCNN → [B*T, hidden_dim, npix_reduced]
        → Flatten space-time → [B, T*npix_reduced, hidden_dim]
        → Add spatio-temporal positional encoding
        → DETR Decoder (queries attend to space-time) → [B, max_tx, hidden_dim]
        → Predict class & xyz → [B, max_tx * 5]

    Args:
        nside: HEALPix nside parameter
        time_bins: Number of temporal timesteps
        max_tx: Maximum number of transmitters to predict (one query per transmitter)
        hidden_dim: Transformer hidden dimension (default 256)
        num_decoder_layers: Number of DETR decoder layers
        nhead: Number of attention heads
        dropout: Dropout probability
        normalize_to_sphere: Whether to normalize xyz outputs to unit sphere
    """
    def __init__(self, nside=8, time_bins=20, max_tx=4,
                 hidden_dim=256, num_decoder_layers=2,
                 nhead=8, dropout=0.1, normalize_to_sphere=True):
        super().__init__()
        from spherical import sphericalConv, sphericalDown

        self.nside = nside
        self.npix = 12 * nside * nside
        self.time_bins = time_bins
        self.max_tx = max_tx
        self.hidden_dim = hidden_dim
        self.normalize_to_sphere = normalize_to_sphere

        # 1. Per-timestep Spherical CNN Feature Extractor (rotation equivariant)
        # Each timestep processed independently to preserve equivariance
        self.conv1 = sphericalConv(nside, 1, 32)  # [B*T, 1, npix] -> [B*T, 32, npix]
        self.bn1 = nn.BatchNorm1d(32)
        self.pool1 = sphericalDown(nside)  # nside -> nside/2

        self.conv2 = sphericalConv(nside // 2, 32, hidden_dim)  # [B*T, 32, npix/4] -> [B*T, hidden_dim, npix/4]
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        self.pool2 = sphericalDown(nside // 2)  # nside/2 -> nside/4

        # Calculate reduced spatial size after pooling
        self.npix_reduced = 12 * (nside // 4) * (nside // 4)

        # Total number of spatio-temporal positions
        self.num_spatiotemporal_positions = time_bins * self.npix_reduced

        # 2. Spatio-temporal positional encoding
        # Encodes both spatial position (HEALPix pixel) and temporal position (timestep)
        self.spatiotemporal_pos_encoding = nn.Parameter(
            torch.randn(1, self.num_spatiotemporal_positions, hidden_dim) * 0.02
        )

        # 3. Dynamic DETR Query Embeddings (one per max_tx transmitter)
        # Fixed number of queries (max_tx), learns which represent real transmitters
        self.query_embed = nn.Parameter(torch.randn(max_tx, hidden_dim) * 0.02)

        # 4. DETR Decoder (queries attend to spatio-temporal features)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True  # Pre-norm for stability
        )
        self.decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=num_decoder_layers,
            norm=nn.LayerNorm(hidden_dim)
        )

        # 5. Prediction head per query
        # Outputs 5 values: [class_logit, x, y, z]
        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 5)  # 1 for class + 3 for position
        )

    def process_timestep(self, x_t):
        """Process single timestep through spherical CNNs (rotation equivariant)."""
        # x_t: [B, 1, npix]
        x = self.conv1(x_t)  # [B, 32, npix]
        x = self.bn1(x)
        x = F.relu(x)
        x = self.pool1(x)  # [B, 32, npix/4]

        x = self.conv2(x)  # [B, hidden_dim, npix/4]
        x = self.bn2(x)
        x = F.relu(x)
        x = self.pool2(x)  # [B, hidden_dim, npix/16]

        return x

    def forward(self, x):
        # Input: [B, time_bins, npix]
        batch_size = x.shape[0]

        # Step 1: Process each timestep independently (preserves rotation equivariance)
        # Reshape to process all timesteps in batch: [B*T, 1, npix]
        x_reshaped = x.view(batch_size * self.time_bins, 1, self.npix)

        # Apply spherical CNNs
        spatial_features = self.process_timestep(x_reshaped)  # [B*T, hidden_dim, npix_reduced]

        # Step 2: Reshape to [B, T, npix_reduced, hidden_dim] preserving spatial structure
        spatial_features = spatial_features.transpose(1, 2)  # [B*T, npix_reduced, hidden_dim]
        spatial_features = spatial_features.reshape(
            batch_size, self.time_bins, self.npix_reduced, self.hidden_dim
        )  # [B, T, npix_reduced, hidden_dim]

        # Step 3: Flatten space-time dimensions for DETR
        # [B, T, npix_reduced, hidden_dim] → [B, T*npix_reduced, hidden_dim]
        spatiotemporal_features = spatial_features.reshape(
            batch_size, self.num_spatiotemporal_positions, self.hidden_dim
        )

        # Step 4: Add spatio-temporal positional encoding
        spatiotemporal_features = spatiotemporal_features + self.spatiotemporal_pos_encoding

        # Step 5: Prepare DETR queries (one per max_tx transmitter)
        # Model learns which slots represent actual transmitters vs. empty slots
        queries = self.query_embed.unsqueeze(0).expand(batch_size, -1, -1)  # [B, max_tx, hidden_dim]

        # Step 6: DETR Decoder (queries attend to all space-time positions)
        decoded = self.decoder(queries, spatiotemporal_features)  # [B, max_tx, hidden_dim]

        # Step 7: Predict class and xyz per query
        predictions = self.predictor(decoded)  # [B, max_tx, 5]

        # Step 8: Normalize xyz to unit sphere if requested (class logit untouched)
        if self.normalize_to_sphere:
            # Extract class and xyz
            class_logit = predictions[..., 0:1]  # [B, max_tx, 1]
            xyz = predictions[..., 1:4]  # [B, max_tx, 3]

            # Normalize xyz
            xyz_normalized = F.normalize(xyz, p=2, dim=-1)  # [B, max_tx, 3]

            # Concatenate back
            predictions = torch.cat([class_logit, xyz_normalized], dim=-1)  # [B, max_tx, 5]

        # Flatten output to match dataset format [B, max_tx * 5]
        predictions = predictions.view(batch_size, -1)  # [B, max_tx * 5]

        return predictions
