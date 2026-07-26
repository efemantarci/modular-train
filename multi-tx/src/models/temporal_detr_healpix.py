import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalDETRHEALPix(nn.Module):
    """
    Hybrid architecture combining rotation equivariance, temporal modeling, and DETR.

    Key features:
    1. Rotation Equivariant: Per-timestep spherical CNN processing preserves SO(3) symmetry
    2. Spatio-Temporal Modeling: DETR attends to all space-time positions jointly
    3. Multi-transmitter: DETR decoder with learnable queries for permutation invariance

    Architecture:
        Input [B, T, npix]
        → Per-timestep SphericalCNN → [B*T, hidden_dim, npix_reduced]
        → Flatten space-time → [B, T*npix_reduced, hidden_dim]
        → Add spatio-temporal positional encoding
        → DETR Decoder (queries attend to space-time) → [B, num_queries, hidden_dim]
        → Predict & normalize to sphere → [B, num_queries * 3]

    Args:
        nside: HEALPix nside parameter
        time_bins: Number of temporal timesteps
        num_queries: Number of transmitters to predict
        values_per_query: Values per transmitter (3 for x,y,z)
        hidden_dim: Transformer hidden dimension (default 256)
        num_decoder_layers: Number of DETR decoder layers
        nhead: Number of attention heads
        dropout: Dropout probability
        normalize_to_sphere: Whether to normalize outputs to unit sphere
    """
    def __init__(self, nside=8, time_bins=20, num_queries=3, values_per_query=3,
                 hidden_dim=256, num_decoder_layers=2,
                 nhead=8, dropout=0.1, normalize_to_sphere=True):
        super().__init__()
        from spherical import sphericalConv, sphericalDown

        self.nside = nside
        self.npix = 12 * nside * nside
        self.time_bins = time_bins
        self.num_queries = num_queries
        self.values_per_query = values_per_query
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

        # 3. DETR Query Embeddings (one per transmitter)
        self.query_embed = nn.Parameter(torch.randn(num_queries, hidden_dim) * 0.02)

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
        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, values_per_query)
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

        # Step 5: Prepare DETR queries
        queries = self.query_embed.unsqueeze(0).expand(batch_size, -1, -1)  # [B, num_queries, hidden_dim]

        # Step 6: DETR Decoder (queries attend to all space-time positions)
        decoded = self.decoder(queries, spatiotemporal_features)  # [B, num_queries, hidden_dim]

        # Step 7: Predict values per query
        predictions = self.predictor(decoded)  # [B, num_queries, values_per_query]

        # Step 8: Normalize to unit sphere if requested
        if self.normalize_to_sphere and self.values_per_query == 3:
            predictions = F.normalize(predictions, p=2, dim=-1)  # [B, num_queries, 3]

        # Flatten output
        predictions = predictions.view(batch_size, -1)  # [B, num_queries * values_per_query]

        return predictions
