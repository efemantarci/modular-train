import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalFullDETRHEALPix(nn.Module):
    """
    Full DETR with explicit temporal processing for HEALPix data.

    Combines the best of both worlds:
    - Per-timestep processing: Each timestep processed independently (temporal awareness)
    - Full spatial resolution: No downsampling (preserves fine spatial details)
    - Transformer Encoder: Self-attention over spatial features per timestep
    - Spatio-temporal DETR: Decoder attends to all space-time positions

    Architecture:
        Input [B, T, npix]
        → For each timestep:
            → Spherical CNN (full resolution) → [B, hidden_dim, npix]
            → Add spatial positional encoding
            → Transformer Encoder (spatial self-attention) → [B, npix, hidden_dim]
        → Concatenate all timesteps → [B, T*npix, hidden_dim]
        → Add spatio-temporal positional encoding
        → DETR Decoder (queries attend to all space-time) → [B, num_queries, hidden_dim]
        → Predictor → [B, num_queries * values_per_query]

    Key differences from TemporalDETRHEALPix:
    - Full resolution (no pooling): Preserves spatial detail
    - Adds Transformer Encoder: Richer feature processing before decoder
    - Separate spatial + temporal encodings: Better position representation

    Key differences from FullDETRHEALPix:
    - Per-timestep processing: Better temporal modeling
    - Spatio-temporal attention: Decoder sees all time steps

    Args:
        nside: HEALPix nside parameter
        time_bins: Number of temporal timesteps
        num_queries: Number of objects to predict (transmitters)
        values_per_query: Values per object (3 for x,y,z)
        hidden_dim: Transformer hidden dimension
        num_encoder_layers: Number of encoder layers per timestep
        num_decoder_layers: Number of DETR decoder layers
        nhead: Number of attention heads
        dropout: Dropout probability
        normalize_to_sphere: Whether to normalize outputs to unit sphere
    """
    def __init__(self, nside=8, time_bins=20, num_queries=3, values_per_query=3,
                 hidden_dim=128, num_encoder_layers=2, num_decoder_layers=2,
                 nhead=8, dropout=0.1, normalize_to_sphere=False):
        super().__init__()
        from spherical import sphericalConv

        self.nside = nside
        self.npix = 12 * nside * nside
        self.time_bins = time_bins
        self.num_queries = num_queries
        self.values_per_query = values_per_query
        self.hidden_dim = hidden_dim
        self.normalize_to_sphere = normalize_to_sphere

        # 1. Per-timestep Spherical CNN Feature Extractor (full resolution)
        self.conv1 = sphericalConv(nside, 1, 32)  # [B*T, 1, npix] -> [B*T, 32, npix]
        self.bn1 = nn.BatchNorm1d(32)

        self.conv2 = sphericalConv(nside, 32, hidden_dim)  # [B*T, 32, npix] -> [B*T, hidden_dim, npix]
        self.bn2 = nn.BatchNorm1d(hidden_dim)

        # 2. Spatial positional encoding (per pixel, shared across timesteps)
        self.spatial_pos_encoding = nn.Parameter(torch.randn(1, self.npix, hidden_dim) * 0.02)

        # 3. Per-timestep Transformer Encoder (spatial self-attention)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True  # Pre-norm for stability
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_encoder_layers,
            norm=nn.LayerNorm(hidden_dim)
        )

        # 4. Temporal positional encoding (one per timestep)
        self.temporal_pos_encoding = nn.Parameter(torch.randn(1, time_bins, 1, hidden_dim) * 0.02)

        # 5. Query Embeddings for DETR
        self.query_embed = nn.Parameter(torch.randn(num_queries, hidden_dim) * 0.02)

        # 6. DETR Decoder (queries attend to all space-time positions)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True
        )
        self.decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=num_decoder_layers,
            norm=nn.LayerNorm(hidden_dim)
        )

        # 7. Prediction head
        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, values_per_query)
        )

    def process_timestep(self, x_t):
        """
        Process single timestep through spherical CNNs at full resolution.

        Args:
            x_t: [B, 1, npix] input for one timestep
        Returns:
            [B, npix, hidden_dim] encoded features
        """
        # Apply spherical convolutions
        x = self.conv1(x_t)  # [B, 32, npix]
        x = self.bn1(x)
        x = F.relu(x)

        x = self.conv2(x)  # [B, hidden_dim, npix]
        x = self.bn2(x)
        x = F.relu(x)

        # Transpose to [B, npix, hidden_dim]
        x = x.transpose(1, 2)

        # Add spatial positional encoding
        x = x + self.spatial_pos_encoding

        # Apply Transformer Encoder (spatial self-attention)
        x = self.encoder(x)  # [B, npix, hidden_dim]

        return x

    def forward(self, x):
        """
        Forward pass.

        Args:
            x: [B, time_bins, npix] input
        Returns:
            [B, num_queries * values_per_query] predictions
        """
        batch_size = x.shape[0]

        # Step 1: Process each timestep independently
        timestep_features = []
        for t in range(self.time_bins):
            x_t = x[:, t:t+1, :]  # [B, 1, npix]
            features_t = self.process_timestep(x_t)  # [B, npix, hidden_dim]
            timestep_features.append(features_t)

        # Stack timesteps: [B, T, npix, hidden_dim]
        timestep_features = torch.stack(timestep_features, dim=1)

        # Step 2: Add temporal positional encoding
        timestep_features = timestep_features + self.temporal_pos_encoding

        # Step 3: Flatten space-time dimensions
        # [B, T, npix, hidden_dim] → [B, T*npix, hidden_dim]
        spatiotemporal_features = timestep_features.reshape(
            batch_size, self.time_bins * self.npix, self.hidden_dim
        )

        # Step 4: Prepare DETR queries
        queries = self.query_embed.unsqueeze(0).expand(batch_size, -1, -1)  # [B, num_queries, hidden_dim]

        # Step 5: DETR Decoder (queries attend to all space-time positions)
        decoded = self.decoder(queries, spatiotemporal_features)  # [B, num_queries, hidden_dim]

        # Step 6: Predict values per query
        predictions = self.predictor(decoded)  # [B, num_queries, values_per_query]

        # Step 7: Normalize to unit sphere if requested
        if self.normalize_to_sphere and self.values_per_query == 3:
            predictions = F.normalize(predictions, p=2, dim=-1)

        # Flatten output
        predictions = predictions.view(batch_size, -1)  # [B, num_queries * values_per_query]

        return predictions