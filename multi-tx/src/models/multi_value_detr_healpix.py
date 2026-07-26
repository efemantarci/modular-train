import torch
import torch.nn as nn
import torch.nn.functional as F
from spherical import sphericalConv


class MultiValueDETRHEALPix(nn.Module):
    """
    DETR for HEALPix data where each query predicts multiple values (e.g., 3D coordinates).

    Use case: Predict transmitter positions on sphere
    - num_queries=3 means 3 transmitters
    - Each query predicts 3 values (x, y, z) or (theta, phi, distance)
    - Total output: [batch, 9] (flattened from [batch, 3, 3])

    Optional normalization to unit sphere:
    - If normalize_to_sphere=True and values_per_query=3, outputs are normalized to unit sphere
    - Each (x, y, z) triplet becomes (x/r, y/r, z/r) where r = sqrt(x² + y² + z²)
    """
    def __init__(self, nside=8, time_bins=20, num_queries=3, values_per_query=3,
                 hidden_dim=64, num_decoder_layers=1, nhead=4, dropout=0.1,
                 normalize_to_sphere=False):
        super().__init__()
        self.nside = nside
        self.npix = 12 * nside * nside
        self.time_bins = time_bins
        self.num_queries = num_queries
        self.values_per_query = values_per_query
        self.hidden_dim = hidden_dim
        self.normalize_to_sphere = normalize_to_sphere

        # 1. Spherical CNN Feature Extractor
        self.conv1 = sphericalConv(nside, time_bins, 32)  # [B, T, npix] -> [B, 32, npix]
        self.conv2 = sphericalConv(nside, 32, hidden_dim)  # [B, 32, npix] -> [B, hidden_dim, npix]

        # 2. Positional encoding for HEALPix pixels
        self.position_embedding = nn.Parameter(torch.randn(1, self.npix, hidden_dim) * 0.02)

        # 3. Query Embeddings: One per transmitter
        self.query_embed = nn.Parameter(torch.randn(num_queries, hidden_dim) * 0.02)

        # 4. Transformer Decoder: Queries attend to CNN features
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            batch_first=True
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_decoder_layers)

        # 5. Prediction head: Each query -> values_per_query values
        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, values_per_query)
        )

    def forward(self, x):
        # Input: [B, time_bins, npix]
        batch_size = x.shape[0]

        # Extract spatial features using spherical convolutions
        x = F.relu(self.conv1(x))  # [B, 32, npix]
        x = F.relu(self.conv2(x))  # [B, hidden_dim, npix]

        # Add positional embeddings
        x = x.transpose(1, 2)  # [B, npix, hidden_dim]
        encoded = x + self.position_embedding  # [B, npix, hidden_dim]

        # Prepare query embeddings
        queries = self.query_embed.unsqueeze(0).expand(batch_size, -1, -1)  # [B, num_queries, hidden_dim]

        # Decode - queries attend to CNN features
        decoded = self.decoder(queries, encoded)  # [B, num_queries, hidden_dim]

        # Predict values_per_query values per query
        predictions = self.predictor(decoded)  # [B, num_queries, values_per_query]

        # Normalize to unit sphere if requested
        if self.normalize_to_sphere and self.values_per_query == 3:
            # predictions: [B, num_queries, 3] - each query has (x, y, z)
            # Normalize each 3D vector to unit length
            predictions = F.normalize(predictions, p=2, dim=-1)  # [B, num_queries, 3]

        # Flatten: [B, num_queries, values_per_query] -> [B, num_queries * values_per_query]
        predictions = predictions.view(batch_size, -1)  # [B, 9] for num_queries=3, values_per_query=3

        return predictions

