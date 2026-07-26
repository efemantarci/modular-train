import torch
import torch.nn as nn
import torch.nn.functional as F
from spherical import sphericalConv


class FullDETRHEALPixCenterDistance(nn.Module):
    """
    DETR model that predicts transmitter positions as factorized centers and distances.

    For each transmitter:
    - Predicts 3D unit vector (center/direction)
    - Predicts scalar distance from origin
    - Final position = center * distance

    This factorization helps the model:
    - Learn directional information independently from distance
    - Apply constraints more naturally (centers on unit sphere, distances positive)

    Args:
        num_queries (int): Number of transmitters to detect
        values_per_query (int): Should be 4 (3 for center + 1 for distance)
    """
    def __init__(self, nside=8, time_bins=20, num_queries=2, values_per_query=4,
                 hidden_dim=64, num_encoder_layers=2, num_decoder_layers=2,
                 nhead=4, dropout=0.1):
        super().__init__()
        assert values_per_query == 4, "values_per_query must be 4 (3 for center + 1 for distance)"

        self.nside = nside
        self.npix = 12 * nside * nside
        self.time_bins = time_bins
        self.num_queries = num_queries
        self.values_per_query = values_per_query
        self.hidden_dim = hidden_dim

        # Spherical CNN Feature Extractor with LayerNorm (more stable than BatchNorm)
        self.conv1 = sphericalConv(nside, time_bins, 32)
        # LayerNorm over the channel dimension
        self.ln1 = nn.LayerNorm(32)
        self.conv2 = sphericalConv(nside, 32, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)

        # Positional encoding
        self.position_embedding = nn.Parameter(torch.randn(1, self.npix, hidden_dim) * 0.02)

        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_encoder_layers,
            norm=nn.LayerNorm(hidden_dim)
        )

        # Query Embeddings
        self.query_embed = nn.Parameter(torch.randn(num_queries, hidden_dim) * 0.02)

        # Transformer Decoder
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

        # Separate prediction heads for center and distance
        # Center head: predicts 3D direction (will be normalized)
        self.center_predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 3)
        )

        # Distance head: predicts scalar distance (will be made positive)
        self.distance_predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x):
        # Input: [B, time_bins, npix]
        batch_size = x.shape[0]

        # Extract spatial features
        x = self.conv1(x)  # [B, 32, npix]
        # Transpose for LayerNorm: [B, 32, npix] -> [B, npix, 32]
        x = x.transpose(1, 2)
        x = self.ln1(x)  # LayerNorm over channel dimension
        x = x.transpose(1, 2)  # Back to [B, 32, npix]
        if torch.isnan(x).any():
            print("NaN after ln1!", flush=True)
            x = torch.nan_to_num(x, nan=0.0)
        x = F.relu(x)

        x = self.conv2(x)  # [B, hidden_dim, npix]
        # Transpose for LayerNorm: [B, hidden_dim, npix] -> [B, npix, hidden_dim]
        x = x.transpose(1, 2)
        x = self.ln2(x)  # LayerNorm over channel dimension
        if torch.isnan(x).any():
            print("NaN after ln2!", flush=True)
            x = torch.nan_to_num(x, nan=0.0)
        x = F.relu(x)
        # Already in [B, npix, hidden_dim] format for positional embeddings

        # Add positional embeddings
        x = x + self.position_embedding

        # Encode with Transformer Encoder
        encoded = self.encoder(x)  # [B, npix, hidden_dim]
        if torch.isnan(encoded).any():
            print("NaN after encoder!", flush=True)
            encoded = torch.nan_to_num(encoded, nan=0.0)

        # Prepare query embeddings
        queries = self.query_embed.unsqueeze(0).expand(batch_size, -1, -1)  # [B, num_queries, hidden_dim]

        # Decode with Transformer Decoder
        decoded = self.decoder(queries, encoded)  # [B, num_queries, hidden_dim]
        if torch.isnan(decoded).any():
            print("NaN after decoder!", flush=True)
            decoded = torch.nan_to_num(decoded, nan=0.0)

        # Predict centers and distances separately
        centers = self.center_predictor(decoded)  # [B, num_queries, 3]
        if torch.isnan(centers).any():
            print("NaN after center_predictor!", flush=True)
            centers = torch.nan_to_num(centers, nan=0.0, posinf=1.0, neginf=-1.0)

        distances = self.distance_predictor(decoded)  # [B, num_queries, 1]
        if torch.isnan(distances).any():
            print("NaN after distance_predictor!", flush=True)
            distances = torch.nan_to_num(distances, nan=0.0)

        # Apply constraints:
        # 1. Normalize centers to unit sphere (with eps to prevent NaN from zero vectors)
        centers = F.normalize(centers, p=2, dim=-1, eps=1e-6)  # [B, num_queries, 3]

        # Concatenate centers and distances: [cx, cy, cz, d] per query
        predictions = torch.cat([centers, distances], dim=-1)  # [B, num_queries, 4]

        # Flatten output: [B, num_queries * 4]
        predictions = predictions.view(batch_size, -1)

        return predictions
