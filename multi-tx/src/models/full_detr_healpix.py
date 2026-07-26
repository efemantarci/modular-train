import torch
import torch.nn as nn
import torch.nn.functional as F
from spherical import sphericalConv


class FullDETRHEALPix(nn.Module):
    """
    Full DETR implementation with Transformer Encoder-Decoder for HEALPix data.

    This is the complete DETR architecture:
    1. Spherical CNN: Extract spatial features with BatchNorm
    2. Transformer Encoder: Process features with self-attention
    3. Transformer Decoder: Query embeddings attend to encoded features
    4. Prediction Head: Map queries to multi-value outputs

    Compared to MultiValueDETRHEALPix:
    - Adds Transformer Encoder for richer feature processing
    - BatchNorm after each spherical conv for better training
    - More parameters but potentially better performance
    """
    def __init__(self, nside=8, time_bins=20, num_queries=3, values_per_query=3,
                 hidden_dim=64, num_encoder_layers=2, num_decoder_layers=2,
                 nhead=4, dropout=0.1, normalize_to_sphere=False):
        super().__init__()
        self.nside = nside
        self.npix = 12 * nside * nside
        self.time_bins = time_bins
        self.num_queries = num_queries
        self.values_per_query = values_per_query
        self.hidden_dim = hidden_dim
        self.normalize_to_sphere = normalize_to_sphere

        # 1. Spherical CNN Feature Extractor with BatchNorm
        self.conv1 = sphericalConv(nside, time_bins, 32)  # [B, T, npix] -> [B, 32, npix]
        self.bn1 = nn.BatchNorm1d(32)

        self.conv2 = sphericalConv(nside, 32, hidden_dim)  # [B, 32, npix] -> [B, hidden_dim, npix]
        self.bn2 = nn.BatchNorm1d(hidden_dim)

        # 2. Positional encoding for HEALPix pixels
        self.position_embedding = nn.Parameter(torch.randn(1, self.npix, hidden_dim) * 0.02)

        # 3. Transformer Encoder: Self-attention over spatial features
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=hidden_dim * 4,  # Standard 4x expansion
            dropout=dropout,
            batch_first=True,
            norm_first=True  # Pre-norm for stability
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_encoder_layers,
            norm=nn.LayerNorm(hidden_dim)
        )

        # 4. Query Embeddings: One per object to detect
        self.query_embed = nn.Parameter(torch.randn(num_queries, hidden_dim) * 0.02)

        # 5. Transformer Decoder: Cross-attention from queries to encoded features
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

        # 6. Prediction head: Map each query to values_per_query outputs
        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, values_per_query)
        )

    def forward(self, x):
        # Input: [B, time_bins, npix]
        batch_size = x.shape[0]

        # Step 1: Extract spatial features with spherical convolutions
        x = self.conv1(x)  # [B, 32, npix]
        x = self.bn1(x)
        x = F.relu(x)

        x = self.conv2(x)  # [B, hidden_dim, npix]
        x = self.bn2(x)
        x = F.relu(x)

        # Step 2: Transpose and add positional embeddings
        x = x.transpose(1, 2)  # [B, npix, hidden_dim]
        x = x + self.position_embedding  # [B, npix, hidden_dim]

        # Step 3: Encode with Transformer Encoder (self-attention)
        encoded = self.encoder(x)  # [B, npix, hidden_dim]

        # Step 4: Prepare query embeddings
        queries = self.query_embed.unsqueeze(0).expand(batch_size, -1, -1)  # [B, num_queries, hidden_dim]

        # Step 5: Decode with Transformer Decoder (cross-attention)
        decoded = self.decoder(queries, encoded)  # [B, num_queries, hidden_dim]

        # Step 6: Predict values_per_query values per query
        predictions = self.predictor(decoded)  # [B, num_queries, values_per_query]

        # Step 7: Normalize to unit sphere if requested
        if self.normalize_to_sphere and self.values_per_query == 3:
            predictions = F.normalize(predictions, p=2, dim=-1)  # [B, num_queries, 3]

        # Flatten output
        predictions = predictions.view(batch_size, -1)  # [B, num_queries * values_per_query]

        return predictions
