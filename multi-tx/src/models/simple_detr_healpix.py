import torch
import torch.nn as nn
import torch.nn.functional as F
from spherical import sphericalConv


class SimpleDETRHEALPix(nn.Module):
    """
    Lightweight DETR (DEtection TRansformer) for HEALPix data.

    DETR concept: Use learnable "object queries" that interact with encoded features
    via cross-attention to predict fixed number of objects (transmitters).

    Simplified architecture to reduce overfitting:
    1. Spherical CNN: Extract spatial features (2 conv layers)
    2. Single Transformer Decoder: Queries directly attend to CNN features
    3. Simple MLP: Map each query to prediction

    Key simplifications vs full DETR:
    - No transformer encoder (CNN features go directly to decoder)
    - Fewer parameters overall
    - Simpler prediction head
    """
    def __init__(self, nside=8, time_bins=20, num_queries=2, hidden_dim=64,
                 num_decoder_layers=1, nhead=4, dropout=0.1):
        super().__init__()
        self.nside = nside
        self.npix = 12 * nside * nside
        self.time_bins = time_bins
        self.num_queries = num_queries
        self.hidden_dim = hidden_dim

        # 1. Spherical CNN Feature Extractor (like LightHEALPixSpatioTemporalRegressor)
        self.conv1 = sphericalConv(nside, time_bins, 32)  # [B, T, npix] -> [B, 32, npix]
        self.conv2 = sphericalConv(nside, 32, hidden_dim)  # [B, 32, npix] -> [B, hidden_dim, npix]

        # 2. Positional encoding for HEALPix pixels (learnable, smaller)
        self.position_embedding = nn.Parameter(torch.randn(1, self.npix, hidden_dim) * 0.02)

        # 3. Query Embeddings: Learnable vectors, one per transmitter
        self.query_embed = nn.Parameter(torch.randn(num_queries, hidden_dim) * 0.02)

        # 4. Lightweight Transformer Decoder: Queries attend to CNN features
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=hidden_dim * 2,  # Reduced from 4x to 2x
            dropout=dropout,
            batch_first=True
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_decoder_layers)

        # 5. Simple prediction head (like LightHEALPixSpatioTemporalRegressor)
        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x):
        # Input: [B, time_bins, npix]
        batch_size = x.shape[0]

        # Step 1: Extract spatial features using spherical convolutions
        x = F.relu(self.conv1(x))  # [B, 32, npix]
        x = F.relu(self.conv2(x))  # [B, hidden_dim, npix]

        # Step 2: Transpose and add positional embeddings
        x = x.transpose(1, 2)  # [B, npix, hidden_dim]
        encoded = x + self.position_embedding  # [B, npix, hidden_dim]

        # Step 3: Prepare query embeddings (expand for batch)
        queries = self.query_embed.unsqueeze(0).expand(batch_size, -1, -1)  # [B, num_queries, hidden_dim]

        # Step 4: Decode - queries attend to encoded CNN features
        decoded = self.decoder(queries, encoded)  # [B, num_queries, hidden_dim]

        # Step 5: Predict one value per query
        predictions = self.predictor(decoded)  # [B, num_queries, 1]
        predictions = predictions.squeeze(-1)  # [B, num_queries]

        return predictions