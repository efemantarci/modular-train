import torch
import torch.nn as nn
import torch.nn.functional as F

class TemporalDETRHEALPixMultiHead(nn.Module):
    def __init__(
        self,
        nside=8,
        time_bins=20,
        num_queries=2,
        hidden_dim=256,
        num_decoder_layers=2,
        nhead=8,
        dropout=0.1,
        prediction_heads=None,
        normalize_directions=True
    ):
        super().__init__()
        from spherical import sphericalConv, sphericalDown

        self.nside = nside
        self.npix = 12 * nside * nside
        self.time_bins = time_bins
        self.num_queries = num_queries
        self.hidden_dim = hidden_dim
        self.normalize_directions = normalize_directions

        if prediction_heads is None:
            self.prediction_heads = {
                'tx_positions': True,
                'tx_directions': True,
                'tx_distances': True,
                'kmeans_directions': True,
                'hit_counts': True
            }
        else:
            self.prediction_heads = prediction_heads

        # 1. Encoder (Shared)
        self.conv1 = sphericalConv(nside, 1, 32)
        self.bn1 = nn.BatchNorm1d(32)
        self.pool1 = sphericalDown(nside)

        self.conv2 = sphericalConv(nside // 2, 32, hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        self.pool2 = sphericalDown(nside // 2)

        self.npix_reduced = 12 * (nside // 4) * (nside // 4)
        self.num_spatiotemporal_positions = time_bins * self.npix_reduced

        self.spatiotemporal_pos_encoding = nn.Parameter(
            torch.randn(1, self.num_spatiotemporal_positions, hidden_dim) * 0.02
        )

        self.query_embed = nn.Parameter(torch.randn(num_queries, hidden_dim) * 0.02)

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

        self._build_prediction_heads(dropout)

    def _build_prediction_heads(self, dropout):
        if self.prediction_heads.get('tx_positions', False):
            self.position_head = nn.Sequential(
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(self.hidden_dim, 3)
            )

        if self.prediction_heads.get('tx_directions', False):
            self.direction_head = nn.Sequential(
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(self.hidden_dim, 3)
            )

        if self.prediction_heads.get('tx_distances', False):
            self.distance_head = nn.Sequential(
                nn.Linear(self.hidden_dim, self.hidden_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(self.hidden_dim // 2, 1)
            )

        if self.prediction_heads.get('kmeans_directions', False):
            self.kmeans_head = nn.Sequential(
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(self.hidden_dim, 3)
            )

        if self.prediction_heads.get('hit_counts', False):
            # Use Softplus to prevent dead neurons
            self.hitcount_head = nn.Sequential(
                nn.Linear(self.hidden_dim, self.hidden_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(self.hidden_dim // 2, 1),
                nn.Softplus() 
            )
            
            # --- CRITICAL FIX: Bias Initialization ---
            # Initialize the final layer bias to a positive value (e.g. 4.0)
            # This ensures the head starts in the "active" region of Softplus
            # and outputs a reasonable starting guess (e.g. ~50 hits).
            nn.init.constant_(self.hitcount_head[3].bias, 4.0)

    def process_timestep(self, x_t):
        x = self.conv1(x_t)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.pool1(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.pool2(x)
        return x

    def forward(self, x):
        batch_size = x.shape[0]

        # --- CRITICAL FIX: Extract Global Intensity ---
        # Calculate log of mean intensity from the RAW input
        # x shape: [B, time_bins, npix]
        # We take mean over space (dim 2) and time (dim 1)
        # Add epsilon 1e-6 to avoid log(0)
        global_intensity = torch.log1p(x.mean(dim=(1, 2), keepdim=True)) # [B, 1]

        # Shared Encoder
        x_reshaped = x.view(batch_size * self.time_bins, 1, self.npix)
        spatial_features = self.process_timestep(x_reshaped)
        spatial_features = spatial_features.transpose(1, 2).reshape(
            batch_size, self.time_bins, self.npix_reduced, self.hidden_dim
        )
        spatiotemporal_features = spatial_features.reshape(
            batch_size, self.num_spatiotemporal_positions, self.hidden_dim
        )
        spatiotemporal_features = spatiotemporal_features + self.spatiotemporal_pos_encoding

        queries = self.query_embed.unsqueeze(0).expand(batch_size, -1, -1)
        decoded = self.decoder(queries, spatiotemporal_features)

        predictions = {}

        if self.prediction_heads.get('tx_positions', False):
            pos_pred = self.position_head(decoded)
            predictions['tx_positions'] = pos_pred.view(batch_size, -1)

        if self.prediction_heads.get('tx_directions', False):
            dir_pred = self.direction_head(decoded)
            if self.normalize_directions:
                dir_pred = F.normalize(dir_pred, p=2, dim=-1)
            predictions['tx_directions'] = dir_pred.view(batch_size, -1)

        if self.prediction_heads.get('tx_distances', False):
            dist_pred = self.distance_head(decoded)
            predictions['tx_distances'] = dist_pred.squeeze(-1)

        if self.prediction_heads.get('kmeans_directions', False):
            kmeans_pred = self.kmeans_head(decoded)
            if self.normalize_directions:
                kmeans_pred = F.normalize(kmeans_pred, p=2, dim=-1)
            predictions['kmeans_directions'] = kmeans_pred.view(batch_size, -1)

        if self.prediction_heads.get('hit_counts', False):
            # 1. Predict residual from features
            hitcount_residual = self.hitcount_head(decoded) # [B, num_queries, 1]
            
            # 2. Add Global Intensity Skip Connection
            # This gives the model a strong "base guess" derived from raw input
            hitcount_pred = hitcount_residual + global_intensity.unsqueeze(1)
            
            predictions['hit_counts'] = hitcount_pred.squeeze(-1)

        return predictions