import torch
import torch.nn as nn
import torch.nn.functional as F
import healpy as hp
import numpy as np

class TemporalDETRHEALPix_v2(nn.Module):
    """
    TemporalDETRHEALPix v2: The "Best of Both Worlds" Architecture.
    
    Combines:
    1. Efficient Backbone (from v1/Best): Aggressive pooling (nside=8 -> 2) for fast attention.
    2. Geometric Encoding (from Modern): Uses exact (x,y,z) coordinates.
    3. Transformer Encoder (from Modern): Allows spatial reasoning before detection.
    
    Architecture:
        Input [B, T, npix (nside=8)]
        → Per-timestep SphericalCNN (Downsample to nside=2) → [B*T, hidden_dim, npix_small]
        → Add Geometric Positional Encoding (x,y,z)
        → Transformer Encoder (Spatial Mixing)
        → Flatten & Add Temporal Encoding
        → Transformer Decoder (Queries attend to Spatio-Temporal Volume)
        → Predict
    """
    def __init__(self, nside=8, time_bins=20, num_queries=3, values_per_query=3,
                 hidden_dim=256, num_encoder_layers=2, num_decoder_layers=2,
                 nhead=8, dropout=0.1, normalize_to_sphere=True):
        super().__init__()
        from spherical import sphericalConv, sphericalDown

        self.nside = nside
        self.time_bins = time_bins
        self.num_queries = num_queries
        self.values_per_query = values_per_query
        self.hidden_dim = hidden_dim
        self.normalize_to_sphere = normalize_to_sphere

        # --- 1. Efficient Backbone (Aggressive Downsampling) ---
        # We process each timestep independently to preserve rotation equivariance
        # Input: nside=8 (12*64 = 768 pixels)
        # Output: nside=2 (12*4 = 48 pixels) -> 16x Reduction in sequence length!
        
        self.conv1 = sphericalConv(nside, 1, 32)
        self.bn1 = nn.BatchNorm1d(32)
        self.pool1 = sphericalDown(nside)      # 8 -> 4

        self.conv2 = sphericalConv(nside // 2, 32, hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        self.pool2 = sphericalDown(nside // 2) # 4 -> 2
        
        # Calculate reduced size
        self.target_nside = nside // 4 # Should be 2
        self.npix_reduced = 12 * self.target_nside * self.target_nside # 48 pixels

        # --- 2. Geometric Positional Encoding ---
        # Fixed Map: The exact (x,y,z) coordinates of the feature pixels
        # These are constant for all samples and all timesteps
        coords = hp.pix2vec(self.target_nside, np.arange(self.npix_reduced))
        coords = torch.tensor(coords, dtype=torch.float32).T # [npix, 3]
        self.register_buffer('grid_coords', coords)
        
        self.pos_proj = nn.Linear(3, hidden_dim) 
        self.time_embed = nn.Embedding(time_bins, hidden_dim)

        # --- 3. Transformer Encoder (Spatial Mixing) ---
        # Allows features to interact spatially before temporal mixing
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=nhead, dim_feedforward=hidden_dim*4,
            dropout=dropout, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)

        # --- 4. Transformer Decoder (Spatio-Temporal Detection) ---
        self.query_embed = nn.Parameter(torch.randn(num_queries, hidden_dim) * 0.02)
        
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim, nhead=nhead, dim_feedforward=hidden_dim*4,
            dropout=dropout, batch_first=True, norm_first=True
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_decoder_layers)

        # --- 5. Prediction Head ---
        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, values_per_query)
        )

    def process_timestep(self, x_t):
        """Process through CNN backbone."""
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
        # Input: [B, time_bins, npix]
        b, t, n = x.shape
        
        # --- Step 1: Backbone (Spatial Features) ---
        # Flatten B and T to process all frames: [B*T, 1, npix]
        x_reshaped = x.view(b * t, 1, n)
        
        # Extract features: [B*T, hidden_dim, npix_reduced]
        spatial_features = self.process_timestep(x_reshaped)
        
        # Transpose for Transformer: [B*T, npix_reduced, hidden_dim]
        spatial_features = spatial_features.transpose(1, 2)
        
        # --- Step 2: Geometric Encoding & Encoder ---
        # Add spatial pos embedding (broadcast to all frames)
        pos_space = self.pos_proj(self.grid_coords).unsqueeze(0) # [1, npix, hidden]
        spatial_features = spatial_features + pos_space
        
        # Run Encoder (Mixes spatial info)
        encoded_frames = self.encoder(spatial_features) # [B*T, npix, hidden]
        
        # --- Step 3: Spatio-Temporal Flattening ---
        # Recover B, T dimensions: [B, T, npix, hidden]
        encoded_frames = encoded_frames.view(b, t, self.npix_reduced, self.hidden_dim)
        
        # Add Temporal Encoding
        time_idx = torch.arange(t, device=x.device).view(1, t, 1)
        pos_time = self.time_embed(time_idx) # [1, T, 1, hidden]
        
        # Combine (Broadcast time across pixels)
        memory = encoded_frames + pos_time # [B, T, npix, hidden]
        
        # Flatten Space-Time: [B, T*npix, hidden]
        memory_flat = memory.reshape(b, t * self.npix_reduced, self.hidden_dim)
        
        # --- Step 4: Detection ---
        queries = self.query_embed.unsqueeze(0).expand(b, -1, -1)
        
        # Queries attend to spacetime features
        decoded = self.decoder(queries, memory_flat)
        
        # Predict
        predictions = self.predictor(decoded)
        
        if self.normalize_to_sphere and self.values_per_query == 3:
            predictions = F.normalize(predictions, p=2, dim=-1)
            
        # Flatten output: [B, num_queries * 3]
        return predictions.view(b, -1)
