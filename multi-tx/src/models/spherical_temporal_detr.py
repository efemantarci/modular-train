import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import healpy as hp

class SphericalTemporalDETR(nn.Module):
    """
    The 'Gold Standard' architecture for Spatio-Temporal Spherical Regression.
    
    Why this is the best version:
    1. Vectorized: Processes all timeframes in parallel (Zero Python loops).
    2. Geometric: Uses exact (x,y,z) coordinates for positional encoding.
    3. Hierarchical: Uses pooling to allow High-Res Input (nside=32) with Low-Res Attention (nside=8).
    4. Encoder-Decoder: Proper feature mixing before detection.
    
    Args:
        input_nside: Resolution of input map (Recommended: 32)
        target_nside: Resolution for Transformer attention (Recommended: 8)
    """
    def __init__(self, input_nside=32, target_nside=8, time_bins=20, 
                 num_queries=2, values_per_query=3, hidden_dim=256, 
                 num_encoder_layers=2, num_decoder_layers=2, nhead=8, 
                 dropout=0.1, normalize_to_sphere=False):
        super().__init__()
        from spherical import sphericalConv, sphericalDown

        self.input_nside = input_nside
        self.target_nside = target_nside
        self.time_bins = time_bins
        self.normalize_to_sphere = normalize_to_sphere
        self.values_per_query = values_per_query
        self.hidden_dim = hidden_dim
        
        # Calculate scaling factor for pooling
        # e.g., 32 -> 8 means we need log2(32/8) = 2 pooling layers
        num_pools = int(np.log2(input_nside // target_nside))
        
        # --- 1. SPHERICAL BACKBONE (CNN) ---
        # We build a dynamic list of layers to downsample to target_nside
        layers = []
        current_nside = input_nside
        in_channels = 1
        
        # Initial Feature Extraction
        layers.append(sphericalConv(current_nside, in_channels, 32))
        layers.append(nn.BatchNorm1d(32))
        layers.append(nn.ReLU())
        in_channels = 32
        
        # Downsampling blocks
        for _ in range(num_pools):
            layers.append(sphericalDown(current_nside))
            current_nside //= 2
            layers.append(sphericalConv(current_nside, in_channels, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            in_channels = hidden_dim

        # Final projection to hidden_dim if backbone doesn't already output it
        if in_channels != hidden_dim:
            layers.append(sphericalConv(current_nside, in_channels, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())

        self.backbone = nn.Sequential(*layers)
        
        # Calculate final feature map size
        self.npix_feat = 12 * target_nside * target_nside

        # --- 2. GEOMETRIC POSITIONAL ENCODING ---
        # Fixed Map: The exact (x,y,z) coordinates of the feature pixels
        coords = hp.pix2vec(target_nside, np.arange(self.npix_feat))
        coords = torch.tensor(coords, dtype=torch.float32).T # [npix, 3]
        self.register_buffer('grid_coords', coords) 

        self.pos_proj = nn.Linear(3, hidden_dim) 
        self.time_embed = nn.Embedding(time_bins, hidden_dim)

        # --- 3. TRANSFORMER ENCODER (Per-Frame Spatial Mixing) ---
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=nhead, dim_feedforward=hidden_dim*4,
            dropout=dropout, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)

        # --- 4. TRANSFORMER DECODER (Global Spatio-Temporal Mixing) ---
        self.query_embed = nn.Parameter(torch.randn(num_queries, hidden_dim) * 0.02)
        
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim, nhead=nhead, dim_feedforward=hidden_dim*4,
            dropout=dropout, batch_first=True, norm_first=True
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_decoder_layers)

        # --- 5. PREDICTION HEAD ---
        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, values_per_query)
        )

    def forward(self, x):
        # Input: [B, T, Input_Npix] (e.g., nside=32)
        b, t, n = x.shape
        
        # --- STEP 1: Vectorized Backbone ---
        # Merge Batch and Time to process all frames parallelly
        x_flat = x.view(b * t, 1, n)
        
        # Run CNN (Downsamples to target_nside, e.g., nside=8)
        features = self.backbone(x_flat) # [B*T, Hidden, Feat_Npix]
        
        # Prepare for Transformer: [B*T, Feat_Npix, Hidden]
        features = features.permute(0, 2, 1)
        
        # --- STEP 2: Spatial Encoding & Mixing ---
        # Add Geometric Positional Encoding (Broadcasts to all timeframes)
        pos_space = self.pos_proj(self.grid_coords).unsqueeze(0) # [1, Feat_Npix, Hidden]
        features = features + pos_space
        
        # Run Encoder (Mixes spatial info per frame)
        encoded_frames = self.encoder(features) # [B*T, Feat_Npix, Hidden]
        
        # --- STEP 3: Spatio-Temporal Flattening ---
        # Unfold time: [B, T, Feat_Npix, Hidden]
        encoded_frames = encoded_frames.view(b, t, self.npix_feat, self.hidden_dim)
        
        # Add Temporal Encoding
        # Create indices [0, 1, ..., T] and repeat for all pixels
        time_idx = torch.arange(t, device=x.device).view(1, t, 1)
        
        pos_time = self.time_embed(time_idx) # [1, T, 1, Hidden]
        
        # Combine and Flatten
        memory = encoded_frames + pos_time
        memory_flat = memory.reshape(b, t * self.npix_feat, self.hidden_dim)
        
        # --- STEP 4: Detection ---
        queries = self.query_embed.unsqueeze(0).expand(b, -1, -1)
        
        # Queries attend to the entire spacetime volume
        decoded = self.decoder(queries, memory_flat)
        
        # Predict (x, y, z)
        out = self.predictor(decoded)
        
        if self.normalize_to_sphere and self.values_per_query == 3:
            out = F.normalize(out, p=2, dim=-1)
            
        return out.view(b, -1)