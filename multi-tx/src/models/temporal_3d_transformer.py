import torch
import torch.nn as nn
from .positional_encoding import PositionalEncoding


class Temporal3DTransformer(nn.Module):
    def __init__(self, spatial_bins=20, output_size=8, d_model=512, dropout=0.2):
        super().__init__()
        # Original CNN layers
        self.conv_layers = nn.Sequential(
            nn.Conv3d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool3d(2),
            nn.Conv3d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool3d(2),
            nn.Conv3d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool3d(2),
            nn.Conv3d(64, 128, 3, padding=1),
            nn.ReLU()
        )

        # Transformer components
        self.conv_proj = nn.Linear(128*(spatial_bins//8)**3, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=8,
                dim_feedforward=2048,
                dropout=dropout
            ),
            num_layers=2
        )

        # Same FC layers as original
        self.fc = nn.Sequential(
            nn.Linear(d_model, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, output_size)
        )

    def forward(self, x):
        batch_size, time_steps = x.shape[:2]
        cnn_features = []

        for t in range(time_steps):
            x_t = x[:, t].unsqueeze(1)  # [2, 1, 20, 20, 20]
            features = self.conv_layers(x_t).flatten(1)  # [2, 1024]
            cnn_features.append(features)

        x = torch.stack(cnn_features, dim=1)  # [2, 5, 1024]
        x = self.conv_proj(x)  # [2, 5, 512]
        x = self.pos_encoder(x)
        x = x.permute(1, 0, 2)  # Transformer expects [seq_len, batch, features]
        x = self.transformer(x)[-1]  # Take last timestep [2, 512]
        return self.fc(x)
