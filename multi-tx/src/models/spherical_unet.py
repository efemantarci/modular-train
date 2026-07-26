import torch
import torch.nn as nn
import torch.nn.functional as F
import healpy as hp


class SphericalUNet(nn.Module):
    """
    Simple U-Net architecture for HEALPix maps using spherical convolutions.

    Input: [batch, time_bins, npix] - e.g., [B, 20, 768] for nside=8
    Output: [batch, npix] - e.g., [B, 768] probability map

    Architecture:
        Encoder: nside 8 → 4 → 2 (bottleneck)
        Decoder: nside 2 → 4 → 8 (with skip connections)

    Args:
        nside (int): HEALPix nside parameter (default: 8)
        time_bins (int): Number of input time bins (default: 20)
        hidden_channels (int): Base number of channels (default: 32)
        nest (bool): Use nested HEALPix indexing (default: True)
    """
    def __init__(self, nside=8, time_bins=20, hidden_channels=32, nest=True):
        super(SphericalUNet, self).__init__()

        from spherical import sphericalConv, sphericalDown, sphericalUp

        self.nside = nside
        self.npix = hp.nside2npix(nside)

        # Input: reduce time dimension to feature channels
        self.input_conv = sphericalConv(nside, time_bins, hidden_channels, nest=nest)
        self.input_bn = nn.BatchNorm1d(hidden_channels)

        # Encoder Level 0 (nside=8, 768 pixels)
        self.enc0_conv1 = sphericalConv(nside, hidden_channels, hidden_channels * 2, nest=nest)
        self.enc0_bn1 = nn.BatchNorm1d(hidden_channels * 2)
        self.enc0_conv2 = sphericalConv(nside, hidden_channels * 2, hidden_channels * 2, nest=nest)
        self.enc0_bn2 = nn.BatchNorm1d(hidden_channels * 2)
        self.down0 = sphericalDown(nside)

        # Encoder Level 1 (nside=4, 192 pixels)
        self.enc1_conv1 = sphericalConv(nside // 2, hidden_channels * 2, hidden_channels * 4, nest=nest)
        self.enc1_bn1 = nn.BatchNorm1d(hidden_channels * 4)
        self.enc1_conv2 = sphericalConv(nside // 2, hidden_channels * 4, hidden_channels * 4, nest=nest)
        self.enc1_bn2 = nn.BatchNorm1d(hidden_channels * 4)
        self.down1 = sphericalDown(nside // 2)

        # Bottleneck Level 2 (nside=2, 48 pixels)
        self.bottleneck_conv1 = sphericalConv(nside // 4, hidden_channels * 4, hidden_channels * 8, nest=nest)
        self.bottleneck_bn1 = nn.BatchNorm1d(hidden_channels * 8)
        self.bottleneck_conv2 = sphericalConv(nside // 4, hidden_channels * 8, hidden_channels * 8, nest=nest)
        self.bottleneck_bn2 = nn.BatchNorm1d(hidden_channels * 8)

        # Decoder Level 1 (nside=4, 192 pixels)
        self.up1 = sphericalUp(nside // 4)
        self.dec1_conv1 = sphericalConv(nside // 2, hidden_channels * 8 + hidden_channels * 4, hidden_channels * 4, nest=nest)
        self.dec1_bn1 = nn.BatchNorm1d(hidden_channels * 4)
        self.dec1_conv2 = sphericalConv(nside // 2, hidden_channels * 4, hidden_channels * 4, nest=nest)
        self.dec1_bn2 = nn.BatchNorm1d(hidden_channels * 4)

        # Decoder Level 0 (nside=8, 768 pixels)
        self.up0 = sphericalUp(nside // 2)
        self.dec0_conv1 = sphericalConv(nside, hidden_channels * 4 + hidden_channels * 2, hidden_channels * 2, nest=nest)
        self.dec0_bn1 = nn.BatchNorm1d(hidden_channels * 2)
        self.dec0_conv2 = sphericalConv(nside, hidden_channels * 2, hidden_channels * 2, nest=nest)
        self.dec0_bn2 = nn.BatchNorm1d(hidden_channels * 2)

        # Output: reduce to 1 channel probability map
        self.output_conv = sphericalConv(nside, hidden_channels * 2, 1, nest=nest)

    def forward(self, x):
        # Input: [B, time_bins, npix]

        # Reduce time dimension
        x = self.input_conv(x)  # [B, hidden_channels, npix]
        x = self.input_bn(x)
        x = F.relu(x)

        # Encoder Level 0
        skip0 = F.relu(self.enc0_bn1(self.enc0_conv1(x)))
        skip0 = F.relu(self.enc0_bn2(self.enc0_conv2(skip0)))
        x = self.down0(skip0)  # [B, hidden_channels*2, npix//4]

        # Encoder Level 1
        skip1 = F.relu(self.enc1_bn1(self.enc1_conv1(x)))
        skip1 = F.relu(self.enc1_bn2(self.enc1_conv2(skip1)))
        x = self.down1(skip1)  # [B, hidden_channels*4, npix//16]

        # Bottleneck
        x = F.relu(self.bottleneck_bn1(self.bottleneck_conv1(x)))
        x = F.relu(self.bottleneck_bn2(self.bottleneck_conv2(x)))

        # Decoder Level 1
        x = self.up1(x)  # [B, hidden_channels*8, npix//4]
        x = torch.cat([x, skip1], dim=1)  # Concatenate skip connection
        x = F.relu(self.dec1_bn1(self.dec1_conv1(x)))
        x = F.relu(self.dec1_bn2(self.dec1_conv2(x)))

        # Decoder Level 0
        x = self.up0(x)  # [B, hidden_channels*4, npix]
        x = torch.cat([x, skip0], dim=1)  # Concatenate skip connection
        x = F.relu(self.dec0_bn1(self.dec0_conv1(x)))
        x = F.relu(self.dec0_bn2(self.dec0_conv2(x)))

        # Output
        x = self.output_conv(x)  # [B, 1, npix]
        x = torch.sigmoid(x)  # Per-pixel probability in [0, 1]

        # Return as [B, npix]
        return x.squeeze(1)
