# modules.py
# Shared building blocks for ResUNet++.
# Based on: Jha et al., "ResUNet++: An Advanced Architecture for Medical
# Image Segmentation" (2019).

import torch
import torch.nn as nn


# ─── Residual Convolutional Block ─────────────────────────────────────────────
class ResidualConv(nn.Module):
    """
    Pre-activation residual block with optional strided downsampling.
    BN → ReLU → Conv3×3(stride) → BN → ReLU → Conv3×3(1) + skip
    """
    def __init__(self, input_dim: int, output_dim: int, stride: int, padding: int):
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.BatchNorm2d(input_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(input_dim, output_dim, kernel_size=3,
                      stride=stride, padding=padding),
            nn.BatchNorm2d(output_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(output_dim, output_dim, kernel_size=3, padding=1),
        )
        self.conv_skip = nn.Sequential(
            nn.Conv2d(input_dim, output_dim, kernel_size=3,
                      stride=stride, padding=1),
            nn.BatchNorm2d(output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_block(x) + self.conv_skip(x)


# ─── Squeeze-and-Excitation Block ─────────────────────────────────────────────
class Squeeze_Excite_Block(nn.Module):
    """Channel-wise attention via global average pooling + FC gating."""
    def __init__(self, channel: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, max(channel // reduction, 1), bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(max(channel // reduction, 1), channel, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


# ─── Atrous Spatial Pyramid Pooling ───────────────────────────────────────────
class ASPP(nn.Module):
    """
    Multi-scale context aggregation via dilated convolutions.
    Three dilation rates (default 6, 12, 18) are concatenated then fused.
    """
    def __init__(self, in_dims: int, out_dims: int, rate: list = None):
        super().__init__()
        if rate is None:
            rate = [6, 12, 18]
        self.aspp_block1 = nn.Sequential(
            nn.Conv2d(in_dims, out_dims, 3, stride=1,
                      padding=rate[0], dilation=rate[0]),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(out_dims),
        )
        self.aspp_block2 = nn.Sequential(
            nn.Conv2d(in_dims, out_dims, 3, stride=1,
                      padding=rate[1], dilation=rate[1]),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(out_dims),
        )
        self.aspp_block3 = nn.Sequential(
            nn.Conv2d(in_dims, out_dims, 3, stride=1,
                      padding=rate[2], dilation=rate[2]),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(out_dims),
        )
        self.output = nn.Conv2d(len(rate) * out_dims, out_dims, 1)
        self._init_weights()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.aspp_block1(x)
        x2 = self.aspp_block2(x)
        x3 = self.aspp_block3(x)
        out = torch.cat([x1, x2, x3], dim=1)
        return self.output(out)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()


# ─── Bilinear Upsampling ───────────────────────────────────────────────────────
class Upsample_(nn.Module):
    """Bilinear 2× upsampling."""
    def __init__(self, scale: int = 2):
        super().__init__()
        self.upsample = nn.Upsample(mode='bilinear', scale_factor=scale,
                                     align_corners=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.upsample(x)


# ─── Attention Gate / Block (skip-connection weighting) ───────────────────────
class AttentionBlock(nn.Module):
    """
    Attention gate that re-weights encoder skip features using decoder signal.
    encoder path: BN → ReLU → Conv3×3 → MaxPool2×2
    decoder path: BN → ReLU → Conv3×3
    gate:         element-wise sum → BN → ReLU → Conv1×1 → sigmoid → scale decoder
    """
    def __init__(self, input_encoder: int, input_decoder: int, output_dim: int):
        super().__init__()
        self.conv_encoder = nn.Sequential(
            nn.BatchNorm2d(input_encoder),
            nn.ReLU(inplace=True),
            nn.Conv2d(input_encoder, output_dim, 3, padding=1),
            nn.MaxPool2d(2, 2),
        )
        self.conv_decoder = nn.Sequential(
            nn.BatchNorm2d(input_decoder),
            nn.ReLU(inplace=True),
            nn.Conv2d(input_decoder, output_dim, 3, padding=1),
        )
        self.conv_attn = nn.Sequential(
            nn.BatchNorm2d(output_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(output_dim, 1, 1),
        )

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        """x1: encoder skip; x2: decoder feature."""
        gate = self.conv_encoder(x1) + self.conv_decoder(x2)
        gate = self.conv_attn(gate)          # (B, 1, H, W)
        return gate * x2
