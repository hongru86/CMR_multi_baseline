# model.py
# Multi-dataset ResUNet++: shared encoder + 4 dataset-specific decoder heads.
#
# Architecture:
#   Shared Encoder:
#     StemBlock → SE1 → ResConv1 (↓2) → SE2 → ResConv2 (↓2)
#                    → SE3 → ResConv3 (↓2) → ASPP_bridge
#   Per-Dataset Decoder (one per dataset type):
#     AttnGate3 → up → cat(skip3) → ResConv_up1
#     AttnGate2 → up → cat(skip2) → ResConv_up2
#     AttnGate1 → up → cat(skip1) → ResConv_up3
#     ASPP_out → Conv1×1(num_classes)

import torch
import torch.nn as nn
from modules import (
    ResidualConv,
    Squeeze_Excite_Block,
    ASPP,
    Upsample_,
    AttentionBlock,
)
from config import DATASET_CONFIGS


# ─── Shared Encoder ───────────────────────────────────────────────────────────
class ResUNetPlusPlusEncoder(nn.Module):
    """
    Shared feature extractor for all dataset types.

    Returns four tensors for skip connections:
        x1 : (B, F0, H,   W)      stem output
        x2 : (B, F1, H/2, W/2)    after SE1 + ResConv1
        x3 : (B, F2, H/4, W/4)    after SE2 + ResConv2
        x5 : (B, F4, H/8, W/8)    after SE3 + ResConv3 → ASPP bridge
    """
    def __init__(self, in_channels: int = 3, filters: list = None):
        super().__init__()
        if filters is None:
            filters = [32, 64, 128, 256, 512]

        # ── Stem (no downsampling) ──────────────────────────────────────────
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, filters[0], kernel_size=3, padding=1),
            nn.BatchNorm2d(filters[0]),
            nn.ReLU(inplace=True),
            nn.Conv2d(filters[0], filters[0], kernel_size=3, padding=1),
        )
        self.stem_skip = nn.Sequential(
            nn.Conv2d(in_channels, filters[0], kernel_size=3, padding=1),
        )

        # ── Encoder stages ─────────────────────────────────────────────────
        self.se1          = Squeeze_Excite_Block(filters[0])
        self.res_conv1    = ResidualConv(filters[0], filters[1], stride=2, padding=1)

        self.se2          = Squeeze_Excite_Block(filters[1])
        self.res_conv2    = ResidualConv(filters[1], filters[2], stride=2, padding=1)

        self.se3          = Squeeze_Excite_Block(filters[2])
        self.res_conv3    = ResidualConv(filters[2], filters[3], stride=2, padding=1)

        # ── ASPP bridge ────────────────────────────────────────────────────
        self.aspp_bridge  = ASPP(filters[3], filters[4])

        self.filters = filters

    def forward(self, x: torch.Tensor):
        # Stem
        x1 = self.stem(x) + self.stem_skip(x)          # (B, F0, H,   W)
        # Stage 1
        x2 = self.se1(x1)
        x2 = self.res_conv1(x2)                         # (B, F1, H/2, W/2)
        # Stage 2
        x3 = self.se2(x2)
        x3 = self.res_conv2(x3)                         # (B, F2, H/4, W/4)
        # Stage 3
        x4 = self.se3(x3)
        x4 = self.res_conv3(x4)                         # (B, F3, H/8, W/8)
        # Bridge
        x5 = self.aspp_bridge(x4)                       # (B, F4, H/8, W/8)

        return x1, x2, x3, x5


# ─── Per-Dataset Decoder ──────────────────────────────────────────────────────
class ResUNetPlusPlusDecoder(nn.Module):
    """
    One decoder branch for a single dataset type.

    Inputs  : skip connections (x1, x2, x3, x5) from the shared encoder.
    Output  : foreground binary logit map of shape (B, num_fg_classes, H, W).
    """
    def __init__(self, filters: list = None, num_fg_classes: int = 1):
        super().__init__()
        if filters is None:
            filters = [32, 64, 128, 256, 512]

        # ── Decoder stage 1: F4→F3 ─────────────────────────────────────────
        self.attn1          = AttentionBlock(filters[2], filters[4], filters[4])
        self.upsample1      = Upsample_(scale=2)
        self.up_res_conv1   = ResidualConv(filters[4] + filters[2], filters[3],
                                           stride=1, padding=1)

        # ── Decoder stage 2: F3→F2 ─────────────────────────────────────────
        self.attn2          = AttentionBlock(filters[1], filters[3], filters[3])
        self.upsample2      = Upsample_(scale=2)
        self.up_res_conv2   = ResidualConv(filters[3] + filters[1], filters[2],
                                           stride=1, padding=1)

        # ── Decoder stage 3: F2→F1 ─────────────────────────────────────────
        self.attn3          = AttentionBlock(filters[0], filters[2], filters[2])
        self.upsample3      = Upsample_(scale=2)
        self.up_res_conv3   = ResidualConv(filters[2] + filters[0], filters[1],
                                           stride=1, padding=1)

        # ── ASPP output + classification head ──────────────────────────────
        self.aspp_out       = ASPP(filters[1], filters[0])
        self.output_layer   = nn.Conv2d(filters[0], num_fg_classes, kernel_size=1)

    def forward(self, x1, x2, x3, x5):
        # Stage 1 ─────────────────────────────────────────────────────────
        d1 = self.attn1(x3, x5)           # attend skip(x3) with bridge(x5)
        d1 = self.upsample1(d1)
        d1 = torch.cat([d1, x3], dim=1)
        d1 = self.up_res_conv1(d1)

        # Stage 2 ─────────────────────────────────────────────────────────
        d2 = self.attn2(x2, d1)
        d2 = self.upsample2(d2)
        d2 = torch.cat([d2, x2], dim=1)
        d2 = self.up_res_conv2(d2)

        # Stage 3 ─────────────────────────────────────────────────────────
        d3 = self.attn3(x1, d2)
        d3 = self.upsample3(d3)
        d3 = torch.cat([d3, x1], dim=1)
        d3 = self.up_res_conv3(d3)

        # Output ───────────────────────────────────────────────────────────
        out = self.aspp_out(d3)
        out = self.output_layer(out)       # (B, num_fg_classes, H, W) — raw logits
        return out


# ─── Full Multi-Dataset Model ─────────────────────────────────────────────────
class MultiDatasetResUNetPlusPlus(nn.Module):
    """
    Shared encoder + 4 dataset-specific decoder heads.

    Usage:
        model = MultiDatasetResUNetPlusPlus()
        fg_logits = model(x, dataset_type='2ch')   # or '4ch', 'sa', 'ras154'

    Loss:
        Use one-vs-rest losses (e.g. BCEWithLogits) with foreground channels.
    """
    DATASET_TYPES = ('2ch', '4ch', 'sa', 'ras154')

    def __init__(self, in_channels: int = 3, filters: list = None):
        super().__init__()
        if filters is None:
            filters = [32, 64, 128, 256, 512]

        self.encoder = ResUNetPlusPlusEncoder(in_channels=in_channels,
                                               filters=filters)

        # Build one decoder per dataset type
        self.decoders = nn.ModuleDict({
            dtype: ResUNetPlusPlusDecoder(
                filters=filters,
                num_fg_classes=DATASET_CONFIGS[dtype]['num_classes'] - 1,
            )
            for dtype in self.DATASET_TYPES
        })

    def forward(self, x: torch.Tensor, dataset_type: str) -> torch.Tensor:
        """
        Args:
            x            : (B, 3, H, W) pseudo-RGB input
            dataset_type : one of '2ch', '4ch', 'sa', 'ras154'

        Returns:
            fg_logits : (B, num_fg_classes, H, W)
        """
        if dataset_type not in self.decoders:
            raise ValueError(
                f"Unknown dataset_type '{dataset_type}'. "
                f"Expected one of {self.DATASET_TYPES}."
            )
        x1, x2, x3, x5 = self.encoder(x)
        return self.decoders[dataset_type](x1, x2, x3, x5)
