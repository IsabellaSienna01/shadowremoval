"""PyTorch model definitions for controlled ablation and ONNX export.

Includes:
- ``VanillaUNet``: standard 4-level U-Net baseline (isolates DL baseline).
- ``ResFreqAttnUNet``: proposed modular architecture combining ResNet-34 encoder,
  ASPP multi-scale bottleneck, CBAM attention, High-Frequency Branch, and optional
  4-channel ``Prior_PCD`` injection with zero-initialized 4th channel weights.
- ``export_to_onnx`` and ``verify_onnx_parity`` utilities.
"""

from __future__ import annotations

import os
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torchvision.models import ResNet34_Weights, resnet34 as _tv_resnet34
except Exception:  # pragma: no cover - optional dependency fallback
    ResNet34_Weights = None
    _tv_resnet34 = None


def adapt_first_conv_to_4ch(conv3: nn.Conv2d) -> nn.Conv2d:
    """Expand a 3-channel Conv2d to 4 channels using zero-initialized prior weights."""
    if conv3.in_channels == 4:
        return conv3
    conv4 = nn.Conv2d(
        4,
        conv3.out_channels,
        kernel_size=conv3.kernel_size,
        stride=conv3.stride,
        padding=conv3.padding,
        dilation=conv3.dilation,
        groups=conv3.groups,
        bias=conv3.bias is not None,
        padding_mode=conv3.padding_mode,
    )
    with torch.no_grad():
        conv4.weight[:, :3].copy_(conv3.weight)
        conv4.weight[:, 3:4].zero_()
        if conv3.bias is not None and conv4.bias is not None:
            conv4.bias.copy_(conv3.bias)
    return conv4


class _DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class VanillaUNet(nn.Module):
    """Standard 4-level U-Net baseline for controlled comparison."""

    def __init__(self, in_channels: int = 3, out_channels: int = 3, base_channels: int = 32, residual: bool = True):
        super().__init__()
        self.in_channels = in_channels
        self.residual = residual
        b = base_channels

        self.enc1 = _DoubleConv(in_channels, b)
        self.enc2 = _DoubleConv(b, b * 2)
        self.enc3 = _DoubleConv(b * 2, b * 4)
        self.enc4 = _DoubleConv(b * 4, b * 8)
        self.pool = nn.MaxPool2d(2)

        self.bottleneck = _DoubleConv(b * 8, b * 16)

        self.up4 = nn.ConvTranspose2d(b * 16, b * 8, kernel_size=2, stride=2)
        self.dec4 = _DoubleConv(b * 16, b * 8)
        self.up3 = nn.ConvTranspose2d(b * 8, b * 4, kernel_size=2, stride=2)
        self.dec3 = _DoubleConv(b * 8, b * 4)
        self.up2 = nn.ConvTranspose2d(b * 4, b * 2, kernel_size=2, stride=2)
        self.dec2 = _DoubleConv(b * 4, b * 2)
        self.up1 = nn.ConvTranspose2d(b * 2, b, kernel_size=2, stride=2)
        self.dec1 = _DoubleConv(b * 2, b)

        self.head = nn.Conv2d(b, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        bn = self.bottleneck(self.pool(e4))

        d4 = self.dec4(torch.cat([self.up4(bn), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        out = self.head(d1)
        if self.residual:
            return torch.clamp(x[:, :3] + out, 0.0, 1.0)
        return torch.sigmoid(out)


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        mid = max(4, channels // reduction)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, mid, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, channels, 1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_pool = F.adaptive_avg_pool2d(x, 1)
        max_pool = F.adaptive_max_pool2d(x, 1)
        attn = torch.sigmoid(self.mlp(avg_pool) + self.mlp(max_pool))
        return x * attn


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_map = torch.mean(x, dim=1, keepdim=True)
        max_map, _ = torch.max(x, dim=1, keepdim=True)
        attn = torch.sigmoid(self.conv(torch.cat([avg_map, max_map], dim=1)))
        return x * attn


class CBAM(nn.Module):
    """Convolutional Block Attention Module (Channel + Spatial)."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.ca = ChannelAttention(channels, reduction=reduction)
        self.sa = SpatialAttention(kernel_size=7)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.sa(self.ca(x))


class ASPP(nn.Module):
    """Atrous Spatial Pyramid Pooling bottleneck for multi-scale shadow context."""

    def __init__(self, in_ch: int, out_ch: int, rates: Tuple[int, int, int] = (1, 6, 12)):
        super().__init__()
        self.b0 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(in_ch, out_ch, 3, padding=r, dilation=r, bias=False),
                    nn.BatchNorm2d(out_ch),
                    nn.ReLU(inplace=True),
                )
                for r in rates
            ]
        )
        self.pool_branch = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.ReLU(inplace=True),
        )
        self.proj = nn.Sequential(
            nn.Conv2d(out_ch * (2 + len(rates)), out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = [self.b0(x)] + [b(x) for b in self.branches]
        p = F.interpolate(self.pool_branch(x), size=x.shape[2:], mode="bilinear", align_corners=False)
        feats.append(p)
        return self.proj(torch.cat(feats, dim=1))


class HighFreqBranch(nn.Module):
    """High-frequency edge extraction branch to preserve crisp document strokes."""

    def __init__(self, out_ch: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        low_pass = F.avg_pool2d(rgb, kernel_size=5, stride=1, padding=2)
        high_freq = rgb - low_pass
        return self.net(high_freq)


class _BasicBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.downsample = (
            nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False), nn.BatchNorm2d(out_ch))
            if stride != 1 or in_ch != out_ch
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


def _make_resnet_layer(in_ch: int, out_ch: int, blocks: int, stride: int) -> nn.Sequential:
    layers = [_BasicBlock(in_ch, out_ch, stride=stride)]
    for _ in range(1, blocks):
        layers.append(_BasicBlock(out_ch, out_ch, stride=1))
    return nn.Sequential(*layers)


class _DecoderStage(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.conv = _DoubleConv(in_ch + skip_ch, out_ch)
        self.cbam = CBAM(out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x_up = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        return self.cbam(self.conv(torch.cat([x_up, skip], dim=1)))


class ResFreqAttnUNet(nn.Module):
    """Proposed modular 1-stage architecture for Hybrid Prior-Guided Shadow Removal."""

    def __init__(self, in_channels: int = 4, out_channels: int = 3, pretrained_encoder: bool = False):
        super().__init__()
        self.in_channels = in_channels

        if _tv_resnet34 is not None:
            weights = ResNet34_Weights.DEFAULT if pretrained_encoder else None
            backbone = _tv_resnet34(weights=weights)
            conv1 = adapt_first_conv_to_4ch(backbone.conv1) if in_channels == 4 else backbone.conv1
            self.stem = nn.Sequential(conv1, backbone.bn1, backbone.relu)
            self.maxpool = backbone.maxpool
            self.layer1 = backbone.layer1
            self.layer2 = backbone.layer2
            self.layer3 = backbone.layer3
            self.layer4 = backbone.layer4
        else:
            conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
            if in_channels == 4:
                conv1 = adapt_first_conv_to_4ch(conv1)
            self.stem = nn.Sequential(conv1, nn.BatchNorm2d(64), nn.ReLU(inplace=True))
            self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
            self.layer1 = _make_resnet_layer(64, 64, 3, stride=1)
            self.layer2 = _make_resnet_layer(64, 128, 4, stride=2)
            self.layer3 = _make_resnet_layer(128, 256, 6, stride=2)
            self.layer4 = _make_resnet_layer(256, 512, 3, stride=2)

        self.aspp = ASPP(512, 256)
        self.cbam_bn = CBAM(256)

        self.dec4 = _DecoderStage(256, 256, 256)
        self.dec3 = _DecoderStage(256, 128, 128)
        self.dec2 = _DecoderStage(128, 64, 64)
        self.dec1 = _DecoderStage(64, 64, 64)

        self.hf_branch = HighFreqBranch(out_ch=32)
        self.refine = nn.Sequential(
            _DoubleConv(64 + 32, 48),
            nn.Conv2d(48, out_channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rgb = x[:, :3]
        s0 = self.stem(x)
        e1 = self.layer1(self.maxpool(s0))
        e2 = self.layer2(e1)
        e3 = self.layer3(e2)
        e4 = self.layer4(e3)

        bn = self.cbam_bn(self.aspp(e4))
        d4 = self.dec4(bn, e3)
        d3 = self.dec3(d4, e2)
        d2 = self.dec2(d3, e1)
        d1 = self.dec1(d2, s0)

        d0 = F.interpolate(d1, size=rgb.shape[2:], mode="bilinear", align_corners=False)
        hf = self.hf_branch(rgb)
        delta_rgb = self.refine(torch.cat([d0, hf], dim=1))
        return torch.clamp(rgb + delta_rgb, 0.0, 1.0)


def export_to_onnx(
    model: nn.Module,
    onnx_path: str,
    in_channels: int = 4,
    img_size: int = 512,
    opset: int = 18,
) -> str:
    """Export PyTorch shadow removal model to a single-file ONNX graph."""
    os.makedirs(os.path.dirname(os.path.abspath(onnx_path)), exist_ok=True)
    model_cpu = model.eval().cpu()
    dummy = torch.randn(1, in_channels, img_size, img_size, dtype=torch.float32)
    export_kwargs = dict(
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
    )
    try:
        torch.onnx.export(model_cpu, dummy, onnx_path, dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model_cpu, dummy, onnx_path, **export_kwargs)
    return onnx_path


def verify_onnx_parity(
    model: nn.Module,
    onnx_path: str,
    in_channels: int = 4,
    img_size: int = 512,
    seed: int = 42,
) -> float:
    """Verify numerical parity between PyTorch and ONNX Runtime outputs."""
    import onnxruntime as ort

    rng = np.random.default_rng(seed)
    x_np = rng.uniform(0.0, 1.0, size=(1, in_channels, img_size, img_size)).astype(np.float32)

    model_cpu = model.eval().cpu()
    with torch.no_grad():
        pt_out = model_cpu(torch.from_numpy(x_np)).numpy()

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    ort_out = sess.run(None, {in_name: x_np})[0]
    return float(np.max(np.abs(pt_out - ort_out)))
