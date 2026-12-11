"""PyTorch model definitions, composite loss, and ONNX export utilities."""

from __future__ import annotations

import os
from typing import Dict, Tuple

import numpy as np
import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet34_Weights, resnet34


def adapt_first_conv_to_4ch(conv3: nn.Conv2d) -> nn.Conv2d:
    """Expand a 3-channel Conv2d to 4 channels using mean-scaled prior weights."""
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
        conv4.weight[:, 3:4].copy_(conv3.weight.mean(dim=1, keepdim=True) * 0.25)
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
    """Squeeze-and-excitation style channel attention using both avg and max pooling."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        mid = max(8, channels // reduction)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, mid, 1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, channels, 1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_w = self.mlp(F.adaptive_avg_pool2d(x, 1))
        max_w = self.mlp(F.adaptive_max_pool2d(x, 1))
        return x * torch.sigmoid(avg_w + max_w)


class SpatialAttention(nn.Module):
    """Spatial attention emphasizing shadow boundaries and document regions."""

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_map = x.mean(dim=1, keepdim=True)
        max_map = x.amax(dim=1, keepdim=True)
        attn = torch.sigmoid(self.conv(torch.cat([avg_map, max_map], dim=1)))
        return x * attn


class CBAM(nn.Module):
    """Channel + Spatial Attention block."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        self.ca = ChannelAttention(channels, reduction=reduction)
        self.sa = SpatialAttention()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.sa(self.ca(x))


class ASPPBottleneck(nn.Module):
    """Multi-scale dilated context aggregation + CBAM at the U-Net bottleneck."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        branch_ch = out_ch // 4
        groups = min(16, branch_ch)
        self.b0 = nn.Sequential(
            nn.Conv2d(in_ch, branch_ch, 1, bias=False),
            nn.GroupNorm(groups, branch_ch),
            nn.SiLU(inplace=True),
        )
        self.b1 = nn.Sequential(
            nn.Conv2d(in_ch, branch_ch, 3, padding=2, dilation=2, bias=False),
            nn.GroupNorm(groups, branch_ch),
            nn.SiLU(inplace=True),
        )
        self.b2 = nn.Sequential(
            nn.Conv2d(in_ch, branch_ch, 3, padding=4, dilation=4, bias=False),
            nn.GroupNorm(groups, branch_ch),
            nn.SiLU(inplace=True),
        )
        self.pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch, branch_ch, 1, bias=False),
            nn.GroupNorm(groups, branch_ch),
            nn.SiLU(inplace=True),
        )
        self.proj = nn.Sequential(
            nn.Conv2d(branch_ch * 4, out_ch, 1, bias=False),
            nn.GroupNorm(min(32, out_ch), out_ch),
            nn.SiLU(inplace=True),
        )
        self.cbam = CBAM(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = F.interpolate(self.pool(x), size=x.shape[2:], mode="bilinear", align_corners=False)
        out = self.proj(torch.cat([self.b0(x), self.b1(x), self.b2(x), p], dim=1))
        return self.cbam(out)


class DecoderBlock(nn.Module):
    """Bilinear upsampling + CBAM-gated skip fusion + double 3x3 residual refinement."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.skip_attn = CBAM(skip_ch) if skip_ch > 0 else None
        total_ch = in_ch + skip_ch
        groups = min(16, out_ch)
        self.conv = nn.Sequential(
            nn.Conv2d(total_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_ch),
            nn.SiLU(inplace=True),
        )
        self.shortcut = (
            nn.Conv2d(total_ch, out_ch, 1, bias=False)
            if total_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None = None) -> torch.Tensor:
        if skip is not None:
            x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
            if self.skip_attn is not None:
                skip = self.skip_attn(skip)
            x = torch.cat([x, skip], dim=1)
        else:
            x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        return self.conv(x) + self.shortcut(x)


class ResFreqAttnUNet(nn.Module):
    """Proposed modular 1-stage architecture for Hybrid Prior-Guided Shadow Removal."""

    def __init__(self, pretrained: bool = False, in_channels: int = 4, pretrained_encoder: bool | None = None):
        super().__init__()
        if pretrained_encoder is not None:
            pretrained = pretrained_encoder
        self.in_channels = in_channels
        weights = ResNet34_Weights.DEFAULT if pretrained else None
        backbone = resnet34(weights=weights)

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        if in_channels == 3:
            conv1 = backbone.conv1
        else:
            conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
            with torch.no_grad():
                conv1.weight[:, :3, :, :].copy_(backbone.conv1.weight)
                if pretrained:
                    conv1.weight[:, 3:, :, :].copy_(backbone.conv1.weight.mean(dim=1, keepdim=True) * 0.25)

        self.stem = nn.Sequential(conv1, backbone.bn1, backbone.relu)
        self.maxpool = backbone.maxpool
        self.enc1 = backbone.layer1
        self.enc2 = backbone.layer2
        self.enc3 = backbone.layer3
        self.enc4 = backbone.layer4

        self.bottleneck = ASPPBottleneck(512, 512)

        self.dec4 = DecoderBlock(512, 256, 256)
        self.dec3 = DecoderBlock(256, 128, 128)
        self.dec2 = DecoderBlock(128, 64, 64)
        self.dec1 = DecoderBlock(64, 64, 64)
        self.dec0 = DecoderBlock(64, 0, 32)

        hf_in_ch = 6 + max(0, in_channels - 3)
        self.hf_branch = nn.Sequential(
            nn.Conv2d(hf_in_ch, 16, 3, padding=1, bias=False),
            nn.GroupNorm(4, 16),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 16, 3, padding=1, bias=False),
            nn.GroupNorm(4, 16),
            nn.SiLU(inplace=True),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(32 + 16, 32, 3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=True),
        )

        self.residual_head = nn.Sequential(
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 3, 1, bias=True),
        )
        nn.init.normal_(self.residual_head[-1].weight, mean=0.0, std=1e-4)
        nn.init.zeros_(self.residual_head[-1].bias)

        self.mask_head = nn.Sequential(
            nn.Conv2d(32, 16, 3, padding=1, bias=False),
            nn.GroupNorm(4, 16),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 1, 1, bias=True),
        )

    def encoder_parameters(self):
        for mod in (self.stem, self.enc1, self.enc2, self.enc3, self.enc4):
            yield from mod.parameters()

    def decoder_parameters(self):
        for mod in (
            self.bottleneck, self.dec4, self.dec3, self.dec2, self.dec1,
            self.dec0, self.hf_branch, self.fuse, self.residual_head, self.mask_head,
        ):
            yield from mod.parameters()

    def forward(self, x: torch.Tensor, return_aux: bool = False) -> Dict[str, torch.Tensor]:
        x_rgb = x[:, :3, :, :]
        x_rgb_norm = (x_rgb - self.mean) / self.std
        if self.in_channels > 3:
            x_extra = x[:, 3:, :, :]
            x_norm = torch.cat([x_rgb_norm, (x_extra - 0.5) / 0.5], dim=1)
        else:
            x_norm = x_rgb_norm

        e0 = self.stem(x_norm)
        e1 = self.enc1(self.maxpool(e0))
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)

        b = self.bottleneck(e4)
        d4 = self.dec4(b, e3)
        d3 = self.dec3(d4, e2)
        d2 = self.dec2(d3, e1)
        d1 = self.dec1(d2, e0)
        d0 = self.dec0(d1, None)

        if d0.shape[2:] != x.shape[2:]:
            d0 = F.interpolate(d0, size=x.shape[2:], mode="bilinear", align_corners=False)

        x_hf = x_rgb - F.avg_pool2d(x_rgb, kernel_size=5, stride=1, padding=2)
        hf_in = torch.cat([x_rgb, x_hf, x[:, 3:, :, :]], dim=1) if self.in_channels > 3 else torch.cat([x_rgb, x_hf], dim=1)
        hf_feat = self.hf_branch(hf_in)
        feat = self.fuse(torch.cat([d0, hf_feat], dim=1))

        delta = self.residual_head(feat)
        pred_raw = x_rgb + delta
        pred = torch.clamp(pred_raw, 0.0, 1.0)

        out = {"pred": pred, "pred_raw": pred_raw, "delta": delta}
        if return_aux:
            out["mask_logits"] = self.mask_head(feat)
        return out


def _gaussian_window(window_size: int = 11, sigma: float = 1.5, channels: int = 3) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    kernel_2d = torch.outer(g, g)
    return kernel_2d.view(1, 1, window_size, window_size).repeat(channels, 1, 1, 1)


def compute_ssim_torch(pred: torch.Tensor, target: torch.Tensor, window: torch.Tensor) -> torch.Tensor:
    """Compute structural similarity (SSIM) in float32 over RGB tensors in [0, 1]."""
    pad = window.shape[-1] // 2
    channels = pred.shape[1]
    mu1 = F.conv2d(pred, window, padding=pad, groups=channels)
    mu2 = F.conv2d(target, window, padding=pad, groups=channels)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(pred * pred, window, padding=pad, groups=channels) - mu1_sq
    sigma2_sq = F.conv2d(target * target, window, padding=pad, groups=channels) - mu2_sq
    sigma12 = F.conv2d(pred * target, window, padding=pad, groups=channels) - mu1_mu2

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2) + 1e-8
    return (num / den).mean()


class ShadowRemovalLoss(nn.Module):
    """Composite loss with shadow-weighted L1, SSIM, Sobel edge, normalized boundary, YCbCr chroma, and mask loss."""

    def __init__(
        self,
        shadow_weight: float = 2.0,
        w_ssim: float = 0.30,
        w_edge: float = 0.10,
        w_mask: float = 0.10,
        w_boundary: float = 0.25,
        w_chroma: float = 0.25,
    ):
        super().__init__()
        self.shadow_weight = shadow_weight
        self.w_ssim = w_ssim
        self.w_edge = w_edge
        self.w_mask = w_mask
        self.w_boundary = w_boundary
        self.w_chroma = w_chroma

        self.register_buffer("ssim_win", _gaussian_window(11, 1.5, 3))

        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32)
        sobel_y = sobel_x.t()
        self.register_buffer("sobel_x", sobel_x.view(1, 1, 3, 3).repeat(3, 1, 1, 1))
        self.register_buffer("sobel_y", sobel_y.view(1, 1, 3, 3).repeat(3, 1, 1, 1))

    def _edge_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        px = F.conv2d(pred, self.sobel_x, padding=1, groups=3)
        py = F.conv2d(pred, self.sobel_y, padding=1, groups=3)
        tx = F.conv2d(target, self.sobel_x, padding=1, groups=3)
        ty = F.conv2d(target, self.sobel_y, padding=1, groups=3)
        return 0.5 * (F.l1_loss(px, tx) + F.l1_loss(py, ty))

    @staticmethod
    def _mask_loss(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, mask)
        probs = torch.sigmoid(logits)
        inter = (probs * mask).sum(dim=(1, 2, 3))
        union = probs.sum(dim=(1, 2, 3)) + mask.sum(dim=(1, 2, 3))
        dice = 1.0 - ((2.0 * inter + 1e-4) / (union + 1e-4)).mean()
        return 0.5 * bce + 0.5 * dice

    @staticmethod
    def _rgb_to_cbcr(rgb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        r = rgb[:, 0:1, :, :]
        g = rgb[:, 1:2, :, :]
        b = rgb[:, 2:3, :, :]
        cb = -0.168736 * r - 0.331264 * g + 0.500000 * b
        cr = 0.500000 * r - 0.418688 * g - 0.081312 * b
        return cb, cr

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
        mask_logits: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        p32 = pred.float()
        t32 = target.float()
        m32 = mask.float()

        weights = 1.0 + self.shadow_weight * m32
        abs_diff = torch.abs(p32 - t32)
        l1_weighted = (weights * abs_diff).mean()
        range_reg = (F.relu(p32 - 1.0) + F.relu(-p32)).mean()

        dil = F.max_pool2d(m32, kernel_size=11, stride=1, padding=5)
        ero = -F.max_pool2d(-m32, kernel_size=11, stride=1, padding=5)
        boundary = torch.clamp(dil - ero, 0.0, 1.0)
        bnd_denom = boundary.sum() * 3.0 + 1e-6
        loss_boundary = (boundary * abs_diff).sum() / bnd_denom

        cb_p, cr_p = self._rgb_to_cbcr(p32)
        cb_t, cr_t = self._rgb_to_cbcr(t32)
        loss_chroma = (weights * (torch.abs(cb_p - cb_t) + torch.abs(cr_p - cr_t))).mean()

        ssim_val = compute_ssim_torch(p32, t32, self.ssim_win)
        loss_ssim = 1.0 - ssim_val
        loss_edge = self._edge_loss(p32, t32)

        total = (
            l1_weighted
            + 0.5 * range_reg
            + self.w_ssim * loss_ssim
            + self.w_edge * loss_edge
            + self.w_boundary * loss_boundary
            + self.w_chroma * loss_chroma
        )
        loss_mask_val = 0.0
        if mask_logits is not None and self.w_mask > 0.0:
            lm = self._mask_loss(mask_logits.float(), m32)
            total = total + self.w_mask * lm
            loss_mask_val = float(lm.detach().item())

        stats = {
            "total": float(total.detach().item()),
            "l1_w": float(l1_weighted.detach().item()),
            "ssim": float(ssim_val.detach().item()),
            "edge": float(loss_edge.detach().item()),
            "boundary": float(loss_boundary.detach().item()),
            "chroma": float(loss_chroma.detach().item()),
            "mask": loss_mask_val,
        }
        return total, stats


class ONNXExportWrapper(nn.Module):
    """Inference-only wrapper returning (pred, delta) for ResFreqAttnUNet."""

    def __init__(self, model: ResFreqAttnUNet):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out = self.model(x, return_aux=False)
        return out["pred"], out["delta"]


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
    if isinstance(model_cpu, ResFreqAttnUNet):
        export_mod: nn.Module = ONNXExportWrapper(model_cpu).eval()
        output_names = ["pred", "delta"]
        dyn_axes = {"input": {0: "batch"}, "pred": {0: "batch"}, "delta": {0: "batch"}}
    else:
        export_mod = model_cpu
        output_names = ["output"]
        dyn_axes = {"input": {0: "batch"}, "output": {0: "batch"}}

    dummy = torch.randn(1, in_channels, img_size, img_size, dtype=torch.float32)
    exported = False
    try:
        batch_dim = torch.export.Dim("batch", min=1, max=32)
        torch.onnx.export(
            export_mod,
            (dummy,),
            onnx_path,
            input_names=["input"],
            output_names=output_names,
            opset_version=opset,
            dynamic_shapes={"x": {0: batch_dim}},
            dynamo=True,
            external_data=False,
        )
        exported = True
    except Exception:
        pass

    if not exported:
        torch.onnx.export(
            export_mod,
            dummy,
            onnx_path,
            input_names=["input"],
            output_names=output_names,
            opset_version=opset,
            dynamic_axes=dyn_axes,
            do_constant_folding=True,
            dynamo=False,
        )

    sidecar = onnx_path + ".data"
    if os.path.exists(sidecar):
        proto = onnx.load(onnx_path, load_external_data=True)
        onnx.save_model(proto, onnx_path, save_as_external_data=False)
        os.remove(sidecar)

    onnx.checker.check_model(onnx_path)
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
        raw_out = model_cpu(torch.from_numpy(x_np))
        pt_out = raw_out["pred"].numpy() if isinstance(raw_out, dict) else raw_out.numpy()

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    ort_out = sess.run(None, {in_name: x_np})[0]
    return float(np.max(np.abs(pt_out - ort_out)))
