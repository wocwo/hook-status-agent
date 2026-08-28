"""CS-YOLO building blocks: C3k2 dual-kernel fusion, SWC, CBAM (Chen 2026 §§3.2.2–3.2.3)."""

from __future__ import annotations

import torch
import torch.nn as nn


def _autopad(k: int, p: int | None = None) -> int:
    return k // 2 if p is None else p


class ConvBNAct(nn.Module):
    def __init__(self, c1: int, c2: int, k: int = 1, s: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, _autopad(k), bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class DualKernelFusion(nn.Module):
    """Eq. (3.1)  Y = X + Conv1x1(Concat[Conv_k1(X), Conv_k2(X)])."""

    def __init__(self, c: int, k1: int = 3, k2: int = 5):
        super().__init__()
        hidden = max(c // 2, 8)
        self.b1 = ConvBNAct(c, hidden, k1, 1)
        self.b2 = ConvBNAct(c, hidden, k2, 1)
        self.proj = ConvBNAct(hidden * 2, c, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.proj(torch.cat([self.b1(x), self.b2(x)], dim=1))
        return x + y


class C3k2MS(nn.Module):
    """Paper C3k2: CSP wrap around dual-kernel residual fusion, k ∈ {3,5,7}."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        k1: int = 3,
        k2: int = 5,
        e: float = 0.5,
    ):
        super().__init__()
        c_ = max(int(c2 * e), 8)
        self.cv1 = ConvBNAct(c1, c_, 1, 1)
        self.cv2 = ConvBNAct(c1, c_, 1, 1)
        self.m = nn.Sequential(*[DualKernelFusion(c_, k1, k2) for _ in range(max(n, 1))])
        self.cv3 = ConvBNAct(2 * c_, c2, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cv3(torch.cat([self.m(self.cv1(x)), self.cv2(x)], dim=1))


class SWC(nn.Module):
    """Synergetic Spatial-and-Channel attention (Eq. 3.2–3.3). Recall-oriented."""

    def __init__(self, c1: int, reduction: int = 16):
        super().__init__()
        hidden = max(c1 // max(reduction, 1), 4)
        self.mlp = nn.Sequential(
            nn.Linear(c1 * 2, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, c1, bias=False),
        )
        self.spatial = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        gap = x.mean(dim=(2, 3))
        gmp = x.amax(dim=(2, 3))
        mc = self.sigmoid(self.mlp(torch.cat([gap, gmp], dim=1))).view(b, c, 1, 1)
        mean_c = x.mean(dim=1, keepdim=True)
        max_c = x.amax(dim=1, keepdim=True)
        ms = self.sigmoid(self.spatial(torch.cat([mean_c, max_c], dim=1)))
        return x * mc * ms


class CBAM(nn.Module):
    """Neck CBAM gate — precision-oriented (paper M2/M3). Identity channels."""

    def __init__(self, c1: int, reduction: int = 16):
        super().__init__()
        hidden = max(c1 // max(reduction, 1), 4)
        self.mlp = nn.Sequential(
            nn.Conv2d(c1, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, c1, 1, bias=False),
        )
        self.spatial = nn.Conv2d(2, 1, 7, padding=3, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mc = self.sigmoid(self.mlp(x.mean(dim=(2, 3), keepdim=True)) + self.mlp(x.amax(dim=(2, 3), keepdim=True)))
        x = x * mc
        mean_c = x.mean(dim=1, keepdim=True)
        max_c = x.amax(dim=1, keepdim=True)
        ms = self.sigmoid(self.spatial(torch.cat([mean_c, max_c], dim=1)))
        return x * ms
