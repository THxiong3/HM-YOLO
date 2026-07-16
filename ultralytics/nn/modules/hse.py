import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNAct(nn.Module):
    """Conv + BN + SiLU."""

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, act=True):
        super().__init__()
        if p is None:
            p = k // 2
        self.conv = nn.Conv2d(c1, c2, k, s, p, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU(inplace=True) if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class HSE(nn.Module):
    """
    HSE: Hodge Structural Enhancement.

    This is the original HSE implementation used in FULL-YOLO.
    It extracts gradient, divergence-like, and curl-like structural responses
    using fixed differential kernels.
    """

    def __init__(self, c1, c2=None, k=3, use_gate=True):
        super().__init__()
        c2 = c1 if c2 is None else c2

        self.c1 = int(c1)
        self.c2 = int(c2)
        self.k = int(k)
        self.use_gate = bool(use_gate)

        self.proj = ConvBNAct(self.c1, self.c2, k=1, s=1) if self.c1 != self.c2 else nn.Identity()

        kx = torch.tensor(
            [[-1.0, 0.0, 1.0],
             [-2.0, 0.0, 2.0],
             [-1.0, 0.0, 1.0]]
        ).view(1, 1, 3, 3) / 8.0

        ky = torch.tensor(
            [[-1.0, -2.0, -1.0],
             [ 0.0,  0.0,  0.0],
             [ 1.0,  2.0,  1.0]]
        ).view(1, 1, 3, 3) / 8.0

        self.register_buffer("kx", kx)
        self.register_buffer("ky", ky)

        self.structure_gate = nn.Sequential(
            ConvBNAct(self.c2 * 5, self.c2, k=1, s=1),
            ConvBNAct(self.c2, self.c2, k=3, s=1, g=self.c2),
            nn.Conv2d(self.c2, self.c2, 1, 1, 0, bias=True),
            nn.Sigmoid(),
        )

        self.detail_encoder = nn.Sequential(
            ConvBNAct(self.c2 * 4, self.c2, k=1, s=1),
            ConvBNAct(self.c2, self.c2, k=self.k, s=1, g=self.c2),
            ConvBNAct(self.c2, self.c2, k=1, s=1),
        )

        self.gamma = nn.Parameter(torch.tensor(0.1))
        self.out = ConvBNAct(self.c2, self.c2, k=1, s=1)

    def _dw_conv(self, x, kernel):
        c = x.shape[1]
        weight = kernel.to(dtype=x.dtype, device=x.device).repeat(c, 1, 1, 1)
        return F.conv2d(x, weight, bias=None, stride=1, padding=1, groups=c)

    def forward(self, x):
        x = self.proj(x)

        gx = self._dw_conv(x, self.kx)
        gy = self._dw_conv(x, self.ky)

        gxx = self._dw_conv(gx, self.kx)
        gyy = self._dw_conv(gy, self.ky)
        gxy = self._dw_conv(gx, self.ky)
        gyx = self._dw_conv(gy, self.kx)

        div = gxx + gyy
        curl = gyx - gxy

        detail = self.detail_encoder(torch.cat([gx, gy, div, curl], dim=1))

        if self.use_gate:
            gate = self.structure_gate(
                torch.cat([x, gx.abs(), gy.abs(), div.abs(), curl.abs()], dim=1)
            )
            detail = gate * detail

        out = x + self.gamma.to(dtype=x.dtype) * detail
        return self.out(out)


__all__ = ["HSE"]
