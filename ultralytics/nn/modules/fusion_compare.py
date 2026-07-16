import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNAct(nn.Module):
    """Conv-BN-SiLU used for fair lightweight fusion operators."""
    def __init__(self, c1, c2, k=1, s=1, p=None, groups=1, act=True):
        super().__init__()
        if p is None:
            p = k // 2
        self.conv = nn.Conv2d(c1, c2, k, s, p, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU(inplace=True) if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


def _align_to_low(high, low):
    """Resize high-level feature to the spatial size of low-level feature."""
    if high.shape[-2:] != low.shape[-2:]:
        high = F.interpolate(high, size=low.shape[-2:], mode="nearest")
    return high


class AdjAddFusion(nn.Module):
    """
    Adjacent-scale Add Fusion.

    Inputs:
        x = [P_l, P_h]
    Output:
        F = Conv(P_l + Align(P_h))
    """
    def __init__(self, ch, k=3):
        super().__init__()
        c_low, c_high = ch[0], ch[1]
        self.c2 = c_low
        self.proj_high = ConvBNAct(c_high, c_low, 1, 1, 0)
        self.out = ConvBNAct(c_low, c_low, k, 1, k // 2)

    def forward(self, x):
        low, high = x[0], x[1]
        high = _align_to_low(self.proj_high(high), low)
        return self.out(low + high)


class AdjConcatFusion(nn.Module):
    """
    Adjacent-scale Concat Fusion.

    Inputs:
        x = [P_l, P_h]
    Output:
        F = Conv(Concat(P_l, Align(P_h)))
    """
    def __init__(self, ch, k=3):
        super().__init__()
        c_low, c_high = ch[0], ch[1]
        self.c2 = c_low
        self.proj_high = ConvBNAct(c_high, c_low, 1, 1, 0)
        self.out = ConvBNAct(c_low * 2, c_low, k, 1, k // 2)

    def forward(self, x):
        low, high = x[0], x[1]
        high = _align_to_low(self.proj_high(high), low)
        return self.out(torch.cat([low, high], dim=1))


class AdjWeightedFusion(nn.Module):
    """
    BiFPN-like weighted adjacent-scale fusion.

    Inputs:
        x = [P_l, P_h]
    Output:
        F = Conv((w_l * P_l + w_h * Align(P_h)) / (w_l + w_h + eps))
    """
    def __init__(self, ch, k=3, eps=1e-4):
        super().__init__()
        c_low, c_high = ch[0], ch[1]
        self.c2 = c_low
        self.eps = eps
        self.proj_high = ConvBNAct(c_high, c_low, 1, 1, 0)
        self.weights = nn.Parameter(torch.ones(2, dtype=torch.float32), requires_grad=True)
        self.out = ConvBNAct(c_low, c_low, k, 1, k // 2)

    def forward(self, x):
        low, high = x[0], x[1]
        high = _align_to_low(self.proj_high(high), low)

        w = torch.relu(self.weights)
        w = w / (w.sum() + self.eps)

        fused = w[0] * low + w[1] * high
        return self.out(fused)


class AdjRawDiffFusion(nn.Module):
    """
    Raw Difference Fusion.

    Inputs:
        x = [P_l, P_h]
    Difference:
        D = Align(P_h) - P_l
    Output:
        F = Conv(Concat(P_l, D))

    This directly tests whether simple adjacent-scale subtraction is enough.
    """
    def __init__(self, ch, k=3):
        super().__init__()
        c_low, c_high = ch[0], ch[1]
        self.c2 = c_low
        self.proj_high = ConvBNAct(c_high, c_low, 1, 1, 0)
        self.out = ConvBNAct(c_low * 2, c_low, k, 1, k // 2)

    def forward(self, x):
        low, high = x[0], x[1]
        high = _align_to_low(self.proj_high(high), low)
        diff = high - low
        return self.out(torch.cat([low, diff], dim=1))


class AdjEncodedDiffFusion(nn.Module):
    """
    Encoded Difference Fusion.

    Inputs:
        x = [P_l, P_h]
    Encoded difference:
        G_l = E_l(P_l)
        G_h = E_h(Align(P_h))
        D = G_h - G_l
    Output:
        F = Conv(Concat(P_l, D))

    This tests whether computing difference in a comparable encoded space
    is sufficient without the full MSIDM task-oriented recomposition.
    """
    def __init__(self, ch, k=3):
        super().__init__()
        c_low, c_high = ch[0], ch[1]
        self.c2 = c_low

        self.proj_high = ConvBNAct(c_high, c_low, 1, 1, 0)

        self.enc_low = nn.Sequential(
            ConvBNAct(c_low, c_low, 1, 1, 0),
            ConvBNAct(c_low, c_low, k, 1, k // 2, groups=c_low),
            ConvBNAct(c_low, c_low, 1, 1, 0),
        )

        self.enc_high = nn.Sequential(
            ConvBNAct(c_low, c_low, 1, 1, 0),
            ConvBNAct(c_low, c_low, k, 1, k // 2, groups=c_low),
            ConvBNAct(c_low, c_low, 1, 1, 0),
        )

        self.out = ConvBNAct(c_low * 2, c_low, k, 1, k // 2)

    def forward(self, x):
        low, high = x[0], x[1]
        high = _align_to_low(self.proj_high(high), low)

        g_low = self.enc_low(low)
        g_high = self.enc_high(high)

        diff = g_high - g_low
        return self.out(torch.cat([low, diff], dim=1))
