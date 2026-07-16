"""
MSIDM: Mobius Scale-specific Increment Decoupling Module.

Ablation switches:
    use_mu_gate=True:
        I = G_high - μ * G_low

    use_mu_gate=False:
        I = G_high - G_low

    use_task_gate=True:
        fused = β * loc + (1 - β) * cls

    use_task_gate=False:
        fused = loc + cls

    use_zeta=True:
        G_low = Z_low(low), G_high = Z_high(A(high))

    use_zeta=False:
        I = A(high) - low
"""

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


class MobiusIncrementExtractor(nn.Module):
    def __init__(self, c_low, c_high, k=3, use_mu_gate=True, use_zeta=True):
        super().__init__()

        self.c_low = int(c_low)
        self.c_high = int(c_high)
        self.k = int(k)
        self.use_mu_gate = bool(use_mu_gate)
        self.use_zeta = bool(use_zeta)

        self.high_proj = ConvBNAct(self.c_high, self.c_low, k=1, s=1)

        self.zeta_low = nn.Sequential(
            ConvBNAct(self.c_low, self.c_low, k=self.k, s=1, g=self.c_low),
            ConvBNAct(self.c_low, self.c_low, k=1, s=1),
        )

        self.zeta_high = nn.Sequential(
            ConvBNAct(self.c_low, self.c_low, k=self.k, s=1, g=self.c_low),
            ConvBNAct(self.c_low, self.c_low, k=1, s=1),
        )

        if self.use_mu_gate:
            self.mu_fn = nn.Sequential(
                ConvBNAct(self.c_low * 2, self.c_low, k=1, s=1),
                ConvBNAct(self.c_low, self.c_low, k=self.k, s=1, g=self.c_low),
                nn.Conv2d(self.c_low, self.c_low, kernel_size=1, stride=1, padding=0, bias=True),
                nn.Sigmoid(),
            )
        else:
            self.mu_fn = None

        self.increment_refine = nn.Sequential(
            ConvBNAct(self.c_low, self.c_low, k=self.k, s=1, g=self.c_low),
            ConvBNAct(self.c_low, self.c_low, k=1, s=1),
        )

        self.fuse = nn.Sequential(
            ConvBNAct(self.c_low * 3, self.c_low, k=1, s=1),
            ConvBNAct(self.c_low, self.c_low, k=self.k, s=1),
        )

        self.gamma = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):
        if not isinstance(x, (list, tuple)) or len(x) != 2:
            raise TypeError("MobiusIncrementExtractor expects [low_feature, high_feature].")

        low, high = x

        high = self.high_proj(high)

        if high.shape[-2:] != low.shape[-2:]:
            high = F.interpolate(high, size=low.shape[-2:], mode="nearest")

        if self.use_zeta:
            G_low = self.zeta_low(low)
            G_high = self.zeta_high(high)

            if self.mu_fn is not None:
                mu = self.mu_fn(torch.cat([G_low, G_high], dim=1))
                increment = G_high - mu * G_low
            else:
                increment = G_high - G_low
        else:
            increment = high - low

        increment = self.increment_refine(increment)

        out = self.fuse(torch.cat([low, high, increment], dim=1))
        out = low + self.gamma.to(dtype=low.dtype, device=low.device) * out

        return out


class IncrementGuidedTaskDecoupler(nn.Module):
    def __init__(self, c_low, c_szi, c_high, k=3, use_task_gate=True):
        super().__init__()

        self.c_low = int(c_low)
        self.c_szi = int(c_szi)
        self.c_high = int(c_high)
        self.k = int(k)
        self.use_task_gate = bool(use_task_gate)

        self.szi_proj = ConvBNAct(self.c_szi, self.c_low, k=1, s=1)
        self.high_proj = ConvBNAct(self.c_high, self.c_low, k=1, s=1)

        self.loc_branch = nn.Sequential(
            ConvBNAct(self.c_low * 2, self.c_low, k=1, s=1),
            ConvBNAct(self.c_low, self.c_low, k=self.k, s=1, g=self.c_low),
            ConvBNAct(self.c_low, self.c_low, k=1, s=1),
        )

        self.cls_branch = nn.Sequential(
            ConvBNAct(self.c_low * 2, self.c_low, k=1, s=1),
            ConvBNAct(self.c_low, self.c_low, k=self.k, s=1, g=self.c_low),
            ConvBNAct(self.c_low, self.c_low, k=1, s=1),
        )

        if self.use_task_gate:
            self.task_gate = nn.Sequential(
                ConvBNAct(self.c_low * 3, self.c_low, k=1, s=1),
                ConvBNAct(self.c_low, self.c_low, k=self.k, s=1, g=self.c_low),
                nn.Conv2d(self.c_low, self.c_low, kernel_size=1, stride=1, padding=0, bias=True),
                nn.Sigmoid(),
            )
        else:
            self.task_gate = None

        self.out = nn.Sequential(
            ConvBNAct(self.c_low * 2, self.c_low, k=1, s=1),
            ConvBNAct(self.c_low, self.c_low, k=self.k, s=1),
        )

        self.gamma = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):
        if not isinstance(x, (list, tuple)) or len(x) != 3:
            raise TypeError("IncrementGuidedTaskDecoupler expects [low_feature, inc_feature, high_feature].")

        low, inc_feat, high = x

        inc_feat = self.szi_proj(inc_feat)
        high = self.high_proj(high)

        if inc_feat.shape[-2:] != low.shape[-2:]:
            inc_feat = F.interpolate(inc_feat, size=low.shape[-2:], mode="nearest")

        if high.shape[-2:] != low.shape[-2:]:
            high = F.interpolate(high, size=low.shape[-2:], mode="nearest")

        loc = self.loc_branch(torch.cat([low, inc_feat], dim=1))
        cls = self.cls_branch(torch.cat([high, inc_feat], dim=1))

        if self.task_gate is not None:
            beta = self.task_gate(torch.cat([low, loc, cls], dim=1))
            fused = beta * loc + (1.0 - beta) * cls
        else:
            fused = loc + cls

        out = self.out(torch.cat([low, fused], dim=1))
        out = low + self.gamma.to(dtype=low.dtype, device=low.device) * out

        return out


class MSIDM(nn.Module):
    """
    YAML args:
        [k, use_mu_gate, use_task_gate, use_zeta]

    Examples:
        [3, True, True, True]       adaptive coefficient + task gate + zeta
        [3, False, True, True]      fixed coefficient
        [3, True, False, True]      direct task fusion
        [3, True, True, False]      direct high-low difference
        [3, False, False, False]    direct increment + direct task fusion
    """

    def __init__(
        self,
        c_low,
        c_high,
        k=3,
        use_mu_gate=True,
        use_task_gate=True,
        use_zeta=True,
    ):
        super().__init__()

        self.c_low = int(c_low)
        self.c_high = int(c_high)
        self.k = int(k)
        self.use_mu_gate = bool(use_mu_gate)
        self.use_task_gate = bool(use_task_gate)
        self.use_zeta = bool(use_zeta)

        self.mobius_extractor = MobiusIncrementExtractor(
            c_low=self.c_low,
            c_high=self.c_high,
            k=self.k,
            use_mu_gate=self.use_mu_gate,
            use_zeta=self.use_zeta,
        )

        self.task_decoupler = IncrementGuidedTaskDecoupler(
            c_low=self.c_low,
            c_szi=self.c_low,
            c_high=self.c_high,
            k=self.k,
            use_task_gate=self.use_task_gate,
        )

    def forward(self, x):
        if not isinstance(x, (list, tuple)) or len(x) != 2:
            raise TypeError("MSIDM expects [low_feature, high_feature].")

        low, high = x

        inc_feat = self.mobius_extractor([low, high])
        out = self.task_decoupler([low, inc_feat, high])

        return out


SIDM = MSIDM


def mobius_reconstruction_loss(recon_high, high):
    return F.mse_loss(recon_high, high)


__all__ = [
    "ConvBNAct",
    "MobiusIncrementExtractor",
    "IncrementGuidedTaskDecoupler",
    "MSIDM",
    "SIDM",
    "mobius_reconstruction_loss",
]
