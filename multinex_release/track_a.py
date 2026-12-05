"""Track A cross-branch inference modules using the frozen Multinex forward path."""

import torch
from torch import nn
from torch.nn import functional as F

from .upstream import LayerNormalization, Multinex


class CrossBranchBridge(nn.Module):
    def __init__(self, channels=39, rank=8):
        super().__init__()
        self.norm_l = LayerNormalization(channels)
        self.norm_c = LayerNormalization(channels)
        self.reduce = nn.Conv2d(2 * channels, rank, 1, bias=True)
        self.dw = nn.Conv2d(rank, rank, 3, padding=1, groups=rank, bias=True)
        self.expand = nn.Conv2d(rank, 2 * channels, 1, bias=True)
        nn.init.zeros_(self.expand.weight)
        nn.init.zeros_(self.expand.bias)

    def forward(self, f_l, f_c):
        joined = torch.cat((self.norm_l(f_l), self.norm_c(f_c)), dim=1)
        hidden = F.silu(self.dw(F.silu(self.reduce(joined))))
        d_l, d_c = self.expand(hidden).chunk(2, dim=1)
        return f_l + d_l, f_c + d_c


class BridgeMultinex(Multinex):
    def __init__(self, **options):
        super().__init__(**options)
        self.bridge_pre_mid = CrossBranchBridge(self.C)
        self.bridge_pre_heads = CrossBranchBridge(self.C)

    def forward(self, rgb):
        l_stack = self.illum_extractor(rgb)
        c_stack = self.chroma_extractor(rgb)
        f_l = self.illum_pre_seq(self.illum_stem(l_stack))
        f_c = self.chroma_pre_seq(self.chroma_stem(c_stack))
        if self.use_illum_attn:
            l_att = self._att_project_to_C(self.illum_att(l_stack), self.illum_att_proj)
            f_l = f_l * torch.sigmoid(l_att)
        if self.use_chroma_attn:
            c_att = self._att_project_to_C(self.chroma_att(c_stack), self.chroma_att_proj)
            f_c = f_c * torch.sigmoid(c_att)
        f_l, f_c = self.bridge_pre_mid(f_l, f_c)
        f_l, f_c = self.bridge_pre_heads(self.illum_mid_seq(f_l), self.chroma_mid_seq(f_c))
        l_hat = self._apply_head_act(self.head_luma(f_l), self.luma_head_act)
        c_hat = self._apply_head_act(self.head_chroma(f_c), self.chroma_head_act)
        out = c_hat * l_hat
        return out + rgb if self.retinex_residual else out
