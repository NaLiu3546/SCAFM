import torch
import torch.nn as nn
import torch.nn.functional as F

class SpatialOperation1D(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(dim, dim, kernel_size=3, padding=1, groups=dim),
            nn.BatchNorm1d(dim),
            nn.ReLU(True),
            nn.Conv1d(dim, 1, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )
    def forward(self, x):

        return x * self.block(x)

class ChannelOperation1D(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.block = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(dim, dim, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )
    def forward(self, x):

        return x * self.block(x)

class RoCAS(nn.Module):

    def __init__(self, dim=512, attn_bias=False, proj_drop=0.):
        super().__init__()
        self.qkv = nn.Conv1d(dim, 3 * dim, kernel_size=1, bias=attn_bias)
        self.oper_q = nn.Sequential(
            SpatialOperation1D(dim),
            ChannelOperation1D(dim),
        )
        self.oper_k = nn.Sequential(
            SpatialOperation1D(dim),
            ChannelOperation1D(dim),
        )
        self.dwc = nn.Conv1d(dim, dim, kernel_size=3, padding=1, groups=dim)  # 深度可分卷积

        self.proj = nn.Conv1d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):

        q, k, v = self.qkv(x).chunk(3, dim=1)  
        q = self.oper_q(q)
        k = self.oper_k(k)
        out = self.proj(self.dwc(q + k) * v)
        out = self.proj_drop(out)
        return out



