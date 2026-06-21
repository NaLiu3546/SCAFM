import torch
import torch.nn as nn
import torch.nn.functional as F

class DWConv1D(nn.Module):
    def __init__(self, in_channels, kernel_size=3):
        super(DWConv1D, self).__init__()
        self.dwconv = nn.Conv1d(in_channels, in_channels, kernel_size, padding=kernel_size//2, groups=in_channels)

    def forward(self, x):
        # x: (B, L, C) → (B, C, L)
        x = x.transpose(1, 2)
        x = self.dwconv(x)
        x = x.transpose(1, 2)
        return x

class SE1D(nn.Module):
    def __init__(self, hidden_dim, reduction=16):
        super(SE1D, self).__init__()
        self.fc1 = nn.Linear(hidden_dim, hidden_dim // reduction, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(hidden_dim // reduction, hidden_dim, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, l, d = x.size()
        y = x.mean(dim=1)
        y = self.fc1(y)
        y = self.relu(y)
        y = self.fc2(y)
        y = self.sigmoid(y).unsqueeze(1)
        return x * y

class CAGLU(nn.Module):
    def __init__(self, in_features, out_features=None, hidden_features=None, reduction=16, drop=0.1):
        super(CAGLU, self).__init__()

        hidden_features = hidden_features or in_features
        out_features = out_features or in_features

        self.linear_a = nn.Linear(in_features, hidden_features)
        self.dwconv = DWConv1D(hidden_features)
        
        self.linear_b = nn.Linear(in_features, hidden_features)
        self.se = SE1D(hidden_features, reduction)

        self.act = nn.GELU()
        self.dropout = nn.Dropout(drop)


        if in_features != out_features:
            self.residual = nn.Linear(in_features, out_features)
        else:
            self.residual = nn.Identity()

        if hidden_features != out_features:
            self.proj_out = nn.Linear(hidden_features, out_features)
        else:
            self.proj_out = nn.Identity()

    def forward(self, x):
        xa = self.linear_a(x)
        xa = self.dwconv(xa)


        xb = self.linear_b(x)
        xb = self.se(xb)

        out = xa + xb
        out = self.proj_out(out)
        out = self.act(out)            
        out = self.dropout(out)
        return out + self.residual(x)
