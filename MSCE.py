import torch
import torch.nn as nn


class BConv1D(nn.Module):

    def __init__(self, ch_in, ch_out, k, s):
        super().__init__()

        self.conv = nn.Conv1d(
            in_channels=ch_in,
            out_channels=ch_out,
            kernel_size=k,
            stride=s,
            padding=k // 2,
            bias=False
        )
        self.bn = nn.BatchNorm1d(ch_out)
        self.act = nn.GELU()

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        return x


class MSCE1D(nn.Module):

    def __init__(self, hidden_size, out_channels):
        super().__init__()

        self.branch1 = nn.Sequential(
            BConv1D(
                ch_in=hidden_size,
                ch_out=out_channels,
                k=1,
                s=1
            ),
            BConv1D(
                ch_in=out_channels,
                ch_out=out_channels,
                k=3,
                s=1
            ),
            BConv1D(
                ch_in=out_channels,
                ch_out=out_channels,
                k=1,
                s=1
            )
        )


        self.pool1 = nn.MaxPool1d(
            kernel_size=3,
            stride=1,
            padding=1
        )
        self.pool2 = nn.MaxPool1d(
            kernel_size=5,
            stride=1,
            padding=2
        )
        self.pool3 = nn.MaxPool1d(
            kernel_size=7,
            stride=1,
            padding=3
        )


        self.fuse_conv = nn.Sequential(
            BConv1D(
                ch_in=4 * out_channels,
                ch_out=out_channels,
                k=1,
                s=1
            )
        )


        self.direct_conv = BConv1D(
            ch_in=hidden_size,
            ch_out=out_channels,
            k=1,
            s=1
        )


        self.out_conv = BConv1D(
            ch_in=2 * out_channels,
            ch_out=out_channels,
            k=1,
            s=1
        )

    def forward(self, x):

        x = x.permute(0, 2, 1).contiguous()


        feat1 = self.branch1(x)

        p1 = self.pool1(feat1)
        p2 = self.pool2(feat1)
        p3 = self.pool3(feat1)

        pooled = torch.cat(
            [feat1, p1, p2, p3],
            dim=1
        )

        fused = self.fuse_conv(pooled)

        shortcut = self.direct_conv(x)
        out = torch.cat(
            [fused, shortcut],
            dim=1
        )

        out = self.out_conv(out)

        out = out.permute(0, 2, 1).contiguous()

        return out