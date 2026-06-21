import torch
import torch.nn as nn
from timm.layers import DropPath, trunc_normal_
import torch.nn.functional as F
from einops import rearrange, repeat
import math
import warnings
warnings.filterwarnings('ignore')


class HighwayMLP(nn.Module):
    def __init__(self, size, num_layers=1, bias=-2, activation=nn.GELU()):
        super().__init__()
        self.size = size
        self.num_layers = num_layers
        self.bias = bias
        self.activation = activation
        

        self.layers = nn.ModuleList()
        for i in range(num_layers):
            layer = nn.ModuleDict({
                'linear': nn.Linear(size, size),
                'transform_gate': nn.Linear(size, size),
            })

            if layer['transform_gate'].bias is not None:
                nn.init.constant_(layer['transform_gate'].bias, bias)
            self.layers.append(layer)
    
    def forward(self, x):
        current = x
        
        for layer in self.layers:

            output = self.activation(layer['linear'](current))
            

            transform_gate = torch.sigmoid(layer['transform_gate'](current))
            

            carry_gate = 1 - transform_gate
            

            current = transform_gate * output + carry_gate * current
        
        return current


class LinearProjection(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0., bias=True):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.to_q = nn.Linear(dim, inner_dim, bias=bias)
        self.to_kv = nn.Linear(dim, inner_dim * 2, bias=bias)
        self.dim = dim
        self.inner_dim = inner_dim

    def forward(self, x, attn_kv=None):
        B_, N, C = x.shape
        if attn_kv is not None:
            attn_kv = attn_kv.unsqueeze(0).repeat(B_, 1, 1)
        else:
            attn_kv = x
        N_kv = attn_kv.size(1)
        q = self.to_q(x).reshape(B_, N, 1, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        kv = self.to_kv(attn_kv).reshape(B_, N_kv, 2, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        q = q[0]
        k, v = kv[0], kv[1]
        return q, k, v


class HighwayEnhancedAttention(nn.Module):
    def __init__(self, dim, win_size, num_heads, token_projection='linear', 
                 qkv_bias=True, qk_scale=None, attn_drop=0., proj_drop=0.,
                 use_highway=True, highway_layers=1, highway_bias=-2):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.win_size = win_size
        self.use_highway = use_highway
        

        self.attn = WindowAttention(
            dim, win_size=win_size, num_heads=num_heads,
            token_projection=token_projection, qkv_bias=qkv_bias,
            qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=proj_drop)
        

        if use_highway:
            self.highway_gate = HighwayMLP(
                dim, 
                num_layers=highway_layers,
                bias=highway_bias,
                activation=nn.GELU()
            )
            self.attention_gate = nn.Sequential(
                nn.Linear(dim * 2, dim // 4),
                nn.GELU(),
                nn.Linear(dim // 4, 1),
                nn.Sigmoid()
            )
    
    def forward(self, x, attn_kv=None, mask=None):

        attn_output = self.attn(x, attn_kv, mask)
        
        if self.use_highway:

            highway_features = self.highway_gate(x)
            

            gate_input = torch.cat([attn_output, highway_features], dim=-1)
            attention_gate = self.attention_gate(gate_input)
            

            output = attention_gate * attn_output + (1 - attention_gate) * highway_features
        else:
            output = attn_output
        
        return output


class WindowAttention(nn.Module):
    def __init__(self, dim, win_size, num_heads, token_projection='linear', qkv_bias=True, qk_scale=None, attn_drop=0.,
                 proj_drop=0.):
        super().__init__()
        self.dim = dim
        self.win_size = win_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.relative_position_bias_table = nn.Parameter(
            torch.zeros(2 * win_size - 1, num_heads))

        coords = torch.arange(win_size)
        relative_coords = coords[:, None] - coords[None, :]
        relative_coords += win_size - 1
        self.register_buffer("relative_position_index", relative_coords)

        trunc_normal_(self.relative_position_bias_table, std=.02)

        if token_projection == 'linear':
            self.qkv = LinearProjection(dim, num_heads, dim // num_heads, bias=qkv_bias)
        else:
            raise Exception("Projection error!")

        self.token_projection = token_projection
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, attn_kv=None, mask=None):
        B_, N, C = x.shape
        q, k, v = self.qkv(x, attn_kv)
        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))

        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.win_size, self.win_size, -1)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()

        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)

        attn = self.softmax(attn)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

    def extra_repr(self) -> str:
        return f'dim={self.dim}, win_size={self.win_size}, num_heads={self.num_heads}'
class WindowAttention_sparse(nn.Module):
    def __init__(self, dim, win_size, num_heads, token_projection='linear', qkv_bias=True, qk_scale=None, attn_drop=0.,
                 proj_drop=0., sparse_only: bool = False, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.win_size = win_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.sparse_only = sparse_only
        self.eps = eps

        self.relative_position_bias_table = nn.Parameter(
            torch.zeros(2 * win_size - 1, num_heads))

        coords = torch.arange(win_size)
        relative_coords = coords[:, None] - coords[None, :]
        relative_coords += win_size - 1
        self.register_buffer("relative_position_index", relative_coords)

        trunc_normal_(self.relative_position_bias_table, std=.02)

        if token_projection == 'linear':
            self.qkv = LinearProjection(dim, num_heads, dim // num_heads, bias=qkv_bias)
        else:
            raise Exception("Projection error!")

        self.token_projection = token_projection
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.softmax = nn.Softmax(dim=-1)
        self.relu = nn.ReLU()
        self.w = nn.Parameter(torch.ones(2))

    def forward(self, x, attn_kv=None, mask=None):
        B_, N, C = x.shape
        q, k, v = self.qkv(x, attn_kv)
        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))

        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.win_size, self.win_size, -1)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()

        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)

        attn_dense = self.softmax(attn)
        attn_sparse_raw = self.relu(attn) ** 2

        if self.sparse_only:
            denom = attn_sparse_raw.sum(dim=-1, keepdim=True) + self.eps
            attn_used = attn_sparse_raw / denom
        else:
            w = torch.softmax(self.w, dim=0)
            attn_used = attn_dense * w[0] + attn_sparse_raw * w[1]

        attn_used = self.attn_drop(attn_used)
        x = (attn_used @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

    def extra_repr(self) -> str:
        return f'dim={self.dim}, win_size={self.win_size}, num_heads={self.num_heads}, sparse_only={self.sparse_only}'



class HighwaySparseAttention(WindowAttention_sparse):
    def __init__(self, dim, win_size, num_heads, token_projection='linear', 
                 qkv_bias=True, qk_scale=None, attn_drop=0., proj_drop=0.,
                 sparse_only=False, eps=1e-6, use_highway=True, highway_layers=1):
        super().__init__(dim, win_size, num_heads, token_projection, qkv_bias,
                        qk_scale, attn_drop, proj_drop, sparse_only, eps)
        
        self.use_highway = use_highway
        if use_highway:

            self.query_highway = HighwayMLP(dim, highway_layers, activation=nn.GELU())
            self.key_highway = HighwayMLP(dim, highway_layers, activation=nn.GELU())
            self.value_highway = HighwayMLP(dim, highway_layers, activation=nn.GELU())
            

            self.attn_highway = HighwayMLP(win_size * win_size, 1, activation=nn.GELU())
    
    def forward(self, x, attn_kv=None, mask=None):
        B_, N, C = x.shape
        
        if self.use_highway:

            x_enhanced = self.query_highway(x)
            if attn_kv is not None:
                attn_kv_enhanced = self.key_highway(attn_kv)
            else:
                attn_kv_enhanced = self.key_highway(x)
        else:
            x_enhanced = x
            attn_kv_enhanced = attn_kv if attn_kv is not None else x
        
        q, k, v = self.qkv(x_enhanced, attn_kv_enhanced)
        q = q * self.scale
        

        attn = (q @ k.transpose(-2, -1))
        

        relative_position_bias = self.relative_position_bias_table[
            self.relative_position_index.view(-1)].view(
            self.win_size, self.win_size, -1)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)
        
        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
        

        attn_dense = self.softmax(attn)
        attn_sparse_raw = self.relu(attn) ** 2
        
        if self.sparse_only:
            denom = attn_sparse_raw.sum(dim=-1, keepdim=True) + self.eps
            attn_used = attn_sparse_raw / denom
        else:
            w = torch.softmax(self.w, dim=0)
            attn_used = attn_dense * w[0] + attn_sparse_raw * w[1]
        

        if self.use_highway:

            attn_flat = attn_used.reshape(B_, self.num_heads, -1)
            attn_enhanced = self.attn_highway(attn_flat)
            attn_used = attn_enhanced.reshape(B_, self.num_heads, N, N)
        
        attn_used = self.attn_drop(attn_used)
        

        if self.use_highway:
            v_enhanced = self.value_highway(x_enhanced)
            v_enhanced = self.qkv.to_v(v_enhanced).reshape(
                B_, N, 1, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)[0]
            x = (attn_used @ v_enhanced).transpose(1, 2).reshape(B_, N, C)
        else:
            x = (attn_used @ v).transpose(1, 2).reshape(B_, N, C)
        
        x = self.proj(x)
        x = self.proj_drop(x)
        return x




class Attention(nn.Module):
    def __init__(self, dim, num_heads, token_projection='linear', qkv_bias=True, qk_scale=None, attn_drop=0.,
                 proj_drop=0.):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = LinearProjection(dim, num_heads, dim // num_heads, bias=qkv_bias)
        self.token_projection = token_projection
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, attn_kv=None, mask=None):
        B_, N, C = x.shape
        q, k, v = self.qkv(x, attn_kv)
        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))
        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
        attn = self.softmax(attn)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

    def extra_repr(self) -> str:
        return f'dim={self.dim}, num_heads={self.num_heads}'


class HighwayEnhancedMlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, 
                 act_layer=nn.GELU, drop=0., highway_layers=1, highway_bias=-2):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop)
        
        # Highway网络部分
        self.highway = HighwayMLP(
            hidden_features,
            num_layers=highway_layers,
            bias=highway_bias,
            activation=nn.GELU()
        )
        
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        
        # Highway处理
        x = self.highway(x)
        
        x = self.fc2(x)
        x = self.drop2(x)
        return x
class HighwayMLP(nn.Module):
    def __init__(self, size, num_layers=1, bias=-2, activation=nn.GELU()):
        super().__init__()
        self.size = size
        self.num_layers = num_layers
        self.bias = bias
        self.activation = activation
        

        self.layers = nn.ModuleList()
        for i in range(num_layers):
            layer = nn.ModuleDict({
                'linear': nn.Linear(size, size),
                'transform_gate': nn.Linear(size, size),
            })

            if layer['transform_gate'].bias is not None:
                nn.init.constant_(layer['transform_gate'].bias, bias)
            self.layers.append(layer)
    
    def forward(self, x):
        current = x
        
        for layer in self.layers:

            output = self.activation(layer['linear'](current))
            

            transform_gate = torch.sigmoid(layer['transform_gate'](current))
            

            carry_gate = 1 - transform_gate
            

            current = transform_gate * output + carry_gate * current
        
        return current


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)
        self.in_features = in_features
        self.hidden_features = hidden_features
        self.out_features = out_features

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class ConvBlock(nn.Module):
    def __init__(self, in_channel, out_channel, strides=1):
        super(ConvBlock, self).__init__()
        self.strides = strides
        self.in_channel = in_channel
        self.out_channel = out_channel
        self.block = nn.Sequential(
            nn.Conv2d(in_channel, out_channel, kernel_size=3, stride=strides, padding=1),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(out_channel, out_channel, kernel_size=3, stride=strides, padding=1),
            nn.LeakyReLU(inplace=True),
        )
        self.conv11 = nn.Conv2d(in_channel, out_channel, kernel_size=1, stride=strides, padding=0)

    def forward(self, x):
        out1 = self.block(x)
        out2 = self.conv11(x)
        out = out1 + out2
        return out


def window_partition(x, win_size):
    B, L, C = x.shape
    pad_len = (win_size - L % win_size) % win_size
    if pad_len > 0:
        x = F.pad(x, (0, 0, 0, pad_len), value=0)
    L_new = x.size(1)
    x = x.view(B, L_new // win_size, win_size, C)
    windows = x.reshape(-1, win_size, C)
    return windows, pad_len


def window_reverse(windows, win_size, B, L, pad_len):
    x = windows.view(B, -1, win_size, windows.size(-1))
    x = x.reshape(B, -1, windows.size(-1))
    if pad_len > 0:
        x = x[:, :-pad_len, :]
    return x



class BiDirectionalHighwayAttention(nn.Module):
    def __init__(self, dim, num_heads, win_size=8, 
                 use_highway=True, highway_layers=2, fusion_method='highway'):
        super().__init__()
        self.dim = dim
        self.fusion_method = fusion_method
        self.use_highway = use_highway
        

        self.forward_attn = WindowAttention_sparse(
            dim, win_size, num_heads, sparse_only=False)
        
        self.reverse_attn = WindowAttention_sparse(
            dim, win_size, num_heads, sparse_only=False)
        

        if use_highway:
            if fusion_method == 'highway':
                self.fusion_highway = HighwayMLP(
                    dim * 2, 
                    highway_layers,
                    activation=nn.GELU()
                )
                self.fusion_proj = nn.Linear(dim * 2, dim)
            elif fusion_method == 'gated_highway':
                self.gate_highway = HighwayMLP(
                    dim * 2,
                    highway_layers,
                    activation=nn.GELU()
                )
                self.fusion_gate = nn.Sequential(
                    nn.Linear(dim * 2, dim // 4),
                    nn.GELU(),
                    nn.Linear(dim // 4, 2),
                    nn.Softmax(dim=-1)
                )
    
    def reverse_sequence(self, x):
        return torch.flip(x, dims=[1])
    
    def forward(self, x):
        B, L, C = x.shape
        

        forward_out = self.forward_attn(x)
        

        reverse_x = self.reverse_sequence(x)
        reverse_out = self.reverse_attn(reverse_x)
        reverse_out = self.reverse_sequence(reverse_out)
        
        if not self.use_highway:

            return (forward_out + reverse_out) * 0.5
        

        if self.fusion_method == 'highway':

            combined = torch.cat([forward_out, reverse_out], dim=-1)
            highway_fused = self.fusion_highway(combined)
            output = self.fusion_proj(highway_fused)
            
        elif self.fusion_method == 'gated_highway':

            combined = torch.cat([forward_out, reverse_out], dim=-1)
            gate_weights = self.fusion_gate(combined)
            

            forward_highway = self.gate_highway(
                torch.cat([forward_out, torch.zeros_like(forward_out)], dim=-1)
            )[:, :, :C]
            reverse_highway = self.gate_highway(
                torch.cat([torch.zeros_like(reverse_out), reverse_out], dim=-1)
            )[:, :, C:]
            
            output = (gate_weights[:, :, 0:1] * forward_highway + 
                     gate_weights[:, :, 1:2] * reverse_highway)
        
        return output


class ASSA(nn.Module):
    def __init__(self, dim, num_heads, win_size=8, shift_size=0,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm, token_projection='linear', token_mlp='leff',
                 att=True, sparseAtt=False, sparse_only=False,

                 use_highway_attention=False,
                 highway_attention_layers=1,
                 use_highway_mlp=False,
                 highway_mlp_layers=1):
        super().__init__()

        self.att = att
        self.sparseAtt = sparseAtt
        self.sparse_only = sparse_only
        self.use_highway_attention = use_highway_attention
        self.use_highway_mlp = use_highway_mlp

        self.dim = dim
        self.win_size = win_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        self.token_mlp = token_mlp

        assert 0 <= self.shift_size < self.win_size,

        if self.att:
            self.norm1 = norm_layer(dim)
            if self.sparseAtt:
                if self.use_highway_attention:
                    self.attn = HighwaySparseAttention(
                        dim, win_size=self.win_size, num_heads=num_heads,
                        qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop,
                        token_projection=token_projection, sparse_only=self.sparse_only,
                        use_highway=True, highway_layers=highway_attention_layers)
                else:
                    self.attn = WindowAttention_sparse(
                        dim, win_size=self.win_size, num_heads=num_heads,
                        qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop,
                        token_projection=token_projection, sparse_only=self.sparse_only)
            else:
                if self.use_highway_attention:
                    self.attn = HighwayEnhancedAttention(
                        dim, win_size=self.win_size, num_heads=num_heads,
                        qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop,
                        token_projection=token_projection, use_highway=True, 
                        highway_layers=highway_attention_layers)
                else:
                    self.attn = WindowAttention(
                        dim, win_size=self.win_size, num_heads=num_heads,
                        qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop,
                        token_projection=token_projection)

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)

        if token_mlp in ['caglu', 'mlp']:
            if self.use_highway_mlp:
                self.mlp = HighwayEnhancedMlp(
                    in_features=dim, hidden_features=mlp_hidden_dim, 
                    act_layer=act_layer, drop=drop,
                    highway_layers=highway_mlp_layers
                )
            else:
                self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        elif token_mlp == 'caglu':
            self.mlp = WrappedCGLU(dim, mlp_hidden_dim, act_layer=act_layer, drop=drop)
        else:
            raise Exception("FFN error!")

    def forward(self, x):
        B, L, C = x.shape
        pad_len = (self.win_size - L % self.win_size) % self.win_size

        shortcut = x

        if pad_len > 0:
            x = F.pad(x, (0, 0, 0, pad_len), value=0)

        L_pad = x.size(1)

        if self.att:
            x = self.norm1(x)
            x_windows, _ = window_partition(x, self.win_size)
            attn_windows = self.attn(x_windows)
            x = window_reverse(attn_windows, self.win_size, B, L_pad, pad_len)
            x = shortcut + self.drop_path(x)

        x = x + self.drop_path(self.mlp(self.norm2(x)))

        if pad_len > 0:
            x = x[:, :L, :]

        return x
  

class BiASSA(nn.Module):

    def __init__(self, dim, num_heads, win_size=8, shift_size=0,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm, token_projection='linear', token_mlp='leff',
                 att=True, sparseAtt=False, sparse_only=False, 
                 bidirectional=True, fusion_method='highway',

                 use_highway_fusion=True,
                 highway_fusion_layers=2,
                 use_highway_mlp=True,
                 highway_mlp_layers=1,
                 use_bidirectional_highway=False):
        super().__init__()
        
        self.bidirectional = bidirectional
        self.fusion_method = fusion_method
        self.dim = dim
        self.use_highway_fusion = use_highway_fusion
        self.use_bidirectional_highway = use_bidirectional_highway

        if use_bidirectional_highway and bidirectional:

            self.bidirectional_attn = BiDirectionalHighwayAttention(
                dim=dim, num_heads=num_heads, win_size=win_size,
                use_highway=True, highway_layers=highway_fusion_layers,
                fusion_method=fusion_method
            )
            self.att = True
            self.norm1 = norm_layer(dim)
        else:

            self.forward_assa = ASSA(
                dim=dim, num_heads=num_heads, win_size=win_size, shift_size=shift_size,
                mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale, drop=drop,
                attn_drop=attn_drop, drop_path=drop_path, act_layer=act_layer,
                norm_layer=norm_layer, token_projection=token_projection,
                token_mlp=token_mlp, att=att, sparseAtt=sparseAtt, sparse_only=sparse_only,
                use_highway_attention=False,
                use_highway_mlp=use_highway_mlp,
                highway_mlp_layers=highway_mlp_layers
            )


            if bidirectional:
                self.reverse_assa = ASSA(
                    dim=dim, num_heads=num_heads, win_size=win_size, shift_size=shift_size,
                    mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale, drop=drop,
                    attn_drop=attn_drop, drop_path=drop_path, act_layer=act_layer,
                    norm_layer=norm_layer, token_projection=token_projection,
                    token_mlp=token_mlp, att=att, sparseAtt=sparseAtt, sparse_only=sparse_only,
                    use_highway_attention=False,
                    use_highway_mlp=use_highway_mlp,
                    highway_mlp_layers=highway_mlp_layers
                )
                

                if use_highway_fusion:
                    if fusion_method == 'highway':

                        self.fusion_highway = HighwayMLP(
                            dim * 2, 
                            num_layers=highway_fusion_layers,
                            bias=-2,
                            activation=act_layer()
                        )
                        self.fusion_proj = nn.Linear(dim * 2, dim)
                    elif fusion_method == 'gated_highway':

                        self.gate_highway = HighwayMLP(
                            dim * 2,
                            num_layers=highway_fusion_layers,
                            bias=-2,
                            activation=act_layer()
                        )
                        self.fusion_gate = nn.Sequential(
                            nn.Linear(dim * 2, dim // 4),
                            act_layer(),
                            nn.Linear(dim // 4, 2),
                            nn.Softmax(dim=-1)
                        )
                    elif fusion_method == 'residual_highway':

                        self.residual_highway = HighwayMLP(
                            dim,
                            num_layers=highway_fusion_layers,
                            bias=-2,
                            activation=act_layer()
                        )
                        self.fusion_weights = nn.Parameter(torch.ones(2))
                else:

                    if fusion_method == 'gated':

                        self.fusion_gate = nn.Sequential(
                            nn.Linear(dim * 2, dim // 4),
                            act_layer(),
                            nn.Linear(dim // 4, 2),
                            nn.Softmax(dim=-1)
                        )
                    elif fusion_method == 'add':

                        self.fusion_weights = nn.Parameter(torch.ones(2))
                    elif fusion_method == 'conv':

                        self.fusion_conv = nn.Conv1d(dim * 2, dim, kernel_size=1)
                    elif fusion_method == 'attention':

                        self.fusion_attn = Attention(dim, num_heads=1)

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def reverse_sequence(self, x):

        return torch.flip(x, dims=[1])

    def forward(self, x):
        if hasattr(self, 'bidirectional_attn') and self.use_bidirectional_highway:

            shortcut = x
            x = self.norm1(x)
            x_windows, pad_len = window_partition(x, self.bidirectional_attn.forward_attn.win_size)
            attn_windows = self.bidirectional_attn(x_windows)
            x = window_reverse(attn_windows, self.bidirectional_attn.forward_attn.win_size, 
                             x.shape[0], x.shape[1], pad_len)
            x = shortcut + self.drop_path(x)
            return x
            

        forward_out = self.forward_assa(x)
        
        if not self.bidirectional:
            return forward_out


        reverse_x = self.reverse_sequence(x)
        reverse_out = self.reverse_assa(reverse_x)
        reverse_out = self.reverse_sequence(reverse_out)
        

        if self.use_highway_fusion:
            if self.fusion_method == 'highway':

                combined = torch.cat([forward_out, reverse_out], dim=-1)
                highway_fused = self.fusion_highway(combined)
                output = self.fusion_proj(highway_fused)
                
            elif self.fusion_method == 'gated_highway':

                combined = torch.cat([forward_out, reverse_out], dim=-1)
                gate_weights = self.fusion_gate(combined)
                

                forward_highway = self.gate_highway(
                    torch.cat([forward_out, torch.zeros_like(forward_out)], dim=-1)
                )[:, :, :self.dim]
                reverse_highway = self.gate_highway(
                    torch.cat([torch.zeros_like(reverse_out), reverse_out], dim=-1)
                )[:, :, self.dim:]
                
                output = (gate_weights[:, :, 0:1] * forward_highway + 
                         gate_weights[:, :, 1:2] * reverse_highway)
                
            elif self.fusion_method == 'residual_highway':

                weights = torch.softmax(self.fusion_weights, dim=0)
                combined = forward_out * weights[0] + reverse_out * weights[1]
                output = self.residual_highway(combined)
                
            else:

                combined = torch.cat([forward_out, reverse_out], dim=-1)
                if hasattr(self, 'fusion_highway'):
                    highway_fused = self.fusion_highway(combined)
                    output = self.fusion_proj(highway_fused)
                else:
                    output = combined.mean(dim=-1, keepdim=True)
                    
        else:

            if self.fusion_method == 'gated':

                combined = torch.cat([forward_out, reverse_out], dim=-1)
                fusion_weights = self.fusion_gate(combined)
                forward_weight = fusion_weights[..., 0:1]
                reverse_weight = fusion_weights[..., 1:2]
                output = forward_out * forward_weight + reverse_out * reverse_weight
                
            elif self.fusion_method == 'add':

                weights = torch.softmax(self.fusion_weights, dim=0)
                output = forward_out * weights[0] + reverse_out * weights[1]
                
            elif self.fusion_method == 'conv':

                combined = torch.cat([forward_out, reverse_out], dim=-1)
                combined = combined.transpose(1, 2)
                output = self.fusion_conv(combined).transpose(1, 2)
                
            elif self.fusion_method == 'attention':

                combined = torch.stack([forward_out, reverse_out], dim=1)
                output = self.fusion_attn(combined)
                output = output.mean(dim=1)
                
            else:

                combined = torch.cat([forward_out, reverse_out], dim=-1)
                if hasattr(self, 'fusion_proj'):
                    output = self.fusion_proj(combined)
                else:
                    output = combined.mean(dim=-1, keepdim=True)

        return output

    def extra_repr(self):
        return (f"bidirectional={self.bidirectional}, fusion_method={self.fusion_method}, "
                f"dim={self.dim}, use_highway_fusion={self.use_highway_fusion}, "
                f"use_bidirectional_highway={self.use_bidirectional_highway}")


class EnhancedBiASSA(nn.Module):

    def __init__(self, dim, num_heads, win_size=8, enhancement_layers=1, 
                 use_highway_enhancement=True, highway_enhancement_layers=1, **kwargs):
        super().__init__()
        
        self.dim = dim
        self.enhancement_layers = enhancement_layers
        self.use_highway_enhancement = use_highway_enhancement
        

        self.bi_assa = BiASSA(
            dim=dim, num_heads=num_heads, win_size=win_size, 
            bidirectional=True, **kwargs
        )
        

        self.enhancement_layers_list = nn.ModuleList()
        for _ in range(enhancement_layers):
            if use_highway_enhancement:
                enhancement_layer = nn.Sequential(
                    nn.LayerNorm(dim),
                    HighwayEnhancedMlp(
                        in_features=dim, 
                        hidden_features=dim * 2,
                        highway_layers=highway_enhancement_layers
                    ),
                    nn.Dropout(kwargs.get('drop', 0.0))
                )
            else:
                enhancement_layer = nn.Sequential(
                    nn.LayerNorm(dim),
                    Mlp(in_features=dim, hidden_features=dim * 2),
                    nn.Dropout(kwargs.get('drop', 0.0))
                )
            self.enhancement_layers_list.append(enhancement_layer)
        

        self.residual_weights = nn.Parameter(torch.ones(enhancement_layers + 1))

    def forward(self, x):

        base_output = self.bi_assa(x)
        

        outputs = [base_output]
        current = base_output
        
        for layer in self.enhancement_layers_list:
            enhanced = layer(current)
            current = current + enhanced
            outputs.append(current)
        

        weights = torch.softmax(self.residual_weights, dim=0)
        final_output = sum(w * out for w, out in zip(weights, outputs))
        
        return final_output


class MultiScaleBiASSA(nn.Module):

    def __init__(self, dim, num_heads, win_sizes=[4, 8, 16], 
                 use_highway_fusion=True, highway_fusion_layers=1, **kwargs):
        super().__init__()
        
        self.win_sizes = win_sizes
        self.dim = dim
        self.use_highway_fusion = use_highway_fusion
        

        self.multi_scale_layers = nn.ModuleList([
            BiASSA(
                dim=dim, num_heads=num_heads, win_size=win_size,
                bidirectional=True, **kwargs
            ) for win_size in win_sizes
        ])
        

        if use_highway_fusion:
            self.scale_fusion = nn.Sequential(
                HighwayMLP(
                    dim * len(win_sizes),
                    num_layers=highway_fusion_layers,
                    activation=nn.GELU()
                ),
                nn.Linear(dim * len(win_sizes), dim),
                nn.GELU(),
                nn.Dropout(kwargs.get('drop', 0.0))
            )
        else:
            self.scale_fusion = nn.Sequential(
                nn.Linear(dim * len(win_sizes), dim),
                nn.GELU(),
                nn.Dropout(kwargs.get('drop', 0.0))
            )
        

        self.scale_attention = nn.Linear(dim, len(win_sizes))

    def forward(self, x):

        scale_outputs = []
        for layer in self.multi_scale_layers:
            scale_output = layer(x)
            scale_outputs.append(scale_output)
        

        scale_weights = torch.softmax(self.scale_attention(x.mean(dim=1)), dim=-1)  # [B, num_scales]
        weighted_outputs = []
        
        for i, output in enumerate(scale_outputs):
            weight = scale_weights[:, i].unsqueeze(-1).unsqueeze(-1)  # [B, 1, 1]
            weighted_outputs.append(output * weight)
        

        if self.use_highway_fusion:

            combined = torch.cat(weighted_outputs, dim=-1)
            fused_output = self.scale_fusion(combined)
        else:
          
            fused_output = sum(weighted_outputs)
        
        return fused_output
