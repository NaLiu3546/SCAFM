import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from transformers import AutoModel, AutoTokenizer
from transformers import logging

from MSCE import MSCE1D
from RoCAS import RoCAS
from CAGLU import CAGLU
from BiASSA import BiASSA


logging.set_verbosity_error()


class LayerNorm(nn.Module):
    def __init__(
        self,
        input_dim,
        cond_dim=0,
        center=True,
        scale=True,
        epsilon=None,
        conditional=False,
        hidden_units=None,
        hidden_activation="linear",
        hidden_initializer="xaiver",
        **kwargs
    ):
        super(LayerNorm, self).__init__()



        self.center = center
        self.scale = scale
        self.conditional = conditional
        self.hidden_units = hidden_units
        self.hidden_initializer = hidden_initializer
        self.epsilon = epsilon or 1e-12
        self.input_dim = input_dim
        self.cond_dim = cond_dim

        if self.center:
            self.beta = nn.Parameter(torch.zeros(input_dim))

        if self.scale:
            self.gamma = nn.Parameter(torch.ones(input_dim))

        if self.conditional:
            if self.hidden_units is not None:
                self.hidden_dense = nn.Linear(
                    in_features=self.cond_dim,
                    out_features=self.hidden_units,
                    bias=False
                )

            if self.center:
                self.beta_dense = nn.Linear(
                    in_features=self.cond_dim,
                    out_features=input_dim,
                    bias=False
                )

            if self.scale:
                self.gamma_dense = nn.Linear(
                    in_features=self.cond_dim,
                    out_features=input_dim,
                    bias=False
                )

        self.initialize_weights()

    def initialize_weights(self):
        if self.conditional:
            if self.hidden_units is not None:
                if self.hidden_initializer == "normal":
                    torch.nn.init.normal_(self.hidden_dense.weight)

                elif self.hidden_initializer == "xavier":

                    torch.nn.init.xavier_uniform_(self.hidden_dense.weight)

            if self.center:
                torch.nn.init.constant_(self.beta_dense.weight, 0)

            if self.scale:
                torch.nn.init.constant_(self.gamma_dense.weight, 0)

    def forward(self, inputs, cond=None):
        if self.conditional:
            if self.hidden_units is not None:
                cond = self.hidden_dense(cond)

            for _ in range(len(inputs.shape) - len(cond.shape)):
                cond = cond.unsqueeze(1)

            if self.center:
                beta = self.beta_dense(cond) + self.beta

            if self.scale:
                gamma = self.gamma_dense(cond) + self.gamma

        else:
            if self.center:
                beta = self.beta

            if self.scale:
                gamma = self.gamma

        outputs = inputs

        if self.center:
            mean = torch.mean(outputs, dim=-1).unsqueeze(-1)
            outputs = outputs - mean

        if self.scale:
            variance = torch.mean(outputs ** 2, dim=-1).unsqueeze(-1)
            std = (variance + self.epsilon) ** 0.5
            outputs = outputs / std
            outputs = outputs * gamma

        if self.center:
            outputs = outputs + beta

        return outputs


class MaskedLayerNorm(nn.Module):
    def __init__(self, shape=(1, 7, 1, 1), dim_index=1):
        super(MaskedLayerNorm, self).__init__()

        self.weight = nn.Parameter(torch.ones(shape))
        self.bias = nn.Parameter(torch.zeros(shape))
        self.dim_index = dim_index
        self.eps = 1e-6

    def forward(self, x):
        u = x.mean(dim=self.dim_index, keepdim=True)

        s = (
            (x - u)
            .pow(2)
            .mean(dim=self.dim_index, keepdim=True)
        )

        x = (x - u) / torch.sqrt(s + self.eps)
        x = self.weight * x + self.bias

        return x


class MaskConv2d(nn.Module):
    def __init__(
        self,
        in_ch,
        out_ch,
        kernel_size=3,
        padding=1,
        groups=1
    ):
        super(MaskConv2d, self).__init__()

        self.conv2d = nn.Conv2d(
            in_ch,out_ch,kernel_size=kernel_size,padding=padding,bias=False,groups=groups
        )

    def forward(self, x, mask):
        x = x * (~mask).type_as(x)
        out = self.conv2d(x)

        return out


class MaskCNN(nn.Module):
    def __init__(
        self,
        input_channels,output_channels,kernel_size=3,depth=3
    ):
        super(MaskCNN, self).__init__()
        layers = []
        for _ in range(depth):
            layers.extend(
                [
                    MaskConv2d(input_channels,input_channels,kernel_size=kernel_size,padding=kernel_size // 2
                    ),MaskedLayerNorm((1, input_channels, 1, 1),dim_index=1),nn.GELU()
                ]
            )
        layers.append(
            MaskConv2d(input_channels,output_channels,kernel_size=kernel_size,padding=kernel_size // 2)
        )
        self.cnns = nn.ModuleList(layers)

    def forward(self, x, mask):
        residual = x

        for layer in self.cnns:
            if isinstance(layer, MaskedLayerNorm):
                x = x + residual
                x = x * (~mask).type_as(x)
                x = layer(x)
                residual = x

            elif not isinstance(layer, nn.GELU):
                x = layer(x, mask)

            else:
                x = layer(x)

        return x


class MaskConvReplacement(nn.Module):
    def __init__(
        self,input_size,channels,depth=3,dropout=0.1
    ):
        super(MaskConvReplacement, self).__init__()

        self.base = nn.Sequential(
            nn.Dropout2d(dropout),
            nn.Conv2d(
                input_size,channels,kernel_size=1
            ),
            nn.GELU()
        )

        self.maskcnn = MaskCNN(
            input_channels=channels,output_channels=channels,kernel_size=3,depth=depth
        )

    def forward(self, x, mask=None):
        x = x.permute(0, 3, 1, 2).contiguous()
        x = self.base(x)
        
        if mask is None:
            mask = torch.zeros_like(x, dtype=torch.bool)

        x = self.maskcnn(x, mask)
        x = x.permute(0, 2, 3, 1).contiguous()

        return x


class MultiHeadBiaffine(nn.Module):
    def __init__(self, dim, out=None, n_head=4):
        super(MultiHeadBiaffine, self).__init__()

        assert dim % n_head == 0, (
            f"Input dim {dim} must be divisible by "
            f"n_head {n_head}"
        )

        in_head_dim = dim // n_head

        if out is None:
            out = dim
            
        out_head_dim = (out + n_head - 1) // n_head
        intermediate_out = out_head_dim * n_head

        self.n_head = n_head
        self.out_dim = out
        self.intermediate_out = intermediate_out
        self.out_head_dim = out_head_dim

        self.W = nn.Parameter(
            nn.init.xavier_normal_(
                torch.empty(
                    self.n_head,
                    self.out_head_dim,
                    in_head_dim,
                    in_head_dim
                )
            )
        )

        self.proj_out = nn.Linear(
            self.intermediate_out,
            out
        )

    def forward(self, h, v):
        bsz, max_len, dim = h.size()

        h = h.reshape(
            bsz,
            max_len,
            self.n_head,
            -1
        )

        v = v.reshape(
            bsz,
            max_len,
            self.n_head,
            -1
        )

        w = torch.einsum(
            "blhx,hdxy,bkhy->bhdlk",
            h,self.W,v
        )
        w = w.reshape(
            bsz,
            self.intermediate_out,
            max_len,
            max_len
        )
        w = w.permute(0, 2, 3, 1).contiguous()
        w = self.proj_out(w)
        w = w.permute(0, 3, 1, 2).contiguous()

        return w


class MultiHeadBiaffineWrapper(nn.Module):
    def __init__(
        self,
        n_in,
        n_out=1,
        n_head=1,
        bias_x=True,
        bias_y=True,
        permute_output=True
    ):
        super().__init__()

        self.bias_x = bias_x
        self.bias_y = bias_y
        self.permute_output = permute_output

        input_dim = n_in + int(bias_x)

        assert input_dim % n_head == 0, (
            f"Input dim ({n_in} + bias) must be "
            f"divisible by n_head={n_head}"
        )

        self.biaffine = MultiHeadBiaffine(
            dim=input_dim,
            out=n_out,
            n_head=n_head
        )

    def forward(self, x, y):
        if self.bias_x:
            x = torch.cat(
                [
                    x,
                    torch.ones_like(x[..., :1])
                ],
                dim=-1
            )

        if self.bias_y:
            y = torch.cat(
                [
                    y,
                    torch.ones_like(y[..., :1])
                ],
                dim=-1
            )

        out = self.biaffine(x, y)

        if self.permute_output:

            out = out.permute(0, 2, 3, 1)

        return out

class CoPredictor(nn.Module):
    def __init__(
        self,
        cls_num,
        hid_size,
        biaffine_size,
        channels,
        ffnn_hid_size,
        dropout=0
    ):
        super().__init__()

        self.mlp1 = CAGLU(
            in_features=hid_size,
            out_features=biaffine_size,
            drop=dropout
        )

        self.mlp2 = CAGLU(
            in_features=hid_size,
            out_features=biaffine_size,
            drop=dropout
        )

        self.biaffine = MultiHeadBiaffineWrapper(
            n_in=biaffine_size,
            n_out=cls_num,
            n_head=4,
            bias_x=True,
            bias_y=True
        )

        self.mlp_rel = CAGLU(
            in_features=channels,
            out_features=ffnn_hid_size,
            drop=dropout
        )

        self.linear = nn.Linear(
            ffnn_hid_size,
            cls_num
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, y, z):

        h = self.dropout(self.mlp1(x))


        t = self.dropout(self.mlp2(y))


        o1 = self.biaffine(h, t)


        B, L, _, C = z.size()


        z = z.view(B, L * L, C)


        z = self.dropout(self.mlp_rel(z))


        z = z.view(B, L, L, -1)


        o2 = self.linear(z)

        return o1 + o2


class Model(nn.Module):
    def __init__(self, config):
        super(Model, self).__init__()

        self.config = config
        self.use_bert_last_4_layers = config.use_bert_last_4_layers
        self.lstm_hid_size = config.lstm_hid_size
        self.conv_hid_size = config.conv_hid_size

        self.bert2transformer_proj = nn.Identity()
        self.fusion_mapping = nn.Identity()

        self.rocas = None
        self.cas_output_proj = None

        lstm_input_size = config.bert_hid_size

        self.bert = AutoModel.from_pretrained(
            "./biobert",
            cache_dir="./cache/",
            output_hidden_states=True
        )

        self.char_model = AutoModel.from_pretrained(
            "./charbert",
            output_hidden_states=True
        )

        self.fusion_proj = nn.Linear(
            config.bert_hid_size + config.char_hid_size,
            config.bert_hid_size
        )

        self.dropout = nn.Dropout(p=0.1)

        if config.bert_hid_size != config.char_hid_size:
            self.char_proj = nn.Linear(
                config.char_hid_size,
                config.bert_hid_size
            )
        else:
            self.char_proj = None

        self.dis_embs = nn.Embedding(
            20,
            config.dist_emb_size
        )

        self.reg_embs = nn.Embedding(
            3,
            config.type_emb_size
        )

        self.encoder = nn.LSTM(
            input_size=config.bert_hid_size,
            hidden_size=config.lstm_hid_size,
            bidirectional=True,
            batch_first=True
        )

        self.msce = MSCE1D(
            config.lstm_hid_size * 2,
            config.spp_out_channels
        )

        self.biassa = BiASSA(
            dim=config.bert_hid_size,
            num_heads=8,
            win_size=8,
            shift_size=0,
            mlp_ratio=4.0,
            qkv_bias=True,
            qk_scale=None,
            drop=0.1,
            attn_drop=0.1,
            drop_path=0.0,
            act_layer=nn.GELU,
            norm_layer=nn.LayerNorm,
            token_projection="linear",
            token_mlp="mlp",
            att=True,
            sparseAtt=True,
            sparse_only=False,
            bidirectional=True,
            fusion_method="highway",
            use_highway_fusion=True,
            highway_fusion_layers=2,
            use_highway_mlp=False,
            highway_mlp_layers=1,
            use_bidirectional_highway=False
        )

        self.mapping_x1 = nn.Conv1d(
            768,
            1024,
            kernel_size=1
        )

        self.mapping_x2 = nn.Conv1d(
            768,
            1024,
            kernel_size=1
        )

        self.attn_map = nn.Linear(
            config.bert_hid_size
            + config.spp_out_channels
            + config.lstm_hid_size * 2,
            config.lstm_hid_size * 2
        )

        conv_input_size = (
            config.lstm_hid_size
            + config.dist_emb_size
            + config.type_emb_size
        )

        self.convLayer = MaskConvReplacement(
            input_size=conv_input_size,
            channels=config.conv_hid_size,
            depth=2,
            dropout=config.conv_dropout
        )

        self.dropout = nn.Dropout(config.emb_dropout)


        self.predictor = CoPredictor(
            config.label_num,
            config.deepfm_hid_size,
            config.biaffine_size,
            config.conv_hid_size,
            config.ffnn_hid_size,
            config.out_dropout
        )

        self.conv_input_proj = nn.Linear(
            config.deepfm_hid_size
            + config.dist_emb_size
            + config.type_emb_size,
            config.conv_hid_size
        )


        self.word_proj = nn.Linear(
            config.deepfm_hid_size,
            config.lstm_hid_size
        )

        self.cln = LayerNorm(
            config.lstm_hid_size,
            config.lstm_hid_size,
            conditional=True
        )

    def forward(
        self,
        bert_inputs,
        char_inputs,
        grid_mask2d,
        dist_inputs,
        pieces2word,
        sent_length
    ):
       
        pieces2word = pieces2word.float()

        bert_outputs = self.bert(
            input_ids=bert_inputs,
            attention_mask=bert_inputs.ne(0).float()
        )

        if self.use_bert_last_4_layers:
            bert_embs = torch.stack(
                bert_outputs.hidden_states[-4:],
                dim=-1
            ).mean(-1)
        else:
            bert_embs = bert_outputs.last_hidden_state


        length = pieces2word.size(1)

        min_value = torch.min(bert_embs).item()


        _bert_embs = bert_embs.unsqueeze(1).expand(
            -1,
            length,
            -1,
            -1
        )

        _bert_embs = torch.masked_fill(
            _bert_embs,
            pieces2word.eq(0).unsqueeze(-1),
            min_value
        )


        word_reps_bert, _ = torch.max(
            _bert_embs,
            dim=2
        )

        char_outputs = self.char_model(
            input_ids=char_inputs,
            attention_mask=char_inputs.ne(0).float(),
            output_hidden_states=True
        )

        last_4_layers = char_outputs.hidden_states[-4:]

        min_len = min(
            layer.size(1)
            for layer in last_4_layers
        )

        truncated_layers = [
            layer[:, :min_len, :]
            for layer in last_4_layers
        ]


        char_embs = torch.stack(
            truncated_layers,
            dim=-1
        ).mean(-1)


        length = pieces2word.size(1)


        _char_embs = char_embs.unsqueeze(1).expand(
            -1,
            length,
            -1,
            -1
        )


        word_reps_char, _ = torch.max(
            _char_embs,
            dim=2
        )

        if self.char_proj is not None:

            word_reps_char = self.char_proj(
                word_reps_char
            )

        word_reps = torch.cat(
            [
                word_reps_bert,
                word_reps_char
            ],
            dim=-1
        )

        word_reps = self.dropout(word_reps)

        word_reps = self.fusion_proj(
            word_reps
        )

        packed_embs = pack_padded_sequence(
            word_reps,
            sent_length.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        packed_outs, (hidden, _) = self.encoder(
            packed_embs
        )

        bilstm_out, _ = pad_packed_sequence(
            packed_outs,
            batch_first=True,
            total_length=sent_length.max()
        )

        batch_size, num_words = pieces2word.shape[:2]

        word_starts = pieces2word.argmax(dim=2)

        word_ends = (
            pieces2word.size(2)
            - 1
            - pieces2word.flip(dims=[2]).argmax(dim=2)
        )

        multiscale_feats = self.msce(
            bilstm_out
        )

        biassa_out = self.biassa(
            word_reps
        )

        spp_feats = self.msce(
            bilstm_out
        )

        bilstm_feats = bilstm_out

        cas_input = torch.cat(
            [
                biassa_out,
                spp_feats,
                bilstm_feats
            ],
            dim=-1
        )


        cas_input = cas_input.permute(
            0,
            2,
            1
        )

        if self.rocas is None:
            self.rocas = RoCAS(
                dim=cas_input.size(1)
            ).to(cas_input.device)


        cas_output = self.rocas(
            cas_input
        )


        cas_output = cas_output.permute(
            0,
            2,
            1
        )

        if self.cas_output_proj is None:
            self.cas_output_proj = nn.Linear(
                cas_output.size(-1),
                self.config.deepfm_hid_size
            ).to(cas_output.device)


        cas_output_reduced = self.cas_output_proj(
            cas_output
        )

     
        word_reps_proj = self.word_proj(
            cas_output_reduced
        )

        attn_out = self.attn_map(
            cas_output
        )

        fusion = attn_out

        if isinstance(
            self.fusion_mapping,
            nn.Identity
        ):
            input_dim = fusion.size(-1)

            self.fusion_mapping = nn.Linear(
                input_dim,
                512
            ).to(fusion.device)

        fusion = self.fusion_mapping(
            fusion
        )

        cln = self.cln(
            fusion.unsqueeze(2),
            fusion
        )

        dis_emb = self.dis_embs(
            dist_inputs
        )

        tril_mask = torch.tril(
            grid_mask2d.clone().long()
        )

        reg_inputs = (
            tril_mask
            + grid_mask2d.clone().long()
        )

        reg_emb = self.reg_embs(
            reg_inputs
        )

        conv_inputs = torch.cat(
            [
                dis_emb,
                reg_emb,
                cln
            ],
            dim=-1
        )

        conv_inputs = torch.masked_fill(
            conv_inputs,
            grid_mask2d.eq(0).unsqueeze(-1),
            0.0
        )

        conv_outputs = self.convLayer(
            conv_inputs,
            mask=grid_mask2d.eq(0).unsqueeze(1)
        )

        conv_outputs = torch.masked_fill(
            conv_outputs,
            grid_mask2d.eq(0).unsqueeze(-1),
            0.0
        )

        outputs = self.predictor(
            word_reps_proj,
            word_reps_proj,
            conv_outputs
        )

        return outputs