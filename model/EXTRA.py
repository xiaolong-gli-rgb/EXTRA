"""EXTRA model and its ablation components."""

import math

import torch
import torch.nn.functional as F
from einops import repeat
from torch import nn

from model.bert import BertTextEncoder
from model.module_layer import (
    AV_Temporal_Attn,
    CrossTransformer,
    LanguageRouterMoeTransformer,
    RMSNorm,
    Transformer,
)


class MambaBlock(nn.Module):
    """最小 Mamba(选择性SSM)块，用于替换 TA(AV_Temporal_Attn)。纯 PyTorch 实现。"""

    def __init__(self, dim, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.dim = dim
        self.d_inner = int(expand * dim)
        self.d_state = d_state
        self.dt_rank = math.ceil(dim / 16)

        self.norm = RMSNorm(dim)
        self.in_proj = nn.Linear(dim, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(
            self.d_inner,
            self.d_inner,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,
            bias=True,
        )
        self.x_proj = nn.Linear(
            self.d_inner, self.dt_rank + self.d_state * 2, bias=False
        )
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        A = repeat(
            torch.arange(1, self.d_state + 1, dtype=torch.float32),
            "n -> d n",
            d=self.d_inner,
        )
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, dim, bias=False)

    def forward(self, x):
        # x: (b, l, dim)
        residual = x
        x = self.norm(x)
        b, l, d = x.shape

        x_res = self.in_proj(x)  # (b, l, 2*d_inner)
        x_in, res = x_res.chunk(2, dim=-1)

        x_in = x_in.transpose(1, 2)  # (b, d_inner, l)
        x_in = self.conv1d(x_in)[:, :, :l]
        x_in = x_in.transpose(1, 2)  # (b, l, d_inner)
        x_in = F.silu(x_in)

        y = self._ssm(x_in)
        y = y * F.silu(res)
        out = self.out_proj(y)
        return out + residual

    def _ssm(self, x):
        A = -torch.exp(self.A_log.float())  # (d_inner, d_state)
        D = self.D.float()
        x_dbl = self.x_proj(x)  # (b, l, dt_rank+2*d_state)
        delta, B, C = torch.split(
            x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1
        )
        delta = F.softplus(self.dt_proj(delta))  # (b, l, d_inner)
        return self._selective_scan(x, delta, A, B, C, D)

    def _selective_scan(self, u, delta, A, B, C, D):
        b, l, d_in = u.shape
        n = A.shape[1]
        deltaA = torch.exp(torch.einsum("bld,dn->bldn", delta, A))
        deltaB_u = torch.einsum("bld,bln,bld->bldn", delta, B, u)
        x = torch.zeros(b, d_in, n, device=u.device, dtype=u.dtype)
        ys = []
        for i in range(l):
            x = deltaA[:, i] * x + deltaB_u[:, i]
            y = torch.einsum("bdn,bn->bd", x, C[:, i])
            ys.append(y)
        y = torch.stack(ys, dim=1)  # (b, l, d_in)
        y = y + u * D
        return y


class GatedFusionMask(nn.Module):
    """带模态掩码的门控融合头（默认全掩码=1时与原 GatedFusion_mlp 等价）。"""

    def __init__(self, dim):
        super().__init__()
        self.gate = nn.Linear(3 * dim, 3)
        self.cls_head = nn.Sequential(
            nn.Linear(dim, dim // 2), nn.GELU(), nn.Dropout(0.1), nn.Linear(dim // 2, 1)
        )

    def forward(self, text, audio, visual, mask):
        combined = torch.cat([text, audio, visual], dim=1)  # (b, 3*dim)
        logits = self.gate(combined)  # (b, 3)
        logits = logits.masked_fill(mask.unsqueeze(0) == 0, float("-inf"))
        gates = F.softmax(logits, dim=1)
        fused = gates[:, 0:1] * text + gates[:, 1:2] * audio + gates[:, 2:3] * visual
        return self.cls_head(fused)


class NoGateFusion(nn.Module):
    """移除门控：对(存在的)模态取均值后进分类头。"""

    def __init__(self, dim):
        super().__init__()
        self.cls_head = nn.Sequential(
            nn.Linear(dim, dim // 2), nn.GELU(), nn.Dropout(0.1), nn.Linear(dim // 2, 1)
        )

    def forward(self, text, audio, visual, mask):
        stack = torch.stack([text, audio, visual], dim=1)  # (b, 3, dim)
        m = mask.view(1, 3, 1)
        fused = (stack * m).sum(dim=1) / m.sum().clamp(min=1.0)
        return self.cls_head(fused)


class EXTRA(nn.Module):
    def __init__(
        self,
        dataset,
        fusion_layer_depth=2,
        num_experts=5,
        top_k=3,
        capacity_factor=1.0,
        dropout=0.0,
        mods="TAV",
        use_explanation=True,
        ea="cross",
        ta="av",
        fusion="smoe",
        use_gate=True,
        bert_pretrained="./pretrained_model",
    ):
        super().__init__()

        self.mods = mods.upper()
        self.use_explanation = use_explanation
        self.ea = ea  # 'cross' | 'linear'
        self.ta = ta  # 'av' | 'concat' | 'mamba' | 'tca'
        self.fusion = fusion  # 'smoe' | 'transformer'
        self.use_gate = use_gate

        print(
            "model参数: ",
            "dataset:",
            dataset,
            "depth:",
            fusion_layer_depth,
            "experts:",
            num_experts,
            "top_k:",
            top_k,
            "cap:",
            capacity_factor,
            "dropout:",
            dropout,
            "| ablation:",
            self.mods,
            "exp=",
            use_explanation,
            "ea=",
            ea,
            "ta=",
            ta,
            "fusion=",
            fusion,
            "gate=",
            use_gate,
        )

        # 模态存在性掩码 (T, A, V)
        mask = torch.tensor(
            [
                1.0 if "T" in self.mods else 0.0,
                1.0 if "A" in self.mods else 0.0,
                1.0 if "V" in self.mods else 0.0,
            ]
        )
        self.register_buffer("mod_mask", mask)

        self.bertmodel = BertTextEncoder(
            use_finetune=True, transformers="bert", pretrained=bert_pretrained
        )

        if dataset == "mosi":
            self.proj_t0 = nn.Linear(768, 128)
            self.proj_a0 = nn.Linear(5, 128)
            self.proj_v0 = nn.Linear(20, 128)
        elif dataset == "mosei":
            self.proj_t0 = nn.Linear(768, 128)
            self.proj_a0 = nn.Linear(74, 128)
            self.proj_v0 = nn.Linear(35, 128)
        else:
            raise ValueError("dataset must be mosi or mosei")

        self.proj_t = Transformer(
            num_frames=50,
            save_hidden=False,
            token_len=1,
            dim=128,
            depth=1,
            heads=8,
            mlp_dim=128,
            dropout=dropout,
            emb_dropout=dropout,
        )
        self.proj_a_feat = Transformer(
            num_frames=50,
            save_hidden=False,
            token_len=1,
            dim=128,
            depth=1,
            heads=8,
            mlp_dim=128,
            dropout=dropout,
            emb_dropout=dropout,
        )
        self.proj_v_feat = Transformer(
            num_frames=50,
            save_hidden=False,
            token_len=1,
            dim=128,
            depth=1,
            heads=8,
            mlp_dim=128,
            dropout=dropout,
            emb_dropout=dropout,
        )

        if self.use_explanation:
            self.proj_a_clue0 = nn.Linear(768, 128)
            self.proj_v_clue0 = nn.Linear(768, 128)
            self.proj_t_clue0 = nn.Linear(768, 128)

            self.proj_a_clue = Transformer(
                num_frames=50,
                save_hidden=False,
                token_len=1,
                dim=128,
                depth=1,
                heads=8,
                mlp_dim=128,
                dropout=dropout,
                emb_dropout=dropout,
            )
            self.proj_v_clue = Transformer(
                num_frames=50,
                save_hidden=False,
                token_len=1,
                dim=128,
                depth=1,
                heads=8,
                mlp_dim=128,
                dropout=dropout,
                emb_dropout=dropout,
            )
            self.proj_t_clue = Transformer(
                num_frames=50,
                save_hidden=False,
                token_len=1,
                dim=128,
                depth=1,
                heads=8,
                mlp_dim=128,
                dropout=dropout,
                emb_dropout=dropout,
            )

            if self.ea == "linear":
                self.ea_audio = nn.Linear(256, 128)
                self.ea_visual = nn.Linear(256, 128)
                self.ea_text = nn.Linear(256, 128)
            else:  # 'cross'
                self.corss_fusion_audio = CrossTransformer(
                    source_num_frames=51,
                    tgt_num_frames=51,
                    token_len=None,
                    dim=128,
                    depth=1,
                    heads=8,
                    mlp_dim=128,
                    dropout=dropout,
                    emb_dropout=dropout,
                )
                self.corss_fusion_visual = CrossTransformer(
                    source_num_frames=51,
                    tgt_num_frames=51,
                    token_len=None,
                    dim=128,
                    depth=1,
                    heads=8,
                    mlp_dim=128,
                    dropout=dropout,
                    emb_dropout=dropout,
                )
                self.cross_fusion_text = CrossTransformer(
                    source_num_frames=51,
                    tgt_num_frames=51,
                    token_len=None,
                    dim=128,
                    depth=1,
                    heads=8,
                    mlp_dim=128,
                    dropout=dropout,
                    emb_dropout=dropout,
                )

        if self.ta == "av":
            self.cross_align_a_v = AV_Temporal_Attn(dim=128, inner_dim=256, d_conv=4)
        elif self.ta == "mamba":
            self.ta_mamba = MambaBlock(dim=128)
        elif self.ta == "tca":
            self.ta_v2a = CrossTransformer(
                source_num_frames=51,
                tgt_num_frames=51,
                token_len=None,
                dim=128,
                depth=1,
                heads=8,
                mlp_dim=128,
                dropout=dropout,
                emb_dropout=dropout,
            )
            self.ta_a2v = CrossTransformer(
                source_num_frames=51,
                tgt_num_frames=51,
                token_len=None,
                dim=128,
                depth=1,
                heads=8,
                mlp_dim=128,
                dropout=dropout,
                emb_dropout=dropout,
            )
        # 'concat' 无参数

        if self.fusion == "transformer":
            self.fusion_trans = Transformer(
                num_frames=153,
                save_hidden=False,
                token_len=None,
                dim=128,
                depth=fusion_layer_depth,
                heads=8,
                mlp_dim=128,
                dropout=dropout,
                emb_dropout=dropout,
            )
        else:  # 'smoe'
            self.text_router_moe_trans = LanguageRouterMoeTransformer(
                num_frames=153,
                token_len=None,
                dim=128,
                depth=fusion_layer_depth,
                heads=8,
                mlp_dim=128,
                num_experts=num_experts,
                top_k=top_k,
                capacity_factor=capacity_factor,
                dropout=dropout,
                emb_dropout=dropout,
            )

        if self.use_gate:
            self.cls_head = GatedFusionMask(dim=128)
        else:
            self.cls_head = NoGateFusion(dim=128)

    def forward(self, text, audio, visual, audio_clue, visual_clue, text_clue):

        text = self.proj_t0(self.bertmodel(text))
        audio = self.proj_a0(audio)
        visual = self.proj_v0(visual)

        text = self.proj_t(text)  # (b,51,128)
        audio = self.proj_a_feat(audio)  # (b,51,128)
        visual = self.proj_v_feat(visual)  # (b,51,128)

        if self.use_explanation:
            audio_clue = self.proj_a_clue0(self.bertmodel(audio_clue))
            visual_clue = self.proj_v_clue0(self.bertmodel(visual_clue))
            text_clue = self.proj_t_clue0(self.bertmodel(text_clue))
            audio_clue = self.proj_a_clue(audio_clue)
            visual_clue = self.proj_v_clue(visual_clue)
            text_clue = self.proj_t_clue(text_clue)

        if "T" not in self.mods:
            text = torch.zeros_like(text)
            if self.use_explanation:
                text_clue = torch.zeros_like(text_clue)
        if "A" not in self.mods:
            audio = torch.zeros_like(audio)
            if self.use_explanation:
                audio_clue = torch.zeros_like(audio_clue)
        if "V" not in self.mods:
            visual = torch.zeros_like(visual)
            if self.use_explanation:
                visual_clue = torch.zeros_like(visual_clue)

        if not self.use_explanation:
            # w/o explanations：EA 退化为直接使用模态特征
            audio_fusion, visual_fusion, text_fusion = audio, visual, text
        elif self.ea == "linear":
            audio_fusion = self.ea_audio(torch.cat([audio, audio_clue], dim=-1))
            visual_fusion = self.ea_visual(torch.cat([visual, visual_clue], dim=-1))
            text_fusion = self.ea_text(torch.cat([text, text_clue], dim=-1))
        else:  # cross
            audio_fusion = self.corss_fusion_audio(source_x=audio, target_x=audio_clue)
            visual_fusion = self.corss_fusion_visual(
                source_x=visual, target_x=visual_clue
            )
            text_fusion = self.cross_fusion_text(source_x=text, target_x=text_clue)

        if self.ta == "av":
            temporal_av = self.cross_align_a_v(audio_fusion, visual_fusion)
        elif self.ta == "concat":
            temporal_av = torch.cat([audio_fusion, visual_fusion], dim=1)
        elif self.ta == "mamba":
            temporal_av = self.ta_mamba(torch.cat([audio_fusion, visual_fusion], dim=1))
        elif self.ta == "tca":
            audio_out = self.ta_v2a(source_x=visual_fusion, target_x=audio_fusion)
            visual_out = self.ta_a2v(source_x=audio_fusion, target_x=visual_fusion)
            temporal_av = torch.cat([audio_out, visual_out], dim=1)

        cat_feat = torch.cat((text_fusion, temporal_av), dim=1)  # (b,153,128)
        if self.fusion == "transformer":
            fused_seq = self.fusion_trans(cat_feat)
        else:
            fused_seq = self.text_router_moe_trans(text_fusion, cat_feat)

        text_extra = fused_seq[:, 0, :]
        audio_extra = fused_seq[:, 51, :]
        visual_extra = fused_seq[:, 102, :]

        output = self.cls_head(
            text_extra, audio_extra, visual_extra, mask=self.mod_mask
        )
        return output
