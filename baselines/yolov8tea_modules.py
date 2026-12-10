"""YOLOv8-TEA (Wang et al., Agronomy 2025, 15(6):1318, doi:10.3390/agronomy15061318) for Ultralytics: a
re-implementation following the published description. The authors released no code; the topology is read from the
paper's Figs. 1b, 2, 3, 6 and 10, and each module follows its original paper and official code:

  MobileViTBlock  MobileViT v1 block (Mehta & Rastegari, ICLR 2022; apple/ml-cvnets): 3x3 conv -> 1x1 projection ->
                  unfold into 2x2 patches -> L pre-norm transformer layers + LayerNorm -> fold -> 1x1 projection ->
                  concat with the input -> 3x3 fusion conv. Replaces the C2f blocks at P3 (layer 4) and P4 (layer 6).
  C2PSA           built into Ultralytics; inserted after SPPF (layer 10).
  DySample        Liu et al., ICCV 2023 (tiny-smart/dysample): 'lp' style, static range factor 0.25, scale 2,
                  groups 4. Replaces both nearest-neighbour upsamplers (layers 11 and 14).
  CoTAttention    Contextual Transformer block (Li et al., TPAMI 2022; JDAI-CV/CoTNet CotLayer), k = 3, after the P3
                  top-down C2f (layer 17); its output feeds the P3 head input and the stride-2 conv. The official CuPy
                  local-aggregation kernel is replaced by an equivalent pure-PyTorch shifted-window sum.
  SegmentTEA      YOLOv8 Segment head whose classification branch is DWConv3x3 -> Conv3x3 -> DWConv3x3 -> Conv3x3 ->
                  Conv2d 1x1 (Fig. 10). Box, mask-coefficient and prototype branches are stock YOLOv8.

Every choice the paper leaves open is listed in TEA_CHOICES. register() makes the classes visible to
ultralytics.nn.tasks.parse_model; checkpoints pickle them as yolov8tea_modules.*, so any script with this directory on
sys.path (e.g. eval_any_r2.py, which runs from it) unpickles them without further hooks.
"""
import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.nn.modules.conv import Conv, DWConv
from ultralytics.nn.modules.head import Segment

__all__ = ('MobileViTBlock', 'DySample', 'CoTAttention', 'SegmentTEA', 'register', 'transfer_yolov8m_seg',
           'TEA_CHOICES', 'STOCK2TEA')

TEA_CHOICES = {
    'base scale': 'YOLOv8m-seg channels and repeats (depth 0.67, width 0.75, max 768) written out explicitly',
    'MobileViT placement': 'replaces C2f at layers 4 (P3, 192 ch) and 6 (P4, 384 ch); C2f at 2 and 8 kept (Fig. 2)',
    'MobileViT transformer': 'MobileViT-XXS stage settings by stride: P3 d=64, L=2, FFN 128; P4 d=80, L=4, FFN 160 '
                             '(lightest published configuration; the paper reports a GFLOPs reduction)',
    'MobileViT heads / patch': '4 heads, 2x2 patches (ml-cvnets defaults)',
    'MobileViT kernels / act': '3x3 local and fusion convs with BN + Swish, 1x1 projections, fusion enabled',
    'MobileViT dropout': 'transformer dropout 0.05, attention and FFN dropout 0 (ml-cvnets XXS config)',
    'MobileViT init': 'Linear xavier-uniform with zero bias (ml-cvnets LinearLayer); convs as Ultralytics',
    'C2PSA': 'Ultralytics C2PSA(576), 1 repeat (YOLO11 row n=2 at depth 0.67), e=0.5, heads = 288 // 64 = 4',
    'DySample': "'lp' style, scale 2, groups 4, static range factor 0.25 (dyscope off), offset init N(0, 0.001)",
    'CoTAttention': 'official CotLayer: k=3, key conv groups 4, share_planes 8, embed factor 2, radix-2 attention '
                    'fusion (reduction 4, min 32 channels), Swish after aggregation',
    'CoTAttention channels': '192 (stock P3 C2f output; the figure labels 512*w, inconsistent with its next conv)',
    'classification branch': 'DWConv3x3(c) -> Conv3x3(c->c3) -> DWConv3x3(c3) -> Conv3x3(c3) -> Conv2d 1x1, '
                             'c3 = max(ch[0], min(nc, 100)) = 192 as in stock YOLOv8 (Fig. 10)',
    'dilated convolutions': 'mentioned in the text without rates and absent from Fig. 10 (all 3x3, p=1): not used',
    'mask-coefficient branch': 'stock (Fig. 10 prints p=0 for its first 3x3 conv, read as a typo)',
    'prototype branch': 'stock YOLOv8 Proto(192, 192, 32)',
    'pretrained init': 'COCO yolov8m-seg.pt into every structurally unchanged layer after shifting neck/head indices '
                       'for the two inserted layers; MobileViT, C2PSA, DySample, CoTAttention and the rebuilt '
                       'classification branch start from their own initialization under the training seed',
}


# ---------------------------------------------------------------------------------------------------- MobileViT v1
class MViTTransformerLayer(nn.Module):
    """Pre-norm transformer encoder of MobileViT v1 (ml-cvnets TransformerEncoder):
    x + Drop(MHSA(LN(x))), then x + Drop(Linear(Drop(Swish(Linear(LN(x))))))."""

    def __init__(self, d, ffn, heads=4, dropout=0.0, attn_dropout=0.0, ffn_dropout=0.0):
        super().__init__()
        assert d % heads == 0, f'transformer width {d} is not divisible by {heads} heads'
        self.heads, self.attn_dropout = heads, attn_dropout
        self.norm1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, ffn), nn.SiLU(), nn.Dropout(ffn_dropout), nn.Linear(ffn, d),
                                 nn.Dropout(dropout))
        for m in (self.qkv, self.proj, self.ffn[0], self.ffn[3]):  # ml-cvnets LinearLayer.reset_params
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_dropout if self.training else 0.0)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(b, n, d)))
        return x + self.ffn(self.norm2(x))


class MobileViTBlock(nn.Module):
    """MobileViT v1 block (ml-cvnets MobileViTBlock with fusion). Output channels equal the input channels c1.

    YAML args: [c1, d, L, ffn, heads, patch, dropout]."""

    def __init__(self, c1, d=64, depth=2, ffn=128, heads=4, patch=2, dropout=0.0, attn_dropout=0.0, ffn_dropout=0.0,
                 k=3):
        super().__init__()
        self.ph = self.pw = patch
        self.local_rep = nn.Sequential(Conv(c1, c1, k), nn.Conv2d(c1, d, 1, bias=False))  # conv_3x3_in, conv_1x1_in
        self.global_rep = nn.Sequential(
            *(MViTTransformerLayer(d, ffn, heads, dropout, attn_dropout, ffn_dropout) for _ in range(depth)),
            nn.LayerNorm(d))
        self.conv_proj = Conv(d, c1, 1)  # conv_1x1_out
        self.fusion = Conv(2 * c1, c1, k)  # conv_3x3_out on concat(input, global features)

    def unfolding(self, x):
        """[B, C, H, W] -> [B*P, N, C] with P = ph*pw pixels per patch and N patches (ml-cvnets v1 order)."""
        b, c, h, w = x.shape
        nh, nw = math.ceil(h / self.ph), math.ceil(w / self.pw)
        interpolate = (nh * self.ph, nw * self.pw) != (h, w)
        if interpolate:  # never at stride 8/16 of a stride-32-padded input; kept from the official code
            x = F.interpolate(x, size=(nh * self.ph, nw * self.pw), mode='bilinear', align_corners=False)
        x = x.reshape(b * c * nh, self.ph, nw, self.pw).transpose(1, 2)  # [B*C*nh, nw, ph, pw]
        x = x.reshape(b, c, nh * nw, self.ph * self.pw).transpose(1, 3)  # [B, P, N, C]
        return x.reshape(b * self.ph * self.pw, nh * nw, c), (b, h, w, nh, nw, interpolate)

    def folding(self, x, info):
        """Inverse of unfolding: [B*P, N, C] -> [B, C, H, W]."""
        b, h, w, nh, nw, interpolate = info
        c = x.shape[-1]
        x = x.contiguous().view(b, self.ph * self.pw, nh * nw, c).transpose(1, 3)  # [B, C, N, P]
        x = x.reshape(b * c * nh, nw, self.ph, self.pw).transpose(1, 2)  # [B*C*nh, ph, nw, pw]
        x = x.reshape(b, c, nh * self.ph, nw * self.pw)
        return F.interpolate(x, size=(h, w), mode='bilinear', align_corners=False) if interpolate else x

    def forward(self, x):
        patches, info = self.unfolding(self.local_rep(x))
        y = self.conv_proj(self.folding(self.global_rep(patches), info))
        return self.fusion(torch.cat((x, y), 1))


# ---------------------------------------------------------------------------------------------------- DySample
class DySample(nn.Module):
    """DySample upsampler (official tiny-smart/dysample). YAML args: [c1, scale, style, groups]."""

    def __init__(self, c1, scale=2, style='lp', groups=4, dyscope=False):
        super().__init__()
        assert style in {'lp', 'pl'}, style
        self.scale, self.style, self.groups = scale, style, groups
        if style == 'pl':
            assert c1 >= scale ** 2 and c1 % scale ** 2 == 0
        assert c1 >= groups and c1 % groups == 0
        cin, cout = (c1 // scale ** 2, 2 * groups) if style == 'pl' else (c1, 2 * groups * scale ** 2)
        self.offset = nn.Conv2d(cin, cout, 1)
        nn.init.normal_(self.offset.weight, 0, 0.001)
        nn.init.zeros_(self.offset.bias)
        if dyscope:
            self.scope = nn.Conv2d(cin, cout, 1)
            nn.init.zeros_(self.scope.weight)
            nn.init.zeros_(self.scope.bias)
        self.register_buffer('init_pos', self._init_pos())

    def _init_pos(self):
        h = torch.arange((-self.scale + 1) / 2, (self.scale - 1) / 2 + 1) / self.scale
        grid = torch.stack(torch.meshgrid([h, h], indexing='ij')).transpose(1, 2)
        return grid.repeat(1, self.groups, 1).reshape(1, -1, 1, 1)

    def sample(self, x, offset):
        # The official code uses .view below; .reshape gives identical values and also accepts the non-contiguous
        # layout that broadcasting the transposed grid against an fp32 offset produces under AMP.
        b, _, h, w = offset.shape
        offset = offset.reshape(b, 2, -1, h, w)
        coords_h = torch.arange(h, device=x.device) + 0.5
        coords_w = torch.arange(w, device=x.device) + 0.5
        coords = torch.stack(torch.meshgrid([coords_w, coords_h], indexing='ij')).transpose(1, 2)
        coords = coords.unsqueeze(1).unsqueeze(0).type(x.dtype)
        normalizer = torch.tensor([w, h], dtype=x.dtype, device=x.device).view(1, 2, 1, 1, 1)
        coords = 2 * (coords + offset) / normalizer - 1
        coords = F.pixel_shuffle(coords.reshape(b, -1, h, w), self.scale).reshape(
            b, 2, -1, self.scale * h, self.scale * w).permute(0, 2, 3, 4, 1).contiguous().flatten(0, 1)
        return F.grid_sample(x.reshape(b * self.groups, -1, h, w), coords, mode='bilinear', align_corners=False,
                             padding_mode='border').view(b, -1, self.scale * h, self.scale * w)

    def forward_lp(self, x):
        if hasattr(self, 'scope'):
            offset = self.offset(x) * self.scope(x).sigmoid() * 0.5 + self.init_pos
        else:
            offset = self.offset(x) * 0.25 + self.init_pos
        return self.sample(x, offset)

    def forward_pl(self, x):
        x_ = F.pixel_shuffle(x, self.scale)
        if hasattr(self, 'scope'):
            offset = F.pixel_unshuffle(self.offset(x_) * self.scope(x_).sigmoid(), self.scale) * 0.5 + self.init_pos
        else:
            offset = F.pixel_unshuffle(self.offset(x_), self.scale) * 0.25 + self.init_pos
        return self.sample(x, offset)

    def forward(self, x):
        return self.forward_pl(x) if self.style == 'pl' else self.forward_lp(x)


# ---------------------------------------------------------------------------------------------------- CoT
class CoTAttention(nn.Module):
    """Contextual Transformer block, official CotLayer of JDAI-CV/CoTNet (Li et al., TPAMI 2022). YAML args: [c1, k].

    static context  K1 = ReLU(BN(GroupConv_kxk(X)))
    attention       A = GN(Conv1x1(ReLU(BN(Conv1x1([X, K1])))))          (W_theta with ReLU, W_delta without)
    dynamic context K2 = Swish(BN(local k x k aggregation of V = BN(Conv1x1(X)) with A)); every A channel is shared by
                    share_planes value channels (value channel c uses A channel c % (C / share_planes))
    output          Y = radix-2 split-attention fusion of K2 and K1
    """

    def __init__(self, c1, k=3, share_planes=8, factor=2, radix=2, reduction=4, key_groups=4):
        super().__init__()
        assert c1 % share_planes == 0 and c1 % key_groups == 0 and c1 % factor == 0
        self.k, self.share, self.radix = k, share_planes, radix
        cw = c1 // share_planes
        self.key_embed = nn.Sequential(nn.Conv2d(c1, c1, k, 1, k // 2, groups=key_groups, bias=False),
                                       nn.BatchNorm2d(c1), nn.ReLU(inplace=True))
        self.embed = nn.Sequential(nn.Conv2d(2 * c1, c1 // factor, 1, bias=False), nn.BatchNorm2d(c1 // factor),
                                   nn.ReLU(inplace=True), nn.Conv2d(c1 // factor, k * k * cw, 1),
                                   nn.GroupNorm(cw, k * k * cw))
        self.conv1x1 = nn.Sequential(nn.Conv2d(c1, c1, 1, bias=False), nn.BatchNorm2d(c1))
        self.bn = nn.BatchNorm2d(c1)
        self.act = nn.SiLU(inplace=True)
        attn = max(c1 * radix // reduction, 32)
        self.se = nn.Sequential(nn.Conv2d(c1, attn, 1), nn.BatchNorm2d(attn), nn.ReLU(inplace=True),
                                nn.Conv2d(attn, radix * c1, 1))

    def aggregate(self, v, a):
        """Local k x k aggregation (CuPy aggregation_zeropad in CoTNet): out[c] = sum_j a[c % cw, j] * v_j[c]."""
        b, c, h, w = v.shape
        k, cw = self.k, c // self.share
        v = F.pad(v, [k // 2] * 4).view(b, self.share, cw, h + k - 1, w + k - 1)
        a = a.view(b, 1, cw, k * k, h, w)
        out = sum(v[..., i:i + h, j:j + w] * a[:, :, :, i * k + j] for i in range(k) for j in range(k))
        return out.reshape(b, c, h, w)

    def forward(self, x):
        b, c = x.shape[:2]
        k1 = self.key_embed(x)
        k2 = self.act(self.bn(self.aggregate(self.conv1x1(x), self.embed(torch.cat([x, k1], 1)))))
        y = torch.stack([k2, k1], 2)  # (B, C, radix, H, W)
        attn = self.se(y.sum(2).mean((2, 3), keepdim=True)).view(b, c, self.radix).softmax(2)
        return (y * attn.view(b, c, self.radix, 1, 1)).sum(2)


# ---------------------------------------------------------------------------------------------------- head
class SegmentTEA(Segment):
    """YOLOv8 Segment head with the YOLOv8-TEA classification branch (Fig. 10). YAML args as Segment: [nc, nm, npr]."""

    def __init__(self, nc=80, nm=32, npr=256, reg_max=16, end2end=False, ch=()):
        super().__init__(nc, nm, npr, reg_max, end2end, ch)
        c3 = max(ch[0], min(self.nc, 100))  # stock YOLOv8 classification width
        self.cv3 = nn.ModuleList(
            nn.Sequential(DWConv(x, x, 3), Conv(x, c3, 3), DWConv(c3, c3, 3), Conv(c3, c3, 3), nn.Conv2d(c3, self.nc, 1))
            for x in ch)
        if end2end:
            self.one2one_cv3 = copy.deepcopy(self.cv3)


# ---------------------------------------------------------------------------------------------------- registration
def register():
    """Expose the modules to ultralytics.nn.tasks.parse_model. parse_model hands a head row reg_max, end2end and its
    input channels only for the stock head classes, tested by identity, so a model whose YAML names SegmentTEA is
    parsed with SegmentTEA standing in for Segment (same arguments; the hiresproto26 pattern). Idempotent."""
    import ultralytics.nn.tasks as tasks

    for cls in (MobileViTBlock, DySample, CoTAttention, SegmentTEA):
        setattr(tasks, cls.__name__, cls)
    if getattr(tasks.parse_model, '_yolov8tea', False):
        return
    prev = tasks.parse_model

    def parse_model(d, ch, verbose=True):
        if not any(row[2] == 'SegmentTEA' for row in list(d.get('backbone', [])) + list(d.get('head', []))):
            return prev(d, ch, verbose)
        stock = tasks.Segment
        tasks.Segment = SegmentTEA
        try:
            return prev(d, ch, verbose)
        finally:
            tasks.Segment = stock

    parse_model._yolov8tea = True
    tasks.parse_model = parse_model


# ---------------------------------------------------------------------------------------------------- pretrained
# yolov8m-seg layer -> YOLOv8-TEA layer for every layer whose structure is unchanged. Layers 4 and 6 (C2f -> MobileViT)
# have no counterpart; C2PSA (10) and CoTAttention (17) are inserted, shifting the neck and head by one and two.
STOCK2TEA = {0: 0, 1: 1, 2: 2, 3: 3, 5: 5, 7: 7, 8: 8, 9: 9, 12: 13, 15: 16, 16: 18, 18: 20, 19: 21, 21: 23, 22: 24}


def transfer_yolov8m_seg(model, weights):
    """Copy COCO yolov8m-seg tensors into a YOLOv8-TEA SegmentationModel wherever name (after the index shift) and shape
    match, except the classification branch (head cv3), whose layers have a different role in SegmentTEA."""
    from ultralytics.nn.tasks import load_checkpoint
    from ultralytics.utils.torch_utils import intersect_dicts

    src = load_checkpoint(str(weights))[0].float().state_dict()
    head = max(STOCK2TEA)
    mapped = {}
    for key, value in src.items():
        _, index, rest = key.split('.', 2)
        if int(index) in STOCK2TEA and not (int(index) == head and rest.startswith('cv3.')):
            mapped[f'model.{STOCK2TEA[int(index)]}.{rest}'] = value
    dst = model.state_dict()
    loaded = intersect_dicts(mapped, dst)
    model.load_state_dict(loaded, strict=False)
    params = dict(model.named_parameters())
    return dict(source=str(weights), tensors_transferred=len(loaded), tensors_total=len(dst),
                tensors_mapped=len(mapped), mapped_shape_mismatch=sorted(set(mapped) - set(loaded)),
                params_transferred=sum(params[k].numel() for k in loaded if k in params),
                params_total=sum(p.numel() for p in params.values()),
                layers_transferred=sorted({int(k.split('.')[1]) for k in loaded}))
