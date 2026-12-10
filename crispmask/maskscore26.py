"""Geometric Confidence Coupling (GCC): learned mask quality head (48->32->32->1 MLP, tw=0.0).

Predicts per-anchor mask IoU from 16-ch projected anchor features concatenated with 32 mask coefficients
(17,089 parameters) and scores NMS candidates by p * q.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ("MaskIoUHead", "install", "add_cli_args", "config_from_args", "CFG")

# ---------------------------------------------------------------------------
# 配置（install() 时更新；import 无副作用）
# ---------------------------------------------------------------------------
CFG = dict(
    enabled=True,  # 总开关（install 后才生效）
    w=1.0,  # ms 回归损失权重（再乘 o2m 分支权重，随训练 0.8->0.1 衰减，与 proto 监督同调度）
    cm=16,  # 每层特征降维通道
    hidden=32,  # 评分 MLP 隐层
    mode="mul",  # 'mul': conf'=conf*q  |  'geo': conf'=conf^(1-a)*q^a（几何平均）
    alpha=0.5,  # geo 模式的 q 指数
    infer=True,  # 推理时是否应用重加权（关=只训练不生效，用于消融）
    q0=0.9,  # 末层 bias 初始化对应的初始 q 值：近中性起点，不扰动预训练 conf 量级
    tw=0.0,  # 厚度加权强度：薄实例质量回归权重 1+tw*(1-t/tref)，0=原版 MS R-CNN
    tref=12.0,  # 厚度参考值(px, proto 分辨率下)
)


class MaskIoUHead(nn.Module):
    """逐 anchor 的 mask-IoU 评分头：小特征 + 掩码系数 -> 标量 logit。

    每个尺度：`feat_i = Conv1x1(P_i) (cm 通道)` 与 `mask_head_i(P_i)` 的 nm 个掩码系数
    逐像素拼接，过共享两层 1x1 卷积 MLP 得 1 通道 logit。输出 (B, 1, A)，A=sum(HW)。

    参数量（yolo26s，ch=(128,256,512)，cm=16，hidden=32，nm=32）：
      feat: (128+256+512)*16 + BN ≈ 14.4k；MLP: 48*32+32 + 32*32+32 + 32+1 ≈ 2.7k
      合计 ≈ 17k << 0.3M。FLOPs ≈ 17k * 8400 anchor ≈ 0.15 GFLOPs。
    """

    def __init__(self, ch: tuple | list, nm: int = 32, cm: int = 16, hidden: int = 32, q0: float = 0.9):
        super().__init__()
        from ultralytics.nn.modules.conv import Conv

        self.feat = nn.ModuleList(Conv(c, cm, k=1) for c in ch)
        self.mlp = nn.Sequential(
            nn.Conv2d(cm + nm, hidden, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, hidden, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, 1, 1),
        )
        last = self.mlp[-1]
        nn.init.zeros_(last.weight)  # 初始各 anchor 评分一致
        nn.init.constant_(last.bias, torch.tensor(float(q0)).logit().item())  # sigmoid 后 ≈ q0，近中性

    def forward(self, feats: list[torch.Tensor], coeffs: list[torch.Tensor]) -> torch.Tensor:
        """Args: feats = [P3,P4,P5] (B,c_i,h_i,w_i)；coeffs = mask_head_i(feats[i]) (B,nm,h_i,w_i)。

        Returns: (B, 1, A) 各 anchor 的 mask-IoU logit。
        """
        out = [self.mlp(torch.cat((self.feat[i](feats[i]), coeffs[i]), 1)).flatten(2) for i in range(len(feats))]
        return torch.cat(out, 2)


# ---------------------------------------------------------------------------
# patch 实现
# ---------------------------------------------------------------------------

def _patch_segment():
    """head.py 三处：__init__ 挂头、forward_head 产 mask_score、_inference 重加权 conf。"""
    from ultralytics.nn.modules.head import Detect, Segment

    if getattr(Segment, "_maskscore26", False):
        return

    _orig_init = Segment.__init__

    def __init__(self, nc=80, nm=32, npr=256, reg_max=16, end2end=False, ch=()):
        _orig_init(self, nc, nm, npr, reg_max, end2end, ch)
        # ch = Detect 侧各尺度通道；Segment26P2 用 Segment.__init__ 时传的是 ch[1:]，尺度数自洽
        if CFG["enabled"]:
            self.ms_head = MaskIoUHead(list(ch), self.nm, CFG["cm"], CFG["hidden"], CFG["q0"])

    def forward_head(self, x, box_head=None, cls_head=None, mask_head=None):
        """与 head.py:360-368 逐行对应，追加 preds['mask_score']（B,1,A）。"""
        if box_head is None or cls_head is None:  # for fused inference
            return {}
        preds = Detect.forward_head(self, x, box_head, cls_head)
        if mask_head is not None:
            bs = x[0].shape[0]
            coeffs = [mask_head[i](x[i]) for i in range(self.nl)]  # 保留逐层，供评分头复用
            preds["mask_coefficient"] = torch.cat([c.view(bs, self.nm, -1) for c in coeffs], 2)
            ms = getattr(self, "ms_head", None)
            if ms is None and CFG["enabled"]:
                # .pt 反序列化绕过 __init__（或基线 ckpt），按实际输入通道惰性补齐
                ms = self.ms_head = MaskIoUHead(
                    [xi.shape[1] for xi in x], self.nm, CFG["cm"], CFG["hidden"], CFG["q0"]
                ).to(device=x[0].device, dtype=x[0].dtype)
            if ms is not None:
                preds["mask_score"] = ms(x, coeffs)
        return preds

    def _inference(self, x):
        """与 head.py:355-358 对应：Detect._inference 已 cat(dbox, sigmoid(scores))，
        这里在拼 mask_coefficient 之前把 q=sigmoid(mask_score) 乘进类分数切片 ->
        NMS 的 conf 过滤/排序（nms.py:81,118-150）与 e2e topk（head.py:254-256）同时生效。"""
        preds = Detect._inference(self, x)  # (B, 4+nc, A)
        ms = x.get("mask_score") if isinstance(x, dict) else None
        if ms is not None and CFG["infer"]:
            q = ms.sigmoid()  # (B, 1, A)
            s = preds[:, 4 : 4 + self.nc]
            if CFG["mode"] == "geo":
                a = CFG["alpha"]
                s = s.pow(1.0 - a) * q.pow(a)
            else:
                s = s * q
            preds = torch.cat((preds[:, :4], s), 1)
        return torch.cat([preds, x["mask_coefficient"]], 1)

    Segment.__init__ = __init__
    Segment.forward_head = forward_head
    Segment._inference = _inference
    Segment._maskscore26 = True


def _gt_thickness(gt_mask: torch.Tensor) -> torch.Tensor:
    """每实例厚度估计: area/perimeter 近似。

    gt_mask: (n,H,W) 0/1 -> (n,) 厚度 px (proto 分辨率)。
    """
    m = gt_mask.float().unsqueeze(1)  # (n,1,H,W)
    area = m.flatten(1).sum(1)  # (n,)
    eroded = -F.max_pool2d(-m, 3, 1, 1)
    perim = (m - eroded).flatten(1).sum(1).clamp(min=1.0)
    return (2.0 * area / perim).clamp(min=0.5)


def _ms_iou_targets(gt_mask, pred_coeffs, proto_i, mxyxy_i):
    """真值 mask IoU：pred = (sigmoid(coeffs@proto)>0.5) 裁到 GT 框内，与 gt 求 IoU。

    与推理侧 ops.process_mask（logit>0 二值化 + crop 到框）口径一致；监督目标无需梯度，
    全部在 no_grad 下算。crop_mask 是 in-place，但输入是新建的张量，安全。
    """
    from ultralytics.utils.ops import crop_mask

    with torch.no_grad():
        pm = torch.einsum("nm,mhw->nhw", pred_coeffs.detach(), proto_i.detach())
        pm = crop_mask(pm.sigmoid().gt(0.5).float(), mxyxy_i).gt(0.5)  # (n,h,w) bool，新张量上 in-place 安全
        gt = gt_mask.detach().gt(0.5)
        inter = (pm & gt).flatten(1).sum(1).float()
        union = (pm | gt).flatten(1).sum(1).float()
        return (inter / union.clamp(min=1.0)).clamp(0.0, 1.0)


def _patch_loss():
    """loss.py 两处 + E2ELoss 两处。"""
    from ultralytics.utils.loss import E2ELoss, v8DetectionLoss, v8SegmentationLoss

    if getattr(v8SegmentationLoss, "_maskscore26", False):
        return

    _orig_csl = v8SegmentationLoss.calculate_segmentation_loss
    _orig_seg_loss = v8SegmentationLoss.loss
    _orig_e2e_init = E2ELoss.__init__
    _orig_e2e_call = E2ELoss.__call__

    def calculate_segmentation_loss(
        self, fg_mask, masks, target_gt_idx, target_bboxes, batch_idx, proto, pred_masks, imgsz
    ):
        """先算原版 seg loss（loss.py:590-651），再在同一套 fg/GT 对应关系上算 ms 回归。

        目标 = 每个正样本 anchor 的预测掩码与其 assigner 分配的 GT 的真实 IoU（no_grad），
        预测 = mask_score logit，损失 = 软标签 BCE（等价 MS R-CNN 的 IoU 回归），按 fg 数归一。
        """
        loss = _orig_csl(self, fg_mask, masks, target_gt_idx, target_bboxes, batch_idx, proto, pred_masks, imgsz)
        ms_logits = getattr(self, "_ms_logits", None)  # (B,A,1)，由 loss() 包装器 stash
        if ms_logits is None or not getattr(self, "_ms_branch", True) or not fg_mask.sum():
            return loss

        _, _, mask_h, mask_w = proto.shape
        mxyxy = (target_bboxes / imgsz[[1, 0, 1, 0]]) * torch.tensor(
            [mask_w, mask_h, mask_w, mask_h], device=proto.device
        )
        tot = 0.0
        for i, single_i in enumerate(zip(fg_mask, target_gt_idx, pred_masks, proto, mxyxy)):
            fg_mask_i, target_gt_idx_i, pred_masks_i, proto_i, mxyxy_i = single_i
            if not fg_mask_i.any():
                continue
            mask_idx = target_gt_idx_i[fg_mask_i]
            if self.overlap:
                gt_mask = (masks[i] == (mask_idx + 1).view(-1, 1, 1)).float()
            else:
                gt_mask = masks[batch_idx.view(-1) == i][mask_idx]
            iou = _ms_iou_targets(gt_mask, pred_masks_i[fg_mask_i], proto_i, mxyxy_i[fg_mask_i])
            logit = ms_logits[i][fg_mask_i, 0]
            if CFG["tw"] > 0:
                # TQS 差异点: 薄 GT 的质量回归加权 (1 + tw*(1-t/tref))
                t = _gt_thickness(gt_mask)  # (n_gt,)
                wgt = 1.0 + CFG["tw"] * (1.0 - t[mask_idx] / CFG["tref"]).clamp(0.0, 1.0)
                tot = tot + (F.binary_cross_entropy_with_logits(logit, iou, reduction="none") * wgt).sum()
            else:
                tot = tot + F.binary_cross_entropy_with_logits(logit, iou, reduction="sum")
        self._ms_extra = tot / fg_mask.sum() * CFG["w"]
        return loss

    def loss(self, preds, batch):
        """包装 v8SegmentationLoss.loss（loss.py:504-564）：

        - 分支门控：_ms_branch=False（E2E 的 one2one 侧）只追加 0 项占位，保证两路 loss
          向量同长（E2ELoss.__call__ 里 l_m*o2m + l_o*o2o 逐元素相加，长度必须一致）。
        - DDP 安全：无 fg 时追加 (logits*0).sum()，保证 ms_head 参数每步都有梯度张量。
        """
        active = (
            CFG["enabled"]
            and getattr(self, "_ms_branch", True)
            and isinstance(preds, dict)
            and "mask_score" in preds
        )
        has_ms = isinstance(preds, dict) and "mask_score" in preds
        self._ms_logits = preds["mask_score"].permute(0, 2, 1).contiguous() if has_ms else None  # (B,A,1)
        self._ms_extra = None
        out, items = _orig_seg_loss(self, preds, batch)
        if not has_ms:
            return out, items
        bs = preds["scores"].shape[0]
        if active and self._ms_extra is not None:
            extra = self._ms_extra
        else:
            extra = self._ms_logits.sum() * 0.0  # 占位：无 fg / one2one 分支
        out = torch.cat((out, (extra * bs).view(1)))
        items = dict(items)
        items["ms_loss"] = extra.detach()
        return out, items

    def e2e_init(self, model, loss_fn=v8DetectionLoss):
        _orig_e2e_init(self, model, loss_fn)
        
        if isinstance(getattr(self, "one2many", None), v8SegmentationLoss):
            self.one2many._ms_branch = True
            self.one2one._ms_branch = False

    def e2e_call(self, preds, batch):
        """与 loss.py:1324-1330 等价，仅把 one2many 侧多出的 ms_loss 合并进日志字典
        （原版只返回 one2one 的 items，不合并的话 ms_loss 在日志里不可见）。"""
        if not isinstance(getattr(self, "one2many", None), v8SegmentationLoss):
            return _orig_e2e_call(self, preds, batch)
        preds = self.one2many.parse_output(preds)
        one2many, one2one = preds["one2many"], preds["one2one"]
        l_m, items_m = self.one2many.loss(one2many, batch)
        l_o, items_o = self.one2one.loss(one2one, batch)
        if "ms_loss" in items_m:
            items_o["ms_loss"] = items_m["ms_loss"]
        return l_m * self.o2m + l_o * self.o2o, items_o

    v8SegmentationLoss.calculate_segmentation_loss = calculate_segmentation_loss
    v8SegmentationLoss.loss = loss
    E2ELoss.__init__ = e2e_init
    E2ELoss.__call__ = e2e_call
    v8SegmentationLoss._maskscore26 = True


# ---------------------------------------------------------------------------
# 公开 API
# ---------------------------------------------------------------------------

def install(enabled=True, w=None, cm=None, hidden=None, mode=None, alpha=None, infer=None, q0=None, tw=None, tref=None, **_ignored):
    """启用 MaskIoU 评分头。必须在建模（YOLO(...)）与 init_criterion 之前调用。

    Args:
        enabled: 总开关。
        w: ms 回归损失权重（默认 1.0；注意它在 E2E 下还会乘 o2m 分支权重 0.8->0.1）。
        cm: 特征降维通道（默认 16）。hidden: MLP 隐层（默认 32）。
        mode: 'mul'（conf*q，MS R-CNN 默认）或 'geo'（几何平均 conf^(1-a)*q^a）。
        alpha: geo 模式指数（默认 0.5）。infer: 推理是否应用重加权（默认 True）。
        q0: 评分头初始输出（sigmoid 后，默认 0.9，近中性）。
        tw: 厚度加权强度（默认 1.0；0 = 原版 MS R-CNN 行为）。tref: 厚度参考 px。

    Returns: 生效配置 dict。
    """
    for k, v in dict(w=w, cm=cm, hidden=hidden, mode=mode, alpha=alpha, infer=infer, q0=q0, tw=tw, tref=tref).items():
        if v is not None:
            CFG[k] = v
    CFG["enabled"] = bool(enabled)
    _patch_segment()
    _patch_loss()
    return dict(CFG)


def add_cli_args(ap):
    """给 argparse 挂开关。"""
    ap.add_argument("--maskscore", action="store_true", help="启用 MaskIoU 质量评分头")
    ap.add_argument("--ms-w", type=float, default=None, help="ms 回归损失权重")
    ap.add_argument("--ms-mode", default=None, choices=("mul", "geo"), help="conf 融合方式")
    ap.add_argument("--ms-alpha", type=float, default=None, help="geo 模式指数")
    ap.add_argument("--ms-cm", type=int, default=None)
    ap.add_argument("--ms-hidden", type=int, default=None)
    return ap


def config_from_args(A):
    """从 argparse.Namespace 取 install() 的 kwargs。"""
    return dict(
        w=getattr(A, "ms_w", None),
        mode=getattr(A, "ms_mode", None),
        alpha=getattr(A, "ms_alpha", None),
        cm=getattr(A, "ms_cm", None),
        hidden=getattr(A, "ms_hidden", None),
    )
