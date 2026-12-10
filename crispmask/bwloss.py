"""Contour-weighted binary cross-entropy mask loss (Morphological Fidelity Learning, Stage A).

Implements Eq. (2) and Supplement Section S1:
    w(x) = 1 + alpha * (1 - |2 * avg_pool_k(y)(x) - 1|)
where k = max(3, round(H / 40)) rounded up to the next odd integer
(k = 5 at 160x160; k = 9 at 320x320) and alpha = 3.0.
"""
import torch
import torch.nn.functional as F
from ultralytics.utils.loss import v8SegmentationLoss
from ultralytics.utils.ops import crop_mask

_CFG = {"alpha": 3.0, "k": 0}


def configure(alpha: float = 3.0, k: int = 0):
    _CFG["alpha"] = float(alpha)
    _CFG["k"] = int(k)


def _kernel(h: int) -> int:
    k = _CFG["k"] or max(3, int(round(h / 40.0)))
    return k if k % 2 == 1 else k + 1


def boundary_weighted_mask_loss(gt_mask, pred, proto, xyxy, area):
    pred_mask = torch.einsum("in,nhw->ihw", pred, proto)
    loss = F.binary_cross_entropy_with_logits(pred_mask, gt_mask, reduction="none")
    k = _kernel(gt_mask.shape[-2])
    a = F.avg_pool2d(gt_mask.unsqueeze(1).float(), k, stride=1, padding=k // 2).squeeze(1)
    w = 1.0 + _CFG["alpha"] * (1.0 - (2.0 * a - 1.0).abs())
    return (crop_mask(loss * w, xyxy).mean(dim=(1, 2)) / area).sum()


def enable(alpha: float = 3.0, k: int = 0):
    configure(alpha, k)
    v8SegmentationLoss.single_mask_loss = staticmethod(boundary_weighted_mask_loss)
    return dict(alpha=_CFG["alpha"], k=("adaptive" if not _CFG["k"] else _CFG["k"]))
