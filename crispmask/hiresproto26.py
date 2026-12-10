"""High-resolution prototype output stage (320x320 @ 640 input) for YOLO26s-seg (MFL Stage A).

Adds 11,104 parameters at YOLO26s width scaling (c_=128 from 0.50*256; 10,848 convolution weights
updated during Stage B RABA + 256 fixed BN parameters):
    160x160 features -> nearest x2 -> 1x1 Conv (c_->64) -> 3x3 DWConv (64) -> 1x1 Conv2d (64->32).
"""
from __future__ import annotations

import copy
import importlib

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.block import Proto26
from ultralytics.nn.modules.conv import Conv, DWConv
from ultralytics.nn.modules.head import Detect, Segment26

__all__ = ("_HRStage", "HRProto26", "Segment26HR", "patch_val", "register")


class _HRStage(nn.Module):
    """Lightweight 160->320 prototype output stage: nearest x2 -> 1x1(c_->hr_ch) -> DW3x3 -> 1x1(->c2)."""

    def __init__(self, c_: int, c2: int, hr_ch: int = 64):
        super().__init__()
        self.up2 = nn.Upsample(scale_factor=2, mode="nearest")
        self.hr_pw = Conv(c_, hr_ch, k=1)
        self.hr_dw = DWConv(hr_ch, hr_ch, k=3)
        self.hr_out = nn.Conv2d(hr_ch, c2, 1, bias=True)
        nn.init.normal_(self.hr_out.weight, std=0.01)
        nn.init.zeros_(self.hr_out.bias)

    def forward(self, h):
        return self.hr_out(self.hr_dw(self.hr_pw(self.up2(h))))


class HRProto26(Proto26):
    """Proto26 equipped with the 320x320 high-resolution output stage (input contract: [P3, P4, P5])."""

    def __init__(self, ch: tuple = (), c_: int = 256, c2: int = 32, nc: int = 80, hr_ch: int = 64):
        super().__init__(ch, c_, c2, nc)
        self.hr = _HRStage(c_, c2, hr_ch)

    def forward(self, x, return_semantic: bool = True):
        feat = x[0]
        for i, f in enumerate(self.feat_refine):
            feat = feat + F.interpolate(f(x[i + 1]), scale_factor=2 ** (i + 1), mode="nearest")
        h = self.cv2(self.upsample(self.cv1(self.feat_fuse(feat))))
        p = self.hr(h)
        if self.training and return_semantic and self.semseg is not None:
            return (p, self.semseg(feat))
        return p


class Segment26HR(Segment26):
    """Segmentation head producing 320x320 shared prototypes via HRProto26."""

    def __init__(self, nc: int = 80, nm: int = 32, npr: int = 256, reg_max=1, end2end=True, ch: tuple = ()):
        Segment26.__init__(self, nc, nm, npr, reg_max, end2end, ch)
        self.proto = HRProto26(ch, self.npr, self.nm, nc)

    def forward(self, x: list[torch.Tensor]):
        feats = list(x[-3:])
        outputs = Detect.forward(self, feats)
        preds = outputs[1] if isinstance(outputs, tuple) else outputs
        proto = self.proto(x)
        if isinstance(preds, dict):
            if "one2one" in preds:
                preds["one2many"]["proto"] = proto
                preds["one2one"]["proto"] = (
                    tuple(p.detach() for p in proto) if isinstance(proto, tuple) else proto.detach()
                )
            else:
                preds["proto"] = proto
        if self.training:
            return preds
        return (outputs, proto) if self.export else ((outputs[0], proto), preds)


def patch_val(verbose: bool = True):
    """Patch Ultralytics SegmentationValidator so postprocessing respects 320x320 HR prototype dimensions."""
    from ultralytics.models.yolo.detect.val import DetectionValidator
    from ultralytics.models.yolo.segment import val as segval
    from ultralytics.utils import ops

    V = segval.SegmentationValidator
    if getattr(V, "_hrval", False):
        return

    _orig_pre = V.preprocess
    _orig_pb = V._prepare_batch

    def preprocess(self, batch):
        self._hr_imgsz = list(batch["img"].shape[2:])
        return _orig_pre(self, batch)

    def postprocess(self, preds):
        proto = preds[0][1] if isinstance(preds[0], tuple) else preds[1]
        self._proto_hw = tuple(proto.shape[2:])
        preds = DetectionValidator.postprocess(self, preds[0])
        imgsz = getattr(self, "_hr_imgsz", None) or [4 * x for x in proto.shape[2:]]
        for i, pred in enumerate(preds):
            coefficient = pred.pop("extra")
            pred["masks"] = self.process(proto[i], coefficient, pred["bboxes"], shape=list(imgsz))
        return preds

    def _prepare_batch(self, si, batch):
        prepared_batch = DetectionValidator._prepare_batch(self, si, batch)
        nl = prepared_batch["cls"].shape[0]
        if self.args.overlap_mask:
            masks = batch["masks"][si]
            index = torch.arange(1, nl + 1, device=masks.device).view(nl, 1, 1)
            masks = (masks == index).float()
        else:
            masks = batch["masks"][batch["batch_idx"] == si]
        if nl:
            proto_hw = getattr(self, "_proto_hw", None)
            if self.process is ops.process_mask_native or proto_hw is None:
                mask_size = [s if self.process is ops.process_mask_native else s // 4
                             for s in prepared_batch["imgsz"]]
            else:
                mask_size = list(proto_hw)
            if tuple(masks.shape[1:]) != tuple(mask_size):
                masks = F.interpolate(masks[None], mask_size, mode="bilinear", align_corners=False)[0]
                masks = masks.gt_(0.5)
        prepared_batch["masks"] = masks
        return prepared_batch

    V.preprocess = preprocess
    V.postprocess = postprocess
    V._prepare_batch = _prepare_batch
    V._hrval = True
    if verbose:
        print("[hiresproto26] patched SegmentationValidator for high-resolution prototypes")


def register(verbose: bool = False):
    """Register HRProto26 and Segment26HR into Ultralytics module namespaces and parse_model."""
    for mod_name in ("ultralytics.nn.modules", "ultralytics.nn.modules.block",
                     "ultralytics.nn.modules.head", "ultralytics.nn.tasks"):
        mod = importlib.import_module(mod_name)
        for cls in (HRProto26, Segment26HR):
            setattr(mod, cls.__name__, cls)

    import ultralytics.nn.tasks as tasks

    if getattr(tasks.parse_model, "_hrproto26", False):
        return
    _prev_parse = tasks.parse_model

    def parse_model(d, ch, verbose=True):
        rows = list(d.get("backbone", [])) + list(d.get("head", []))
        if not any(r[2] == "Segment26HR" for r in rows):
            return _prev_parse(d, ch, verbose)
        d = copy.deepcopy(d)
        for r in d["backbone"] + d["head"]:
            if r[2] == "Segment26HR":
                r[2] = "Segment26"
        prev = tasks.Segment26
        tasks.Segment26 = Segment26HR
        try:
            return _prev_parse(d, ch, verbose)
        finally:
            tasks.Segment26 = prev

    parse_model._hrproto26 = True
    tasks.parse_model = parse_model
    if verbose:
        print("[hiresproto26] registered HRProto26 and Segment26HR")
