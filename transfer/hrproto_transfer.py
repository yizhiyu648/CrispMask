"""Apply the current HR output stage to the stock YOLOv8/11 prototype trunk.

The base model's feature routing is retained. The added upsample / pointwise /
depthwise / output projection is identical to CrispMask's HR output stage.
"""
from ultralytics.nn.modules.block import Proto
from hiresproto26 import _HRStage


class HRProtoTransfer(Proto):
    def forward(self, x):
        return self.hr(self.cv2(self.upsample(self.cv1(x))))


def install(model):
    head = model.model[-1]
    proto = head.proto
    if isinstance(proto, HRProtoTransfer):
        return
    assert type(proto) is Proto, type(proto)
    channels = proto.cv2.conv.out_channels
    proto.__class__ = HRProtoTransfer
    proto.hr = _HRStage(channels, head.nm, 64)
    assert channels == 128 and head.nm == 32
    assert sum(p.numel() for p in proto.hr.parameters()) == 11104
    head.end2end = False
