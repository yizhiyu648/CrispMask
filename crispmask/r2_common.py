"""Round-2 (2026-10-21) shared helpers.

Reuses the frozen native640 operators of the full-transfer study (transfer_common.py: FP32, TF32 off,
same rasterization, NMS and logit assembly) and adds a loader that also accepts the paper's YOLO26s
checkpoints. Nothing in the earlier project directories is modified.
"""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _d in ('crispmask', 'evaluation', 'transfer', 'deployment', 'baselines'):
    if str(_REPO_ROOT / _d) not in _sys.path:
        _sys.path.insert(0, str(_REPO_ROOT / _d))
import os
from pathlib import Path
import sys

FT = Path(os.environ.get("CRISPMASK_TRANSFER_ROOT", "./crispmask"))
sys.path.insert(0, str(FT))
from transfer_common import *  # noqa: E402,F401,F403  (adds the runtime path, sets FP32 matmul, DATA, PROTOCOL)

R2 = Path(__file__).resolve().parent
COMPLETION = Path(os.environ.get("CRISPMASK_DATA_ROOT", "./data"))
YOLO26S_SOURCES = {
    ('full', 0): 'A.pt', ('full', 1): 'A_s1.pt', ('full', 2): 'A_s2.pt',
    ('base', 0): 'BASE_s0.pt', ('base', 1): 'BASE_s1.pt', ('base', 2): 'BASE_s2.pt',
}


def source_path(backbone, mode, seed):
    """Stage A ('full') or BASE checkpoint that the paper reports for this backbone and start."""
    if backbone == 'yolo26s':
        return COMPLETION / 'inputs' / YOLO26S_SOURCES[(mode, seed)]
    return FT / 'runs' / f'{backbone}_{mode}_s{seed}' / 'weights/best.pt'


def load_any(path, full=True, infer_q=True, device='cuda'):
    """Load a BASE or Stage A model. infer_q=False keeps the quality head but stops it from
    reweighting class scores, so NMS ranks candidates by class probability alone."""
    import hiresproto26
    import maskscore26
    import hrproto_transfer  # noqa: F401  registers the YOLOv8/11 HR stage for unpickling
    from ultralytics import YOLO
    hiresproto26.register()
    maskscore26.install(enabled=full, infer=bool(full and infer_q), mode='mul', tw=0.)
    model = YOLO(str(path)).model.float().to(device).eval()
    head = model.model[-1]
    head.end2end = False
    assert hasattr(head, 'ms_head') == full, 'quality head presence does not match the stage'
    assert hasattr(head.proto, 'hr') == full, 'HR prototype stage presence does not match the stage'
    return model.requires_grad_(False)


def load_refined_hr(model, path):
    """Replace the HR output weights with a Stage B checkpoint (round-2 or the paper's train_attr.py)."""
    ck = torch.load(path, map_location='cpu', weights_only=False)
    state = ck['hr_state']
    assert state is not None, f'{path} has no HR state'
    model.model[-1].proto.hr.load_state_dict(state, strict=True)
    return ck
