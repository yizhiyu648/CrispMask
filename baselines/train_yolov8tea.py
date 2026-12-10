"""Round-2 YOLOv8-TEA comparator with the paper's BASE recipe (copy of train_base_r2.py; the original is unchanged).

YOLOv8-TEA (Wang et al., Agronomy 2025, 15(6):1318) is re-implemented following the published description
(yolov8tea_modules.py, yolov8m-tea-seg.yaml). It is trained exactly like the other YOLO comparators: the same
9,363/2,014 split with 640 input, batch 24, up to 200 epochs, patience 60, SGD-auto, lr0 .01 -> lrf .01 cosine,
3 warm-up epochs, mosaic with close_mosaic 10, scale .5, copy-paste off, nbs 64, mask_ratio 4, AMP and a deterministic
seed. best.pt is chosen on DEV by the Ultralytics fitness. Interrupted runs resume from last.pt.

The network is built from the YAML after the trainer has seeded, then initialized from COCO yolov8m-seg.pt in every
structurally unchanged layer (yolov8tea_modules.transfer_yolov8m_seg); MobileViT, C2PSA, DySample, CoTAttention and the
rebuilt classification branch keep their own initialization. The head is one-to-many (end2end off), like YOLOv8.
--smoke trains 1 epoch on 2% of the training images into smoke_tea/ and never touches runs/.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

R2 = Path(__file__).resolve().parent
RUNTIME = Path(os.environ.get("CRISPMASK_RUNTIME", "./crispmask"))
sys.path[:0] = [str(R2), str(RUNTIME), os.environ.get("CRISPMASK_EXTRA_SITE", ".")]
os.environ.setdefault('TEA_STRICT_BATCH', '1')
os.environ.setdefault('YOLO_AUTOINSTALL', 'false')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch  # noqa: E402
from ultralytics import YOLO  # noqa: E402
from ultralytics.models.yolo.segment import SegmentationTrainer  # noqa: E402
from ultralytics.utils.downloads import attempt_download_asset  # noqa: E402

import yolov8tea_modules as tea  # noqa: E402

MODELS = {'yolov8tea': ('yolov8m-tea-seg.yaml', 'yolov8m-seg.pt')}  # architecture, COCO weights of unchanged layers


class TEASegTrainer(SegmentationTrainer):
    """Builds YOLOv8-TEA from its YAML; a fresh run then receives the COCO yolov8m-seg transfer, a resumed run its
    last.pt (passed in as weights by the trainer)."""

    pretrained = None

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
        if weights is None:
            report = tea.transfer_yolov8m_seg(model, TEASegTrainer.pretrained)
            (Path(self.save_dir) / 'tea_transfer.json').write_text(json.dumps(report, indent=2) + '\n')
            print('TEA_TRANSFER', {k: v for k, v in report.items() if k != 'layers_transferred'}, flush=True)
        return model


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=list(MODELS), required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--batch', type=int, default=24)
    ap.add_argument('--smoke', action='store_true', help='1 epoch on 2%% of the training images, into smoke_tea/')
    ap.add_argument('--smoke-epochs', type=int, default=1, help='epochs of a --smoke run (resume test)')
    a = ap.parse_args()
    tea.register()
    project = R2 / ('smoke_tea' if a.smoke else 'runs')
    name = f'{a.model}_s{a.seed}'
    out = project / name
    receipt = out / 'complete.json'
    if receipt.exists():
        print('ALREADY_COMPLETE', name)
        return
    cfg = R2 / MODELS[a.model][0]
    weights = Path(attempt_download_asset(str(R2 / 'weights' / MODELS[a.model][1])))
    TEASegTrainer.pretrained = weights
    torch.set_num_threads(4)
    kwargs = dict(data=os.environ.get("CRISPMASK_DATA_YAML", "./data/tea.yaml"), epochs=200, batch=a.batch, imgsz=640,
                  seed=a.seed, patience=60, mask_ratio=4, device='0', workers=6, cos_lr=True, copy_paste=0.0,
                  mosaic=1.0, scale=0.5, close_mosaic=10, project=str(project), name=name, exist_ok=True,
                  plots=False, val=True, deterministic=True, amp=True, optimizer='auto', lr0=.01, lrf=.01,
                  warmup_epochs=3.0, overlap_mask=True, nbs=64)
    if a.smoke:
        kwargs.update(epochs=a.smoke_epochs, fraction=0.02)
    last = out / 'weights' / 'last.pt'
    transfer_file = out / 'tea_transfer.json'
    start = time.time()
    if last.exists():
        YOLO(str(last), task='segment').train(resume=True, trainer=TEASegTrainer)
    else:
        YOLO(str(cfg), task='segment').train(trainer=TEASegTrainer, **kwargs)
    transfer = json.loads(transfer_file.read_text()) if transfer_file.exists() else None
    results = out / 'results.csv'
    epochs = sum(1 for _ in open(results)) - 1 if results.exists() else None
    receipt.write_text(json.dumps(dict(model=a.model, seed=a.seed, weights=str(weights), recipe=kwargs,
                                       epochs_run=epochs, hours=(time.time() - start) / 3600,
                                       best=str(out / 'weights' / 'best.pt'),
                                       cfg=str(cfg), cfg_sha256=sha(cfg),
                                       modules_sha256=sha(R2 / 'yolov8tea_modules.py'),
                                       transfer=None if transfer is None else {
                                           k: transfer[k] for k in ('tensors_transferred', 'tensors_total',
                                                                    'params_transferred', 'params_total')}),
                                  indent=2, default=str) + '\n')
    print('COMPLETE', name, epochs, 'epochs')


if __name__ == '__main__':
    main()
