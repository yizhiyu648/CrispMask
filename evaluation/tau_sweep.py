"""AQI temperature sweep for Supplementary Fig. S1: the paper's CrispMask models (Stage A + paper Stage B
weights, q on) on DEV, final score p * AQI(tau) for a grid of temperatures, plus p * q. Masks, NMS and
protocol are those of eval_r2.py; only the final score changes."""
import sys as _sys
from pathlib import Path as _Path
_KIT_ROOT = _Path(__file__).resolve().parent.parent
for _d in ('crispmask', 'evaluation', 'transfer', 'deployment', 'baselines'):
    if str(_KIT_ROOT / _d) not in _sys.path:
        _sys.path.insert(0, str(_KIT_ROOT / _d))
import os
import argparse

from r2_common import *  # noqa: F401,F403
from evaluate_transfer import evaluate
from pycocotools import mask as mu
from ultralytics.utils import ops

TAUS = [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0]


def aqi_grid(lg, boxes, grid):
    ib = torch.tensor([int_box(b) for b in boxes], device=lg.device)
    x1, y1, x2, y2 = (ib[:, i][:, None, None] for i in range(4))
    inside = (grid[None, :, None] >= y1) & (grid[None, :, None] < y2) & (grid[None, None, :] >= x1) & (grid[None, None, :] < x2)
    support = (lg > 0) & inside
    area = support.sum((1, 2)).float()
    out = {}
    for tau in TAUS:
        rho = torch.sigmoid(lg / tau)
        inter = (rho * support).sum((1, 2))
        outside = (rho * (inside & ~support)).sum((1, 2))
        out[tau] = inter / (area + outside).clamp_min(1e-6)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--split', default='dev')
    a = ap.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    model = load_any(source_path('yolo26s', 'full', a.seed), full=True, infer_q=True)
    load_refined_hr(model, R2 / f'paper_B/HRONLY_s{a.seed}/last.pt')
    ev = Path(os.environ.get("CRISPMASK_DATA_ROOT", "./data"))
    gt = ev / 'gt' / ('GT_native640_COCO.json' if a.split == 'dev' else 'GT_test2012_native640_COCO.json')
    root = Path(os.environ.get("CRISPMASK_DEV_DIR", "./data/valid")) if a.split == 'dev' else ev / 'data/test2012'
    data = json.loads(gt.read_text())
    images = sorted(data['images'], key=lambda im: im['id'])
    grid = torch.arange(640, device='cuda')
    rows, cols = [], {k: [] for k in ['p', 'p_q'] + [f'tau{t}' for t in TAUS]}
    with torch.inference_mode():
        for info in images:
            raw, proto, pred = unpack(model, read_image(root / 'images' / info['file_name']).to('cuda'))
            ds, aa = run_nms(raw)
            det, anc = ds[0], aa[0]
            for first in range(0, len(det), 32):
                d, anchors = det[first:first + 32], anc[first:first + 32]
                lg = native_logits(proto[0], d)
                masks = ops.crop_mask((lg > 0).to(torch.uint8), d[:, :4]).cpu().numpy()
                q = pred['mask_score'][0, 0, anchors].sigmoid()
                p = (d[:, 4] / q.clamp_min(1e-6)).clamp(0, 1)
                cols['p'].extend(p.float().cpu().tolist()); cols['p_q'].extend((p * q).float().cpu().tolist())
                for tau, v in aqi_grid(lg, d[:, :4], grid).items():
                    cols[f'tau{tau}'].extend((p * v).float().cpu().tolist())
                for mask in masks:
                    enc = mu.encode(np.asfortranarray(mask)); enc['counts'] = enc['counts'].decode('ascii')
                    rows.append(dict(image_id=info['id'], category_id=1, segmentation=enc))
    ids = [x['id'] for x in images]
    res = {}
    for k, v in cols.items():
        r, _ = evaluate(data, [dict(x, score=s) for x, s in zip(rows, v)], ids)
        res[k] = dict(AP=r['metrics_percent']['AP'], AP90=r['AP_by_IoU'][8])
        print(a.seed, k, round(res[k]['AP'], 4), round(res[k]['AP90'], 2), flush=True)
    save_json(R2 / 'analysis' / f'tau_sweep_{a.split}_s{a.seed}.json', dict(seed=a.seed, split=a.split, taus=TAUS, results=res))


if __name__ == '__main__':
    main()
