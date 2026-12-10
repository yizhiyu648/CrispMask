"""Round-2 evaluation on the frozen native640 protocol (FP32, conf .001, NMS IoU .7, max_det 300,
official COCOeval over the top-100 predictions), with several post-NMS scorings of identical masks.

--q on   : NMS ranks candidates by p*q (paper setting); --q off : by class probability p alone.
Scorings (same masks, same retained set):
  shipped    score emitted by the network (p*q with --q on, p with --q off or for BASE)
  p          class probability
  p_q        p * learned quality q
  p_aqi      p * AQI, AQI = sum(M*rho) / (sum(M) + sum((1-M)*rho)), rho = sigmoid(z/1.5)   (paper)
  p_mness    p * mean sigmoid(z) inside the thresholded mask (maskness-style mean foreground response)
  p_mness15  p * mean sigmoid(z/1.5) inside the mask (same temperature as AQI, no outside term)
All quality terms use the integer box ROI of the paper's AQI; masks keep the float-box rendering crop.
"""
import sys as _sys
from pathlib import Path as _Path
_KIT_ROOT = _Path(__file__).resolve().parent.parent
for _d in ('crispmask', 'evaluation', 'transfer', 'deployment', 'baselines'):
    if str(_KIT_ROOT / _d) not in _sys.path:
        _sys.path.insert(0, str(_KIT_ROOT / _d))
import os
import argparse
import gzip
import time

from r2_common import *  # noqa: F401,F403
from evaluate_transfer import evaluate  # same COCOeval wrapper as the transfer study
from pycocotools import mask as mu
from ultralytics.utils import ops

GRID = None


def roi_scores(lg, boxes):
    """Vectorized AQI / maskness over each detection's integer box ROI."""
    global GRID
    if GRID is None:
        GRID = torch.arange(640, device=lg.device)
    ib = torch.tensor([int_box(b) for b in boxes], device=lg.device)
    x1, y1, x2, y2 = (ib[:, i][:, None, None] for i in range(4))
    inside = (GRID[None, :, None] >= y1) & (GRID[None, :, None] < y2) & (GRID[None, None, :] >= x1) & (GRID[None, None, :] < x2)
    support = (lg > 0) & inside
    rho = torch.sigmoid(lg / 1.5)
    inter = (rho * support).sum((1, 2))
    area = support.sum((1, 2)).float()
    outside = (rho * (inside & ~support)).sum((1, 2))
    aqi = inter / (area + outside).clamp_min(1e-6)
    mness = (torch.sigmoid(lg) * support).sum((1, 2)) / area.clamp_min(1)
    mness15 = inter / area.clamp_min(1)
    return aqi, mness, mness15


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--backbone', choices=['yolo26s', 'yolov8s', 'yolo11s'], required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--stage', choices=['BASE', 'A', 'B'], required=True)
    ap.add_argument('--split', choices=['dev', 'test'], required=True)
    ap.add_argument('--q', choices=['on', 'off'], default='on')
    ap.add_argument('--refined', default='', help='checkpoint with hr_state (stage B only)')
    ap.add_argument('--name', required=True)
    a = ap.parse_args()
    assert (a.stage == 'B') == bool(a.refined), '--refined is required for stage B only'
    full = a.stage != 'BASE'
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.manual_seed(0)
    source = source_path(a.backbone, 'full' if full else 'base', a.seed)
    model = load_any(source, full=full, infer_q=(a.q == 'on'))
    refined = Path(a.refined) if a.refined else None
    if refined:
        load_refined_hr(model, refined)
    ev = Path(os.environ.get("CRISPMASK_DATA_ROOT", "./data"))
    gt = ev / 'gt' / ('GT_native640_COCO.json' if a.split == 'dev' else 'GT_test2012_native640_COCO.json')
    root = Path(os.environ.get("CRISPMASK_DEV_DIR", "./data/valid")) if a.split == 'dev' else ev / 'data/test2012'
    data = json.loads(gt.read_text())
    images = sorted(data['images'], key=lambda im: im['id'])
    assert len(images) == (2014 if a.split == 'dev' else 2012)
    out = R2 / 'evaluation' / a.split / a.name
    out.mkdir(parents=True, exist_ok=True)
    identity = dict(source=str(source), source_sha256=sha(source), refined=str(refined) if refined else None,
                    refined_sha256=sha(refined) if refined else None, gt_sha256=sha(gt), q=a.q, stage=a.stage,
                    protocol=PROTOCOL, code={'eval_aqi.py': sha(Path(__file__)), 'r2_common.py': sha(_KIT_ROOT / 'crispmask' / 'r2_common.py')})
    if (out / 'result.json').exists():
        assert json.loads((out / 'result.json').read_text())['identity'] == identity, 'identity changed'
        print('ALREADY_COMPLETE', a.name, flush=True)
        return
    names = ['shipped', 'p', 'p_q', 'p_aqi', 'p_mness', 'p_mness15'] if full else ['shipped', 'p_aqi', 'p_mness', 'p_mness15']
    rows, cols = [], {k: [] for k in names}
    start = time.monotonic()
    state = dict(status='running', images_done=0, images=len(images), identity=identity)
    save_json(out / 'execution.json', state)
    try:
        with torch.inference_mode():
            for index, info in enumerate(images):
                raw, proto, pred = unpack(model, read_image(root / 'images' / info['file_name']).to('cuda'))
                ds, aa = run_nms(raw)
                det, anc = ds[0], aa[0]
                for first in range(0, len(det), 32):
                    d, anchors = det[first:first + 32], anc[first:first + 32]
                    lg = native_logits(proto[0], d)
                    masks = ops.crop_mask((lg > 0).to(torch.uint8), d[:, :4]).cpu().numpy()
                    shipped = d[:, 4]
                    aqi, mness, mness15 = roi_scores(lg, d[:, :4])
                    if full:
                        q = pred['mask_score'][0, 0, anchors].sigmoid()
                        p = (shipped / q.clamp_min(1e-6)).clamp(0, 1) if a.q == 'on' else shipped
                        batch = dict(shipped=shipped, p=p, p_q=p * q, p_aqi=p * aqi, p_mness=p * mness, p_mness15=p * mness15)
                    else:
                        batch = dict(shipped=shipped, p_aqi=shipped * aqi, p_mness=shipped * mness, p_mness15=shipped * mness15)
                    for k in names:
                        cols[k].extend(batch[k].float().cpu().tolist())
                    for mask in masks:
                        enc = mu.encode(np.asfortranarray(mask))
                        enc['counts'] = enc['counts'].decode('ascii')
                        rows.append(dict(image_id=info['id'], category_id=1, segmentation=enc))
                if (index + 1) % 250 == 0 or index + 1 == len(images):
                    state.update(images_done=index + 1, seconds=time.monotonic() - start)
                    save_json(out / 'execution.json', state)
                    print(a.name, a.split, index + 1, '/', len(images), flush=True)
        assert all(len(v) == len(rows) for v in cols.values())
        with gzip.open(out / 'predictions_shipped.json.gz', 'wt') as f:
            json.dump([dict(r, score=s) for r, s in zip(rows, cols['shipped'])], f)
        np.savez_compressed(out / 'scores.npz', image_id=np.array([r['image_id'] for r in rows]),
                            **{k: np.array(v, dtype=np.float32) for k, v in cols.items()})
        results = {}
        ids = [x['id'] for x in images]
        for k in names:
            results[k], log = evaluate(data, [dict(r, score=s) for r, s in zip(rows, cols[k])], ids)
            (out / f'coco_{k}.txt').write_text(log)
        result = dict(status='complete', identity=identity, backbone=a.backbone, seed=a.seed, stage=a.stage,
                      split=a.split, q=a.q, images=len(images), predictions=len(rows), scores=results,
                      torch=torch.__version__, device=torch.cuda.get_device_name(0),
                      parameters=sum(p.numel() for p in model.parameters()), seconds=time.monotonic() - start,
                      decoder='FP32; conf=.001; NMS IoU=.7; max_det=300; COCOeval maxDets=[1,10,100]; tau=1.5')
        save_json(out / 'result.json', result)
        state.update(status='complete')
        save_json(out / 'execution.json', state)
        print('COMPLETE', a.name, {k: round(v['metrics_percent']['AP'], 4) for k, v in results.items()}, flush=True)
    except BaseException as e:
        state.update(status='failed', error=repr(e))
        save_json(out / 'execution.json', state)
        raise


if __name__ == '__main__':
    main()
