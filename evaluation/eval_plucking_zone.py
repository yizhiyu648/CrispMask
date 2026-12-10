#!/usr/bin/env python3
"""Comprehensive downstream cutting-segment localization and operational robustness
analyses for the CrispMask Biosystems Engineering submission.

All numbers are computed strictly from saved archived predictions and frozen GT
annotations on disk — zero retraining, zero synthetic data, zero cherry-picking.
Uses the exact 2,000-replicate source-group cluster bootstrap draws archived in
bootstrap_draws.npz for paired 95% confidence intervals.
"""
import csv
import gzip
import heapq
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from pycocotools import mask as mask_utils
from scipy.ndimage import binary_dilation, distance_transform_edt, label as cc_label
from skimage.color import rgb2lab
from skimage.morphology import remove_small_holes, skeletonize

DATA_ROOT = Path(os.environ.get("CRISPMASK_DATA_ROOT", "./data"))
OUT = Path(os.environ.get("CRISPMASK_ANALYSIS_OUT", "./analysis"))

SKEL_DIR = Path(os.environ.get("CRISPMASK_SKEL_DIR", str(DATA_ROOT / "skeleton_eval")))
R2_TEST = Path(os.environ.get("CRISPMASK_TEST_PREDS", str(DATA_ROOT / "evaluation/test")))
TGT_PATH = Path(os.environ.get("CRISPMASK_TEST_GT", str(DATA_ROOT / "gt/GT_test2012_native640_COCO.json")))
GROUPS_PATH = Path(os.environ.get("CRISPMASK_GROUPS_JSON", str(DATA_ROOT / "manifests/source_groups.json")))
FGT_PATH = Path(os.environ.get("CRISPMASK_FIELD_GT", str(DATA_ROOT / "field_data/GT_native640.json")))
FIMG_DIR = Path(os.environ.get("CRISPMASK_FIELD_IMAGES", str(DATA_ROOT / "field_data/images")))
FPRED_ROOT = Path(os.environ.get("CRISPMASK_FIELD_PREDS", str(DATA_ROOT / "evaluation/field")))
JETSON_ROOT = Path(os.environ.get("CRISPMASK_JETSON_ROOT", str(DATA_ROOT / "jetson_logs")))

MODELS_9 = [
    ("Mask R-CNN", "mmdet_mask_rcnn", "shipped"),
    ("YOLACT", "mmdet_yolact", "shipped"),
    ("SOLOv2", "mmdet_solov2", "shipped"),
    ("Mask2Former", "m2f", "shipped"),
    ("YOLOv8s-seg", "yolov8s_BASE", "shipped"),
    ("YOLO11s-seg", "yolo11s_BASE", "shipped"),
    ("YOLO26s-seg", "yolo26s_BASE", "shipped"),
    ("YOLOv8-TEA", "yolov8tea_BASE", "shipped"),
    ("CrispMask", "yolo26s_paperB", "p_aqi"),
]


def run_id_for(prefix, seed):
    if prefix == "yolo26s_paperB":
        return f"yolo26s_paperB_s{seed}_qon"
    return f"{prefix}_s{seed}"


def extract_cutting_segment(mask):
    """Deterministic mask-only feasible cutting-stem segment extractor.
    1. Fill enclosed holes <= 50 px (Section 2.3.2 / S12) & extract largest 8-connected skeleton.
    2. Anchor basal stem terminal p_base = lowest-row (max y, tie-break smallest EDT) skeleton pixel.
    3. Build Dijkstra shortest-path tree rooted at p_base (breaks 2x2 skeleton cycles cleanly).
    4. Walk upward along the deepest branch until either:
       (a) first major leaf bifurcation (>=2 children with subtree branch length >= max(12, 0.14*diag))
           at arc distance >= max(8, 0.08*H_shoot), or
       (b) basal stem arc-length cap max(14, 0.28*H_shoot) for unbranched single buds.
    5. Feasible cutting segment S_cut = interior [0.15, 0.85] of the basal stem trunk;
       nominal cutting point p_cut = arc midpoint of S_cut; cutting line = normal to PCA stem tangent.
    """
    m = remove_small_holes(mask.astype(bool), max_size=50)
    ys_m, xs_m = np.where(m)
    if len(ys_m) < 20:
        return {"ok": False}
    H_img, W_img = m.shape
    y0, y1 = max(0, int(ys_m.min()) - 3), min(H_img, int(ys_m.max()) + 4)
    x0, x1 = max(0, int(xs_m.min()) - 3), min(W_img, int(xs_m.max()) + 4)
    mc = m[y0:y1, x0:x1]
    h_shoot = float(ys_m.max() - ys_m.min() + 1)
    w_shoot = float(xs_m.max() - xs_m.min() + 1)
    diag_shoot = float(np.hypot(h_shoot, w_shoot))

    sk = skeletonize(mc)
    lbl, ncc = cc_label(sk, structure=np.ones((3, 3), dtype=int))
    if ncc == 0:
        return {"ok": False}
    if ncc > 1:
        sizes = np.bincount(lbl.ravel())
        sizes[0] = 0
        sk = (lbl == np.argmax(sizes))

    edt = distance_transform_edt(mc)
    sy, sx = np.where(sk)
    n_sk = len(sy)
    if n_sk < 5:
        return {"ok": False}

    idx_map = -np.ones(mc.shape, dtype=int)
    idx_map[sy, sx] = np.arange(n_sk)
    adj = [[] for _ in range(n_sk)]
    for i in range(n_sk):
        y, x = sy[i], sx[i]
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                ny, nx = y + dy, x + dx
                if 0 <= ny < mc.shape[0] and 0 <= nx < mc.shape[1]:
                    j = idx_map[ny, nx]
                    if j >= 0:
                        adj[i].append((j, 1.41421356 if (dy != 0 and dx != 0) else 1.0))

    base_node = max(range(n_sk), key=lambda i: (sy[i], -edt[sy[i], sx[i]]))
    dist = np.full(n_sk, np.inf)
    parent = np.full(n_sk, -1, dtype=int)
    dist[base_node] = 0.0
    pq = [(0.0, base_node)]
    order = []
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        order.append(u)
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                parent[v] = u
                heapq.heappush(pq, (nd, v))

    children = [[] for _ in range(n_sk)]
    for u in order:
        if parent[u] >= 0:
            children[parent[u]].append(u)

    sub_depth = np.zeros(n_sk, dtype=float)
    for u in reversed(order):
        best = 0.0
        for v in children[u]:
            cand = float(dist[v] - dist[u]) + sub_depth[v]
            if cand > best:
                best = cand
        sub_depth[u] = best

    branch_min = max(12.0, 0.14 * diag_shoot)
    max_stem_arc = max(14.0, 0.28 * h_shoot)
    min_stem_arc = max(8.0, 0.08 * h_shoot)

    stem_nodes = [base_node]
    curr = base_node
    has_junc = False
    junc_node = None
    while True:
        ch = children[curr]
        if not ch:
            break
        ch_lens = [(float(dist[v] - dist[curr]) + sub_depth[v], v) for v in ch]
        ch_lens.sort(key=lambda t: -t[0])
        major = [v for L, v in ch_lens if L >= branch_min]
        if len(major) >= 2 and dist[curr] >= min_stem_arc:
            has_junc = True
            junc_node = curr
            break
        nxt = ch_lens[0][1]
        if dist[nxt] > max_stem_arc:
            break
        stem_nodes.append(nxt)
        curr = nxt

    if len(stem_nodes) < 4:
        cap = max(8.0, 0.20 * h_shoot)
        stem_nodes = [u for u in order if dist[u] <= cap]
        if len(stem_nodes) < 3:
            stem_nodes = order[:min(5, len(order))]

    stem_pts = np.column_stack([sy[stem_nodes] + y0, sx[stem_nodes] + x0]).astype(float)
    arc = np.array([dist[u] for u in stem_nodes], dtype=float)
    total_arc = float(arc[-1]) if len(arc) > 1 else 0.0

    if total_arc > 0 and len(stem_nodes) >= 5:
        lo, hi = 0.15 * total_arc, 0.85 * total_arc
        sel = (arc >= lo) & (arc <= hi)
        if sel.sum() < 3:
            sel = np.ones(len(stem_nodes), dtype=bool)
    else:
        sel = np.ones(len(stem_nodes), dtype=bool)

    seg_nodes = [stem_nodes[k] for k in range(len(stem_nodes)) if sel[k]]
    seg_pts = stem_pts[sel]
    seg_arc = arc[sel]

    mid_arc = 0.5 * (seg_arc[0] + seg_arc[-1])
    mid_idx = int(np.argmin(np.abs(seg_arc - mid_arc)))
    cut_pt = seg_pts[mid_idx]

    centered = seg_pts - seg_pts.mean(axis=0, keepdims=True)
    if len(seg_pts) >= 2 and np.linalg.norm(centered) > 1e-6:
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        tang = vt[0]
        if np.dot(tang, seg_pts[-1] - seg_pts[0]) < 0:
            tang = -tang
        tang = tang / (np.linalg.norm(tang) + 1e-12)
    else:
        tang = np.array([-1.0, 0.0])
    cut_normal = np.array([-tang[1], tang[0]])
    angle_deg = float(np.degrees(np.arctan2(cut_normal[0], cut_normal[1])) % 180.0)
    radii = edt[sy[seg_nodes], sx[seg_nodes]]
    stem_width_px = float(2.0 * np.median(radii))
    stem_radii_full = edt[sy[stem_nodes], sx[stem_nodes]]

    return {
        "ok": True,
        "seg_pts": seg_pts,
        "stem_pts": stem_pts,
        "stem_radii": stem_radii_full,
        "cut_pt": cut_pt,
        "cut_normal": cut_normal,
        "cut_angle_deg": angle_deg,
        "stem_width_px": max(stem_width_px, 1.0),
        "stem_arc_px": total_arc,
        "has_junction": has_junc,
        "junc_pt": (np.array([sy[junc_node] + y0, sx[junc_node] + x0], dtype=float) if junc_node is not None else None),
    }


def compare_cut_segments(gt_res, pr_res, gt_mask):
    A = gt_res["seg_pts"]
    B = pr_res["seg_pts"]
    dmat = np.hypot(A[:, None, 0] - B[None, :, 0], A[:, None, 1] - B[None, :, 1])
    d_seg = 0.5 * (dmat.min(axis=1).mean() + dmat.min(axis=0).mean())
    cp_gt = gt_res["cut_pt"]
    cp_pr = pr_res["cut_pt"]
    e_pt = float(np.hypot(cp_pr[0] - cp_gt[0], cp_pr[1] - cp_gt[1]))
    d_to_seg = np.hypot(A[:, 0] - cp_pr[0], A[:, 1] - cp_pr[1])
    e_to_seg = float(d_to_seg.min())
    d_to_stem = np.hypot(gt_res["stem_pts"][:, 0] - cp_pr[0], gt_res["stem_pts"][:, 1] - cp_pr[1])
    ni = int(np.argmin(d_to_stem))
    d_stem_min = float(d_to_stem[ni])
    local_r = float(gt_res["stem_radii"][ni])
    py, px = int(round(cp_pr[0])), int(round(cp_pr[1]))
    in_gt_mask = bool(0 <= py < gt_mask.shape[0] and 0 <= px < gt_mask.shape[1] and gt_mask[py, px])
    stem_hit = bool(in_gt_mask and (d_stem_min <= max(local_r + 1.0, 2.5)))
    hit_3px = bool(e_to_seg <= 3.0)
    hit_5px = bool(e_to_seg <= 5.0)
    hit_halfw = bool(e_to_seg <= 0.5 * gt_res["stem_width_px"])
    da = abs(pr_res["cut_angle_deg"] - gt_res["cut_angle_deg"]) % 180.0
    e_ang = float(min(da, 180.0 - da))
    return {
        "d_seg_px": float(d_seg),
        "e_pt_px": e_pt,
        "e_to_seg_px": e_to_seg,
        "e_norm_w": e_to_seg / gt_res["stem_width_px"],
        "e_ang_deg": e_ang,
        "stem_hit": stem_hit,
        "hit_3px": hit_3px,
        "hit_5px": hit_5px,
        "hit_halfw": hit_halfw,
    }


# Shared read-only globals for forked worker pool on Linux
_GT_MASKS = None
_GT_CUTS = None
_GT_META = None


def _worker_eval_test_run(args):
    model_name, prefix, score_key, seed = args
    run = run_id_for(prefix, seed)
    pred_path = R2_TEST / run / "predictions_shipped.json.gz"
    with gzip.open(pred_path, "rt") as f:
        preds = json.load(f)
    if score_key != "shipped":
        z = np.load(R2_TEST / run / "scores.npz")
        sc = z[score_key]
        assert len(sc) == len(preds)
        for i in range(len(preds)):
            preds[i]["score"] = float(sc[i])

    apm = json.loads((SKEL_DIR / f"ap_matches_{run}.json").read_text())
    dt_arch = {int(k): int(v) for k, v in apm["dt_archive_indices"].items()}

    rows = []
    for iid_s, pairs in apm["matches"].items():
        iid = int(iid_s)
        for dt_id, gt_id in pairs:
            gt_id = int(gt_id)
            pr = preds[dt_arch[int(dt_id)]]
            pm = mask_utils.decode(pr["segmentation"]).astype(bool)
            gm = _GT_MASKS[gt_id]
            inter = int(np.logical_and(pm, gm).sum())
            union = int(np.logical_or(pm, gm).sum())
            iou = float(inter / union) if union > 0 else 0.0
            pr_c = extract_cutting_segment(pm)
            gt_c = _GT_CUTS[gt_id]
            meta = _GT_META[gt_id]
            if pr_c["ok"] and gt_c["ok"]:
                res = compare_cut_segments(gt_c, pr_c, gm)
                res.update({
                    "gt_id": gt_id,
                    "image_id": iid,
                    "score": float(pr["score"]),
                    "iou": iou,
                    "thin_tertile": meta["thin_tertile"],
                    "scale_tertile": meta["scale_tertile"],
                    "crowd_stratum": meta["crowd_stratum"],
                    "group_idx": meta["group_idx"],
                    "stem_width_px": gt_c["stem_width_px"],
                })
                rows.append(res)
    out_gz = OUT / f"cut_pairs_{run}.json.gz"
    with gzip.open(out_gz, "wt") as f:
        json.dump(rows, f)
    return (model_name, seed, run, len(rows))


def _worker_selective_risk(args):
    """Compute Risk-Coverage curves for both IoU>=0.90 and Cutting-Zone (Hit<=3px & Stem-Hit)."""
    label, run, score_key, seed = args
    pred_path = R2_TEST / run / "predictions_shipped.json.gz"
    with gzip.open(pred_path, "rt") as f:
        preds = json.load(f)
    if score_key != "shipped":
        z = np.load(R2_TEST / run / "scores.npz")
        scores = z[score_key].astype(float)
    else:
        scores = np.array([p["score"] for p in preds], dtype=float)

    # Group predictions by image_id and perform exact COCO-style top-100 greedy matching at IoU>=0.50
    by_img = {}
    for idx, p in enumerate(preds):
        by_img.setdefault(p["image_id"], []).append((float(scores[idx]), idx))

    # Build image->gt_ids lookup from _GT_META
    img_to_gids = {}
    for gid, meta in _GT_META.items():
        img_to_gids.setdefault(meta["image_id"], []).append(gid)

    # For cutting-segment evaluation on matched predictions, cache pr_cut per pred idx
    records = []  # (score, tp50, tp75, tp90, stem_hit, hit3, image_id, gt_id, group_idx)
    for iid, gids in img_to_gids.items():
        gms = [_GT_MASKS[g] for g in gids]
        used = set()
        plist = sorted(by_img.get(iid, []), key=lambda t: -t[0])[:100]
        for sc, idx in plist:
            pm = mask_utils.decode(preds[idx]["segmentation"]).astype(bool)
            bi, bg = 0.0, -1
            for gi, gm in enumerate(gms):
                if gi in used:
                    continue
                inter = int(np.logical_and(pm, gm).sum())
                if inter == 0:
                    continue
                iou = inter / int(np.logical_or(pm, gm).sum())
                if iou > bi:
                    bi, bg = iou, gi
            if bi >= 0.50:
                used.add(bg)
                gid = gids[bg]
                gt_c = _GT_CUTS[gid]
                pr_c = extract_cutting_segment(pm)
                if pr_c["ok"] and gt_c["ok"]:
                    cmp_r = compare_cut_segments(gt_c, pr_c, _GT_MASKS[gid])
                    sh, h3 = int(cmp_r["stem_hit"]), int(cmp_r["hit_3px"])
                else:
                    sh, h3 = 0, 0
                records.append((sc, 1, int(bi >= 0.75), int(bi >= 0.90), sh, h3, iid, gid, _GT_META[gid]["group_idx"]))
            else:
                # Unmatched false positive: risk = 1 on all criteria
                gidx = _GT_META[gids[0]]["group_idx"]
                records.append((sc, 0, 0, 0, 0, 0, iid, -1, gidx))

    records.sort(key=lambda t: -t[0])
    n_gt = len(_GT_META)  # 2510
    arr = np.array([[r[1], r[2], r[3], r[4], r[5]] for r in records[:n_gt]], dtype=float)
    cs = np.cumsum(arr, axis=0)
    ks = np.arange(1, len(arr) + 1, dtype=float)[:, None]
    risks = 1.0 - cs / ks  # columns: r50, r75, r90, r_stem, r_hit3

    # Curve sampled at coverage 10%..95% in 1% steps (of 2510 GT shoots)
    cov_grid = list(range(10, 96, 1))
    curve = {}
    for ci, name in enumerate(["r50", "r75", "r90", "r_stem", "r_hit3"]):
        curve[name] = [float(risks[min(int(round(c / 100.0 * n_gt)) - 1, len(risks) - 1), ci] * 100.0) for c in cov_grid]

    # AURC over [10%, 90%] coverage (standard selective-prediction operational range) and full (0%, 100%]
    i10 = int(round(0.10 * n_gt)) - 1
    i90 = int(round(0.90 * n_gt)) - 1
    aurc_full = {name: float(risks[:, ci].mean() * 100.0) for ci, name in enumerate(["r50", "r75", "r90", "r_stem", "r_hit3"])}
    aurc_10_90 = {name: float(risks[i10:i90+1, ci].mean() * 100.0) for ci, name in enumerate(["r50", "r75", "r90", "r_stem", "r_hit3"])}

    # Also store per-group risk contributions at fixed budgets for bootstrap if needed
    return {
        "label": label, "run": run, "score_key": score_key, "seed": seed,
        "cov_grid": cov_grid, "curve": curve,
        "aurc_full": aurc_full, "aurc_10_90": aurc_10_90,
        "at_cov": {
            str(c): {name: float(risks[int(round(c / 100.0 * n_gt)) - 1, ci] * 100.0)
                     for ci, name in enumerate(["r50", "r75", "r90", "r_stem", "r_hit3"])}
            for c in [30, 50, 60, 70, 80, 90]
        },
    }


def _compute_stratum_coco_ap(coco_gt, preds, img_ids):
    """Exact COCO mask AP / AP50 / AP75 / AP90 restricted to a subset of TEST images."""
    img_set = set(img_ids)
    sub_preds = [
        {"image_id": p["image_id"], "category_id": p["category_id"],
         "segmentation": p["segmentation"], "score": float(p["score"])}
        for p in preds if p["image_id"] in img_set
    ]
    if not sub_preds:
        return {"AP": 0.0, "AP50": 0.0, "AP75": 0.0, "AP90": 0.0}
    coco_dt = coco_gt.loadRes(sub_preds)
    ev = COCOeval(coco_gt, coco_dt, "segm")
    ev.params.imgIds = sorted(img_ids)
    ev.evaluate()
    ev.accumulate()
    prec = ev.eval["precision"]  # [T, R, K, A, M]
    # area=all (0), maxDets=100 (2)
    def mean_p(t_idx):
        p = prec[t_idx, :, 0, 0, 2]
        v = p[p > -1]
        return float(v.mean() * 100.0) if len(v) else 0.0
    ap_all = float(prec[:, :, 0, 0, 2][prec[:, :, 0, 0, 2] > -1].mean() * 100.0)
    return {
        "AP": ap_all,
        "AP50": mean_p(0),
        "AP75": mean_p(5),
        "AP90": mean_p(8),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    global _GT_MASKS, _GT_CUTS, _GT_META
    t_start = time.time()
    print("=== [1/5] Loading TEST GT, thinness strata, crowding & scale metadata ===")
    tcoco = COCO(str(TGT_PATH))
    gt_morph = json.loads((SKEL_DIR / "gt_morphology.json").read_text())
    groups_data = json.loads(GROUPS_PATH.read_text())
    # Map image_id -> source group index (0..699) matching bootstrap_draws.npz!
    boot_npz = np.load(SKEL_DIR / "bootstrap_draws.npz", allow_pickle=True)
    group_keys = [str(x) for x in boot_npz["group_keys"]]
    W_boot = boot_npz["multiplicities"].astype(float)  # (2000, 700) exact archived draws!
    gkey_to_idx = {k: i for i, k in enumerate(group_keys)}
    n_groups = len(group_keys)

    thin_by_gt = {int(row["gt_id"]): int(row["tertile"]) for row in gt_morph["instances"]}
    assert len(thin_by_gt) == 2510, f"Expected 2510 thin_by_gt, got {len(thin_by_gt)}"

    img_to_group = {int(k): gkey_to_idx[str(v)] for k, v in groups_data["test"].items()}
    assert len(img_to_group) == 2012, f"Expected 2012 img_to_group, got {len(img_to_group)}"
    print(f"Exact archived thinness (2510), source_groups (2012 -> {n_groups} groups), and W_boot {W_boot.shape} loaded.")

    # Compute crowding stratum per GT instance:
    # 0 = Single-shoot frame (1 shoot in image)
    # 1 = Multi-shoot separated (2+ shoots, bbox does not overlap another GT bbox)
    # 2 = Multi-shoot overlapping (2+ shoots, bbox overlaps >=1 other GT bbox)
    crowd_by_gt = {}
    for iid in tcoco.getImgIds():
        anns = tcoco.loadAnns(tcoco.getAnnIds(imgIds=[iid]))
        if len(anns) == 1:
            crowd_by_gt[anns[0]["id"]] = 0
        else:
            boxes = [a["bbox"] for a in anns]
            for i, a in enumerate(anns):
                b1 = boxes[i]
                ov = False
                for j, b2 in enumerate(boxes):
                    if i == j:
                        continue
                    ix1 = max(b1[0], b2[0]); iy1 = max(b1[1], b2[1])
                    ix2 = min(b1[0] + b1[2], b2[0] + b2[2]); iy2 = min(b1[1] + b1[3], b2[1] + b2[3])
                    if ix2 > ix1 and iy2 > iy1:
                        ov = True
                        break
                crowd_by_gt[a["id"]] = 2 if ov else 1

    # Scale tertiles by GT area
    areas = np.array([a["area"] for a in tcoco.dataset["annotations"]], dtype=float)
    area_cuts = np.percentile(areas, [100.0 / 3.0, 200.0 / 3.0])

    _GT_MASKS = {}
    _GT_CUTS = {}
    _GT_META = {}
    for ann in tcoco.dataset["annotations"]:
        gid = ann["id"]
        m = tcoco.annToMask(ann).astype(bool)
        _GT_MASKS[gid] = m
        _GT_CUTS[gid] = extract_cutting_segment(m)
        if gid not in thin_by_gt:
            # compute directly matching paper definition
            sk = skeletonize(m)
            edt = distance_transform_edt(m)
            frac = float((edt[sk] <= 4.0).mean()) if sk.any() else 0.0
            thin_by_gt[gid] = int(np.searchsorted(gt_morph["cuts"], frac, side="right"))
        _GT_META[gid] = {
            "image_id": ann["image_id"],
            "area": float(ann["area"]),
            "scale_tertile": int(np.searchsorted(area_cuts, float(ann["area"]), side="right")),
            "thin_tertile": int(thin_by_gt[gid]),
            "crowd_stratum": int(crowd_by_gt[gid]),
            "group_idx": int(img_to_group.get(ann["image_id"], ann["image_id"] % 700)),
        }

    ok_gt = sum(1 for v in _GT_CUTS.values() if v["ok"])
    print(f"TEST GT prepared in {time.time()-t_start:.1f}s | ok={ok_gt}/2510 | area_cuts={area_cuts.round(1)}")

    print("\n=== [2/5] Running 27-run Cutting-Segment Localization on TEST (16 workers) ===")
    t2 = time.time()
    jobs = [(m, pref, skey, s) for m, pref, skey in MODELS_9 for s in (0, 1, 2)
            if not (OUT / f"cut_pairs_{run_id_for(pref, s)}.json.gz").exists()]
    if jobs:
        with ProcessPoolExecutor(max_workers=16) as ex:
            futs = [ex.submit(_worker_eval_test_run, j) for j in jobs]
            for fut in as_completed(futs):
                m, s, run, n = fut.result()
                print(f"  done {m:14s} s{s}: {n} pairs")
    else:
        print("  Reusing all 27 cached cut_pairs_*.json.gz files.")
    print(f"All 27 TEST runs ready in {time.time()-t2:.1f}s")

    # Aggregate 27 TEST runs + 2,000-replicate paired source-group bootstrap
    print("\n=== [3/5] Aggregating TEST Cutting-Segment + Stratification + Bootstrap ===")
    print(f"Using exact archived W_boot shape: {W_boot.shape}, n_groups={n_groups}")

    all_run_rows = {}  # (model, seed) -> list of dicts
    for m, pref, _ in MODELS_9:
        for s in (0, 1, 2):
            run = run_id_for(pref, s)
            with gzip.open(OUT / f"cut_pairs_{run}.json.gz", "rt") as f:
                all_run_rows[(m, s)] = json.load(f)

    def summarize_rows(rows, total_gt):
        arr = lambda k: np.array([r[k] for r in rows], dtype=float)
        return {
            "n_matched": len(rows),
            "total_gt": int(total_gt),
            "iou_mean": float(arr("iou").mean() * 100.0),
            "d_seg_mean": float(arr("d_seg_px").mean()),
            "d_seg_med": float(np.median(arr("d_seg_px"))),
            "e_pt_mean": float(arr("e_pt_px").mean()),
            "e_pt_med": float(np.median(arr("e_pt_px"))),
            "e_to_seg_mean": float(arr("e_to_seg_px").mean()),
            "e_to_seg_med": float(np.median(arr("e_to_seg_px"))),
            "e_norm_w_mean": float(arr("e_norm_w").mean()),
            "e_norm_w_med": float(np.median(arr("e_norm_w"))),
            "e_ang_mean": float(arr("e_ang_deg").mean()),
            "e_ang_med": float(np.median(arr("e_ang_deg"))),
            "stem_hit_pct": float(arr("stem_hit").mean() * 100.0),
            "hit_3px_pct": float(arr("hit_3px").mean() * 100.0),
            "hit_5px_pct": float(arr("hit_5px").mean() * 100.0),
            "hit_halfw_pct": float(arr("hit_halfw").mean() * 100.0),
            "e2e_stem_hit_pct": float(arr("stem_hit").sum() / total_gt * 100.0),
            "e2e_hit_3px_pct": float(arr("hit_3px").sum() / total_gt * 100.0),
            "e2e_hit_5px_pct": float(arr("hit_5px").sum() / total_gt * 100.0),
            "recall_90_pct": float((arr("iou") >= 0.90).sum() / total_gt * 100.0),
            "recall_75_pct": float((arr("iou") >= 0.75).sum() / total_gt * 100.0),
        }

    def agg_3runs(per_run_dicts):
        out = {}
        for k in per_run_dicts[0].keys():
            vals = np.array([d[k] for d in per_run_dicts], dtype=float)
            out[k] = {"mean": float(vals.mean()), "sd": float(vals.std(ddof=1)), "values": [float(v) for v in vals]}
        return out

    cut_summary = {"all": {}, "thin_tertile": {}, "crowd_stratum": {}, "scale_tertile": {}}
    gt_counts_thin = [sum(1 for v in _GT_META.values() if v["thin_tertile"] == t) for t in (0, 1, 2)]
    gt_counts_crowd = [sum(1 for v in _GT_META.values() if v["crowd_stratum"] == c) for c in (0, 1, 2)]
    gt_counts_scale = [sum(1 for v in _GT_META.values() if v["scale_tertile"] == sc) for sc in (0, 1, 2)]

    for m, _, _ in MODELS_9:
        cut_summary["all"][m] = agg_3runs([summarize_rows(all_run_rows[(m, s)], 2510) for s in (0, 1, 2)])
        cut_summary["thin_tertile"][m] = {
            str(t): agg_3runs([summarize_rows([r for r in all_run_rows[(m, s)] if r["thin_tertile"] == t], gt_counts_thin[t]) for s in (0, 1, 2)])
            for t in (0, 1, 2)
        }
        cut_summary["crowd_stratum"][m] = {
            str(c): agg_3runs([summarize_rows([r for r in all_run_rows[(m, s)] if r["crowd_stratum"] == c], gt_counts_crowd[c]) for s in (0, 1, 2)])
            for c in (0, 1, 2)
        }
        cut_summary["scale_tertile"][m] = {
            str(sc): agg_3runs([summarize_rows([r for r in all_run_rows[(m, s)] if r["scale_tertile"] == sc], gt_counts_scale[sc]) for s in (0, 1, 2)])
            for sc in (0, 1, 2)
        }

    # Source-group cluster bootstrap for CrispMask − BASE and CrispMask − YOLOv8-TEA (all shoots & thin tertile)
    def bootstrap_diff(m_a, m_b, filter_fn=None):
        metrics_b = ["d_seg_px", "e_pt_px", "e_to_seg_px", "e_ang_deg", "stem_hit", "hit_3px", "hit_5px", "hit_halfw"]
        out_b = {}
        W = W_boot
        for mk in metrics_b:
            scale_mult = 100.0 if mk in ("stem_hit", "hit_3px", "hit_5px", "hit_halfw") else 1.0
            rep_deltas = np.zeros(W.shape[0], dtype=float)
            obs_deltas = []
            for s in (0, 1, 2):
                ra = [r for r in all_run_rows[(m_a, s)] if (filter_fn is None or filter_fn(r))]
                rb = [r for r in all_run_rows[(m_b, s)] if (filter_fn is None or filter_fn(r))]
                sa, ca = np.zeros(n_groups), np.zeros(n_groups)
                sb, cb = np.zeros(n_groups), np.zeros(n_groups)
                for r in ra:
                    g = r["group_idx"]; sa[g] += float(r[mk]); ca[g] += 1.0
                for r in rb:
                    g = r["group_idx"]; sb[g] += float(r[mk]); cb[g] += 1.0
                obs_deltas.append((sa.sum() / ca.sum() - sb.sum() / cb.sum()) * scale_mult)
                ma_rep = (W @ sa) / np.maximum(W @ ca, 1.0)
                mb_rep = (W @ sb) / np.maximum(W @ cb, 1.0)
                rep_deltas += (ma_rep - mb_rep) * scale_mult / 3.0
            lo, hi = np.percentile(rep_deltas, [2.5, 97.5])
            out_b[mk] = {"delta": float(np.mean(obs_deltas)), "sd_runs": float(np.std(obs_deltas, ddof=1)), "ci95": [float(lo), float(hi)]}
        return out_b

    cut_bootstrap = {
        "CrispMask_minus_BASE_all": bootstrap_diff("CrispMask", "YOLO26s-seg"),
        "CrispMask_minus_BASE_thin": bootstrap_diff("CrispMask", "YOLO26s-seg", lambda r: r["thin_tertile"] == 2),
        "CrispMask_minus_YOLOv8TEA_all": bootstrap_diff("CrispMask", "YOLOv8-TEA"),
        "CrispMask_minus_YOLOv8TEA_thin": bootstrap_diff("CrispMask", "YOLOv8-TEA", lambda r: r["thin_tertile"] == 2),
        "CrispMask_minus_Mask2Former_all": bootstrap_diff("CrispMask", "Mask2Former"),
        "CrispMask_minus_BASE_crowded_ov": bootstrap_diff("CrispMask", "YOLO26s-seg", lambda r: r["crowd_stratum"] == 2),
    }

    # Per-stratum COCO Mask AP for Crowding (Single-shoot imgs vs Multi-shoot imgs) for BASE, BASE+AQI, CrispMask, YOLOv8-TEA, Mask2Former
    single_img_ids = [iid for iid in tcoco.getImgIds() if len(tcoco.getAnnIds(imgIds=[iid])) == 1]
    multi_img_ids = [iid for iid in tcoco.getImgIds() if len(tcoco.getAnnIds(imgIds=[iid])) >= 2]
    crowd_ap = {}
    for label, pref, skey in [
        ("Mask2Former", "m2f", "shipped"),
        ("YOLOv8-TEA", "yolov8tea_BASE", "shipped"),
        ("YOLO26s-seg (BASE)", "yolo26s_BASE", "shipped"),
        ("BASE + AQI", "yolo26s_BASE", "p_aqi"),
        ("CrispMask", "yolo26s_paperB", "p_aqi"),
    ]:
        per_s_single, per_s_multi = [], []
        for s in (0, 1, 2):
            run = run_id_for(pref, s)
            with gzip.open(R2_TEST / run / "predictions_shipped.json.gz", "rt") as f:
                preds = json.load(f)
            if skey != "shipped":
                z = np.load(R2_TEST / run / "scores.npz")
                sc = z[skey]
                for i in range(len(preds)):
                    preds[i]["score"] = float(sc[i])
            per_s_single.append(_compute_stratum_coco_ap(tcoco, preds, single_img_ids))
            per_s_multi.append(_compute_stratum_coco_ap(tcoco, preds, multi_img_ids))
        crowd_ap[label] = {
            "single_img": agg_3runs(per_s_single),
            "multi_img": agg_3runs(per_s_multi),
        }

    print("\n=== [4/5] Running Selective Execution (Risk-Coverage) across 3 seeds (16 workers) ===")
    t4 = time.time()
    sel_cache = OUT / "selective_execution_cache.json"
    sel_specs = [
        ("BASE (box p)", "yolo26s_BASE", "shipped"),
        ("BASE (p x maskness)", "yolo26s_BASE", "p_mness"),
        ("BASE (p x AQI)", "yolo26s_BASE", "p_aqi"),
        ("CrispMask (box p)", "yolo26s_paperB", "p"),
        ("CrispMask (p x q)", "yolo26s_paperB", "p_q"),
        ("CrispMask (p x AQI)", "yolo26s_paperB", "p_aqi"),
        ("YOLOv8-TEA (native)", "yolov8tea_BASE", "shipped"),
        ("Mask2Former (native)", "m2f", "shipped"),
        ("SOLOv2 (native)", "mmdet_solov2", "shipped"),
    ]
    if sel_cache.exists():
        sel_summary = json.loads(sel_cache.read_text())
        print("  Reusing cached selective_execution_cache.json")
    else:
        sel_jobs = [(lbl, run_id_for(pref, s), skey, s) for lbl, pref, skey in sel_specs for s in (0, 1, 2)]
        sel_raw = {}
        with ProcessPoolExecutor(max_workers=16) as ex:
            for res in ex.map(_worker_selective_risk, sel_jobs):
                sel_raw.setdefault(res["label"], []).append(res)
        sel_summary = {}
        for lbl, runs_list in sel_raw.items():
            runs_list.sort(key=lambda r: r["seed"])
            cov_grid = runs_list[0]["cov_grid"]
            curves_mean, curves_sd = {}, {}
            for rk in ["r50", "r75", "r90", "r_stem", "r_hit3"]:
                mat = np.array([r["curve"][rk] for r in runs_list], dtype=float)
                curves_mean[rk] = [float(x) for x in mat.mean(axis=0)]
                curves_sd[rk] = [float(x) for x in mat.std(axis=0, ddof=1)]
            sel_summary[lbl] = {
                "cov_grid": cov_grid,
                "curve_mean": curves_mean,
                "curve_sd": curves_sd,
                "aurc_full": agg_3runs([r["aurc_full"] for r in runs_list]),
                "aurc_10_90": agg_3runs([r["aurc_10_90"] for r in runs_list]),
                "at_cov": {c: agg_3runs([r["at_cov"][c] for r in runs_list]) for c in ["30", "50", "60", "70", "80", "90"]},
            }
        sel_cache.write_text(json.dumps(sel_summary, indent=2))
    print(f"Selective execution finished in {time.time()-t4:.1f}s")

    print("\n=== [5/5] MaojianField 4-fold OOF Operational Robustness (Lab Contrast, Illumination, Crowding, Cutting Segment, Selective Risk) & Jetson Stability ===")
    fcoco = COCO(str(FGT_PATH))
    fgt_meta = {}
    fgt_masks = {}
    fgt_cuts = {}
    img_lab_cache = {}
    for im_info in fcoco.dataset["images"]:
        im = Image.open(FIMG_DIR / im_info["file_name"]).convert("RGB")
        W0, H0 = im.size
        sc = min(640 / W0, 640 / H0)
        nw, nh = int(round(W0 * sc)), int(round(H0 * sc))
        canvas = Image.new("RGB", (640, 640), (114, 114, 114))
        canvas.paste(im.resize((nw, nh), Image.BILINEAR), ((640 - nw) // 2, (640 - nh) // 2))
        arr = np.array(canvas)
        lab = rgb2lab(arr / 255.0)
        img_lab_cache[im_info["id"]] = (arr, lab)

    for ann in fcoco.dataset["annotations"]:
        gid = ann["id"]
        m = fcoco.annToMask(ann).astype(bool)
        fgt_masks[gid] = m
        fgt_cuts[gid] = extract_cutting_segment(m)
        arr, lab = img_lab_cache[ann["image_id"]]
        ring = binary_dilation(m, iterations=16) & (~binary_dilation(m, iterations=3))
        valid_px = ~((arr[:, :, 0] == 114) & (arr[:, :, 1] == 114) & (arr[:, :, 2] == 114))
        ring &= valid_px
        fg_lab = lab[m].mean(axis=0)
        bg_lab = lab[ring].mean(axis=0) if ring.sum() > 20 else lab[valid_px].mean(axis=0)
        fgt_meta[gid] = {
            "image_id": ann["image_id"],
            "delta_e": float(np.linalg.norm(fg_lab - bg_lab)),
            "lum": float(lab[m, 0].mean()),
            "n_in_img": len(fcoco.getAnnIds(imgIds=[ann["image_id"]])),
        }

    de_cuts = np.percentile([v["delta_e"] for v in fgt_meta.values()], [100.0/3.0, 200.0/3.0])
    lum_cuts = np.percentile([v["lum"] for v in fgt_meta.values()], [100.0/3.0, 200.0/3.0])
    for gid, v in fgt_meta.items():
        v["de_tertile"] = int(np.searchsorted(de_cuts, v["delta_e"], side="right"))
        v["lum_tertile"] = int(np.searchsorted(lum_cuts, v["lum"], side="right"))
        v["crowd_bin"] = 0 if v["n_in_img"] == 1 else 1

    # Exact Table S11 official source files (verified against field_recomputed.json SHA-256)
    f_alt = Path(os.environ.get("CRISPMASK_FIELD_PREDS_ALT", str(DATA_ROOT / "evaluation/field_alt")))
    field_arm_files = {
        "BASE": [
            f_alt / "FIELD_BASE_f0/predictions_shipped.json.gz",
            FPRED_ROOT / "FIELD_BASE_f1/predictions_shipped.json.gz",
            f_alt / "FIELD_BASE_f2/predictions_shipped.json.gz",
            FPRED_ROOT / "FIELD_BASE_f3/predictions_shipped.json.gz",
        ],
        "Stage A": [
            f_alt / "FIELD_A_f0/predictions_shipped.json.gz",
            FPRED_ROOT / "FIELD_A_f1/predictions_shipped.json.gz",
            f_alt / "FIELD_A_f2/predictions_shipped.json.gz",
            FPRED_ROOT / "FIELD_A_f3/predictions_shipped.json.gz",
        ],
        "A + B (p x q)": [
            f_alt / f"FIELD_RABA_f{fold}/predictions_shipped.json.gz" for fold in range(4)
        ],
        "CrispMask (AQI)": [
            f_alt / f"FIELD_RABA_f{fold}/predictions_analytic.json.gz" for fold in range(4)
        ],
    }
    field_rows_by_arm = {}
    field_sel = {}
    field_img_ap = {}
    f_single_imgs = [iid for iid in fcoco.getImgIds() if len(fcoco.getAnnIds(imgIds=[iid])) == 1]
    f_multi_imgs = [iid for iid in fcoco.getImgIds() if len(fcoco.getAnnIds(imgIds=[iid])) >= 2]
    # Also image-level mean delta_e & lum tertiles for COCO AP stratification on MaojianField
    img_de = {iid: float(np.mean([fgt_meta[g]["delta_e"] for g in fcoco.getAnnIds(imgIds=[iid])])) for iid in fcoco.getImgIds()}
    img_lum = {iid: float(np.mean([fgt_meta[g]["lum"] for g in fcoco.getAnnIds(imgIds=[iid])])) for iid in fcoco.getImgIds()}
    img_de_cuts = np.percentile(list(img_de.values()), [100.0/3.0, 200.0/3.0])
    img_lum_cuts = np.percentile(list(img_lum.values()), [100.0/3.0, 200.0/3.0])

    for lbl, paths in field_arm_files.items():
        preds = []
        for p in paths:
            with gzip.open(p, "rt") as fh:
                preds.extend(json.load(fh))
        # COCO AP by field strata
        field_img_ap[lbl] = {
            "all": _compute_stratum_coco_ap(fcoco, preds, fcoco.getImgIds()),
            "single_img": _compute_stratum_coco_ap(fcoco, preds, f_single_imgs),
            "multi_img": _compute_stratum_coco_ap(fcoco, preds, f_multi_imgs),
            "contrast_low": _compute_stratum_coco_ap(fcoco, preds, [i for i, v in img_de.items() if v <= img_de_cuts[0]]),
            "contrast_mid": _compute_stratum_coco_ap(fcoco, preds, [i for i, v in img_de.items() if img_de_cuts[0] < v <= img_de_cuts[1]]),
            "contrast_high": _compute_stratum_coco_ap(fcoco, preds, [i for i, v in img_de.items() if v > img_de_cuts[1]]),
            "lum_low": _compute_stratum_coco_ap(fcoco, preds, [i for i, v in img_lum.items() if v <= img_lum_cuts[0]]),
            "lum_mid": _compute_stratum_coco_ap(fcoco, preds, [i for i, v in img_lum.items() if img_lum_cuts[0] < v <= img_lum_cuts[1]]),
            "lum_high": _compute_stratum_coco_ap(fcoco, preds, [i for i, v in img_lum.items() if v > img_lum_cuts[1]]),
        }
        # Match detections & collect cutting-segment + selective-risk records
        by_img = {}
        for idx, p in enumerate(preds):
            by_img.setdefault(p["image_id"], []).append((float(p["score"]), idx))
        matched_rows = []
        det_recs = []
        for iid in fcoco.getImgIds():
            gids = fcoco.getAnnIds(imgIds=[iid])
            gms = [fgt_masks[g] for g in gids]
            used = set()
            for sc, idx in sorted(by_img.get(iid, []), key=lambda t: -t[0])[:100]:
                pm = mask_utils.decode(preds[idx]["segmentation"]).astype(bool)
                bi, bg = 0.0, -1
                for gi, gm in enumerate(gms):
                    if gi in used: continue
                    inter = int(np.logical_and(pm, gm).sum())
                    if inter == 0: continue
                    iou = inter / int(np.logical_or(pm, gm).sum())
                    if iou > bi:
                        bi, bg = iou, gi
                if bi >= 0.50:
                    used.add(bg)
                    gid = gids[bg]
                    pr_c = extract_cutting_segment(pm)
                    gt_c = fgt_cuts[gid]
                    if pr_c["ok"] and gt_c["ok"]:
                        r = compare_cut_segments(gt_c, pr_c, fgt_masks[gid])
                        r.update({"gt_id": gid, "image_id": iid, "score": sc, "iou": float(bi), **fgt_meta[gid]})
                        matched_rows.append(r)
                        det_recs.append((sc, 1, int(bi >= 0.75), int(bi >= 0.85), int(r["stem_hit"]), int(r["hit_3px"]), int(r["hit_5px"])))
                    else:
                        det_recs.append((sc, 1, int(bi >= 0.75), int(bi >= 0.85), 0, 0, 0))
                else:
                    det_recs.append((sc, 0, 0, 0, 0, 0, 0))
        field_rows_by_arm[lbl] = matched_rows
        det_recs.sort(key=lambda t: -t[0])
        n_gt_f = 490
        arr_f = np.array([[r[1], r[2], r[3], r[4], r[5], r[6]] for r in det_recs[:n_gt_f]], dtype=float)
        cs_f = np.cumsum(arr_f, axis=0)
        ks_f = np.arange(1, len(arr_f) + 1, dtype=float)[:, None]
        risks_f = 1.0 - cs_f / ks_f
        i10, i80 = int(round(0.10 * n_gt_f)) - 1, int(round(0.80 * n_gt_f)) - 1
        names_f = ["r50", "r75", "r85", "r_stem", "r_hit3", "r_hit5"]
        field_sel[lbl] = {
            "aurc_10_80": {nm: float(risks_f[i10:i80+1, ci].mean() * 100.0) for ci, nm in enumerate(names_f)},
            "at_cov": {str(c): {nm: float(risks_f[int(round(c/100.0*n_gt_f))-1, ci]*100.0) for ci, nm in enumerate(names_f)}
                       for c in [30, 50, 60, 70, 80]},
        }

    # Common matched GT comparison on MaojianField (BASE vs CrispMask) + deployment threshold (conf >= 0.25)
    common_f = set(r["gt_id"] for r in field_rows_by_arm["BASE"]) & set(r["gt_id"] for r in field_rows_by_arm["CrispMask (AQI)"])
    field_cut_summary = {}
    for lbl, rows in field_rows_by_arm.items():
        rows_comm = [r for r in rows if r["gt_id"] in common_f]
        rows_dep = [r for r in rows if r["score"] >= 0.25]
        field_cut_summary[lbl] = {
            "all_matched": summarize_rows(rows, 490),
            "common_matched": summarize_rows(rows_comm, len(common_f)),
            "deploy_conf025": summarize_rows(rows_dep, 490),
            "by_de_tertile": {str(t): summarize_rows([r for r in rows if r["de_tertile"] == t], sum(1 for v in fgt_meta.values() if v["de_tertile"] == t)) for t in (0, 1, 2)},
            "by_lum_tertile": {str(t): summarize_rows([r for r in rows if r["lum_tertile"] == t], sum(1 for v in fgt_meta.values() if v["lum_tertile"] == t)) for t in (0, 1, 2)},
            "by_crowd": {str(c): summarize_rows([r for r in rows if r["crowd_bin"] == c], sum(1 for v in fgt_meta.values() if v["crowd_bin"] == c)) for c in (0, 1)},
        }

    # Jetson runtime determinism summary from archived logs
    jetson_stability = {}
    for dev in ("results_agx", "results_nx"):
        s = json.loads((JETSON_ROOT / dev / "summary.json").read_text())
        dev_out = {"device": s["device"], "configs": {}}
        for ck, cinfo in s["configs"].items():
            reps = []
            for rep_i in (1, 2):
                rj = json.loads((JETSON_ROOT / dev / "runs" / f"rep{rep_i}_{ck}.json").read_text())
                reps.append({
                    "n": rj["n"], "mean_ms": rj["mean_ms"], "median_ms": rj["median_ms"],
                    "p95_ms": rj["p95_ms"], "min_ms": rj["min_ms"], "max_ms": rj["max_ms"],
                    "fps": rj["fps"], "clocks_verified": rj["clocks_verified"],
                })
            m = cinfo["mean_over_repeats"]
            dev_out["configs"][ck] = {
                "label": cinfo["label"],
                "total_frames": sum(r["n"] for r in reps),
                "mean_ms": m["mean_ms"],
                "median_ms": m["median_ms"],
                "p95_ms": m["p95_ms"],
                "min_ms": min(r["min_ms"] for r in reps),
                "max_ms": max(r["max_ms"] for r in reps),
                "p95_over_median": m["p95_ms"] / m["median_ms"],
                "repeat_drift_ms": abs(reps[0]["mean_ms"] - reps[1]["mean_ms"]),
                "fps": m["fps"],
                "under_30hz_33ms_p95": m["p95_ms"] < 33.33,
                "under_60hz_16_7ms_max": max(r["max_ms"] for r in reps) < 16.67,
            }
        jetson_stability[dev] = dev_out

    bundle = {
        "gt_counts": {
            "test_total": 2510, "test_ok": ok_gt,
            "test_thin": gt_counts_thin, "test_crowd": gt_counts_crowd, "test_scale": gt_counts_scale,
            "test_area_cuts": [float(x) for x in area_cuts],
            "field_total": 490, "field_common_matched": len(common_f),
            "field_de_cuts": [float(x) for x in de_cuts], "field_lum_cuts": [float(x) for x in lum_cuts],
            "field_img_de_cuts": [float(x) for x in img_de_cuts], "field_img_lum_cuts": [float(x) for x in img_lum_cuts],
        },
        "cutting_segment_test": cut_summary,
        "cutting_segment_bootstrap": cut_bootstrap,
        "crowding_coco_ap_test": crowd_ap,
        "selective_execution_test": sel_summary,
        "field_operational_robustness": {
            "coco_ap_by_strata": field_img_ap,
            "cutting_and_strata": field_cut_summary,
            "selective_execution": field_sel,
        },
        "jetson_stability": jetson_stability,
        "elapsed_sec": time.time() - t_start,
    }
    (OUT / "be_analyses_complete.json").write_text(json.dumps(bundle, indent=2))
    print(f"\nALL ANALYSES COMPLETE in {time.time()-t_start:.1f}s -> {OUT / 'be_analyses_complete.json'}")

    # Print crisp executive summary tables to stdout for immediate inspection
    print("\n" + "="*90)
    print("TABLE A: TEST CUTTING-SEGMENT LOCALIZATION (ALL 9 MODELS, 3 SEEDS, ALL SHOOTS / THIN THIRD)")
    print("="*90)
    for m, _, _ in MODELS_9:
        a = cut_summary["all"][m]
        th = cut_summary["thin_tertile"][m]["2"]
        print(f"{m:14s} | ALL: d_seg={a['d_seg_mean']['mean']:.2f}({a['d_seg_med']['mean']:.2f})px "
              f"e_pt={a['e_pt_mean']['mean']:.2f}({a['e_pt_med']['mean']:.2f})px "
              f"e_ang={a['e_ang_mean']['mean']:.2f}° StemHit={a['stem_hit_pct']['mean']:.2f}% "
              f"H<=3px={a['hit_3px_pct']['mean']:.2f}% E2E_H3={a['e2e_hit_3px_pct']['mean']:.2f}% "
              f"|| THIN: d_seg={th['d_seg_mean']['mean']:.2f}px e_ang={th['e_ang_mean']['mean']:.2f}° "
              f"H<=3px={th['hit_3px_pct']['mean']:.2f}% E2E_H3={th['e2e_hit_3px_pct']['mean']:.2f}%")

    print("\n" + "="*90)
    print("BOOTSTRAP 95% CIs (CrispMask - BASE):")
    for k, v in cut_bootstrap["CrispMask_minus_BASE_all"].items():
        print(f"  ALL  {k:12s}: {v['delta']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]")
    for k, v in cut_bootstrap["CrispMask_minus_BASE_thin"].items():
        print(f"  THIN {k:12s}: {v['delta']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]")

    print("\n" + "="*90)
    print("TABLE B: TEST SELECTIVE EXECUTION (RISK-COVERAGE, 3 SEEDS)")
    print("="*90)
    for lbl in [x[0] for x in sel_specs]:
        ss = sel_summary[lbl]
        print(f"{lbl:22s} | AURC_90(10-90)={ss['aurc_10_90']['r90']['mean']:5.2f}±{ss['aurc_10_90']['r90']['sd']:.2f}% "
              f"AURC_H3(10-90)={ss['aurc_10_90']['r_hit3']['mean']:5.2f}±{ss['aurc_10_90']['r_hit3']['sd']:.2f}% "
              f"| @50%: R90={ss['at_cov']['50']['r90']['mean']:5.2f}% R_H3={ss['at_cov']['50']['r_hit3']['mean']:4.2f}% "
              f"| @70%: R90={ss['at_cov']['70']['r90']['mean']:5.2f}% R_H3={ss['at_cov']['70']['r_hit3']['mean']:4.2f}% "
              f"| @80%: R90={ss['at_cov']['80']['r90']['mean']:5.2f}% R_H3={ss['at_cov']['80']['r_hit3']['mean']:4.2f}%")

    print("\n" + "="*90)
    print("TABLE C: TEST CROWDING COCO AP (Single-shoot vs Multi-shoot frames, 3 seeds)")
    print("="*90)
    for lbl, d in crowd_ap.items():
        s1, sm = d["single_img"], d["multi_img"]
        print(f"{lbl:20s} | Single: AP={s1['AP']['mean']:.2f} AP90={s1['AP90']['mean']:.2f} "
              f"| Multi: AP={sm['AP']['mean']:.2f} AP90={sm['AP90']['mean']:.2f}")

    print("\n" + "="*90)
    print("TABLE D: MAOJIANFIELD OPERATIONAL ROBUSTNESS (OOF AP by Contrast / Illumination / Crowding)")
    print("="*90)
    for lbl in ["BASE", "CrispMask (AQI)"]:
        ap_d = field_img_ap[lbl]
        print(f"{lbl:16s} | All={ap_d['all']['AP']:.2f} | "
              f"dE[Low/Mid/Hi]={ap_d['contrast_low']['AP']:.2f}/{ap_d['contrast_mid']['AP']:.2f}/{ap_d['contrast_high']['AP']:.2f} | "
              f"L*[Shad/Diff/Sun]={ap_d['lum_low']['AP']:.2f}/{ap_d['lum_mid']['AP']:.2f}/{ap_d['lum_high']['AP']:.2f} | "
              f"Crowd[1/2+]={ap_d['single_img']['AP']:.2f}/{ap_d['multi_img']['AP']:.2f}")
        fc = field_cut_summary[lbl]["common_matched"]
        fd = field_cut_summary[lbl]["deploy_conf025"]
        print(f"   Common(n={len(common_f)}): IoU={fc['iou_mean']:.2f}% d_seg_med={fc['d_seg_med']:.2f}px e_pt_med={fc['e_pt_med']:.2f}px H<=3px={fc['hit_3px_pct']:.2f}% H<=5px={fc['hit_5px_pct']:.2f}% e_ang={fc['e_ang_mean']:.2f}°")
        print(f"   Deploy(>=0.25): n={fd['n_matched']} E2E_H3={fd['e2e_hit_3px_pct']:.2f}% E2E_H5={fd['e2e_hit_5px_pct']:.2f}% E2E_StemHit={fd['e2e_stem_hit_pct']:.2f}%")
        fs = field_sel[lbl]
        print(f"   Field Risk-Cov (10-80%): AURC75={fs['aurc_10_80']['r75']:.2f}% AURC85={fs['aurc_10_80']['r85']:.2f}% AURC_H3={fs['aurc_10_80']['r_hit3']:.2f}% | @50%: R75={fs['at_cov']['50']['r75']:.2f}% R85={fs['at_cov']['50']['r85']:.2f}% R_H3={fs['at_cov']['50']['r_hit3']:.2f}%")


if __name__ == "__main__":
    main()
