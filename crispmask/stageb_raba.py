"""Round-2 Stage B (RABA) with an explicit reference weight.

Same recipe as stageb_transfer.py: 2,880 updates, batch 8, AdamW 1e-4 with zero weight decay,
50-update warm-up then cosine decay, gradient clipping at 1, only the 10,848 HR convolution
weights trainable, all BatchNorm parameters and buffers fixed. Added:
  --lam       weight of the MSE between the current and the frozen Stage A HR output
              (paper recipe: 1; ablation: 0)
  --backbone  yolo26s uses the paper's Stage A checkpoints
Assignments are cached once per (backbone, seed) and shared by every lambda, so the arms are paired.
"""
import argparse
import copy
import math
import time

from scipy.optimize import linear_sum_assignment

from r2_common import *  # noqa: F401,F403

UPDATES, BATCH, LR = 2880, 8, 1e-4


@torch.no_grad()
def build_targets(model, files, path, identity, device):
    if path.exists():
        saved = torch.load(path, map_location='cpu', weights_only=False)
        assert saved['identity'] == identity, 'Target cache identity changed'
        return saved['records']
    records = []
    for index, fn in enumerate(files):
        gt = torch.from_numpy(rasterize(DATA / 'labels' / f'{Path(fn).stem}.txt')).to(device)
        raw, proto, pred = unpack(model, read_image(DATA / 'images' / fn).to(device))
        assert 'mask_score' in pred, 'Quality patch is inactive'
        ds, aa = run_nms(raw)
        det, anc = ds[0], aa[0]
        rec = dict(file=fn, n_gt=len(gt), inst=[])
        if len(det) and len(gt):
            matrix = matching_iou(proto[0], det, gt)
            for g, p in zip(*linear_sum_assignment(-matrix)):
                if matrix[g, p] < .3:
                    continue
                rec['inst'].append(dict(gt=int(g), anchor=int(anc[p]), box=list(int_box(det[p, :4])),
                                        coefficient=det[p, 6:].float().cpu(), native_iou=float(matrix[g, p])))
        records.append(rec)
        if (index + 1) % 200 == 0 or index + 1 == len(files):
            print('CACHE', index + 1, '/', len(files), 'instances', sum(len(x['inst']) for x in records), flush=True)
    assert any(x['inst'] for x in records), 'No matched training instances'
    path.parent.mkdir(parents=True, exist_ok=True)
    save_torch(path, dict(identity=identity, records=records))
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--backbone', choices=['yolo26s', 'yolov8s', 'yolo11s'], required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--lam', type=float, default=1.0)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--save-every', type=int, default=80)
    a = ap.parse_args()
    name = f'{a.backbone}_refine_s{a.seed}_lam{a.lam:g}'
    out = R2 / 'runs' / name
    assert not (out / 'refined.pt').exists(), f'{out} is already complete'
    assert not out.exists() or a.resume, f'Refusing to overwrite {out}; pass --resume'
    out.mkdir(parents=True, exist_ok=True)
    src = source_path(a.backbone, 'full', a.seed)
    device = torch.device('cuda')
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    files = sorted(p.name for p in (DATA / 'images').iterdir() if p.suffix.lower() in {'.jpg', '.jpeg', '.png'})
    cache_identity = dict(protocol=PROTOCOL, source_sha256=sha(src),
                          labels={f: sha(DATA / 'labels' / f'{Path(f).stem}.txt') for f in files},
                          images={f: sha(DATA / 'images' / f) for f in files},
                          matcher='NMS conf .001 / IoU .7 / max_det 300; Hungarian on native640 mask IoU; keep >= .3',
                          code={'transfer_common.py': sha(FT / 'transfer_common.py')})
    config = dict(backbone=a.backbone, seed=a.seed, lam=a.lam, max_updates=UPDATES, batch=BATCH, lr=LR)
    previous = None
    if a.resume and (out / 'last.pt').exists():
        previous = torch.load(out / 'last.pt', map_location='cpu', weights_only=False)
        assert previous['config'] == config
    meta = dict(arm=name, status='building_assignments', protocol=PROTOCOL, started=time.time(), source=str(src),
                source_sha256=sha(src), config=config, torch=torch.__version__, cuda=torch.version.cuda,
                device=torch.cuda.get_device_name(0), updates=0)
    save_json(out / 'execution.json', meta)
    try:
        model = load_any(src, full=True, infer_q=True)
        cache = R2 / 'cache' / f'{a.backbone}_assign_s{a.seed}.pt'
        records = build_targets(model, files, cache, cache_identity, device)
        keys = [i for i, r in enumerate(records) if r['inst']]
        meta.update(candidate_images=len(files), images=len(keys),
                    instances=sum(len(records[i]['inst']) for i in keys),
                    multi_instance_images=sum(len(records[i]['inst']) > 1 for i in keys),
                    assignments_sha256=sha(cache))
        hr = model.model[-1].proto.hr
        reference = copy.deepcopy(hr).eval().requires_grad_(False)
        for n, p in hr.named_parameters():
            p.requires_grad_('bn' not in n)
        params = [p for p in hr.parameters() if p.requires_grad]
        allowed = {n for n, p in model.named_parameters() if p.requires_grad}
        assert sum(p.numel() for p in params) == 10848
        frozen_before = tensor_digest({n: v for n, v in model.state_dict().items() if n not in allowed})
        initial_hr = tensor_digest(hr.state_dict())
        meta.update(trainable_parameters=10848, trainable_names=sorted(allowed), frozen_before=frozen_before,
                    initial_hr=initial_hr)
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda u: min(1., (u + 1) / 50) * (.1 + .9 * .5 * (1 + math.cos(math.pi * min(1., u / UPDATES)))))
        rng = np.random.default_rng(a.seed)
        order, offset, epoch, upd = [], 0, -1, 0
        trust_history = []
        if previous:
            hr.load_state_dict(previous['hr_state'], strict=True)
            opt.load_state_dict(previous['optimizer'])
            sched.load_state_dict(previous['scheduler'])
            rng.bit_generator.state = previous['rng_state']
            torch.set_rng_state(previous['torch_rng_state'])
            torch.cuda.set_rng_state_all(previous['cuda_rng_states'])
            order, offset, epoch, upd = (previous[k] for k in ['order', 'offset', 'epoch', 'updates'])
            trust_history = previous.get('trust_history', [])
            assert previous['frozen_digest'] == frozen_before
        capture = {}
        handle = hr.register_forward_pre_hook(lambda m, inputs: capture.update(x=inputs[0].detach()))
        targets = {}
        t0 = time.monotonic()
        meta.update(status='running', updates=upd)

        def checkpoint():
            frozen = tensor_digest({n: v for n, v in model.state_dict().items() if n not in allowed})
            assert frozen == frozen_before, 'Frozen parameter or BN buffer changed'
            save_torch(out / 'last.pt', dict(config=config, hr_state=hr.state_dict(), optimizer=opt.state_dict(),
                                             scheduler=sched.state_dict(), rng_state=rng.bit_generator.state,
                                             torch_rng_state=torch.get_rng_state(),
                                             cuda_rng_states=torch.cuda.get_rng_state_all(), order=order,
                                             offset=offset, epoch=epoch, updates=upd, frozen_digest=frozen,
                                             trust_history=trust_history))
            meta.update(updates=upd, epoch=epoch, frozen_unchanged=True, elapsed=time.monotonic() - t0,
                        hr_sha256=tensor_digest(hr.state_dict()))
            save_json(out / 'execution.json', meta)

        while upd < UPDATES:
            if offset >= len(order):
                order = rng.permutation(keys).tolist()
                offset, epoch = 0, epoch + 1
            selected = order[offset:offset + BATCH]
            imgs = torch.cat([read_image(DATA / 'images' / records[k]['file']) for k in selected]).to(device)
            with torch.no_grad():
                _, _, pred = unpack(model, imgs)
                feature = capture['x']
                ref = reference(feature)
            opt.zero_grad(set_to_none=True)
            cur = hr(feature)
            losses, ious = [], []
            for bi, k in enumerate(selected):
                rec = records[k]
                if k not in targets:
                    targets[k] = torch.from_numpy(rasterize(DATA / 'labels' / f"{Path(rec['file']).stem}.txt"))
                for ins in rec['inst']:
                    coef = ins['coefficient'].to(device)
                    if upd == 0:
                        torch.testing.assert_close(coef, pred['mask_coefficient'][bi, :, ins['anchor']], atol=3e-4, rtol=3e-4)
                    x1, y1, x2, y2 = ins['box']
                    step = max(1, math.ceil(max(x2 - x1, y2 - y1) / 160))
                    logit = (coef[:, None, None] * sample_proto(cur[bi:bi + 1], ins['box'], step)).sum(0)
                    y = targets[k][ins['gt'], y1:y2:step, x1:x2:step].to(device).float()
                    assert logit.shape == y.shape
                    w = boundary_weight(y)
                    bce = F.binary_cross_entropy_with_logits(logit, y, weight=w, reduction='sum') / w.sum()
                    prob = logit.sigmoid()
                    dice = 1. - (2 * (prob * y).sum() + 1) / (prob.sum() + y.sum() + 1)
                    losses.append(bce + dice)
                    with torch.no_grad():
                        pm, gm = logit > 0, y > .5
                        ious.append(float((pm & gm).sum()) / max(1, float((pm | gm).sum())))
            assert losses, 'Effective batch has no instances'
            trust = F.mse_loss(cur, ref)
            recon = torch.stack(losses).mean()
            loss = recon + a.lam * trust if a.lam else recon
            assert torch.isfinite(loss)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            assert all(p.grad is None for n, p in model.named_parameters() if n not in allowed)
            opt.step()
            sched.step()
            upd, offset = upd + 1, offset + len(selected)
            trust_history.append(float(trust.detach()))
            meta.update(loss=float(loss.detach()), recon=float(recon.detach()), trust=float(trust.detach()),
                        train_iou=float(np.mean(ious) * 100), batch_instances=len(losses), gradient_norm=float(gn),
                        lr=sched.get_last_lr()[0])
            if upd == 1 or upd % 160 == 0 or upd == UPDATES:
                print(f'upd {upd}/{UPDATES} loss {meta["loss"]:.5f} recon {meta["recon"]:.5f} '
                      f'mse_ref {meta["trust"]:.6f} trainIoU {meta["train_iou"]:.2f}', flush=True)
            if upd % a.save_every == 0 or upd == UPDATES:
                checkpoint()
        handle.remove()
        assert tensor_digest(hr.state_dict()) != initial_hr, 'HR weights did not change'
        save_torch(out / 'refined.pt', dict(hr_state=hr.state_dict(), protocol=PROTOCOL, source=str(src),
                                            source_sha256=sha(src), backbone=a.backbone, seed=a.seed, lam=a.lam,
                                            updates=upd, frozen_digest=frozen_before, config=config,
                                            final_mse_to_reference=trust_history[-1],
                                            mean_mse_last_160=float(np.mean(trust_history[-160:]))))
        meta.update(status='complete', finished=time.time(), checkpoint_sha256=sha(out / 'refined.pt'),
                    final_mse_to_reference=trust_history[-1], mean_mse_last_160=float(np.mean(trust_history[-160:])))
        save_json(out / 'execution.json', meta)
    except BaseException as e:
        meta.update(status='failed', error=repr(e), failed=time.time())
        save_json(out / 'execution.json', meta)
        raise


if __name__ == '__main__':
    main()
