#!/usr/bin/env python3
"""Portable full-source Stage A entry. Frozen source runtime is never edited.

Optional method modules expose install(model, **config) after the trainer loads
source weights, before optimizer creation, and return JSON metadata. This is
intentionally a new entry, not a claim of bitwise replay.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import sys
import time


class SanityComplete(Exception):
    pass


def main():
    p = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parents[1]
    p.add_argument('--runtime', default=os.environ.get("CRISPMASK_RUNTIME", "./crispmask"))
    p.add_argument('--data', default=str(here / 'configs/data.yaml'))
    p.add_argument('--model', default=str(here / 'configs/yolo26s-seghr.yaml'))
    p.add_argument('--weights', default=str(here / 'weights/yolo26s-seg.pt'))
    p.add_argument('--init-mode', choices=['pretrained', 'continuation'], default='pretrained')
    p.add_argument('--name', required=True)
    p.add_argument('--project', default=str(here / 'runs'))
    p.add_argument('--device', default='0', help='One physical CUDA device per process.')
    p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--batch', type=int, default=24)
    p.add_argument('--workers', type=int, default=10)
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--patience', type=int, default=60)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--optimizer', default='auto')
    p.add_argument('--lr0', type=float, default=0.01)
    p.add_argument('--lrf', type=float, default=0.01)
    p.add_argument('--warmup-epochs', type=float, default=3.0)
    p.add_argument('--mosaic', type=float, default=1.0)
    p.add_argument('--close-mosaic', type=int, default=10)
    p.add_argument('--method-module', default='', help='Optional importable method implementation.')
    p.add_argument('--method-dir', default=str(here / 'methods'))
    p.add_argument('--method-config', default='', help='JSON object consumed only by the method module.')
    p.add_argument('--sanity-batches', type=int, default=0, help='Stop after N actual batches; never a quality result.')
    p.add_argument('--sanity-max-batches', type=int, default=16, help='Allow initial AMP scale adaptation up to this hard bound.')
    p.add_argument('--amp', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--nbs', type=int, default=64, help='nominal batch size; accumulate = round(nbs/batch)')
    a = p.parse_args()
    if ',' in a.device:
        p.error('Use one GPU per run to retain source batch/BN semantics.')
    if a.sanity_batches < 0:
        p.error('--sanity-batches must be nonnegative')
    if a.sanity_batches > a.sanity_max_batches:
        p.error('--sanity-max-batches must be at least --sanity-batches')
    out = Path(a.project) / a.name
    if out.exists():
        raise FileExistsError(f'Refusing to overwrite existing run: {out}')
    out.mkdir(parents=True)
    os.environ.setdefault('TEA_STRICT_BATCH', '1')
    sys.path[:0] = [str(here / 'source'), str(Path(a.runtime).resolve()), str(Path(a.method_dir).resolve())]
    import torch
    from ultralytics import YOLO
    from ultralytics.models.yolo.segment import SegmentationTrainer
    from ultralytics.utils.torch_utils import init_seeds
    import bwloss
    import hiresproto26
    import maskscore26

    for mod in [hiresproto26]:
        mod.register()
    hiresproto26.patch_val()
    quality = maskscore26.install(tw=0.0)
    boundary = bwloss.enable(alpha=3.0, k=0)
    method = importlib.import_module(a.method_module) if a.method_module else None
    method_config = json.loads(a.method_config) if a.method_config else {}
    init_seeds(a.seed, deterministic=True)

    metadata = {
        'entry_kind': 'restored_source_recipe_new_portable_entry',
        'initialization': a.init_mode,
        'continuation_is_not_pretrained_stage_a': a.init_mode == 'continuation',
        'args': vars(a), 'quality': dict(quality), 'bwloss': boundary,
        'torch': torch.__version__, 'cuda': torch.version.cuda,
        'modules': {m.__name__: m.__file__ for m in [hiresproto26, maskscore26, bwloss]},
        'source_augmentation': True, 'source_detection_mask_quality_losses': True,
        'new_unmatched_query_zero_mask_loss': False,
        'batches': [], 'batches_seen': 0, 'optimizer_steps': 0, 'optimizer_attempts': 0,
        'initial_scaler_updates': [],
    }

    def write_meta(filename='execution.json'):
        (out / filename).write_text(json.dumps(metadata, indent=2, default=str) + '\n')

    class StageATrainer(SegmentationTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            model = super().get_model(cfg, weights, verbose)
            if method:
                metadata['method_installation'] = method.install(model, **method_config)
            return model

        def optimizer_step(self):
            # Record live gradients before the source optimizer clears them.
            if metadata['optimizer_steps'] == 0:
                scopes = {}
                for name, par in self.model.named_parameters():
                    scope = ('quality' if 'ms_head' in name else 'proto' if '.proto.' in name else
                             'coeff_o2o' if 'one2one_cv4' in name else 'coeff_o2m' if '.cv4.' in name else
                             'detect' if any(s in name for s in ['.cv2.', '.cv3.', 'one2one_cv2', 'one2one_cv3']) else
                             'backbone_neck')
                    rec = scopes.setdefault(scope, dict(parameters=0, trainable=0, with_grad=0, finite=True, nonzero_grad=0))
                    rec['parameters'] += par.numel()
                    if par.requires_grad:
                        rec['trainable'] += par.numel()
                    if par.grad is not None:
                        rec['with_grad'] += par.numel()
                        rec['finite'] = rec['finite'] and bool(torch.isfinite(par.grad).all())
                        rec['nonzero_grad'] += int(torch.count_nonzero(par.grad))
                metadata['first_optimizer_gradient_scopes'] = scopes
            scale_before = self.scaler.get_scale()
            super().optimizer_step()
            metadata['optimizer_attempts'] += 1
            metadata['optimizer_steps'] += int(self.scaler.get_scale() >= scale_before)
            if len(metadata['initial_scaler_updates']) < a.sanity_max_batches:
                metadata['initial_scaler_updates'].append({
                    'before': scale_before, 'after': self.scaler.get_scale(),
                    'optimizer_updated': self.scaler.get_scale() >= scale_before,
                })

    yolo = YOLO(a.weights if a.init_mode == 'continuation' else a.model)
    if a.init_mode == 'pretrained':
        yolo.load(a.weights)

    def setup(trainer):
        model = trainer.model
        head = model.model[-1]
        metadata.update(
            trainer_class=type(trainer).__name__,
            actual_batch=trainer.batch_size,
            optimizer_class=type(trainer.optimizer).__name__,
            optimizer_groups=[{k: v for k, v in g.items() if k != 'params'} for g in trainer.optimizer.param_groups],
            train_images=len(trainer.train_loader.dataset),
            val_images=len(trainer.test_loader.dataset),
            head_class=type(head).__name__, proto_class=type(head.proto).__name__,
            parameters=sum(p.numel() for p in model.parameters()),
            trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        )
        if trainer.batch_size != a.batch:
            raise RuntimeError('Actual batch differs from requested source recipe')
        if model.args.freeze is not None:
            raise RuntimeError('Full-source entry unexpectedly froze layers')
        write_meta()

    def batch_end(trainer):
        metadata['batches_seen'] += 1
        if not bool(torch.isfinite(trainer.loss).all()):
            raise FloatingPointError('Nonfinite training loss')
        if len(metadata['batches']) < (a.sanity_max_batches if a.sanity_batches else 3):
            metadata['batches'].append({
                'epoch': trainer.epoch,
                'loss': float(trainer.loss.detach()),
                'items': {n: float(x.detach()) for n, x in trainer.loss_items.items()},
            })
        if a.sanity_batches and metadata['batches_seen'] >= a.sanity_batches and metadata['optimizer_steps']:
            metadata['status'] = 'sanity_passed'
            metadata['max_cuda_memory_allocated'] = torch.cuda.max_memory_allocated(trainer.device)
            metadata['max_cuda_memory_reserved'] = torch.cuda.max_memory_reserved(trainer.device)
            write_meta('sanity_result.json')
            raise SanityComplete()
        if a.sanity_batches and metadata['batches_seen'] >= a.sanity_max_batches:
            raise FloatingPointError('Sanity exhausted AMP adaptation bound without a finite optimizer update')

    yolo.add_callback('on_pretrain_routine_end', setup)
    yolo.add_callback('on_train_batch_end', batch_end)
    started = time.monotonic()
    metadata['status'] = 'starting'
    write_meta()
    try:
        yolo.train(
            trainer=StageATrainer,
            data=a.data, task='segment', epochs=a.epochs, batch=a.batch,
            imgsz=a.imgsz, seed=a.seed, patience=a.patience, mask_ratio=2,
            device=a.device, workers=a.workers, cos_lr=True,
            copy_paste=0.0, mosaic=a.mosaic, scale=0.5, close_mosaic=a.close_mosaic,
            project=a.project, name=a.name, exist_ok=True,
            plots=True, val=True, deterministic=True, amp=a.amp,
            freeze=None, optimizer=a.optimizer, lr0=a.lr0, lrf=a.lrf,
            warmup_epochs=a.warmup_epochs, overlap_mask=True, nbs=a.nbs,
        )
        metadata['status'] = 'training_complete'
    except SanityComplete:
        print('SOURCE_STAGE_A_SANITY_PASSED', flush=True)
    except BaseException as exc:
        metadata['status'] = 'failed'
        metadata['error'] = repr(exc)
        raise
    finally:
        metadata['elapsed_seconds'] = time.monotonic() - started
        write_meta()


if __name__ == '__main__':
    main()
