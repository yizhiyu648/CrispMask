"""Paired current-method transfer: identical base/full training environment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
RUNTIME = Path(os.environ.get("CRISPMASK_RUNTIME", "./crispmask"))
sys.path[:0] = [str(ROOT), str(RUNTIME)]
os.environ.setdefault('TEA_STRICT_BATCH', '1')
os.environ.setdefault('YOLO_AUTOINSTALL', 'false')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
from ultralytics import YOLO
from ultralytics.models.yolo.segment import SegmentationTrainer
from ultralytics.utils.torch_utils import init_seeds


class SanityComplete(Exception):
    pass


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--backbone',choices=['yolov8s','yolo11s'],required=True)
    ap.add_argument('--mode',choices=['base','full'],required=True)
    ap.add_argument('--seed',type=int,required=True)
    ap.add_argument('--sanity-batches',type=int,default=0)
    ap.add_argument('--epochs',type=int,default=200)
    a=ap.parse_args()
    name=f'{a.backbone}_{a.mode}_s{a.seed}'+('_sanity' if a.sanity_batches else '')
    out=ROOT/'runs'/name
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True)
    weights=ROOT/'pretrained'/f'{a.backbone}-seg.pt'
    meta=dict(args=vars(a),status='initializing',started=time.time(),
              weights=str(weights),weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
              torch=torch.__version__,cuda=torch.version.cuda,device=torch.cuda.get_device_name(0),
              code_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.glob('*.py')},
              batches_seen=0,optimizer_updates=0,initial_losses=[])
    def write():
        (out/'execution.json').write_text(json.dumps(meta,indent=2,default=str)+'\n')
    if a.mode=='full':
        import hiresproto26,maskscore26,hrproto_transfer
        import bwloss
        hiresproto26.register()
        hiresproto26.patch_val()
        meta['quality']=dict(maskscore26.install(enabled=True,infer=True,mode='mul',tw=0.0))
        meta['boundary']=bwloss.enable(alpha=3.0,k=0)
    init_seeds(a.seed,deterministic=True)
    torch.set_num_threads(4)

    class Trainer(SegmentationTrainer):
        def get_model(self,cfg=None,weights=None,verbose=True):
            model=super().get_model(cfg,weights,verbose)
            if a.mode=='full':hrproto_transfer.install(model)
            return model

        def optimizer_step(self):
            if meta['optimizer_updates']==0:
                info={}
                for n,p in self.model.named_parameters():
                    key='HR' if '.proto.hr.' in n else 'quality' if 'ms_head' in n else 'shared'
                    z=info.setdefault(key,dict(parameters=0,with_gradient=0,nonzero_gradient=0,finite=True))
                    z['parameters']+=p.numel()
                    if p.grad is not None:
                        z['with_gradient']+=p.numel()
                        z['nonzero_gradient']+=int(torch.count_nonzero(p.grad))
                        z['finite']=z['finite'] and bool(torch.isfinite(p.grad).all())
                meta['gradient_scopes']=info
            before=self.scaler.get_scale()
            super().optimizer_step()
            if self.scaler.get_scale()>=before:meta['optimizer_updates']+=1

    model=YOLO(str(weights))
    def setup(trainer):
        h=trainer.model.model[-1]
        meta.update(status='training',train_images=len(trainer.train_loader.dataset),
                    dev_images=len(trainer.test_loader.dataset),actual_batch=trainer.batch_size,
                    optimizer=type(trainer.optimizer).__name__,
                    optimizer_groups=[{k:v for k,v in g.items() if k!='params'} for g in trainer.optimizer.param_groups],
                    parameters=sum(p.numel() for p in trainer.model.parameters()),
                    head=type(h).__name__,proto=type(h.proto).__name__,
                    quality_head=hasattr(h,'ms_head'),mask_ratio=trainer.args.mask_ratio)
        assert trainer.batch_size==24
        assert meta['train_images']==9363 and meta['dev_images']==2014
        assert hasattr(h.proto,'hr')==(a.mode=='full')
        assert hasattr(h,'ms_head')==(a.mode=='full')
        write()
    def batch(trainer):
        meta['batches_seen']+=1
        assert torch.isfinite(trainer.loss).all(),'nonfinite training loss'
        if len(meta['initial_losses'])<16:
            items=trainer.loss_items
            meta['initial_losses'].append({k:float(v.detach()) for k,v in items.items()} if isinstance(items,dict) else items.detach().cpu().tolist())
        if a.sanity_batches and meta['batches_seen']>=a.sanity_batches and meta['optimizer_updates']:
            assert all(x['finite'] for x in meta['gradient_scopes'].values())
            if a.mode=='full':
                assert meta['gradient_scopes']['HR']['nonzero_gradient']>0
                assert meta['gradient_scopes']['quality']['nonzero_gradient']>0
            meta['status']='sanity_passed'
            meta['max_memory_bytes']=torch.cuda.max_memory_allocated()
            write()
            raise SanityComplete()
        if a.sanity_batches and meta['batches_seen']>=24:
            raise RuntimeError('No finite optimizer update during sanity window')
    def epoch(trainer):
        meta['last_epoch']=trainer.epoch+1
        meta['elapsed_seconds']=time.time()-meta['started']
        write()
    model.add_callback('on_pretrain_routine_end',setup)
    model.add_callback('on_train_batch_end',batch)
    model.add_callback('on_fit_epoch_end',epoch)
    write()
    try:
        model.train(trainer=Trainer,
                    data=os.environ.get("CRISPMASK_DATA_YAML", "./data/tea.yaml"),
                    epochs=a.epochs,batch=24,imgsz=640,seed=a.seed,patience=60,
                    mask_ratio=2 if a.mode=='full' else 4,device='0',workers=6,
                    cos_lr=True,copy_paste=0.0,mosaic=1.0,scale=0.5,close_mosaic=10,
                    project=str(ROOT/'runs'),name=name,exist_ok=True,plots=False,val=True,
                    deterministic=True,amp=True,freeze=None,optimizer='auto',lr0=.01,lrf=.01,
                    warmup_epochs=3.0,overlap_mask=True,nbs=64)
        meta['status']='complete'
    except SanityComplete:
        print('TRANSFER_SANITY_PASSED',name,flush=True)
    except BaseException as e:
        meta.update(status='failed',error=repr(e))
        raise
    finally:
        meta['elapsed_seconds']=time.time()-meta['started']
        write()


if __name__=='__main__':main()
