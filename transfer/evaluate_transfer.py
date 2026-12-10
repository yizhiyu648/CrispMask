"""Frozen native640 evaluation; identical masks for B and B+AQI.
GT and scoring protocol are inherited from evaluate_attr.py, with no field head.
"""
import sys as _sys
from pathlib import Path as _Path
_KIT_ROOT = _Path(__file__).resolve().parent.parent
for _d in ('crispmask', 'evaluation', 'transfer', 'deployment', 'baselines'):
    if str(_KIT_ROOT / _d) not in _sys.path:
        _sys.path.insert(0, str(_KIT_ROOT / _d))
import os
import argparse,contextlib,gzip,io,time
from transfer_common import *
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from pycocotools import mask as mu
from ultralytics.utils import ops
EVIDENCE=Path(os.environ.get("CRISPMASK_DATA_ROOT", "./data"))

def evaluate(data,records,ids):
    buf=io.StringIO()
    with contextlib.redirect_stdout(buf):
        coco=COCO();coco.dataset=data;coco.createIndex()
        if records:dt=coco.loadRes(records)
        else:
            dt=COCO();dt.dataset=dict(images=data['images'],categories=data['categories'],annotations=[]);dt.createIndex()
        ev=COCOeval(coco,dt,'segm');ev.params.imgIds=ids;ev.params.catIds=[1]
        ev.evaluate();ev.accumulate();ev.summarize()
    names=['AP','AP50','AP75','AP_small','AP_medium','AP_large','AR1','AR10','AR100','AR_small','AR_medium','AR_large']
    metrics={n:float(v*100) if v>=0 else None for n,v in zip(names,ev.stats)}
    pr=ev.eval['precision'][:,:,0,0,2]
    return dict(metrics_percent=metrics,AP_by_IoU=[float(x[x>-1].mean()*100) if (x>-1).any() else None for x in pr]),buf.getvalue()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--backbone',choices=['yolov8s','yolo11s'],required=True)
    ap.add_argument('--seed',type=int,required=True);ap.add_argument('--stage',choices=['BASE','A','B'],required=True)
    ap.add_argument('--split',choices=['dev','test'],default='test');ap.add_argument('--limit',type=int,default=0)
    ap.add_argument('--tag',default='');ap.add_argument('--refined-tag',default='');a=ap.parse_args()
    if a.limit or a.refined_tag:assert a.tag
    torch.set_num_threads(4);cv2.setNumThreads(1);torch.manual_seed(0)
    mode='base' if a.stage=='BASE' else 'full'
    source=ROOT/'runs'/f'{a.backbone}_{mode}_s{a.seed}'/'weights/best.pt'
    model=load_model(source,full=a.stage!='BASE')
    refined=None
    if a.stage=='B':
        refined=ROOT/'runs'/(f'{a.backbone}_refine_s{a.seed}'+('_'+a.refined_tag if a.refined_tag else ''))/'refined.pt'
        ck=torch.load(refined,map_location='cpu',weights_only=False)
        assert ck['protocol']==PROTOCOL and ck['source_sha256']==sha(source)
        if not a.tag:assert ck['updates']==2880 and ck['config']['limit']==0
        model.model[-1].proto.hr.load_state_dict(ck['hr_state'],strict=True)
    gt=EVIDENCE/'gt'/('GT_native640_COCO.json' if a.split=='dev' else 'GT_test2012_native640_COCO.json')
    root=Path(os.environ.get("CRISPMASK_DEV_DIR", "./data/valid")) if a.split=='dev' else EVIDENCE/'data/test2012'
    data=json.loads(gt.read_text());images=sorted(data['images'],key=lambda im:im['id'])
    assert len(images)==(2014 if a.split=='dev' else 2012)
    if a.split=='test':assert len(data['annotations'])==2510
    if a.limit:images=images[:a.limit]
    name=f'{a.backbone}_{a.stage}_s{a.seed}'+('_'+a.tag if a.tag else '')
    out=ROOT/'evaluation'/a.split/name;out.mkdir(parents=True,exist_ok=True)
    identity=dict(source_sha256=sha(source),refined_sha256=sha(refined) if refined else None,
        gt_sha256=sha(gt),image_ids=[x['id'] for x in images],protocol=PROTOCOL,
        code={'evaluate_transfer.py': sha(Path(__file__)), 'transfer_common.py': sha(_KIT_ROOT / 'crispmask' / 'transfer_common.py')})
    if (out/'result.json').exists():
        assert json.loads((out/'result.json').read_text())['identity']==identity
        print('ALREADY_COMPLETE',name,flush=True);return
    predictions={'shipped':[]}
    if a.stage=='B':predictions['analytic']=[]
    start=time.monotonic()
    state=dict(status='running',stage=a.stage,backbone=a.backbone,seed=a.seed,images_done=0,images=len(images),identity=identity)
    save_json(out/'execution.json',state)
    try:
        with torch.inference_mode():
            for index,info in enumerate(images):
                raw,proto,pred=unpack(model,read_image(root/'images'/info['file_name']).to('cuda'))
                ds,aa=run_nms(raw);det,anc=ds[0],aa[0]
                for first in range(0,len(det),32):
                    d=det[first:first+32];anchors=anc[first:first+32]
                    lg=native_logits(proto[0],d)
                    masks=ops.crop_mask((lg>0).to(torch.uint8),d[:,:4]).cpu().numpy()
                    scores=d[:,4].cpu().tolist();analytic=[]
                    if a.stage=='B':
                        cls=(d[:,4]/pred['mask_score'][0,0,anchors].sigmoid().clamp_min(1e-6)).clamp(0,1)
                        for j,box in enumerate(d[:,:4]):
                            x1,y1,x2,y2=int_box(box);z=lg[j,y1:y2,x1:x2]
                            mask=(z>0).float();prob=(z/1.5).sigmoid()
                            q=(mask*prob).sum()/(mask.sum()+((1-mask)*prob).sum()).clamp_min(1e-6)
                            analytic.append(float(cls[j]*q))
                    for j,mask in enumerate(masks):
                        enc=mu.encode(np.asfortranarray(mask));enc['counts']=enc['counts'].decode('ascii')
                        row=dict(image_id=info['id'],category_id=1,segmentation=enc)
                        predictions['shipped'].append(dict(row,score=scores[j]))
                        if a.stage=='B':predictions['analytic'].append(dict(row,score=analytic[j]))
                if (index+1)%100==0 or index+1==len(images):
                    state.update(images_done=index+1,seconds=time.monotonic()-start);save_json(out/'execution.json',state)
                    print(name,a.split,index+1,'/',len(images),flush=True)
        results={}
        for key,rows in predictions.items():
            dst=out/f'predictions_{key}.json.gz';tmp=dst.with_suffix('.gz.tmp')
            with gzip.open(tmp,'wt') as f:json.dump(rows,f)
            tmp.replace(dst)
            results[key],log=evaluate(data,rows,[x['id'] for x in images]);(out/f'coco_{key}.txt').write_text(log)
        if a.stage=='B':
            assert len(predictions['shipped'])==len(predictions['analytic'])
            assert all(x['segmentation']==y['segmentation'] and x['image_id']==y['image_id'] for x,y in zip(predictions['shipped'],predictions['analytic']))
        result=dict(status='complete',identity=identity,backbone=a.backbone,seed=a.seed,stage=a.stage,split=a.split,
            images=len(images),predictions=len(predictions['shipped']),scores=results,torch=torch.__version__,
            parameters=sum(p.numel() for p in model.parameters()),seconds=time.monotonic()-start,
            aqi_changes_geometry=False,decoder='FP32; conf=.001; NMS IoU=.7; max_det=300; COCOeval maxDets=[1,10,100]',tau=1.5)
        save_json(out/'result.json',result);state.update(status='complete');save_json(out/'execution.json',state)
        print('COMPLETE',name,{k:v['metrics_percent']['AP'] for k,v in results.items()},flush=True)
    except BaseException as e:
        state.update(status='failed',error=repr(e));save_json(out/'execution.json',state);raise
if __name__=='__main__':main()
