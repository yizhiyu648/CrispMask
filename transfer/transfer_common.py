"""Native640 operators from field_core.py/build_exact.py, for cross-backbone transfer."""
from pathlib import Path
import hashlib, json, os, sys
ROOT = Path(__file__).resolve().parent
RUNTIME = Path(os.environ.get("CRISPMASK_RUNTIME", "./crispmask"))
sys.path[:0] = [str(ROOT), str(RUNTIME)]
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('YOLO_AUTOINSTALL', 'false')
import cv2
import numpy as np
import torch
import torch.nn.functional as F
# Use full FP32 arithmetic for matching, refinement and evaluation.
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
DATA = Path(os.environ.get("CRISPMASK_POOL1916", "./data/train1916"))
PROTOCOL = 'native640_fixed_instance_hr_v2'

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save_json(path, value):
    path=Path(path); tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,default=str)+'\n');tmp.replace(path)
def save_torch(path, value):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp');torch.save(value,tmp);tmp.replace(path)
def read_image(path):
    bgr=cv2.imread(str(path));assert bgr is not None and bgr.shape==(640,640,3),path
    return torch.from_numpy(bgr[:,:,::-1].copy()).permute(2,0,1)[None].float()/255.
def rasterize(path):
    out=[]
    for line in Path(path).read_text().splitlines():
        v=np.array([float(x) for x in line.split()],dtype=np.float64)
        if len(v)<7:continue
        assert int(v[0])==0 and len(v)%2==1,path
        mask=np.zeros((640,640),np.uint8)
        cv2.fillPoly(mask,[(v[1:].reshape(-1,2)*640.).astype(np.int32)],1)
        out.append(mask)
    return np.stack(out) if out else np.zeros((0,640,640),np.uint8)
def int_box(box):
    x1,y1,x2,y2=[int(round(float(t))) for t in box]
    x1,y1=max(0,min(639,x1)),max(0,min(639,y1))
    return x1,y1,max(x1+1,min(640,x2)),max(y1+1,min(640,y2))
def sample_proto(proto,box,stride):
    x1,y1,x2,y2=box
    us=torch.arange(x1,x2,stride,device=proto.device,dtype=torch.float32)+.5
    vs=torch.arange(y1,y2,stride,device=proto.device,dtype=torch.float32)+.5
    y,x=torch.meshgrid(2.*vs/640.-1.,2.*us/640.-1.,indexing='ij')
    return F.grid_sample(proto,torch.stack((x,y),-1)[None],align_corners=False,padding_mode='border')[0]
def boundary_weight(y):
    avg=F.avg_pool2d(F.pad(y[None,None],(4,4,4,4),mode='replicate'),9,1)[0,0]
    return 1.+3.*(1.-(2.*avg-1.).abs())
def load_model(path,full=True,device='cuda'):
    import hiresproto26,maskscore26,hrproto_transfer
    from ultralytics import YOLO
    hiresproto26.register();maskscore26.install(enabled=full,infer=full,mode='mul',tw=0.)
    model=YOLO(str(path)).model.float().to(device).eval();head=model.model[-1];head.end2end=False
    assert hasattr(head,'ms_head')==full
    assert isinstance(head.proto,hrproto_transfer.HRProtoTransfer)==full
    return model.requires_grad_(False)
def unpack(model,imgs):
    (raw,proto),pred=model(imgs);pred=pred.get('one2many',pred)
    assert raw.shape[0]==proto.shape[0]==imgs.shape[0]
    return raw,proto,pred
def run_nms(raw):
    from ultralytics.utils import nms
    ds,aa=nms.non_max_suppression(raw.clone(),.001,.7,nc=1,max_det=300,end2end=False,return_idxs=True)
    assert len(ds)==len(aa)==raw.shape[0]
    return ds,[a.flatten().long() for a in aa]
def native_logits(proto,det):
    from ultralytics.utils import ops
    return ops.scale_masks((det[:,6:]@proto.flatten(1)).reshape(1,len(det),*proto.shape[-2:]),(640,640))[0]
def matching_iou(proto,det,gt,chunk=32):
    from ultralytics.utils import ops
    gf=gt.flatten(1).float();result=[]
    for start in range(0,len(det),chunk):
        d=det[start:start+chunk];lg=native_logits(proto,d)
        pf=ops.crop_mask((lg>0).to(torch.uint8),d[:,:4]).flatten(1).float()
        inter=gf@pf.T
        result.append(inter/(gf.sum(1)[:,None]+pf.sum(1)[None]-inter).clamp_min(1))
    return torch.cat(result,1).cpu().numpy()
def tensor_digest(state):
    h=hashlib.sha256()
    for n,v in sorted(state.items()):
        h.update(n.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
