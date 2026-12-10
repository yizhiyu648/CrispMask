"""Image and instance counts of every robustness stratum (identical definitions to eval_plucking_zone.py)."""
import json
import os
from pathlib import Path
import numpy as np
from PIL import Image
from skimage.color import rgb2lab
from scipy.ndimage import binary_dilation
from pycocotools.coco import COCO

import eval_plucking_zone as R


def main():
    out = {}
    t = COCO(str(R.TGT_PATH))
    n_ann = {i: len(t.getAnnIds(imgIds=[i])) for i in t.getImgIds()}
    out['test'] = {
        'single_img': {'images': sum(v == 1 for v in n_ann.values()), 'instances': sum(v for v in n_ann.values() if v == 1)},
        'multi_img': {'images': sum(v >= 2 for v in n_ann.values()), 'instances': sum(v for v in n_ann.values() if v >= 2)},
    }
    f = COCO(str(R.FGT_PATH))
    meta = {}
    for im_info in f.dataset['images']:
        im = Image.open(R.FIMG_DIR / im_info['file_name']).convert('RGB')
        W0, H0 = im.size
        sc = min(640 / W0, 640 / H0)
        nw, nh = int(round(W0 * sc)), int(round(H0 * sc))
        canvas = Image.new('RGB', (640, 640), (114, 114, 114))
        canvas.paste(im.resize((nw, nh), Image.BILINEAR), ((640 - nw) // 2, (640 - nh) // 2))
        arr = np.array(canvas)
        lab = rgb2lab(arr / 255.0)
        valid = ~((arr[:, :, 0] == 114) & (arr[:, :, 1] == 114) & (arr[:, :, 2] == 114))
        for ann in f.loadAnns(f.getAnnIds(imgIds=[im_info['id']])):
            m = f.annToMask(ann).astype(bool)
            ring = binary_dilation(m, iterations=16) & (~binary_dilation(m, iterations=3)) & valid
            fg = lab[m].mean(axis=0)
            bg = lab[ring].mean(axis=0) if ring.sum() > 20 else lab[valid].mean(axis=0)
            meta[ann['id']] = (im_info['id'], float(np.linalg.norm(fg - bg)), float(lab[m, 0].mean()))
    ids = f.getImgIds()
    na = {i: len(f.getAnnIds(imgIds=[i])) for i in ids}
    img_de = {i: float(np.mean([meta[g][1] for g in f.getAnnIds(imgIds=[i])])) for i in ids}
    img_lum = {i: float(np.mean([meta[g][2] for g in f.getAnnIds(imgIds=[i])])) for i in ids}
    dc = np.percentile(list(img_de.values()), [100 / 3, 200 / 3])
    lc = np.percentile(list(img_lum.values()), [100 / 3, 200 / 3])
    sel = {
        'single_img': [i for i in ids if na[i] == 1], 'multi_img': [i for i in ids if na[i] >= 2],
        'contrast_low': [i for i in ids if img_de[i] <= dc[0]],
        'contrast_mid': [i for i in ids if dc[0] < img_de[i] <= dc[1]],
        'contrast_high': [i for i in ids if img_de[i] > dc[1]],
        'lum_low': [i for i in ids if img_lum[i] <= lc[0]],
        'lum_mid': [i for i in ids if lc[0] < img_lum[i] <= lc[1]],
        'lum_high': [i for i in ids if img_lum[i] > lc[1]],
    }
    out['field'] = {k: {'images': len(v), 'instances': int(sum(na[i] for i in v))} for k, v in sel.items()}
    out['field_img_de_cuts'] = [float(x) for x in dc]
    out['field_img_lum_cuts'] = [float(x) for x in lc]
    out_path = Path(os.environ.get("CRISPMASK_ANALYSIS_OUT", "./analysis")) / 'strata_counts.json'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding='utf-8')
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
