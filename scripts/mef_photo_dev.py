"""Common photometric DEVELOPMENT adapter. No test access, no CORD, no retraining.
Use existing team inference with reencode_qf100 + fallback_morph for all conditions.
Use the same manifest with infer-mef for MEF checkpoints; then use team eval_metrics.
"""
import argparse,csv,hashlib,json,random,os,re
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image
import torch
from run_mef_v3_factorial import check_sources,paired,sel,gate
from full_cycle import sha,key,audit,dump,write_csv
from run import read_rows,prepare
CONDS=('clean',)+gate.NEW_SHIFTS
FIELDS=['id','source_id','image','mask','label','dataset','subset','split','condition','localization','op','pair_id','control_for','control_id','control_population','ocr','qa_flag']

def shifted(im,condition,i):
    if condition=='clean':return im.copy()
    return gate.photometric(im,condition,random.Random(20261210*7919+i*104729+62857))

def binary_mask(path,size):
    with Image.open(path) as f:
        if f.size!=size:raise ValueError('mask geometry mismatch')
        a=np.asarray(f.convert('L'))
    # Same threshold as common team evaluator, not the historical MEF >0 convention.
    y=a>(127 if a.max(initial=0)>1 else 0)
    return y,int(np.count_nonzero((a>0)!=y))

def build(a):
    check_sources()
    if sha(a.manifest)!=paired.BASE_MANIFEST_SHA:raise RuntimeError('manifest hash mismatch')
    allrows=read_rows(a.manifest);dev=[r for r in allrows if r['split'] in ('train','val')];rows=[r for r in dev if r['split']=='val']
    if len(rows)!=755 or sum(r['operation']!='clean' for r in rows)!=555 or any(r['source_id'].casefold() in paired.PROTECTED for r in dev):raise RuntimeError('wrong validation population')
    aud=audit(dev,512)
    if aud['invalid'] or aud['cross_split_exact_duplicates'] or aud['decoded_exact_duplicates_within_or_across_by_later_split'] or aud['decoded_dataset_digest']!=sel.BASE_DIGEST:raise RuntimeError('development audit/digest failed')
    out=Path(a.out).resolve();tmp=out.with_name(out.name+'.building')
    if out.exists() or tmp.exists():raise RuntimeError('new output and staging directories required')
    tmp.mkdir(parents=True);(tmp/'images').mkdir();(tmp/'masks').mkdir();records=[];inventory=[]
    for i,r in enumerate(rows):
        if r['operation'] not in ('replacement','removal','clean'):raise RuntimeError('unexpected operation')
        with Image.open(r['image']) as f:im=f.convert('RGB')
        ident=key(r);positive=r['operation']!='clean';maskpath='';diff=0
        if r['mask']:
            y,diff=binary_mask(r['mask'],im.size)
            if bool(y.any())!=positive:raise RuntimeError('empty/invalid canonical mask '+ident)
            if positive:
                maskpath=f'masks/{ident}.png';Image.fromarray(y.astype(np.uint8)*255).save(tmp/maskpath)
        elif positive:raise RuntimeError('missing positive mask')
        gen={'srnet':'tsroie','lama':'lama','sd15':'sd15'}.get(r['generator']) if positive else 'clean'
        if not gen:raise RuntimeError('unknown generator '+r['generator'])
        for cond in CONDS:
            sid=f'{ident}_{cond}';rel=f'images/{sid}.png';trans=shifted(im,cond,i);trans.save(tmp/rel)
            records.append(dict(id=sid,source_id=r['source_id'],image=rel,mask=maskpath,label=int(positive),dataset=gen,subset='seen' if positive else 'pristine',split='val',condition=cond,localization=int(positive),op=r['operation'],pair_id='',control_for='',control_id='' if positive else sid,control_population='unspecified',ocr='',qa_flag='mef_dev_unbound_clean' if not positive else ''))
            inventory.append(dict(id=sid,base_id=ident,index=i,condition=cond,image_sha256=sha(tmp/rel),mask_sha256=sha(tmp/maskpath) if maskpath else '',width=im.width,height=im.height,mask_threshold_changed_pixels=diff))
    with (tmp/'manifest.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader();w.writerows(records)
    write_csv(tmp/'inventory.csv',inventory)
    dump(tmp/'protocol.json',dict(status='complete',purpose='development only',split='val',n_base=len(rows),n_records=len(records),conditions=list(CONDS),base_manifest_sha256=sha(a.manifest),base_digest=sel.BASE_DIGEST,manifest_sha256=sha(tmp/'manifest.csv'),inventory_sha256=sha(tmp/'inventory.csv'),gate_sha256=sel.GATE_SHA,adapter_sha256=sha(__file__),dct='reencode_qf100 for all conditions',ocr='fallback_morph independently from each observed image',mask='team canonical >127 if max>1 else >0',controls='unbound original MEF validation clean crops; use allow-unbound-controls; not FPR-183',note='All images materialized as PNG including clean. This compares common inputs but is not the previous native JPEG protocol. No reserved test or CORD.'))
    tmp.rename(out);print('DEV MANIFEST:',out/'manifest.csv',flush=True)

@torch.no_grad()
def infer(a):
    check_sources();root=Path(a.data).resolve();meta=json.loads((root/'protocol.json').read_text());mp=root/'manifest.csv';inv=root/'inventory.csv'
    if meta['status']!='complete' or meta['split']!='val' or meta['base_digest']!=sel.BASE_DIGEST or meta['adapter_sha256']!=sha(__file__) or meta['gate_sha256']!=sel.GATE_SHA or sha(mp)!=meta['manifest_sha256'] or sha(inv)!=meta['inventory_sha256']:raise RuntimeError('protocol mismatch')
    rows=list(csv.DictReader(mp.open(newline='',encoding='utf-8')));inventory={r['id']:r for r in csv.DictReader(inv.open(newline='',encoding='utf-8'))}
    if len(rows)!=3775 or len(inventory)!=3775 or {r['id'] for r in rows}!=set(inventory) or Counter(r['condition'] for r in rows)!=Counter({c:755 for c in CONDS}) or any(r['split']!='val' or r['source_id'].casefold() in paired.PROTECTED or not re.fullmatch(r'[0-9a-f]{20}_(?:clean|illumination_ood|color_ood|contrast_ood|combined_ood)',r['id']) for r in rows):raise RuntimeError('invalid development manifest')
    # Explicit run root and checkpoint must agree with the selected arm and seed.
    run=Path(a.run).resolve();summ=json.loads((run/'summary.json').read_text());ckpt=Path(a.ckpt).resolve()
    if summ['name']!=a.arm or summ['seed']!=a.seed or ckpt!=run/f"best_epoch{summ['best_epoch']}.pt":raise RuntimeError('checkpoint/recipe mismatch')
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    device=torch.device('cuda');m=(sel.SelectiveNet if a.arm in ('G4','G5') else sel.BASE_MODEL)(False,False,False).to(device).eval()
    ck=torch.load(ckpt,map_location='cpu',weights_only=True)
    if ck['epoch']!=summ['best_epoch'] or ck['pixel_threshold']!=summ['pixel_threshold'] or ck['image_threshold']!=summ['image_threshold']:raise RuntimeError('checkpoint metadata mismatch')
    m.load_state_dict(ck['model'],strict=True);del ck
    out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=False);runmeta=dict(status='running',arm=a.arm,seed=a.seed,manifest_sha256=sha(mp),checkpoint_sha256=sha(ckpt),pixel_threshold=summ['pixel_threshold'],image_threshold=summ['image_threshold'],aggregation='team topk chosen in development',adapter_sha256=sha(__file__),torch=torch.__version__);dump(out/'infer_run.json',runmeta)
    for j,r in enumerate(rows,1):
        if not p2_time_ok(a):raise RuntimeError('stop hour reached; use a new output for a fresh run')
        path=(root/r['image']).resolve();iv=inventory[r['id']]
        if path.parent!=root/'images' or sha(path)!=iv['image_sha256']:raise RuntimeError('input mismatch')
        if r['mask']:
            mp=(root/r['mask']).resolve()
            if mp.parent!=root/'masks' or sha(mp)!=iv['mask_sha256']:raise RuntimeError('mask mismatch')
        with Image.open(path) as f:im=f.convert('RGB')
        p=gate.predict(m,im,device)
        if p.shape!=(im.height,im.width) or not np.isfinite(p).all() or p.min()<0 or p.max()>1:raise RuntimeError('invalid map')
        dst=out/(r['id']+'.npy');temp=dst.with_suffix('.tmp')
        with temp.open('wb') as f:np.save(f,p,allow_pickle=False)
        os.replace(temp,dst)
        if j%100==0:print(a.arm,j,'/',len(rows),flush=True)
    dump(out/'infer_run.json',{**runmeta,'status':'complete','n_records':len(rows)})

def p2_time_ok(a):return sel.p2.time_ok(a)

def main():
    ap=argparse.ArgumentParser(description=__doc__);sub=ap.add_subparsers(dest='cmd',required=True)
    b=sub.add_parser('build');b.add_argument('--manifest',required=True);b.add_argument('--out',required=True)
    i=sub.add_parser('infer-mef');i.add_argument('--data',required=True);i.add_argument('--arm',choices=['G0','G1','G2','G3','G4','G5'],required=True);i.add_argument('--seed',type=int,choices=[42,43],required=True);i.add_argument('--run',required=True);i.add_argument('--ckpt',required=True);i.add_argument('--out',required=True);i.add_argument('--stop-hour',type=int,default=17)
    a=ap.parse_args()
    if a.cmd=='build':build(a)
    else:
        if not 1<=a.stop_hour<=17:ap.error('invalid stop hour')
        infer(a)
if __name__=='__main__':main()
