"""Development-only G0/G1 experiment and native-resolution diagnostic.
No test image decoding, no new data, no architecture changes. Queue only.
"""
import argparse, gc, hashlib, json, random, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader
import run_mef_v2_phase2 as p2
import run_mef_v2_paired_data as paired
from full_cycle import audit, sha, dump, write_csv, key, detail, counts
from run import read_rows, prepare
from mef_v2_phase2_model import Phase2Net

OLD_SHIFTS=tuple(p2.SHIFTS)
NEW_SHIFTS=('illumination_ood','color_ood','contrast_ood','combined_ood')
BASE_LOADER=p2.loader
BASE_DEGRADE=p2.degrade
# All transformations apply to entire valid image, before padding, independent of label/mask.
def photometric(im,mode,rng):
    ar=np.asarray(im,dtype=np.float32)/255.; h,w=ar.shape[:2]
    xx=np.linspace(-1,1,w,dtype=np.float32)[None,:]; yy=np.linspace(-1,1,h,dtype=np.float32)[:,None]
    if mode=='train':
        a,b=rng.uniform(-.13,.13),rng.uniform(-.13,.13)
        gain=rng.uniform(.85,1.15); gamma=rng.uniform(.8,1.2); contrast=rng.uniform(.8,1.15)
        rgb=np.array([rng.uniform(.92,1.08) for _ in range(3)],np.float32)
        field=1+a*xx+b*yy
    elif mode in NEW_SHIFTS:
        sign=rng.choice([-1.,1.]); angle=rng.uniform(0,6.2831853)
        a=.28*np.cos(angle); b=.28*np.sin(angle)
        field=1+sign*(a*xx+b*yy) if mode in ('illumination_ood','combined_ood') else np.ones((h,w),np.float32)
        gain=.78 if mode=='combined_ood' else 1.
        gamma=(1.42 if sign>0 else .65) if mode in ('contrast_ood','combined_ood') else 1.
        contrast=.70 if mode in ('contrast_ood','combined_ood') else 1.
        rgb=np.array([1.20,1.,.80] if sign>0 else [.80,1.,1.20],np.float32) if mode in ('color_ood','combined_ood') else np.ones(3,np.float32)
    else: raise ValueError(mode)
    ar=np.clip(ar,0,1)**gamma
    ar=(ar-.5)*contrast+.5
    ar=ar*gain*field[...,None]*rgb
    return Image.fromarray(np.rint(np.clip(ar,0,1)*255).astype(np.uint8),'RGB')

class Data(p2.ReceiptData):
    def __init__(self,rows,size,mode,seed,shift,diverse):
        super().__init__(rows,size,mode,seed,shift);self.diverse=diverse
    def __getitem__(self,i):
        r=self.rows[i];rng=random.Random(self.seed*1000003+i)
        with Image.open(r['image']) as f:im=f.convert('RGB')
        if r['mask']:
            with Image.open(r['mask']) as f:mask=f.convert('L')
        else:mask=None
        mode=self.shift
        if self.mode!='none' and rng.random()<.5:
            mode='randomjpeg' if self.mode=='jpeg' else rng.choice(['randomjpeg','randomjpeg','doublejpeg','resize','blur','noise','tone'])
        # Independent random stream preserves original degradation choice and randomness.
        photo_rng=random.Random(self.seed*7919+i*104729+62857)
        if self.diverse and photo_rng.random()<.5:im=photometric(im,'train',photo_rng)
        im=photometric(im,mode,photo_rng) if mode in NEW_SHIFTS else BASE_DEGRADE(im,mode,rng)
        x,y,v,_=prepare(im,mask,self.size)
        if bool(y.any())!=(r['operation']!='clean'):raise ValueError('invalid mask '+key(r))
        return x,y,v,i

def loader(rows,a,device,seed,mode='none',shift='clean',train=False):
    diverse=train and a.arm=='G1'
    if not diverse and shift not in NEW_SHIFTS:return BASE_LOADER(rows,a,device,seed,mode,shift,train)
    ds=Data(rows,a.size,mode,seed,shift,diverse)
    return DataLoader(ds,batch_size=a.batch,shuffle=train,generator=torch.Generator().manual_seed(seed),num_workers=0,pin_memory=device.type=='cuda',drop_last=train and len(rows)%a.batch==1)

# Native-resolution diagnostic: no masks used in prediction/tile selection.
def starts(n,t=512,stride=384):
    if n<=t:return [0]
    return sorted(set(list(range(0,n-t+1,stride))+[n-t]))
@torch.no_grad()
def predict(m,im,device):
    x,_,v,(nw,nh,w,h)=prepare(im,None,512)
    p=m(x[None].to(device),v[None].to(device))['mask'][0,0,:nh,:nw].float().sigmoid().cpu().numpy()
    if not np.isfinite(p).all():raise RuntimeError('nonfinite prediction')
    return np.array(Image.fromarray(p).resize((w,h),Image.Resampling.BILINEAR),dtype=np.float32)
@torch.no_grad()
def tile_predict(m,im,device):
    w,h=im.size; total=np.zeros((h,w),np.float32);weight=np.zeros_like(total);tiles=0
    for y in starts(h):
        for x in starts(w):
            crop=im.crop((x,y,min(x+512,w),min(y+512,h)));cw,ch=crop.size
            p=predict(m,crop,device)
            # Positive taper gives full coverage, minimizes overlap seams.
            wy=np.maximum(np.hanning(ch),.1).astype(np.float32);wx=np.maximum(np.hanning(cw),.1).astype(np.float32)
            ww=wy[:,None]*wx[None,:];total[y:y+ch,x:x+cw]+=p*ww;weight[y:y+ch,x:x+cw]+=ww;tiles+=1
    if not (weight>0).all():raise RuntimeError('tile coverage gap')
    return total/weight,tiles

def record(r,p,y,pt):
    pp=p.ravel();yy=y.ravel();k=max(1,int(len(pp)*.001))
    return dict(id=key(r),source=hashlib.sha256(r['source_id'].encode()).hexdigest()[:20],generator=r['generator'],operation=r['operation'],positive=bool(yy.any()),area=int(yy.sum()),pixels=len(pp),score=float(np.partition(pp,-k)[-k:].mean()),counts=counts(pp,yy,[pt]))

def diag(a,device,out):
    if not a.pilot_root:return
    # Reverify existing paired data and protected IDs; never decode group test.
    groups,_,aud=paired.prepare_groups(a)
    if aud['decoded_dataset_digest']!='3e53e1a75e6f8900962bf19f7c6096d118a2553f5fc7a0b6fc2a10dbe045546f':raise ValueError('paired data digest mismatch')
    result=[]
    for folder,expected in [('mef_v2_phase2',{'S0':25,'S3':24}),('mef_v2_paired_data',{'S0':24,'S3':21})]:
        root=p2.ROOT/'runs'/folder
        for arm,ep in expected.items():
            if not p2.time_ok(a):return False
            d=root/f'{arm}_seed42';path=d/f'best_epoch{ep}.pt'; s=json.loads((d/'summary.json').read_text())
            if s['best_epoch']!=ep:raise ValueError('unexpected baseline checkpoint')
            ck=torch.load(path,map_location='cpu',weights_only=True)
            if ck['epoch']!=ep or ck['pixel_threshold']!=s['pixel_threshold'] or ck['image_threshold']!=s['image_threshold']:raise ValueError('checkpoint metadata mismatch')
            m=Phase2Net(False,False,arm=='S3').to(device).eval();m.load_state_dict(ck['model'],strict=True);pt,it=ck['pixel_threshold'],ck['image_threshold'];del ck
            rr={k:[] for k in ('global','tiles','mean_fusion')};inventory=[]
            for r in groups['pilot_val']:
                with Image.open(r['image']) as f:im=f.convert('RGB')
                g=predict(m,im,device);t,n=tile_predict(m,im,device)
                # Labels only accessed after all predictions are produced.
                if r['mask']:
                    with Image.open(r['mask']) as f:y=np.asarray(f.convert('L'))>0
                else:y=np.zeros((im.height,im.width),bool)
                for mode,p in [('global',g),('tiles',t),('mean_fusion',(g+t)*.5)]:rr[mode].append(record(r,p,y,pt))
                inventory.append(dict(id=key(r),width=im.width,height=im.height,tiles=n))
            dest=out/'diagnostic'/folder/arm;dest.mkdir(parents=True,exist_ok=True)
            for mode,rows in rr.items():
                met,flat=detail(rows,0,it);dump(dest/(mode+'_metrics.json'),met);write_csv(dest/(mode+'_per_image.csv'),flat)
                result.append(dict(checkpoint=folder+'/'+arm,sha256=sha(path),mode=mode,pixel_threshold=pt,image_threshold=it,**met['overall']))
            dump(dest/'inventory.json',inventory);del m;gc.collect();torch.cuda.empty_cache()
    write_csv(out/'resolution_diagnostic.csv',result);return True

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--manifest',required=True);ap.add_argument('--pilot-root');ap.add_argument('--access-cleared',action='store_true');ap.add_argument('--out',default='runs/mef_v3_gate');ap.add_argument('--resume',action='store_true');ap.add_argument('--stop-hour',type=int,default=17);ap.add_argument('--max-epochs-this-run',type=int);a=ap.parse_args()
    if a.pilot_root and not a.access_cleared:ap.error('Pilot access authorization required')
    if not 1<=a.stop_hour<=17 or (a.max_epochs_this_run is not None and a.max_epochs_this_run<1):ap.error('invalid time budget')
    paired.check_sources()
    if sha(Path(paired.__file__))!='853ea0fc407dcf61b3787fe0e7a76eb9c9242e1090ded32c8a6891e820ffe3f8':raise ValueError('paired runner source mismatch')
    if sha(a.manifest)!=paired.BASE_MANIFEST_SHA:raise ValueError('manifest changed')
    rows=read_rows(a.manifest);groups={s:[r for r in rows if r['split']==s] for s in ('train','val')};dev=groups['train']+groups['val']
    if [len(groups[s]) for s in ('train','val')]!=[3498,755] or any(r['source_id'].casefold() in paired.PROTECTED for r in dev):raise ValueError('development population mismatch')
    aud=audit(dev,512)
    if aud['invalid'] or aud['cross_split_exact_duplicates'] or aud['decoded_exact_duplicates_within_or_across_by_later_split']:raise ValueError('development audit failed')
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    device=torch.device('cuda');torch.set_num_threads(min(torch.get_num_threads(),4))
    a.epochs=25;a.batch=8;a.size=512;a.lr=1e-4;a.random_init=False;a.no_amp=False;a.used=0
    out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=a.resume)
    lock=dict(source=sha(Path(__file__)),paired=sha(Path(paired.__file__)),base_sources=paired.EXPECTED_SOURCES,manifest=sha(a.manifest),digest=aud['decoded_dataset_digest'],pilot_root=str(Path(a.pilot_root).resolve()) if a.pilot_root else None,pilot_manifest=paired.PILOT_MANIFEST_SHA if a.pilot_root else None,seeds=[42,43],arms=['G0','G1'],torch=torch.__version__,torchvision=p2.torchvision.__version__,device=torch.cuda.get_device_name(),stop_hour=a.stop_hour)
    lp=out/'lock.json'
    if lp.exists():
        if json.loads(lp.read_text())!=lock:raise RuntimeError('resume lock mismatch')
    elif any(out.iterdir()):raise RuntimeError('nonempty unlocked output')
    else:dump(lp,lock)
    dump(out/'dataset_audit.json',aud)
    p2.ARMS.update({'G0':(False,False,False),'G1':(False,False,False)})
    p2.SHIFTS=OLD_SHIFTS+NEW_SHIFTS;p2.loader=loader
    completed=[];scheduled=[f'{arm}_seed{seed}' for seed in (42,43) for arm in ('G0','G1')]
    def progress(err=None):
        flat=[]
        for r in completed:
            row={k:v for k,v in r.items() if k!='metrics'}
            for shift,m in r['metrics'].items():
                for k in ('pixel_f1','pixel_iou','image_auc','image_tpr','image_fpr','clean_pixel_fpr'):row[shift+'_'+k]=m[k]
            row['old_robust_f1']=float(np.mean([r['metrics'][s]['pixel_f1'] for s in OLD_SHIFTS if s!='clean']))
            row['new_photo_f1']=float(np.mean([r['metrics'][s]['pixel_f1'] for s in NEW_SHIFTS]));flat.append(row)
        write_csv(out/'comparison.csv',flat);dump(out/'status.json',dict(completed=[f"{r['name']}_seed{r['seed']}" for r in completed],scheduled=scheduled,all_done=len(completed)==len(scheduled) and err is None,error=err,note='Development only. Synthetic photometric proxies, not new material/source/generator generalization. Tile thresholds inherited from full-page validation, descriptive only.'))
        p2.pack(out)
    try:
        # First recover completed runs even if stopping before training.
        for label in scheduled:
            s=out/label/'summary.json'
            if s.exists():completed.append(json.loads(s.read_text()))
        if a.pilot_root and not (out/'resolution_diagnostic.csv').exists():
            if not p2.time_ok(a) or diag(a,device,out) is False:progress();return 75
            progress()
        for seed in (42,43):
            for arm in ('G0','G1'):
                a.arm=arm;d=out/f'{arm}_seed{seed}'
                if (d/'summary.json').exists():continue
                if not p2.check_budget(a):progress();return 75
                d.mkdir(exist_ok=True)
                dump(d/'recipe.json',dict(arm=arm,seed=seed,base_augmentation='multi',extra_photometric_probability=.5 if arm=='G1' else 0.,heldout_conditions=list(NEW_SHIFTS),selection='original clean validation only'))
                r=p2.train_arm(a,groups,device,arm,seed,d)
                gc.collect();torch.cuda.empty_cache()
                if r is None:progress();return 75
                r['augmentation']='multi+whole_image_photometric_p50' if arm=='G1' else 'multi';dump(d/'summary.json',r);completed.append(r);progress()
    except Exception as e:progress(repr(e));raise
    progress();return 0
if __name__=='__main__':raise SystemExit(main())
