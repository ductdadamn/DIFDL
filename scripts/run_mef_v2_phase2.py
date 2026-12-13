"""MEF V2 phase 2: receipt small-region and fusion experiments; optional approved crossed data.
Run from DIFDL root via GPU queue. Never scores the test split.
"""
import argparse, csv, gc, hashlib, io, json, os, random, sys, time, zipfile
from pathlib import Path
from collections import Counter
from datetime import datetime
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'MEF_FULL_CYCLE'
sys.path.insert(0,str(BASE))
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import torch, torchvision
from torch.utils.data import DataLoader
from full_cycle import (audit, sha, dump, write_csv, collect_stats, calibrate, metrics,
                        detail, focal_loss, GRID, key)
from run import read_rows, prepare
from model import loss_fn
from mef_v2_phase2_model import Phase2Net, area_loss

# name: (small-region loss, full-resolution refinement, quality-conditioned gate)
ARMS={'S0':(False,False,False),'S1':(True,False,False),'S2':(False,True,False),'S3':(False,False,True),'S4':(True,True,True),'D1':(False,False,False)}
DEFAULT_ARMS=['S0','S1','S2','S3','S4']
SHIFTS=('clean','jpeg70','jpeg50','doublejpeg','resize','blur','noise')

def jpeg(im,q):
    with io.BytesIO() as buf:
        im.save(buf,format='JPEG',quality=q);buf.seek(0)
        with Image.open(buf) as f:return f.convert('RGB')

def degrade(im,mode,rng):
    if mode=='clean':return im
    if mode=='jpeg70':return jpeg(im,70)
    if mode=='jpeg50':return jpeg(im,50)
    if mode=='doublejpeg':return jpeg(jpeg(im,90),65)
    if mode=='resize':
        w,h=im.size;scale=.65
        return im.resize((max(1,round(w*scale)),max(1,round(h*scale))),Image.Resampling.BILINEAR).resize((w,h),Image.Resampling.BILINEAR)
    if mode=='blur':return im.filter(ImageFilter.GaussianBlur(.8))
    if mode=='noise':
        ar=np.asarray(im,dtype=np.float32); noise=np.random.default_rng(rng.getrandbits(64)).normal(0,3,(ar.shape[0],ar.shape[1],1))
        return Image.fromarray(np.uint8(np.clip(ar+noise,0,255)))
    if mode=='tone':return ImageEnhance.Contrast(ImageEnhance.Brightness(im).enhance(rng.uniform(.9,1.1))).enhance(rng.uniform(.9,1.1))
    if mode=='randomjpeg':return jpeg(im,rng.choice([50,70,90]))
    raise ValueError(mode)

class ReceiptData:
    def __init__(self,rows,size,mode='none',seed=0,shift='clean'):
        self.rows=rows;self.size=size;self.mode=mode;self.seed=seed;self.shift=shift;self.reference=None
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i];rng=random.Random(self.seed*1000003+i)
        with Image.open(r['image']) as f:im=f.convert('RGB')
        if r['mask']:
            with Image.open(r['mask']) as f:mask=f.convert('L')
        else:mask=None
        mode=self.shift
        if self.mode!='none' and rng.random()<.5:
            mode='randomjpeg' if self.mode=='jpeg' else rng.choice(['randomjpeg','randomjpeg','doublejpeg','resize','blur','noise','tone'])
        im=degrade(im,mode,rng)
        x,y,v,_=prepare(im,mask,self.size)
        if bool(y.any())!=(r['operation']!='clean'):raise ValueError('invalid mask '+key(r))
        return x,y,v,i

def loader(rows,a,device,seed,mode='none',shift='clean',train=False):
    ds=ReceiptData(rows,a.size,mode,seed,shift)
    return DataLoader(ds,batch_size=a.batch,shuffle=train,generator=torch.Generator().manual_seed(seed),num_workers=0,pin_memory=device.type=='cuda',drop_last=train and len(rows)%a.batch==1)

def atomic_save(obj,p):
    tmp=p.with_suffix('.tmp');torch.save(obj,tmp);os.replace(tmp,p)

def set_seed(s):
    random.seed(s);np.random.seed(s%(2**32));torch.manual_seed(s)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(s)

def time_ok(a):
    return datetime.now().hour<a.stop_hour

def check_budget(a):
    return time_ok(a) and (a.max_epochs_this_run is None or a.used<a.max_epochs_this_run)

def pack(out):
    target=out.parent/(out.name+'_RESULTS_UPLOAD.zip');tmp=target.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.rglob('*')):
            if f.is_file() and f.suffix in ('.json','.csv','.txt'):z.write(f,f.relative_to(out))
    os.replace(tmp,target);print('RESULTS:',target,flush=True)

def train_arm(a,rows,device,name,seed,d):
    small,refine,reliability=ARMS[name];arch='A0';aug='multi';focal=cosine=True;tr,va=rows['train'],rows['val'];d.mkdir(exist_ok=True)
    if name=='D1':
        extra=rows['extra'];rng=random.Random(seed);forged=[i for i,r in enumerate(tr) if r['operation']!='clean'];replace=set(rng.sample(forged,len(extra)));tr=[r for i,r in enumerate(tr) if i not in replace]+extra
        dump(d/'training_selection.json',{'removed_base_ids':[key(r) for i,r in enumerate(rows['train']) if i in replace],'extra_ids':[key(r) for r in extra],'coverage':dict(Counter(r['generator']+' / '+r['operation'] for r in tr))})
    set_seed(seed);m=Phase2Net(False if (d/'last.pt').exists() else not a.random_init,refine,reliability).to(device)
    opt=torch.optim.AdamW((p for p in m.parameters() if p.requires_grad),lr=a.lr)
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda' and not a.no_amp)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.epochs,eta_min=a.lr*.05) if cosine else None
    last=d/'last.pt';history=[];best=-1.;best_epoch=0;start=1
    if last.exists():
        ck=torch.load(last,map_location=device,weights_only=True);m.load_state_dict(ck['model']);opt.load_state_dict(ck['opt']);scaler.load_state_dict(ck['scaler'])
        if sched:sched.load_state_dict(ck['sched'])
        history=ck['history'];best=ck['best'];best_epoch=ck['best_epoch'];start=ck['epoch']+1
        if not (d/f'best_epoch{best_epoch}.pt').is_file():raise RuntimeError('selected checkpoint missing')
        del ck
    config={'name':name,'seed':seed,'arch':arch,'small_loss':small,'refinement':refine,'quality_gate':reliability,'augmentation':aug,'focal':focal,'cosine':cosine,'epochs':a.epochs,'train_n':len(tr),'val_n':len(va),'batch':a.batch,'size':a.size,'parameters_total':sum(p.numel() for p in m.parameters()),'parameters_trainable':sum(p.numel() for p in m.parameters() if p.requires_grad)}
    dump(d/'config.json',config)
    vl=loader(va,a,device,0)
    for epoch in range(start,a.epochs+1):
        if not check_budget(a):return None
        ep_seed=seed*10000+epoch;set_seed(ep_seed);tl=loader(tr,a,device,ep_seed,aug,train=True);m.train();losses=[];tick=time.time();lr=opt.param_groups[0]['lr']
        for x,y,v,_ in tl:
            x,y,v=[t.to(device) for t in (x,y,v)];opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type,enabled=scaler.is_enabled()):loss=(area_loss if small else focal_loss)(m(x,v),y,v)
            if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
            scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(m.parameters(),5.);scaler.step(opt);scaler.update();losses.append(float(loss.detach()))
        if sched:sched.step()
        rs=collect_stats(m,vl,device,GRID);ix,it=calibrate(rs);met=metrics(rs,ix,it);row={'epoch':epoch,'loss':float(np.mean(losses)),'lr':lr,'sec':time.time()-tick,**met};history.append(row)
        if met['pixel_f1']>best:
            best=met['pixel_f1'];best_epoch=epoch;atomic_save({'model':m.state_dict(),'epoch':epoch,'pixel_threshold':float(GRID[ix]),'image_threshold':it},d/f'best_epoch{epoch}.pt')
        atomic_save({'model':m.state_dict(),'opt':opt.state_dict(),'scaler':scaler.state_dict(),'sched':sched.state_dict() if sched else None,'history':history,'best':best,'best_epoch':best_epoch,'epoch':epoch},last)
        for p in d.glob('best_epoch*.pt'):
            if p.name!=f'best_epoch{best_epoch}.pt':p.unlink()
        dump(d/'history.json',history);a.used+=1;print(name,seed,json.dumps(row),flush=True)
    # Allow a completed arm's evaluations to resume separately at the next window.
    if not time_ok(a):return None
    ck=torch.load(d/f'best_epoch{best_epoch}.pt',map_location=device,weights_only=True);m.load_state_dict(ck['model']);pt,it=ck['pixel_threshold'],ck['image_threshold'];del ck
    report={}
    for shift in SHIFTS:
        if not time_ok(a):return None
        # fixed seed across arms and model seeds for stochastic evaluation noise
        rs=collect_stats(m,loader(va,a,device,20261210,shift=shift),device,[pt],diag=shift=='clean')
        det,flat=detail(rs,0,it);dump(d/(shift+'_metrics.json'),det);write_csv(d/(shift+'_per_image.csv'),flat);report[shift]=det['overall']
    result={**config,'best_epoch':best_epoch,'pixel_threshold':pt,'image_threshold':it,'metrics':report}
    dump(d/'summary.json',result);return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',required=True);p.add_argument('--extra-manifest');p.add_argument('--out',default='runs/mef_v2_phase2');p.add_argument('--arms',nargs='+',choices=ARMS,default=DEFAULT_ARMS);p.add_argument('--seeds',nargs='+',type=int,default=[42]);p.add_argument('--epochs',type=int,default=25);p.add_argument('--batch',type=int,default=8);p.add_argument('--size',type=int,default=512);p.add_argument('--lr',type=float,default=1e-4);p.add_argument('--stop-hour',type=int,default=17);p.add_argument('--max-epochs-this-run',type=int);p.add_argument('--random-init',action='store_true');p.add_argument('--no-amp',action='store_true');p.add_argument('--allow-cpu',action='store_true');p.add_argument('--check-only',action='store_true');p.add_argument('--resume',action='store_true');a=p.parse_args()
    if a.batch<2 or a.epochs<1 or a.size<64 or a.size%32 or a.lr<=0 or not 1<=a.stop_hour<=(24 if a.allow_cpu else 17) or len(set(a.arms))!=len(a.arms) or len(set(a.seeds))!=len(a.seeds) or (a.max_epochs_this_run is not None and a.max_epochs_this_run<1):p.error('invalid configuration')
    # Require original source and avoid scoring test; audit only reads its decoded content.
    rr=read_rows(a.manifest);groups={s:[r for r in rr if r['split']==s] for s in ['train','val','test']}
    for s in ['train','val']:
        if len(groups[s])<a.batch or len({r['operation']=='clean' for r in groups[s]})!=2:raise ValueError(s+' needs sufficient clean and forged records')
    if not groups['test']:raise ValueError('original test split missing')
    extra=read_rows(a.extra_manifest) if a.extra_manifest else []
    if ('D1' in a.arms)!=bool(extra):raise ValueError('D1 requires --extra-manifest; use extra only with D1')
    if extra:
        known={r['source_id']:r['split'] for r in rr};paths={r['image'] for r in rr};train_gens={r['generator'].lower() for r in groups['train']}
        protected=({r['generator'].lower() for r in groups['test']}-train_gens)|{'anytext','textdiffuser','textdiffuser2','textdiffuser-2','td2','chatgpt','gemini','canva','gpt-image-1'}
        for r in extra:
            if r['split']!='train' or known.get(r['source_id'])!='train' or r['generator'].strip().lower() in protected or r['operation'] not in ('replacement','removal','insertion') or r['image'] in paths:raise ValueError('unsafe extra row: '+key(r))
            paths.add(r['image'])
        if len(extra)>sum(r['operation']!='clean' for r in groups['train']):raise ValueError('extra exceeds matched forged budget')
        print('EXTRA COVERAGE:',json.dumps(dict(Counter(r['generator']+' / '+r['operation'] for r in extra))),flush=True)
    groups['extra']=extra
    aud=audit(rr+extra,a.size)
    if aud['invalid'] or aud['cross_split_exact_duplicates'] or (extra and aud['decoded_exact_duplicates_within_or_across_by_later_split']):raise ValueError('dataset audit failed: '+json.dumps(aud))
    print('DATA CHECK:',json.dumps({'splits':{s:len(v) for s,v in groups.items()},'coverage':{s:dict(Counter(r['generator']+' / '+r['operation'] for r in v)) for s,v in groups.items()},'digest':aud['decoded_dataset_digest']}),flush=True)
    if a.check_only:return 0
    device=torch.device('cuda' if torch.cuda.is_available() and not a.allow_cpu else 'cpu')
    if device.type!='cuda' and not a.allow_cpu:p.error('CUDA unavailable')
    torch.set_num_threads(min(torch.get_num_threads(),4));a.used=0
    out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=a.resume)
    lock={'args':{k:v for k,v in vars(a).items() if k not in ('out','resume','manifest','extra_manifest','check_only','used','max_epochs_this_run')},'manifest_sha256':sha(a.manifest),'extra_manifest_sha256':sha(a.extra_manifest) if extra else None,'dataset_digest':aud['decoded_dataset_digest'],'sources':{str(f.relative_to(ROOT)):sha(f) for f in [Path(__file__).resolve(),Path(__file__).with_name('mef_v2_phase2_model.py'),*[BASE/n for n in ['model.py','run.py','ablation_model.py','full_cycle.py']]]},'torch':torch.__version__,'torchvision':torchvision.__version__,'device':torch.cuda.get_device_name() if device.type=='cuda' else 'CPU'}
    lp=out/'lock.json'
    if lp.exists():
        if json.loads(lp.read_text())!=lock:raise ValueError('resume lock mismatch: use new output; previous results preserved')
    elif a.resume and any(out.iterdir()):raise ValueError('resume without lock refused')
    else:dump(lp,lock)
    dump(out/'dataset_audit.json',aud)
    completed=[];pending=[f'{n}_seed{s}' for n in a.arms for s in a.seeds];error=None
    def progress():
        flat=[]
        for r in completed:
            row={k:v for k,v in r.items() if k!='metrics'}
            for shift,m in r['metrics'].items():
                for k in ['pixel_f1','pixel_iou','image_auc','image_tpr','image_fpr','clean_pixel_fpr']:row[shift+'_'+k]=m[k]
            row['robust_f1_mean']=float(np.mean([r['metrics'][s]['pixel_f1'] for s in SHIFTS if s!='clean']))
            flat.append(row)
        write_csv(out/'comparison.csv',flat)
        dump(out/'status.json',{'completed':[f"{r['name']}_seed{r['seed']}" for r in completed],'scheduled':pending,'error':error,'all_done':len(completed)==len(pending) and error is None,'note':'Receipt development validation only; frozen clean thresholds applied to shifts. D1 is joint data change, not isolated generator or manipulation effect.'})
        pack(out)
    try:
        for name in a.arms:
            for seed in a.seeds:
                d=out/f'{name}_seed{seed}';summ=d/'summary.json'
                if summ.exists():completed.append(json.loads(summ.read_text()));continue
                if not check_budget(a):progress();return 75
                r=train_arm(a,groups,device,name,seed,d)
                gc.collect()
                if device.type=='cuda':torch.cuda.empty_cache()
                if r is None:progress();return 75
                completed.append(r);progress()
    except Exception as exc:
        error=repr(exc);progress();raise
    progress();return 0
if __name__=='__main__':raise SystemExit(main())
