"""Independent MEF-Net controlled DocTamper experiment; validation only."""
import argparse, csv, hashlib, io, json, os, random, time, zipfile
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from run import read_rows, prepare
from model import loss_fn
from ablation_model import AblationNet, CONFIGS
from full_cycle import audit, dump, sha, loader, collect_stats, calibrate, metrics, detail, write_csv, GRID


def rgb_hash(im):
    return hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()

class DocTamper:
    def __init__(self, path):
        import lmdb
        self.path=Path(path).resolve()
        if not self.path.is_dir(): raise FileNotFoundError(self.path)
        self.env=lmdb.open(str(self.path),readonly=True,lock=False,readahead=False,meminit=False,max_readers=64)
        with self.env.begin(write=False) as t:
            self.n=int(t.get(b'num-samples'))
        if self.n<1: raise ValueError('Empty DocTamper LMDB')
    def read(self,i):
        with self.env.begin(write=False) as t:
            b=t.get(f'image-{i:09d}'.encode()); m=t.get(f'label-{i:09d}'.encode())
        if b is None or m is None: raise ValueError(f'Missing LMDB keys at {i}')
        with Image.open(io.BytesIO(b)) as f: im=f.convert('RGB')
        with Image.open(io.BytesIO(m)) as f: mask=f.convert('L')
        if im.size!=mask.size: raise ValueError(f'DocTamper shape mismatch {i}')
        return im,mask
    def signature(self):
        p=self.path/'data.mdb'; s=p.stat()
        return {'path':str(self.path),'n':self.n,'bytes':s.st_size,'mtime_ns':s.st_mtime_ns}
    def close(self): self.env.close()

def train_plan(tr,dt,extra,seed,epoch,size,forbidden):
    """Same receipt core, same number of extra examples, same image label counts."""
    rng=np.random.default_rng(np.random.SeedSequence([seed,epoch,711]))
    if extra>dt.n: raise ValueError('extra > DocTamper training set size')
    ids=[];labels=[]; hashes=[];rejected=0
    for i in rng.permutation(dt.n):
        if len(ids)==extra: break
        im,m=dt.read(int(i)); h=rgb_hash(im)
        if h in forbidden: raise ValueError(f'Exact cross-dataset RGB leakage: DT index {i}')
        original=bool(np.asarray(m).any())
        _,y,_,_=prepare(im,m,size)
        if original and not y.any():
            rejected+=1;continue
        ids.append(int(i));labels.append(original); hashes.append(hashlib.sha256((h+hashlib.sha256(m.tobytes()).hexdigest()).encode()).hexdigest())
    if len(ids)!=extra: raise ValueError('Not enough valid DocTamper images')
    pool={True:[i for i,r in enumerate(tr) if r['operation']!='clean'],False:[i for i,r in enumerate(tr) if r['operation']=='clean']}
    if not all(pool.values()): raise ValueError('Receipt training requires clean and forged')
    controls=[int(rng.choice(pool[label])) for label in labels]
    return ids,controls,{'doc_indices':ids,'doc_content_digest':hashlib.sha256(''.join(hashes).encode()).hexdigest(),'doc_forged':sum(labels),'doc_clean':len(labels)-sum(labels),'vanished_mask_rejected':rejected,'control_receipt_indices':controls}

class Mixed(Dataset):
    def __init__(self,tr,dt,items,size,jpeg):self.tr=tr;self.dt=dt;self.items=items;self.size=size;self.jpeg=jpeg
    def __len__(self):return len(self.items)
    def __getitem__(self,i):
        src,j=self.items[i]
        if src=='dt':im,m=self.dt.read(j); positive=bool(np.asarray(m).any())
        else:
            r=self.tr[j]
            with Image.open(r['image']) as f: im=f.convert('RGB')
            if r['mask']:
                with Image.open(r['mask']) as f:m=f.convert('L')
            else:m=None
            positive=r['operation']!='clean'
        if self.jpeg:
            buf=io.BytesIO();im.save(buf,format='JPEG',quality=random.randint(65,100));buf.seek(0)
            with Image.open(buf) as f:im=f.convert('RGB')
        x,y,v,_=prepare(im,m,self.size)
        if bool(y.any())!=positive:raise ValueError(f'Mask vanished or invalid at {src}:{j}')
        return x,y,v

def seed_all(seed):
    random.seed(seed);np.random.seed(seed%(2**32));torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

def save_pt(p, data):
    tmp=p.with_suffix('.tmp');torch.save(data,tmp);tmp.replace(p)

def stop_now(a):return a.stop_hour is not None and time.localtime().tm_hour>=a.stop_hour

def train_arm(a,tr,va,dt,plans,device,seed,arm,d):
    d.mkdir(exist_ok=True);seed_all(seed)
    m=AblationNet(a.arch,not a.random_init).to(device);opt=torch.optim.AdamW((p for p in m.parameters() if p.requires_grad),lr=a.lr)
    sc=torch.amp.GradScaler('cuda',enabled=device.type=='cuda' and not a.no_amp)
    history=[];best=-1.;start_epoch=1;last=d/'last.pt'
    if last.exists():
        ck=torch.load(last,map_location='cpu',weights_only=True);m.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);sc.load_state_dict(ck['scaler']);history=ck['history'];best=ck['best'];start_epoch=ck['epoch']+1
        # Restore authoritative best checkpoint from last if the last epoch improved.
        if ck['epoch']==ck['best_epoch']:
            save_pt(d/'best.pt',{'model':ck['model'],'epoch':ck['epoch'],'pixel_threshold':ck['pt'],'image_threshold':ck['it'],'arch':a.arch,'size':a.size})
    vl=loader(va,a.size,a.batch,device,seed)
    for epoch in range(start_epoch,a.epochs+1):
        if stop_now(a):return False
        seed_all(seed*100000+epoch); tick=time.time();ids,controls,_=plans[epoch-1]
        items=[('receipt',i) for i in range(len(tr))]
        if arm=='hybrid':items += [('dt',i) for i in ids]
        if arm=='matched':items += [('receipt',i) for i in controls]
        dl=DataLoader(Mixed(tr,dt,items,a.size,not a.no_jpeg),batch_size=a.batch,shuffle=True,num_workers=0,pin_memory=device.type=='cuda',generator=torch.Generator().manual_seed(seed*100000+epoch))
        m.train();losses=[]
        for step,(x,y,v) in enumerate(dl,1):
            if stop_now(a):return False # incomplete epoch restarts; previous epoch checkpoint retained
            x,y,v=[t.to(device) for t in (x,y,v)];opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type,enabled=sc.is_enabled()): loss=loss_fn(m(x,v),y,v)
            if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
            sc.scale(loss).backward();sc.unscale_(opt);torch.nn.utils.clip_grad_norm_(m.parameters(),5.);sc.step(opt);sc.update();losses.append(float(loss.detach()))
            if step%100==0:print(f'{arm} seed={seed} epoch={epoch} step={step}/{len(dl)}',flush=True)
        if stop_now(a):return False
        records=collect_stats(m,vl,device,GRID);ix,it=calibrate(records);met=metrics(records,ix,it);pt=float(GRID[ix]);row={'epoch':epoch,'train_draws':len(items),'batches':len(dl),'loss':float(np.mean(losses)),'seconds':time.time()-tick,**met};history.append(row)
        improved=met['pixel_f1']>best
        best_epoch=epoch if improved else max(history[:-1],key=lambda r:r['pixel_f1'])['epoch']
        best=max(best,met['pixel_f1'])
        # Last is atomic; if interrupted before best write, resume reconstructs improved best from last.
        save_pt(last,{'model':m.state_dict(),'optimizer':opt.state_dict(),'scaler':sc.state_dict(),'epoch':epoch,'best':best,'best_epoch':best_epoch,'pt':pt,'it':it,'history':history})
        if improved:save_pt(d/'best.pt',{'model':m.state_dict(),'epoch':epoch,'pixel_threshold':pt,'image_threshold':it,'arch':a.arch,'size':a.size})
        dump(d/'history.json',history);print(arm,seed,json.dumps(row),flush=True)
    if stop_now(a):return False
    ck=torch.load(d/'best.pt',map_location='cpu',weights_only=True);m.load_state_dict(ck['model']);pt,it=ck['pixel_threshold'],ck['image_threshold'];rec=collect_stats(m,vl,device,[pt]);val,flat=detail(rec,0,it);dump(d/'validation_metrics.json',val);write_csv(d/'validation_per_image.csv',flat)
    dump(d/'summary.json',{'arm':arm,'seed':seed,'arch':a.arch,'best_epoch':ck['epoch'],'pixel_threshold':pt,'image_threshold':it,**val['overall']})
    return True

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',required=True);p.add_argument('--dt-lmdb',required=True);p.add_argument('--out',default='runs/independent');p.add_argument('--epochs',type=int,default=25);p.add_argument('--batch',type=int,default=8);p.add_argument('--size',type=int,default=512);p.add_argument('--lr',type=float,default=1e-4);p.add_argument('--extra',type=int,default=1800);p.add_argument('--seeds',type=int,nargs='+',default=[42]);p.add_argument('--arms',nargs='+',choices=['original','matched','hybrid'],default=['matched','hybrid']);p.add_argument('--arch',choices=CONFIGS,default='A0');p.add_argument('--random-init',action='store_true');p.add_argument('--no-jpeg',action='store_true');p.add_argument('--no-amp',action='store_true');p.add_argument('--allow-cpu',action='store_true');p.add_argument('--stop-hour',type=int,choices=range(1,24));p.add_argument('--resume',action='store_true');p.add_argument('--check-only',action='store_true');a=p.parse_args()
    if min(a.epochs,a.batch,a.extra)<1 or a.size<64 or a.size%32 or a.lr<=0 or len(set(a.seeds))!=len(a.seeds) or len(set(a.arms))!=len(a.arms) or any(s<0 or s>10000 for s in a.seeds):p.error('Invalid settings')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type=='cpu' and not (a.allow_cpu or a.check_only):p.error('CUDA unavailable')
    torch.set_num_threads(min(torch.get_num_threads(),2));rows=read_rows(a.manifest);tr=[r for r in rows if r['split']=='train'];va=[r for r in rows if r['split']=='val'];test=[r for r in rows if r['split']=='test']
    if not test or not all(any(r['operation']==op for r in rs) for rs in (tr,va) for op in ('clean',)) or not all(any(r['operation']!='clean' for r in rs) for rs in (tr,va)):raise ValueError('Need train/val both classes and test')
    if {r['generator'] for r in tr+va}&{'anytext','textdiffuser','textdiffuser2','td2'}:raise ValueError('Held-out generator found in development splits')
    dt=DocTamper(a.dt_lmdb)
    try:
        aud=audit(rows,a.size)
        if aud['invalid'] or aud['cross_split_exact_duplicates']:raise ValueError('Receipt audit failed: '+str(aud['invalid'][:3])+str(aud['cross_split_exact_duplicates'][:3]))
        forbidden=set()
        for r in va+test:
            with Image.open(r['image']) as f:forbidden.add(rgb_hash(f.convert('RGB')))
        print('RECEIPT COUNTS',dict(Counter(r['split'] for r in rows)),'DT',dt.n,flush=True)
        if a.check_only:
            _,_,d=train_plan(tr,dt,min(a.extra,16),a.seeds[0],1,a.size,forbidden);print('CHECK PASS (16 or fewer DT records)',{k:v for k,v in d.items() if not isinstance(v,list)},flush=True);return 0
        out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=a.resume);lock=out/'lock.json'
        cfg={'args':{k:v for k,v in vars(a).items() if k not in ('resume','out','check_only','manifest','dt_lmdb')},'manifest':sha(a.manifest),'receipt_digest':aud['decoded_dataset_digest'],'dt':dt.signature(),'sources':{f:sha(Path(__file__).parent/f) for f in ('train_independent.py','model.py','run.py','ablation_model.py','full_cycle.py')},'torch':str(torch.__version__),'device':torch.cuda.get_device_name() if device.type=='cuda' else 'CPU'}
        if lock.exists():
            if json.loads(lock.read_text())!=cfg:raise ValueError('Resume mismatch; use new output directory')
        elif any(out.iterdir()):raise ValueError('Output directory nonempty without run lock')
        else:dump(lock,cfg)
        dump(out/'receipt_audit.json',aud);results=[]
        def bundle():
            results=[json.loads(f.read_text()) for f in sorted(out.glob('*/summary.json'))];write_csv(out/'comparison.csv',results)
            target=out.parent/(out.name+'_RESULTS_UPLOAD.zip')
            with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
                for f in sorted(out.rglob('*')):
                    if f.is_file() and f.suffix in ('.json','.csv'):z.write(f,f.relative_to(out))
            print('RESULTS:',target,flush=True)
        try:
            for seed in a.seeds:
                plans=[]
                for epoch in range(1,a.epochs+1):
                    if stop_now(a):return 75
                    ids,controls,info=train_plan(tr,dt,a.extra,seed,epoch,a.size,forbidden);plans.append((ids,controls,info));print(f'PLAN seed={seed} epoch={epoch} DT={len(ids)}',flush=True)
                planfile=out/f'plan_seed{seed}.json';data=[x[2] for x in plans]
                if planfile.exists() and json.loads(planfile.read_text())!=data:raise ValueError('DocTamper plan/content changed')
                dump(planfile,data)
                for arm in a.arms:
                    d=out/f'{arm}_seed{seed}'
                    if (d/'summary.json').exists():
                        if not (d/'best.pt').exists():raise ValueError('Missing best checkpoint')
                        continue
                    if not train_arm(a,tr,va,dt,plans,device,seed,arm,d):print('PAUSED at server cutoff; requeue same command with --resume',flush=True);return 75
            return 0
        finally:bundle()
    finally:dt.close()
if __name__=='__main__':raise SystemExit(main())
