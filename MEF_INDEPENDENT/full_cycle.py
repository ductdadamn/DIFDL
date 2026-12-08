"""MEF validation-only development suite. Does not perform inference on old test split."""
import argparse, csv, gc, hashlib, io, json, math, pathlib, random, sys, time, traceback, zipfile
from collections import Counter, defaultdict
import numpy as np
from PIL import Image
import torch, torchvision
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.metrics import roc_auc_score, average_precision_score
from run import read_rows, prepare, Data
from model import loss_fn
from ablation_model import AblationNet, CONFIGS
P=pathlib.Path
GRID=np.arange(.1,.91,.05)
RECIPES={'B1':{'focal':True},'B2':{'balance':'operation'},'B3':{'cosine':True},'B4':{'jpeg':True},'B5':{'highres':True},'B6':{'balance':'generator'}}
def dump(p,x):
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(p)
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def key(r):return hashlib.sha256((r['source_id']+'|'+r['image']).encode()).hexdigest()[:20]
def mean(xs):return float(np.mean(xs)) if len(xs) else None
def write_csv(p,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w',newline='',encoding='utf-8') as f:
        if fields:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def audit(rows,size):
    seen={};within=Counter();cross=[];areas=defaultdict(list); failures=[];digest=hashlib.sha256()
    for r in rows:
        try:
            with Image.open(r['image']) as f: im=f.convert('RGB')
            h=hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
            if h in seen:
                prev=seen[h];within[r['split']]+=1
                if prev['split']!=r['split']:cross.append([key(prev),key(r)])
            else:seen[h]=r
            # Audit decoded content and masks, including old test, without model scoring.
            if r['mask']:
                with Image.open(r['mask']) as f: mask=f.convert('L')
            else:mask=None
            if mask is not None and mask.size!=im.size:raise ValueError('mask/image size mismatch')
            digest.update((key(r)+'|'+h+'|'+(hashlib.sha256(mask.tobytes()).hexdigest() if mask is not None else '-')).encode())
            positive=bool(mask is not None and np.asarray(mask).any())
            if positive!=(r['operation']!='clean'):raise ValueError('clean/forged mask mismatch')
            if r['split']!='test':
                _,y,v,_=prepare(im,mask,size)
                if positive and not y.any():raise ValueError('mask vanished after resize')
                if positive:areas[r['split']+' / '+r['operation']].append(float(y.sum()/v.sum()))
        except Exception as e:failures.append({'id':key(r),'error':str(e)})
    return {'n':len(rows),'decoded_dataset_digest':digest.hexdigest(),'decoded_exact_duplicates_within_or_across_by_later_split':dict(within),'cross_split_exact_duplicates':cross,'invalid':failures,'dev_mask_area_quantiles':{k:[float(x) for x in np.quantile(v,[0,.25,.5,.75,1])] for k,v in areas.items()},'note':'Exact decoded RGB hashes only; near duplicates and annotation semantics not established.'}
class AugData(Data):
    def __init__(self,rows,size,quality=None,augment=False):super().__init__(rows,size);self.quality=quality;self.augment=augment
    def __getitem__(self,i):
        r=self.rows[i]
        with Image.open(r['image']) as f:im=f.convert('RGB')
        q=random.choice([50,70,90]) if self.augment and random.random()<.5 else self.quality
        if q is not None:
            buf=io.BytesIO();im.save(buf,format='JPEG',quality=q);buf.seek(0)
            with Image.open(buf) as f:im=f.convert('RGB')
        if r['mask']:
            with Image.open(r['mask']) as f:mask=f.convert('L')
        else:mask=None
        x,y,v,_=prepare(im,mask,self.size)
        if bool(y.any())!=(r['operation']!='clean'):raise ValueError('mask mismatch or vanished: '+key(r))
        return x,y,v,i

def loader(rows,size,batch,device,seed,train=False,recipe=None,quality=None,eval_size=None):
    recipe=recipe or {};g=torch.Generator().manual_seed(seed);sampler=None
    if train and recipe.get('balance'):
        k=recipe['balance'];counts=Counter(r[k] for r in rows);weights=[1/math.sqrt(counts[r[k]]) for r in rows];sampler=WeightedRandomSampler(weights,len(rows),replacement=True,generator=g)
    ds=AugData(rows,size,quality,train and recipe.get('jpeg',False));ds.reference=Data(rows,eval_size) if eval_size is not None and eval_size!=size else None
    return DataLoader(ds,batch_size=batch,shuffle=train and sampler is None,sampler=sampler,num_workers=0,pin_memory=device.type=='cuda',generator=g)
def focal_loss(out,y,v):
    z=out['mask'].float();p=z.sigmoid();ce=F.binary_cross_entropy_with_logits(z,y,reduction='none');pt=torch.where(y.bool(),p,1-p)
    focal=(ce*(1-pt).square()*torch.where(y.bool(),.75,.25)*v).sum()/v.sum().clamp_min(1)
    pp=p*v;yy=y*v;dice=1-((2*(pp*yy).sum((1,2,3))+1)/(pp.sum((1,2,3))+yy.sum((1,2,3))+1)).mean()
    bd=F.max_pool2d(y,3,1,1)+F.max_pool2d(-y,3,1,1)
    edge=(F.binary_cross_entropy_with_logits(out['boundary'].float(),bd,reduction='none')*v).sum()/v.sum().clamp_min(1)
    return focal+dice+.2*edge

def counts(p,y,ts):
    # Match NumPy scalar promotion (grid numpy scalars vs saved Python floats).
    pos=np.sort(p[y]);neg=np.sort(p[~y]);result=[];cache={}
    for t in ts:
        dt=np.result_type(p,t);cut=np.asarray(t,dtype=dt)
        if dt not in cache:cache[dt]=(pos.astype(dt,copy=False),neg.astype(dt,copy=False))
        a,b=cache[dt];tp=len(pos)-int(np.searchsorted(a,cut));fp=len(neg)-int(np.searchsorted(b,cut));result.append((tp,fp,len(pos)-tp))
    return np.asarray(result,dtype=np.int64)
@torch.no_grad()
def collect_stats(m,dl,device,ts,diag=False):
    m.eval();rows=[]
    for x,y,v,idx in dl:
        out=m(x.to(device),v.to(device));prob=out['mask'].sigmoid().cpu();gate=out['gate'];gate=gate.cpu() if gate is not None and diag else None
        if not torch.isfinite(prob).all():raise RuntimeError('nonfinite predictions')
        for j,i in enumerate(idx.tolist()):
            valid=v[j].bool();pp=prob[j];yy0=y[j];g=F.interpolate(gate[j:j+1],size=y.shape[-2:],mode='nearest')[0] if gate is not None else None
            if dl.dataset.reference is not None:
                _,ref_y,ref_v,_=dl.dataset.reference[i];h=int(valid[0].any(1).sum());w=int(valid[0].any(0).sum());valid=ref_v.bool();rh=int(valid[0].any(1).sum());rw=int(valid[0].any(0).sum());pp=F.interpolate(pp[None,:,:h,:w],size=(rh,rw),mode='bilinear',align_corners=False)[0];yy0=ref_y[:,:rh,:rw];valid=valid[:,:rh,:rw]
                if g is not None:g=F.interpolate(g[None,:,:h,:w],size=(rh,rw),mode='nearest')[0]
            p=pp[valid].numpy();yy=yy0[valid].numpy().astype(bool);k=max(1,int(len(p)*.001));r=dl.dataset.rows[i]
            row={'id':key(r),'source':hashlib.sha256(r['source_id'].encode()).hexdigest()[:20],'generator':r['generator'],'operation':r['operation'],'positive':bool(yy.any()),'area':int(yy.sum()),'pixels':len(p),'score':float(np.partition(p,-k)[-k:].mean()),'counts':counts(p,yy,ts)}
            if g is not None:
                g=g[:,valid[0]];ym=torch.from_numpy(yy)
                for label,mask in [('all',torch.ones_like(ym)),('forged',ym),('background',~ym)]:
                    if mask.any():
                        for n,w in zip(['visual','forensic','peer','matching'],g[:,mask].mean(1).tolist()):row['gate_'+label+'_'+n]=w
            rows.append(row)
    return rows

def metrics(rows,ix,it):
    f=[];ious=[];prec=[];rec=[];cleanfp=[];labels=[];scores=[]
    for r in rows:
        tp,fp,fn=map(int,r['counts'][ix]);labels.append(r['positive']);scores.append(r['score'])
        if r['positive']:
            f.append(2*tp/max(2*tp+fp+fn,1));ious.append(tp/max(tp+fp+fn,1));prec.append(tp/max(tp+fp,1));rec.append(tp/max(tp+fn,1))
        else:cleanfp.append(fp/r['pixels'])
    labels=np.array(labels,dtype=bool);scores=np.array(scores);pred=scores>=it;both=len(set(labels))==2
    return dict(n=len(rows),forged=int(labels.sum()),clean=int((~labels).sum()),pixel_f1=mean(f),pixel_iou=mean(ious),pixel_precision=mean(prec),pixel_recall=mean(rec),clean_pixel_fpr=mean(cleanfp),image_auc=float(roc_auc_score(labels,scores)) if both else None,image_ap=float(average_precision_score(labels,scores)) if both else None,image_tpr=mean(pred[labels]),image_fpr=mean(pred[~labels]))
def calibrate(rows):
    ix=max(range(len(GRID)),key=lambda i:metrics(rows,i,.5)['pixel_f1']);clean=np.array([r['score'] for r in rows if not r['positive']]);cand=np.unique(np.r_[clean,np.nextafter(clean,np.inf),0.,1.000001]);it=min(t for t in cand if (clean>=t).mean()<=.05);return ix,float(it)
def detail(rows,ix,it):
    d={'overall':metrics(rows,ix,it)}
    for name,fn in [('by_generator',lambda r:r['generator']),('by_operation',lambda r:r['operation']),('by_generator_operation',lambda r:r['generator']+' / '+r['operation']),('by_mask_area',lambda r:'clean' if not r['positive'] else '<0.1%' if r['area']/r['pixels']<.001 else '0.1-1%' if r['area']/r['pixels']<.01 else '>=1%')]:
        groups=defaultdict(list)
        for r in rows:groups[fn(r)].append(r)
        d[name]={k:metrics(v,ix,it) for k,v in sorted(groups.items())}
    flat=[]
    for r in rows:
        tp,fp,fn=map(int,r['counts'][ix]);flat.append({**{k:v for k,v in r.items() if k!='counts'},'tp':tp,'fp':fp,'fn':fn,'pixel_f1':2*tp/max(2*tp+fp+fn,1) if r['positive'] else None,'image_pred':r['score']>=it})
    return d,flat

def spec(arch,recipe=None,fold=None):return {'arch':arch,'recipe':recipe or {},'fold':fold}
def train_one(a,groups,device,name,s,seed,d):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if device.type=='cuda':torch.cuda.manual_seed_all(seed)
    recipe=s['recipe'];size=a.high_size if recipe.get('highres') else a.size
    tr,va=groups['train'],groups['val'];held=[]
    if s['fold']:
        tr=[r for r in tr if r['generator']!=s['fold']];held=[r for r in va if r['generator']==s['fold']];va=[r for r in va if r['generator']!=s['fold']]
        if not held:raise ValueError('no held-out generator validation records')
    for rs in [tr,va]:
        if not any(r['operation']=='clean' for r in rs) or not any(r['operation']!='clean' for r in rs):raise ValueError('train/val need both classes')
    tl=loader(tr,size,a.batch,device,seed,True,recipe);vl=loader(va,size,a.batch,device,seed,eval_size=a.size)
    m=AblationNet(s['arch'],not a.random_init).to(device);opt=torch.optim.AdamW((p for p in m.parameters() if p.requires_grad),lr=a.lr);scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda' and not a.no_amp);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.epochs,eta_min=a.lr*.05) if recipe.get('cosine') else None
    config=dict(name=name,seed=seed,**s,size=size,evaluation_size=a.size,batch=a.batch,epochs=a.epochs,lr=a.lr,pretrained=not a.random_init,amp=scaler.is_enabled(),train_n=len(tr),val_n=len(va),parameters_total=sum(p.numel() for p in m.parameters()),parameters_trainable=sum(p.numel() for p in m.parameters() if p.requires_grad))
    dump(d/'config.json',config);history=[];best=-1.;start=time.time()
    if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(1,a.epochs+1):
        m.train();losses=[];tick=time.time();lr=opt.param_groups[0]['lr']
        for x,y,v,_ in tl:
            x,y,v=[t.to(device) for t in (x,y,v)];opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type,enabled=scaler.is_enabled()):loss=(focal_loss if recipe.get('focal') else loss_fn)(m(x,v),y,v)
            if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
            scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(m.parameters(),5.);scaler.step(opt);scaler.update();losses.append(float(loss.detach()))
        if sched:sched.step()
        rows=collect_stats(m,vl,device,GRID);ix,it=calibrate(rows);met=metrics(rows,ix,it);row=dict(epoch=epoch,loss=mean(losses),lr=lr,sec=time.time()-tick,**met);history.append(row);dump(d/'history.json',history);print(name,seed,json.dumps(row),flush=True)
        if met['pixel_f1']>best:
            best=met['pixel_f1'];tmp=d/'best.tmp';torch.save(dict(model=m.state_dict(),config=config,epoch=epoch,pixel_threshold=float(GRID[ix]),image_threshold=it),tmp);tmp.replace(d/'best.pt')
    ck=torch.load(d/'best.pt',map_location=device,weights_only=True);m.load_state_dict(ck['model']);pt,it=ck['pixel_threshold'],ck['image_threshold'];peak=torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else None;reserved=torch.cuda.max_memory_reserved(device)/2**20 if device.type=='cuda' else None
    train_sec=time.time()-start;robust={}
    rows=collect_stats(m,vl,device,[pt],True);val,flat=detail(rows,0,it);write_csv(d/'validation_per_image.csv',flat);dump(d/'validation_metrics.json',val)
    if held:
        rows=collect_stats(m,loader(held,size,a.batch,device,seed,eval_size=a.size),device,[pt],True);hd,flat=detail(rows,0,it);dump(d/'heldout_dev_metrics.json',hd);write_csv(d/'heldout_dev_per_image.csv',flat)
    else:hd=None
    # Compression shifts: use thresholds fixed on uncompressed selection validation.
    if not s['fold'] and not a.skip_jpeg_eval:
        for q in [70,50]:
            rows=collect_stats(m,loader(va,size,a.batch,device,seed,quality=q,eval_size=a.size),device,[pt]);rd,_=detail(rows,0,it);robust[str(q)]=rd
    dump(d/'jpeg_validation.json',robust)
    result={**config,'best_epoch':ck['epoch'],'pixel_threshold':pt,'image_threshold':it,'overall':val['overall'],'heldout_dev':hd['overall'] if hd else None,'jpeg':{q:r['overall'] for q,r in robust.items()},'train_and_selection_sec':train_sec,'elapsed_sec':time.time()-start,'peak_allocated_mib':peak,'peak_reserved_mib':reserved}
    dump(d/'summary.json',result);return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',required=True);p.add_argument('--out',default='runs/full_cycle');p.add_argument('--epochs',type=int,default=25);p.add_argument('--batch',type=int,default=8);p.add_argument('--size',type=int,default=512);p.add_argument('--high-size',type=int,default=640);p.add_argument('--lr',type=float,default=1e-4);p.add_argument('--seeds',nargs='+',type=int,default=[42,43,44]);p.add_argument('--fold-generators',nargs='*',default=['srnet','sd15']);p.add_argument('--random-init',action='store_true');p.add_argument('--no-amp',action='store_true');p.add_argument('--allow-cpu',action='store_true');p.add_argument('--skip-jpeg-eval',action='store_true');p.add_argument('--skip-logo',action='store_true');p.add_argument('--resume',action='store_true');a=p.parse_args()
    if min(a.epochs,a.batch)<1 or a.size<64 or a.high_size<a.size or a.size%32 or a.high_size%32 or a.lr<=0 or not a.seeds or len(set(a.seeds))!=len(a.seeds):p.error('invalid settings')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type=='cpu' and not a.allow_cpu:p.error('CUDA unavailable; activate original GPU environment')
    torch.set_num_threads(min(torch.get_num_threads(),4));out=P(a.out).resolve();out.mkdir(parents=True,exist_ok=a.resume);lock=out/'run_lock.json'; target=out.parent/(out.name+'_RESULTS_UPLOAD.zip');results={};failures={};scheduled=[];selection={};fatal=None;resume_guard=bool(a.resume and lock.exists());resume_verified=not resume_guard
    def save_progress():
        dump(out/'status.json',{'completed':len(results),'scheduled_so_far':len(scheduled),'failed':failures,'fatal':fatal,'selection':selection,'completed_keys':list(results),'scheduled_keys':scheduled,'note':'Validation development only; old test not scored.'})
        flat=[]
        for r in results.values():
            flat.append({k:v for k,v in r.items() if k not in ('overall','heldout_dev','jpeg','recipe')} | {'recipe':json.dumps(r['recipe'],sort_keys=True)} | r['overall'] | {'heldout_f1':(r['heldout_dev'] or {}).get('pixel_f1'),'heldout_recall':(r['heldout_dev'] or {}).get('image_tpr')} | {f'jpeg{q}_{k}':v for q,m in r['jpeg'].items() for k,v in m.items() if k in ('pixel_f1','image_tpr','image_fpr','image_auc')})
        write_csv(out/'comparison.csv',flat)
        stats=[]
        for name in sorted({r['name'] for r in results.values()}):
            rr=[r for r in results.values() if r['name']==name];row={'name':name,'seeds':','.join(str(r['seed']) for r in rr),'n_seeds':len(rr)}
            for k in ('pixel_f1','pixel_iou','image_auc','image_tpr','image_fpr'):
                vv=[r['overall'][k] for r in rr if r['overall'][k] is not None];row[k+'_mean']=mean(vv);row[k+'_sd']=float(np.std(vv,ddof=1)) if len(vv)>1 else None
            stats.append(row)
        write_csv(out/'seed_summary.csv',stats)
    def run(name,s,seed):
        k=f'{name}_seed{seed}';scheduled.append(k);d=out/k;d.mkdir(exist_ok=True)
        try:
            if (d/'summary.json').exists() and (d/'best.pt').exists():
                if not a.resume:raise RuntimeError('existing run; use --resume')
                r=json.loads((d/'summary.json').read_text());assert all(r[x]==v for x,v in s.items()) and r['seed']==seed and r['name']==name
                print('REUSE',k,flush=True)
            else:
                # Incomplete experiments restart from seed; completed runs are reused.
                for f in d.iterdir():
                    if f.is_file():f.unlink()
                print('START',k,s,flush=True);r=train_one(a,groups,device,name,s,seed,d)
            results[k]=r;return r
        except Exception as e:
            failures[k]=str(e);(d/'error.txt').write_text(traceback.format_exc());print('FAILED',k,str(e),flush=True);return None
        finally:
            gc.collect()
            if device.type=='cuda':torch.cuda.empty_cache()
            save_progress()
    try:
        rows=read_rows(a.manifest);groups={s:[r for r in rows if r['split']==s] for s in ('train','val','test')}
        if not all(groups.values()):raise ValueError('all three splits required')
        for s in ('train','val'):
            if not any(r['operation']=='clean' for r in groups[s]) or not any(r['operation']!='clean' for r in groups[s]):raise ValueError(s+' needs both classes')
        args={k:v for k,v in vars(a).items() if k not in ('out','resume','manifest')};cfg={'args':args,'manifest_sha256':sha(a.manifest),'source_hashes':{f:sha(P(__file__).parent/f) for f in ('model.py','run.py','ablation_model.py','full_cycle.py')},'torch':torch.__version__,'torchvision':torchvision.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name() if device.type=='cuda' else 'CPU','split_counts':{s:len(rs) for s,rs in groups.items()},'groups':{s:dict(Counter(r['generator']+' / '+r['operation'] for r in rs)) for s,rs in groups.items()}}
        if lock.exists():
            if json.loads(lock.read_text())!=cfg:raise ValueError('resume settings/source/manifest/environment mismatch; use new output directory')
        else:dump(lock,cfg)
        print('Auditing dataset decoded hashes and masks...',flush=True);aud=audit(rows,a.size)
        if a.resume and (out/'dataset_audit.json').exists() and json.loads((out/'dataset_audit.json').read_text()).get('decoded_dataset_digest')!=aud['decoded_dataset_digest']:raise ValueError('dataset content changed since prior audit; new run required')
        resume_verified=True
        dump(out/'dataset_audit.json',aud)
        if aud['cross_split_exact_duplicates'] or aud['invalid']:raise ValueError('dataset audit failed: see dataset_audit.json; no training allowed')
        s0=a.seeds[0];archs={x:spec(x) for x in CONFIGS};recipes={x:spec('A0',v) for x,v in RECIPES.items()};specs=archs|recipes
        for n,s in specs.items():run(n,s,s0)
        base=results.get(f'A0_seed{s0}')
        if base is None:raise RuntimeError('A0 baseline failed; selection blocked')
        def rank(names):return sorted([n for n in names if f'{n}_seed{s0}' in results],key=lambda n:(-results[f'{n}_seed{s0}']['overall']['pixel_f1'],n))
        ar=rank(archs);br=rank(recipes);selection.update(architecture_ranking=ar,recipe_ranking=br,criterion='first-seed macro forged validation pixel F1; ties by ID; exploratory')
        if ar and br and ar[0]!='A0':
            specs['C1']=spec(ar[0],RECIPES[br[0]]);selection['combined_from']=[ar[0],br[0]];run('C1',specs['C1'],s0)
        else:selection['combined_from']=None;selection['combined_note']='Skipped duplicate combination or no completed recipe.'
        ranking=rank(specs);finalists=['A0']+[n for n in ranking if n!='A0'][:2];selection.update(screen_ranking=ranking,repeat_finalists=finalists);dump(out/'selection.json',selection)
        for n in finalists:
            for seed in a.seeds[1:]:run(n,specs[n],seed)
        # Choose held-out development candidate before evaluating folds; use first-seed screen rank.
        if not a.skip_logo:
            candidate=next((n for n in ranking if n!='A0'),'A0');selection['logo_candidate']=candidate;selection['logo_folds']=a.fold_generators
            for fold in a.fold_generators:
                if fold not in {r['generator'] for r in groups['train']} or fold not in {r['generator'] for r in groups['val']}:
                    failures['fold_'+fold]='generator absent from train or validation';continue
                safe=''.join(c if c.isalnum() or c in '-_' else '_' for c in fold)
                for n in dict.fromkeys(['A0',candidate]):run('L_'+safe+'_'+n,spec(specs[n]['arch'],specs[n]['recipe'],fold),s0)
        dump(out/'selection.json',selection)
    except Exception as e:
        fatal=str(e)
        if resume_verified:(out/'fatal.txt').write_text(traceback.format_exc())
        print(traceback.format_exc(),flush=True)
    finally:
        if resume_verified:
            save_progress()
            with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
                for f in sorted(out.rglob('*')):
                    if f.is_file() and f.suffix in ('.json','.csv','.txt'):z.write(f,f.relative_to(out))
            print('UPLOAD THIS:',target,flush=True)
        else:print('Resume refused; prior results preserved.',flush=True)
    return int(bool(fatal or failures))
if __name__=='__main__':raise SystemExit(main())
