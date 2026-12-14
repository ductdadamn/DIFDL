"""MEF paired data pilot: matched-budget S0/S3, original validation only for selection.
Run via GPU queue; no test pixel access.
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
    rs=collect_stats(m,loader(rows['pilot_val'],a,device,20261210),device,[pt]); det,flat=detail(rs,0,it);dump(d/'pilot_val_descriptive.json',det);write_csv(d/'pilot_val_per_image.csv',flat)
    result={**config,'best_epoch':best_epoch,'pixel_threshold':pt,'image_threshold':it,'metrics':report}
    dump(d/'summary.json',result);return result

EXPECTED_SOURCES = {'scripts/run_mef_v2_phase2.py': '47b20f5c8e43f9fc51c286db0c5bc18d7c0e6ab1788d0f80ad6caae226b8571c', 'scripts/mef_v2_phase2_model.py': '7f9d33573ad15371c34f8dadb490f4d9f0e121afe32ac2fd5d58e576343a1b88', 'MEF_FULL_CYCLE/model.py': '611f705e3a05521505b1311ec89678bb95b7c3d5df302baf2c7e10550087ad1b', 'MEF_FULL_CYCLE/run.py': 'e6a13580731a9921909c9c1568e316e2c717bc7410478060131624d6650af14d', 'MEF_FULL_CYCLE/ablation_model.py': 'ca02f694f99d7e32fa75402673bc6a970eae3eaf7c463654b4e80cfc60e42f70', 'MEF_FULL_CYCLE/full_cycle.py': 'c7ea02fe7049513c511e749ee6103dd0cbe4816b3821dba6d98db2fd6c5e6045'}
BASE_MANIFEST_SHA = 'ba2ce30f79740642624caee6ec2eaf9749cd48df3f3439c05cda66b4879826a9'
PILOT_MANIFEST_SHA = '712f166bbe1b241639f4eb665b0bd6063134b758264db8630d0c2f7f514faf7a'
PILOT_CHECKSUM_SHA = '9650d5cd3d456f031e71021b18df1ac89bbe039ee099b9df32826376b271cf83'
PROTECTED = frozenset(['x00016469619', 'x00016469620', 'x00016469669', 'x00016469676', 'x51005230616', 'x51005230657', 'x51005268275', 'x51005268408', 'x51005288570', 'x51005337872', 'x51005337877', 'x51005361883', 'x51005361898', 'x51005433514', 'x51005433533', 'x51005433543', 'x51005433552', 'x51005433556', 'x51005442366', 'x51005442382', 'x51005442397', 'x51005447839', 'x51005447842', 'x51005447848', 'x51005447851', 'x51005447860', 'x51005453729', 'x51005568829', 'x51005568866', 'x51005568884', 'x51005568911', 'x51005568914', 'x51005577191', 'x51005577192', 'x51005587267', 'x51005605286', 'x51005605295', 'x51005621482', 'x51005663277', 'x51005675095', 'x51005675099', 'x51005676534', 'x51005676537', 'x51005676544', 'x51005676545', 'x51005677331', 'x51005677337', 'x510056849111', 'x51005685355', 'x51005705727', 'x51005705729', 'x51005711402', 'x51005711453', 'x51005712017', 'x51005719864', 'x51005719905', 'x51005719912', 'x51005724554', 'x51005724627', 'x51005745190', 'x51005745213', 'x51005745298', 'x51005746206', 'x51005749895', 'x51005757220', 'x51005757233', 'x51005757248', 'x51005757324', 'x51005764161', 'x51005806685', 'x51006008073', 'x51006008082', 'x51006008089', 'x51006008105', 'x51006008206', 'x51006327960', 'x51006328919', 'x51006329183', 'x51006329388', 'x51006334741', 'x51006335552', 'x51006335818', 'x51006349086', 'x51006350737', 'x51006387737', 'x51006387932', 'x51006388065', 'x51006388069', 'x51006389963', 'x51006392122', 'x51006401723', 'x51006401977', 'x51006414512', 'x51006414519', 'x51006414532', 'x51006414533', 'x51006414599', 'x51006414638', 'x51006414671', 'x51006414680', 'x51006414712', 'x51006414715', 'x51006414720', 'x51006438346', 'x51006466062', 'x51006502531', 'x51006502540', 'x51006555570', 'x51006555784', 'x51006555818', 'x51006556591', 'x51006556603', 'x51006556604', 'x51006556610', 'x51006556648', 'x51006556650', 'x51006556806', 'x51006556808', 'x51006556810', 'x51006556812', 'x51006556827', 'x51006556828', 'x51006556829', 'x51006556830', 'x51006556838', 'x51006556840', 'x51006556841', 'x51006556865', 'x51006557184', 'x51006557188', 'x51006557507', 'x51006557508', 'x51006619342', 'x51006619345', 'x51006619507', 'x51006619561', 'x51006619764', 'x51006619780', 'x51006619784', 'x51006619863', 'x51006619869', 'x51006620182', 'x51006620189', 'x51006620190', 'x51006620191', 'x51006647933', 'x51006713996', 'x51006714065', 'x51006828200', 'x51006857126', 'x51006913019', 'x51006913031', 'x51006913061', 'x51006913074', 'x51007103597', 'x51007103702', 'x51007231364', 'x51007231370', 'x51007339098', 'x51007339116', 'x51007339118', 'x51007339125', 'x51007339127', 'x51007339132', 'x51007339161', 'x51007339165', 'x51007339638', 'x51007339639', 'x51007339642', 'x51007339648', 'x51007339653', 'x51007579714', 'x51007843145', 'x51007846270', 'x51007846282', 'x51007846326', 'x51007846366', 'x51007846371', 'x51007846393', 'x51007846398', 'x51007846403', 'x51007846410', 'x51008042791', 'x51008099043', 'x51008099046', 'x51008099073', 'x51008099088', 'x51008114216', 'x51008114217', 'x51008114266', 'x51008123450', 'x51008142005', 'x51008142058', 'x51008142059', 'x51008145504', 'x51008145505', 'x51008164991', 'x51009008091'])

def check_sources():
    for rel,digest in EXPECTED_SOURCES.items():
        if sha(ROOT/rel)!=digest:raise ValueError('Phase 2 source changed: '+rel)

def selection(base,pilot):
    tr=[r for r in base if r['split']=='train']; va=[r for r in base if r['split']=='val']
    ex=[r for r in pilot if r['split']=='train'];pv=[r for r in pilot if r['split']=='val']
    if (len(tr),len(va),len(ex),len(pv))!=(3498,755,128,8):raise ValueError('Unexpected row counts')
    # fixed substitution for both architectures, never based on test performance
    rng=random.Random(42); out=list(tr); removed=[]
    for op in ['replacement','clean']:
        candidates=[i for i,r in enumerate(tr) if r['operation']==op]
        incoming=[r for r in ex if r['operation']==op]
        if len(incoming)!=64:raise ValueError('Unexpected pilot class count')
        for i,r in zip(sorted(rng.sample(candidates,64)),incoming):
            removed.append({'old':key(tr[i]),'new':key(r),'operation':op});out[i]=r
    if Counter(r['operation'] for r in tr)!=Counter(r['operation'] for r in out):raise ValueError('Operation balance changed')
    return {'train':out,'val':va,'pilot_val':pv},removed

def prepare_groups(a):
    check_sources()
    if sha(a.manifest)!=BASE_MANIFEST_SHA:raise ValueError('Original manifest SHA differs from Phase 2')
    # read_rows checks file existence, but does not open any images.
    base=read_rows(a.manifest); root=Path(a.pilot_root).resolve();mp=root/'manifest.csv';cp=root/'checksums.csv'
    if sha(mp)!=PILOT_MANIFEST_SHA or sha(cp)!=PILOT_CHECKSUM_SHA:raise ValueError('Pilot manifest/checksums differ from audited report')
    pilot=read_rows(mp)
    with cp.open(newline='',encoding='utf-8-sig') as f:checks=list(csv.DictReader(f))
    expected={Path(r[k]).resolve() for r in pilot for k in ['image','mask'] if r[k]}
    seen=set()
    for r in checks:
        p=(root/r['path']).resolve()
        if not p.is_relative_to(root) or p in seen or sha(p)!=r['sha256']:raise ValueError('Pilot checksum/path mismatch')
        seen.add(p)
    if len(seen)!=204 or seen!=expected:raise ValueError('Pilot file inventory mismatch')
    old={r['source_id'].casefold() for r in base}; test={r['source_id'].casefold() for r in base if r['split']=='test'}
    if len(PROTECTED)!=198 or not test or not test<=PROTECTED:raise ValueError('Unexpected protected IDs')
    for r in base+pilot:
        if r['split']!='test' and r['source_id'].casefold() in PROTECTED:raise ValueError('Protected source in development')
    from collections import defaultdict
    grouped=defaultdict(list)
    for r in pilot:
        if not r['source_id'].startswith('cord:') or r['source_id'].casefold() in old or r['split'] not in ['train','val'] or (r['operation'],r['generator']) not in [('replacement','ideogram'),('clean','clean')]:raise ValueError('Unsafe pilot row')
        grouped[r['source_id']].append(r)
    if len(grouped)!=68 or any(len(v)!=2 or {r['operation'] for r in v}!={'replacement','clean'} or len({r['split'] for r in v})!=1 for v in grouped.values()):raise ValueError('Invalid pairs')
    # Include all original development images, including removed rows, in duplicate check.
    aud=audit([r for r in base if r['split']!='test']+pilot,a.size)
    if aud['invalid'] or aud['cross_split_exact_duplicates'] or aud['decoded_exact_duplicates_within_or_across_by_later_split']:raise ValueError('Development pixel audit failed: '+json.dumps(aud))
    groups,removed=selection(base,pilot)
    return groups,removed,aud

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',required=True);p.add_argument('--pilot-root',required=True);p.add_argument('--out',default='runs/mef_v2_paired_data');p.add_argument('--arms',nargs='+',choices=['S0','S3'],default=['S0','S3']);p.add_argument('--seeds',nargs='+',type=int,default=[42]);p.add_argument('--epochs',type=int,default=25);p.add_argument('--batch',type=int,default=8);p.add_argument('--size',type=int,default=512);p.add_argument('--lr',type=float,default=1e-4);p.add_argument('--stop-hour',type=int,default=17);p.add_argument('--max-epochs-this-run',type=int);p.add_argument('--random-init',action='store_true');p.add_argument('--no-amp',action='store_true');p.add_argument('--allow-cpu',action='store_true');p.add_argument('--check-only',action='store_true');p.add_argument('--resume',action='store_true');p.add_argument('--access-cleared',action='store_true',help='Confirm authorized access and shared server use');a=p.parse_args()
    if not a.access_cleared:p.error('Dataset permission must be confirmed first')
    if (a.epochs,a.batch,a.size,a.lr,a.seeds)!=(25,8,512,1e-4,[42]) or a.random_init or a.no_amp or a.allow_cpu or not 1<=a.stop_hour<=17 or len(set(a.arms))!=len(a.arms) or (a.max_epochs_this_run is not None and a.max_epochs_this_run<1):p.error('Use original Phase 2 configuration')
    groups,removed,aud=prepare_groups(a)
    print('DATA CHECK:',json.dumps({'splits':{s:len(v) for s,v in groups.items()},'coverage':{s:dict(Counter(r['generator']+' / '+r['operation'] for r in v)) for s,v in groups.items()},'digest':aud['decoded_dataset_digest'],'removed':len(removed),'test_pixels_read':False}),flush=True)
    if a.check_only:return 0
    device=torch.device('cuda' if torch.cuda.is_available() and not a.allow_cpu else 'cpu')
    if device.type!='cuda' and not a.allow_cpu:p.error('CUDA unavailable')
    torch.set_num_threads(min(torch.get_num_threads(),4));a.used=0
    out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=a.resume)
    lock={'args':{k:v for k,v in vars(a).items() if k not in ('out','resume','manifest','pilot_root','check_only','used','max_epochs_this_run')},'manifest_sha256':sha(a.manifest),'pilot_manifest_sha256':PILOT_MANIFEST_SHA,'pilot_checksums_sha256':PILOT_CHECKSUM_SHA,'substitution':removed,'dataset_digest':aud['decoded_dataset_digest'],'sources':{str(f.relative_to(ROOT)):sha(f) for f in [Path(__file__).resolve(),Path(__file__).with_name('mef_v2_phase2_model.py'),*[BASE/n for n in ['model.py','run.py','ablation_model.py','full_cycle.py']]]},'torch':torch.__version__,'torchvision':torchvision.__version__,'device':torch.cuda.get_device_name() if device.type=='cuda' else 'CPU'}
    lp=out/'lock.json'
    if lp.exists():
        if json.loads(lp.read_text())!=lock:raise ValueError('resume lock mismatch: use new output; previous results preserved')
    elif a.resume and any(out.iterdir()):raise ValueError('resume without lock refused')
    else:dump(lp,lock)
    dump(out/'dataset_audit.json',aud);dump(out/'training_selection.json',removed)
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
        dump(out/'status.json',{'completed':[f"{r['name']}_seed{r['seed']}" for r in completed],'scheduled':pending,'error':error,'all_done':len(completed)==len(pending) and error is None,'note':'Receipt development validation only; frozen clean thresholds applied to shifts. Paired pilot is a joint data change, not isolated generator or manipulation effect. Pilot validation descriptive only; no test pixels read.'})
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
