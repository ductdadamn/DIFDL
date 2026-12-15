"""Development-only selective generalization: G2/G3/G4, two matched seeds.
Reuse frozen G0/G1 results from job 0021; never score group test or CORD.
"""
import argparse,csv,gc,hashlib,json,random
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader
import run_mef_v3_gate as gate
import run_mef_v2_phase2 as p2
import run_mef_v2_paired_data as paired
from mef_v3_selective_model import SelectiveNet
from full_cycle import audit,sha,dump,write_csv,key
from run import read_rows,prepare
BASE_MODEL=p2.Phase2Net
ARMS=('G2','G3','G4');SEEDS=(42,43)
SHIFTS=gate.OLD_SHIFTS+gate.NEW_SHIFTS
RECIPES={'G2':{'augmentation':'color_only_p50','visual_view':'raw'},'G3':{'augmentation':'whole_image_photometric_p25','visual_view':'raw'},'G4':{'augmentation':'multi','visual_view':'valid_channel_gain_normalized'}}
BASE_DIGEST='749dcaaa52df89a61d71585b78dbad94ad8dfd3f5cc4ebb9beb05a6721d52846'
GATE_SHA='2cfc353db8d0f65ce57f83a469889ac4844c330192d773376a0487846ba75b59'
PAIRED_SHA='853ea0fc407dcf61b3787fe0e7a76eb9c9242e1090ded32c8a6891e820ffe3f8'

def color_only(im,rng):
    ar=np.asarray(im,dtype=np.float32)/255.
    rgb=np.array([rng.uniform(.92,1.08) for _ in range(3)],np.float32)
    return Image.fromarray(np.rint(np.clip(ar*rgb,0,1)*255).astype(np.uint8),'RGB')

class Data(p2.ReceiptData):
    def __init__(self,rows,size,mode,seed,shift,arm):
        super().__init__(rows,size,mode,seed,shift);self.arm=arm
    def __getitem__(self,i):
        r=self.rows[i];rng=random.Random(self.seed*1000003+i)
        with Image.open(r['image']) as f:im=f.convert('RGB')
        if r['mask']:
            with Image.open(r['mask']) as f:mask=f.convert('L')
        else:mask=None
        mode=self.shift
        if self.mode!='none' and rng.random()<.5:
            mode='randomjpeg' if self.mode=='jpeg' else rng.choice(['randomjpeg','randomjpeg','doublejpeg','resize','blur','noise','tone'])
        photo_rng=random.Random(self.seed*7919+i*104729+62857)
        if self.arm=='G2' and photo_rng.random()<.5:im=color_only(im,photo_rng)
        if self.arm=='G3' and photo_rng.random()<.25:im=gate.photometric(im,'train',photo_rng)
        im=gate.photometric(im,mode,photo_rng) if mode in gate.NEW_SHIFTS else gate.BASE_DEGRADE(im,mode,rng)
        x,y,v,_=prepare(im,mask,self.size)
        if bool(y.any())!=(r['operation']!='clean'):raise ValueError('invalid mask '+key(r))
        return x,y,v,i

def loader(rows,a,device,seed,mode='none',shift='clean',train=False):
    # G4 and every evaluation use identical input pixels to G0.
    if not train or a.arm=='G4':return gate.loader(rows,a,device,seed,mode,shift,train)
    ds=Data(rows,a.size,mode,seed,shift,a.arm)
    return DataLoader(ds,batch_size=a.batch,shuffle=train,generator=torch.Generator().manual_seed(seed),num_workers=0,pin_memory=device.type=='cuda',drop_last=train and len(rows)%a.batch==1)

def configure(a):
    p2.ARMS.update({n:(False,False,False) for n in ARMS})
    p2.SHIFTS=SHIFTS;p2.loader=loader
    p2.Phase2Net=SelectiveNet if a.arm=='G4' else BASE_MODEL

def flatten(r):
    row={k:v for k,v in r.items() if k!='metrics'}
    for shift,m in r['metrics'].items():
        for k in ('pixel_f1','pixel_iou','image_auc','image_ap','image_tpr','image_fpr','clean_pixel_fpr'):row[shift+'_'+k]=m[k]
    row['old_robust_f1']=float(np.mean([r['metrics'][s]['pixel_f1'] for s in gate.OLD_SHIFTS if s!='clean']))
    row['new_photo_f1']=float(np.mean([r['metrics'][s]['pixel_f1'] for s in gate.NEW_SHIFTS]));return row

def read_baselines(root):
    expected=json.loads((Path(__file__).resolve().parents[1]/'results_mef'/'v3_gate_baseline_hashes.json').read_text())
    for rel,h in expected.items():
        if sha(root/rel)!=h:raise RuntimeError('Frozen baseline mismatch: '+rel)
    return [json.loads((root/f'{arm}_seed{seed}'/'summary.json').read_text()) for seed in SEEDS for arm in ('G0','G1')]

def per_image(root,arm,seed,shift):
    with (root/f'{arm}_seed{seed}'/(shift+'_per_image.csv')).open(newline='') as f:rows=list(csv.DictReader(f))
    result={r['id']:r for r in rows}
    if len(result)!=755 or len(rows)!=755:raise RuntimeError('unexpected validation records')
    return result

def differences(out,old,completed):
    # Average paired seed differences only when both seeds complete. Cluster by source.
    done={(r['name'],r['seed']) for r in completed};output=[]
    for arm in ARMS:
        if not all((arm,s) in done for s in SEEDS):continue
        for category,shifts in [('standard',('clean',)),('old_robust',gate.OLD_SHIFTS[1:]),('photo',gate.NEW_SHIFTS)]:
            delta={};src={}
            for seed in SEEDS:
                for shift in shifts:
                    a,b=per_image(out,arm,seed,shift),per_image(old,'G0',seed,shift)
                    if a.keys()!=b.keys():raise RuntimeError('paired IDs mismatch')
                    for k,r in a.items():
                        t=b[k]
                        if any(r[field]!=t[field] for field in ('source','positive','area','pixels','generator','operation')):raise RuntimeError('paired metadata mismatch')
                        if r['positive']=='True':
                            if k in src and src[k]!=r['source']:raise RuntimeError('source changed')
                            src[k]=r['source'];delta.setdefault(k,[]).append(float(r['pixel_f1'])-float(t['pixel_f1']))
            if len(delta)!=555 or any(len(v)!=2*len(shifts) for v in delta.values()):raise RuntimeError('positive coverage mismatch')
            grouped={}
            for k,v in delta.items():grouped.setdefault(src[k],[]).append(float(np.mean(v)))
            ss=sorted(grouped);sums=np.array([sum(grouped[s]) for s in ss]);nums=np.array([len(grouped[s]) for s in ss]);rng=np.random.default_rng(42);idx=rng.integers(0,len(ss),size=(10000,len(ss)));draw=sums[idx].sum(1)/nums[idx].sum(1)
            output.append(dict(arm=arm,baseline='G0',category=category,n_images=len(delta),n_sources=len(ss),delta_f1=float(sums.sum()/nums.sum()),ci_low=float(np.quantile(draw,.025)),ci_high=float(np.quantile(draw,.975)),note='Conditional on two trained seeds; validation only'))
    if output:write_csv(out/'paired_diffs.csv',output)

def operating_points(out,old,completed,baselines):
    # Descriptive validation ROC operating points. Not thresholds for test/deployment.
    from sklearn.metrics import roc_curve
    rows=[]
    for r in baselines+completed:
        root=old if r['name'] in ('G0','G1') else out
        for shift in SHIFTS:
            records=list(per_image(root,r['name'],r['seed'],shift).values())
            y=np.array([x['positive']=='True' for x in records]);scores=np.array([float(x['score']) for x in records])
            fpr,tpr,_=roc_curve(y,scores,drop_intermediate=False)
            rows.append(dict(arm=r['name'],seed=r['seed'],shift=shift,fpr_at_recall95=float(fpr[tpr>=.95].min()),recall_at_fpr05=float(tpr[fpr<=.05].max()),note='Descriptive validation ROC only; not an operational calibration'))
    write_csv(out/'validation_operating_points.csv',rows)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--manifest',required=True);ap.add_argument('--baseline-root',default='runs/mef_v3_gate');ap.add_argument('--out',default='runs/mef_v3_selective');ap.add_argument('--resume',action='store_true');ap.add_argument('--stop-hour',type=int,default=17);ap.add_argument('--max-epochs-this-run',type=int);a=ap.parse_args()
    if not 1<=a.stop_hour<=17 or (a.max_epochs_this_run is not None and a.max_epochs_this_run<1):ap.error('invalid time budget')
    paired.check_sources()
    if sha(gate.__file__)!=GATE_SHA or sha(paired.__file__)!=PAIRED_SHA or sha(a.manifest)!=paired.BASE_MANIFEST_SHA:raise RuntimeError('source/manifest mismatch')
    old=Path(a.baseline_root).resolve();baselines=read_baselines(old)
    rows=read_rows(a.manifest);groups={s:[r for r in rows if r['split']==s] for s in ('train','val')};dev=groups['train']+groups['val']
    if [len(groups[s]) for s in ('train','val')]!=[3498,755] or any(r['source_id'].casefold() in paired.PROTECTED for r in dev):raise RuntimeError('development population mismatch')
    aud=audit(dev,512)
    if aud['invalid'] or aud['cross_split_exact_duplicates'] or aud['decoded_exact_duplicates_within_or_across_by_later_split'] or aud['decoded_dataset_digest']!=BASE_DIGEST:raise RuntimeError('development audit/digest failed')
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    device=torch.device('cuda');torch.set_num_threads(min(torch.get_num_threads(),4));a.epochs=25;a.batch=8;a.size=512;a.lr=1e-4;a.random_init=False;a.no_amp=False;a.used=0
    out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=a.resume)
    lock=dict(source=sha(__file__),model=sha(Path(__file__).with_name('mef_v3_selective_model.py')),gate=GATE_SHA,paired=PAIRED_SHA,base_sources=paired.EXPECTED_SOURCES,baseline_hash=sha(Path(__file__).resolve().parents[1]/'results_mef'/'v3_gate_baseline_hashes.json'),baseline_root=str(old),manifest=sha(a.manifest),digest=BASE_DIGEST,seeds=list(SEEDS),arms=list(ARMS),recipes=RECIPES,torch=torch.__version__,torchvision=p2.torchvision.__version__,device=torch.cuda.get_device_name(),stop_hour=a.stop_hour)
    lp=out/'lock.json'
    if lp.exists():
        if json.loads(lp.read_text())!=lock:raise RuntimeError('resume lock mismatch')
    elif any(out.iterdir()):raise RuntimeError('nonempty unlocked output')
    else:dump(lp,lock)
    dump(out/'dataset_audit.json',aud);dump(out/'baseline_summaries.json',baselines)
    scheduled=[f'{arm}_seed{s}' for s in SEEDS for arm in ARMS];completed=[]
    def progress(err=None):
        write_csv(out/'comparison.csv',[flatten(r) for r in baselines+completed]);dump(out/'status.json',dict(completed=[f"{r['name']}_seed{r['seed']}" for r in completed],scheduled=scheduled,all_done=len(completed)==len(scheduled) and err is None,error=err,note='Development only; original clean checkpoint selection. Photometric conditions reused for targeted development, not independent final test.'))
        p2.pack(out)
    try:
        for label in scheduled:
            s=out/label/'summary.json'
            if s.exists():
                r=json.loads(s.read_text());recipe=RECIPES[r['name']]
                # train_arm saves its summary before the wrapper adds recipe fields.
                # Recover that narrow interruption window only with the locked recipe and complete history.
                if json.loads((s.parent/'recipe.json').read_text())!=recipe or r['epochs']!=25 or len(json.loads((s.parent/'history.json').read_text()))!=25 or set(r['metrics'])!=set(SHIFTS):raise RuntimeError('incomplete summary '+label)
                if any(k in r and r[k]!=v for k,v in recipe.items() if k!='augmentation'):raise RuntimeError('inconsistent summary '+label)
                if r['augmentation'] not in ('multi',recipe['augmentation']):raise RuntimeError('inconsistent augmentation '+label)
                r.update(recipe);dump(s,r);completed.append(r)
        for seed in SEEDS:
            for arm in ARMS:
                a.arm=arm;d=out/f'{arm}_seed{seed}'
                if (d/'summary.json').exists():continue
                if not p2.check_budget(a):progress();return 75
                configure(a);d.mkdir(exist_ok=True);dump(d/'recipe.json',RECIPES[arm]);r=p2.train_arm(a,groups,device,arm,seed,d)
                gc.collect();torch.cuda.empty_cache()
                if r is None:progress();return 75
                r.update(RECIPES[arm]);dump(d/'summary.json',r);completed.append(r);progress()
        differences(out,old,completed)
        operating_points(out,old,completed,baselines)
    except Exception as exc:progress(repr(exc));raise
    progress();return 0
if __name__=='__main__':raise SystemExit(main())
