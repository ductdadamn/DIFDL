"""Complete the G0/G3/G4/G5 factorial using frozen development controls.
G5 = exact G3 training loader + exact G4 architecture; two seeds, no test decoding.
"""
import argparse, gc, json
from pathlib import Path
import numpy as np
import torch
import run_mef_v3_selective as sel
from full_cycle import audit, sha, dump, write_csv
from run import read_rows
p2=sel.p2; gate=sel.gate; paired=sel.paired
ROOT=Path(__file__).resolve().parents[1]
FROZEN=ROOT/'results_mef'/'v3_selective_baseline_hashes.json'
RECIPE={'augmentation':'whole_image_photometric_p25','visual_view':'valid_channel_gain_normalized'}
SEEDS=sel.SEEDS; SHIFTS=sel.SHIFTS

def check_sources():
    paired.check_sources()
    expected={'scripts/run_mef_v3_gate.py':sel.GATE_SHA,'scripts/run_mef_v2_paired_data.py':sel.PAIRED_SHA,
              'scripts/run_mef_v3_selective.py':'ef4211e97adff7a265400ae3f816981a42c34e7de023095a3bde310b027db53a',
              'scripts/mef_v3_selective_model.py':'be5d02daad17edaf4c788f50376f23d97c0991f7adbfcb7806a411fd6b355402'}
    for path,h in expected.items():
        if sha(ROOT/path)!=h:raise RuntimeError('source mismatch '+path)
    return expected

def loader(rows,a,device,seed,mode='none',shift='clean',train=False):
    # Pass a separate namespace so the caller's G5 identity never changes.
    from types import SimpleNamespace
    g3=SimpleNamespace(**vars(a));g3.arm='G3'
    return sel.loader(rows,g3,device,seed,mode,shift,train)

def frozen_controls(old,selective):
    base=sel.read_baselines(old)
    hashes=json.loads(FROZEN.read_text())
    for rel,h in hashes.items():
        if sha(selective/rel)!=h:raise RuntimeError('selective baseline mismatch '+rel)
    status=json.loads((selective/'status.json').read_text())
    if not status['all_done'] or status['error'] is not None:raise RuntimeError('incomplete selective controls')
    for seed in SEEDS:
        for arm in ('G2','G3','G4'):
            r=json.loads((selective/f'{arm}_seed{seed}'/'summary.json').read_text())
            if r['name']!=arm or r['seed']!=seed or r['epochs']!=25 or set(r['metrics'])!=set(SHIFTS):raise RuntimeError('invalid frozen summary')
            base.append(r)
    return base

CONTRASTS={
 'architecture_original_training':{'G4':1,'G0':-1},
 'architecture_diverse_training':{'G5':1,'G3':-1},
 'augmentation_original_architecture':{'G3':1,'G0':-1},
 'augmentation_selective_architecture':{'G5':1,'G4':-1},
 'interaction':{'G5':1,'G4':-1,'G3':-1,'G0':1},
 'combined_vs_original':{'G5':1,'G0':-1}}

def factorial(out,old,selective,completed):
    if {(r['name'],r['seed']) for r in completed}!={('G5',s) for s in SEEDS}:return
    roots={'G0':old,'G3':selective,'G4':selective,'G5':out};result=[]
    for category,shifts in [('standard',('clean',)),('old_robust',gate.OLD_SHIFTS[1:]),('photo',gate.NEW_SHIFTS)]:
        seed_values={};src={}
        for seed in SEEDS:
            vals={arm:{} for arm in roots}
            for shift in shifts:
                records={arm:sel.per_image(root,arm,seed,shift) for arm,root in roots.items()}
                ref=records['G0']
                if any(x.keys()!=ref.keys() for x in records.values()):raise RuntimeError('factorial sample mismatch')
                for k,r in ref.items():
                    for arm,rr in records.items():
                        t=rr[k]
                        if any(r[f]!=t[f] for f in ('source','positive','area','pixels','generator','operation')):raise RuntimeError('factorial metadata mismatch')
                        if r['positive']=='True':vals[arm].setdefault(k,[]).append(float(t['pixel_f1']))
                    if r['positive']=='True':
                        if k in src and src[k]!=r['source']:raise RuntimeError('source mismatch')
                        src[k]=r['source']
            if any(len(v)!=555 or any(len(x)!=len(shifts) for x in v.values()) for v in vals.values()):raise RuntimeError('factorial positive coverage mismatch')
            seed_values[seed]={arm:{k:float(np.mean(v)) for k,v in vv.items()} for arm,vv in vals.items()}
        for name,weights in CONTRASTS.items():
            by_seed={s:{k:sum(w*seed_values[s][arm][k] for arm,w in weights.items()) for k in src} for s in SEEDS}
            groups={}
            for k,g in src.items():groups.setdefault(g,[]).append(float(np.mean([by_seed[s][k] for s in SEEDS])))
            sums=np.array([sum(groups[g]) for g in sorted(groups)]);nums=np.array([len(groups[g]) for g in sorted(groups)])
            idx=np.random.default_rng(42).integers(0,len(groups),size=(10000,len(groups)));draw=sums[idx].sum(1)/nums[idx].sum(1)
            result.append(dict(category=category,contrast=name,seed42=float(np.mean(list(by_seed[42].values()))),seed43=float(np.mean(list(by_seed[43].values()))),delta_f1=float(sums.sum()/nums.sum()),ci_low=float(np.quantile(draw,.025)),ci_high=float(np.quantile(draw,.975)),n_images=len(src),n_sources=len(groups),note='Development only; source-cluster uncertainty conditional on two seeds'))
    write_csv(out/'factorial_diffs.csv',result)

def operating_points(out,old,selective,controls,completed):
    from sklearn.metrics import roc_curve
    results=[]
    for r in controls+completed:
        root=old if r['name'] in ('G0','G1') else out if r['name']=='G5' else selective
        for shift in SHIFTS:
            records=list(sel.per_image(root,r['name'],r['seed'],shift).values());y=np.array([x['positive']=='True' for x in records]);scores=np.array([float(x['score']) for x in records]);fpr,tpr,_=roc_curve(y,scores,drop_intermediate=False)
            results.append(dict(arm=r['name'],seed=r['seed'],shift=shift,fpr_at_recall95=float(fpr[tpr>=.95].min()),recall_at_fpr05=float(tpr[fpr<=.05].max()),note='Descriptive development ROC; not deployment thresholds'))
    write_csv(out/'validation_operating_points.csv',results)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--manifest',required=True);ap.add_argument('--baseline-root',default='runs/mef_v3_gate');ap.add_argument('--selective-root',default='runs/mef_v3_selective');ap.add_argument('--out',default='runs/mef_v3_factorial');ap.add_argument('--resume',action='store_true');ap.add_argument('--stop-hour',type=int,default=17);ap.add_argument('--max-epochs-this-run',type=int);a=ap.parse_args()
    if not 1<=a.stop_hour<=17 or (a.max_epochs_this_run is not None and a.max_epochs_this_run<1):ap.error('invalid time budget')
    sources=check_sources()
    if sha(a.manifest)!=paired.BASE_MANIFEST_SHA:raise RuntimeError('manifest mismatch')
    old=Path(a.baseline_root).resolve();selective=Path(a.selective_root).resolve();controls=frozen_controls(old,selective)
    rows=read_rows(a.manifest);groups={s:[r for r in rows if r['split']==s] for s in ('train','val')};dev=groups['train']+groups['val']
    if [len(groups[s]) for s in ('train','val')]!=[3498,755] or any(r['source_id'].casefold() in paired.PROTECTED for r in dev):raise RuntimeError('development population mismatch')
    aud=audit(dev,512)
    if aud['invalid'] or aud['cross_split_exact_duplicates'] or aud['decoded_exact_duplicates_within_or_across_by_later_split'] or aud['decoded_dataset_digest']!=sel.BASE_DIGEST:raise RuntimeError('development audit/digest failed')
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    device=torch.device('cuda');torch.set_num_threads(min(torch.get_num_threads(),4));a.epochs=25;a.batch=8;a.size=512;a.lr=1e-4;a.random_init=False;a.no_amp=False;a.used=0;a.arm='G5'
    out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=a.resume)
    lock=dict(source=sha(__file__),sources=sources,base_sources=paired.EXPECTED_SOURCES,baseline_hash=sha(ROOT/'results_mef'/'v3_gate_baseline_hashes.json'),selective_hash=sha(FROZEN),baseline_root=str(old),selective_root=str(selective),manifest=sha(a.manifest),digest=sel.BASE_DIGEST,seeds=list(SEEDS),recipe=RECIPE,torch=torch.__version__,torchvision=p2.torchvision.__version__,device=torch.cuda.get_device_name(),stop_hour=a.stop_hour)
    lp=out/'lock.json'
    if lp.exists():
        if json.loads(lp.read_text())!=lock:raise RuntimeError('resume lock mismatch')
    elif any(out.iterdir()):raise RuntimeError('nonempty unlocked output')
    else:dump(lp,lock)
    dump(out/'dataset_audit.json',aud);dump(out/'baseline_summaries.json',controls)
    p2.ARMS['G5']=(False,False,False);p2.SHIFTS=SHIFTS;p2.loader=loader;p2.Phase2Net=sel.SelectiveNet
    completed=[];scheduled=[f'G5_seed{s}' for s in SEEDS]
    def progress(err=None):
        write_csv(out/'comparison.csv',[sel.flatten(r) for r in controls+completed]);dump(out/'status.json',dict(completed=[f"{r['name']}_seed{r['seed']}" for r in completed],scheduled=scheduled,all_done=len(completed)==2 and err is None and (out/'factorial_diffs.csv').is_file() and (out/'validation_operating_points.csv').is_file(),error=err,note='Development only. No reserved test scoring; factorial effects conditional on seeds and development sources.'))
        p2.pack(out)
    try:
        for seed in SEEDS:
            d=out/f'G5_seed{seed}';s=d/'summary.json'
            if s.exists():
                r=json.loads(s.read_text())
                if r['name']!='G5' or r['seed']!=seed or r['epochs']!=25 or len(json.loads((d/'history.json').read_text()))!=25 or set(r['metrics'])!=set(SHIFTS) or json.loads((d/'recipe.json').read_text())!=RECIPE:raise RuntimeError('incomplete summary '+str(d))
                if r['augmentation'] not in ('multi',RECIPE['augmentation']) or ('visual_view' in r and r['visual_view']!=RECIPE['visual_view']):raise RuntimeError('inconsistent recipe')
                r.update(RECIPE);dump(s,r);completed.append(r);continue
            if not p2.check_budget(a):progress();return 75
            d.mkdir(exist_ok=True);dump(d/'recipe.json',RECIPE);r=p2.train_arm(a,groups,device,'G5',seed,d);gc.collect();torch.cuda.empty_cache()
            if r is None:progress();return 75
            r.update(RECIPE);dump(s,r);completed.append(r);progress()
        factorial(out,old,selective,completed);operating_points(out,old,selective,controls,completed)
    except Exception as exc:progress(repr(exc));raise
    progress();return 0
if __name__=='__main__':raise SystemExit(main())
