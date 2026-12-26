"""Read-only reuse of official results; resumable photo inference; paired source bootstrap."""
import csv,json,sys,os,subprocess,zipfile,hashlib
from pathlib import Path
from datetime import datetime
import numpy as np
from PIL import Image
import mef_v4_official_runner as b
R=Path.cwd(); O=R/'runs/mef_v4_final_campaign'; D=R/'runs/mef_photo_test_v1/data'; T=R/'runs/team_photo_final'; O.mkdir(parents=True,exist_ok=True)
def compare(a,c,dest):
 rows=b.read(a)+b.read(c); models=sorted({r['model'] for r in rows}); out=[]; rng=np.random.default_rng(20261223)
 for arm in ('CNF','CNFA'):
  names=[f'{arm}_seed{s}' for s in (42,43,44)]
  for other in [m for m in models if m not in names and not m.startswith(('CNF','G0','G5'))]:
   for cond in sorted({r['condition'] for r in rows}):
    groups=[{r['id']:r for r in rows if r['model']==m and r['condition']==cond} for m in names+[other]]
    if not groups[0]:continue
    b.require(all(set(g)==set(groups[0]) for g in groups),'membership mismatch')
    for key in groups[0]:
     ref=groups[0][key]
     for g in groups[1:]:
      b.require(all(g[key][k]==ref[k] for k in ('source_id','label','localization','dataset','op')),'metadata mismatch')
      if ref['image_sha256']:b.require(g[key]['image_sha256']==ref['image_sha256'],'clean hash mismatch')
    for dataset in ['all']+sorted({r['dataset'] for r in groups[0].values()}):
     clusters={}
     for k,r in groups[0].items():
      if r['localization']!='1' or (dataset!='all' and r['dataset']!=dataset):continue
      vals=[float(g[k]['pixel_f1']) for g in groups]; delta=np.mean(vals[:3])-vals[3]; clusters.setdefault(r['source_id'],[]).append(delta)
     if not clusters:continue
     sums=np.array([sum(v) for v in clusters.values()]); ns=np.array([len(v) for v in clusters.values()]); ix=rng.integers(0,len(ns),(2000,len(ns))); boot=sums[ix].sum(1)/ns[ix].sum(1)
     out.append(dict(arm=arm,reference=other,condition=cond,dataset=dataset,n=int(ns.sum()),sources=len(ns),delta=float(sums.sum()/ns.sum()),lo=float(np.quantile(boot,.025)),hi=float(np.quantile(boot,.975))))
 with dest.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
def pack():
 p=R/'runs/MEF_V4_CONSOLIDATED_RESULTS_UPLOAD.zip';tmp=p.with_suffix('.tmp')
 with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
  for f in O.rglob('*'):
   if f.is_file() and f.suffix in ('.csv','.json','.md'):z.write(f,f.relative_to(R))
 os.replace(tmp,p)
def main():
 compare(b.O/'test_eval/per_image.csv',b.Z/'all4_eval_top01/per_image.csv',O/'official_paired.csv');pack()
 import torch
 from mef_v4_campaign import Net
 from run_mef_v3_factorial import check_sources,gate
 check_sources();b.require(b.sha(R/'scripts/mef_v4_campaign.py')=='bb967abcd4078faa8dfbd2ad27cdb2e55be83a23494fcac13babec73ebd20e3b','architecture hash');b.require(b.sha(b.E)=='17058efea7f131daf99259c4ed527aea08985716e9d37d6181f75e7145030052','evaluator hash')
 rows=b.read(D/'manifest.csv');inv=b.read(D/'inventory.csv');protocol=json.loads((D/'protocol.json').read_text());b.require(len(rows)==len(inv)==11850,'photo count');b.require(b.sha(D/'manifest.csv')==protocol['manifest_sha'] and b.sha(D/'inventory.csv')==protocol['inventory_sha'],'photo protocol hash')
 for r,v in zip(rows,inv):b.require(r['id']==v['id'] and b.sha(r['image'])==v['image_sha256'] and (not r['mask'] or b.sha(r['mask'])==v['mask_sha256']),'photo integrity')
 preds=[];device=torch.device('cuda')
 for arm,seed,epoch,h in b.CK:
  name=f'{arm}_seed{seed}';ck=R/f'runs/mef_v4_campaign_fixed/confirm/{name}/best_epoch{epoch}.pt';b.require(b.sha(ck)==h,'checkpoint hash');out=O/name;out.mkdir(exist_ok=True);mp=out/'infer_run.json';cfg=dict(checkpoint=h,protocol=b.sha(D/'protocol.json'),runner=b.sha(__file__),torch=torch.__version__)
  if mp.exists():b.require(json.loads(mp.read_text())['config']==cfg,'resume mismatch')
  else:b.require(not list(out.glob('*.npy')),'orphan maps');b.dump(mp,dict(config=cfg,status='running'))
  model=Net(arm,False).to(device).eval();state=torch.load(ck,map_location='cpu',weights_only=True);b.require(state['epoch']==epoch,'epoch');model.load_state_dict(state['model'],strict=True);del state
  with torch.no_grad():
   for i,r in enumerate(rows,1):
    dst=out/(r['id']+'.npy')
    with Image.open(r['image']) as im:
     if dst.exists():p=np.load(dst,allow_pickle=False)
     else:
      if datetime.now().hour>=17:raise SystemExit(75)
      p=gate.predict(model,im.convert('RGB'),device)
     b.require(p.shape==(im.height,im.width) and np.isfinite(p).all() and p.min()>=0 and p.max()<=1,'invalid map')
    if not dst.exists():
     with dst.with_suffix('.tmp').open('wb') as f:np.save(f,p,allow_pickle=False)
     os.replace(dst.with_suffix('.tmp'),dst)
    if i%200==0:print(name,i,len(rows),flush=True)
  b.dump(mp,dict(config=cfg,status='complete',n_records=len(rows)));del model;torch.cuda.empty_cache();preds+=['--pred',f'{name}={out}']
 dest=O/'photo_eval'
 if not dest.exists():subprocess.run([sys.executable,str(b.E),'--manifest',str(D/'manifest.csv'),'--split','test',*preds,'--out',str(dest),'--aggregation','topk','--top-percent','0.1','--pixel-threshold','0.5','--image-threshold','0.5'],check=True)
 compare(dest/'per_image.csv',T/'eval/per_image.csv',O/'photo_paired.csv')
 b.dump(O/'status.json',dict(complete=True,scope='official paired and photometric only',independent='blocked: provenance and semantic QA',limitations=['positive byte identity not established for official comparison','bootstrap conditional on fixed seeds','team photo preprocessing differs']))
 pack()
if __name__=='__main__':main()
