"""Run from DIFDL root via FIFO. Strict input audit, frozen checkpoints, resumable maps."""
import csv, hashlib, json, os, sys, subprocess, math
from pathlib import Path
from datetime import datetime
import numpy as np
from PIL import Image
ROOT=Path.cwd(); sys.path.insert(0,str(ROOT/'scripts'))
Z=ROOT/'runs/zam_official/fresh_rerun_1e73038'; L=ROOT/'results_freeze_zang/manifests'; O=ROOT/'runs/mef_official_v1'
E=ROOT/'runs/evaluator_704285b/eval_metrics.py'
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def read(p):
 with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def dump(p,d):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2));os.replace(t,p)
def require(x,msg):
 if not x:raise RuntimeError(msg)
SPECS={'val':('difdl_val_1e73038_official.csv','ffb67cc6aac09718afcadb5b5c5b545040cfc2394516b90fb5ba0b5e46605750',['val_canonical.csv'],'val_eval_top01',1014),'test':('difdl_all4_1e73038_official.csv','b9c68a426a3b0a2aacf7a9a6c5212af448661212b8925cd2c833745ab5734558',['test123_canonical.csv','commercial_test4.csv'],'all4_eval_top01',6618)}
CK=[('G5',42,'factorial',18,'139d46208ea1c4a34279f5c6db178b898b921bd749eee14091aa6cb00b5cf8ec'),('G5',43,'factorial',22,'b5379276817cd7b7330fc824e88badf57ae6f4cfc2e66df90c7759cc7c2dfff6'),('G0',42,'gate',21,'248589f16b9ca60f9d0aa0721699e6fca0d168d4d1fa42c727f3361c040929ff'),('G0',43,'gate',25,'ae023f75f3d0ff5323965095c33c4d876ca5bde2a7ca932715c1a13dea70b93c')]
def audit(split):
 name,h,locals_,ref,n=SPECS[split];p=Z/'manifests'/name;require(sha(p)==h,'official hash');rows=read(p);require(len(rows)==n,'count')
 local={}
 for f in locals_:
  for r in read(L/f):
   require(r['id'] not in local,'duplicate local');local[r['id']]=r
 require(set(local)=={r['id'] for r in rows},'membership')
 refs={r['id']:r for r in read(Z/ref/'per_image.csv') if r['model']=='trufor'};require(set(refs)==set(local),'reference membership')
 inv=[];clean=0;positive=0
 for r in rows:
  sid=r['id'];require(sid not in ('','.','..') and '/' not in sid and '\\' not in sid,'unsafe ID');old=local[sid];rr=refs[sid]
  for k in ('source_id','label','dataset','subset','split','condition','localization','op'):require(r[k]==old[k],sid+' '+k)
  for k in ('image','mask'):
   v=old.get(k,'').strip();r[k]=str((L/v).resolve()) if v not in ('','0','none','None') else ''
  r['ocr']='';ih=sha(r['image']);mh=sha(r['mask']) if r['mask'] else ''
  with Image.open(r['image']) as im: size=im.size;im.verify()
  if r['label']=='0':require(ih==rr['image_sha256'],sid+' clean hash');clean+=1
  if r['mask']:
   with Image.open(r['mask']) as im:require(im.size==size,sid+' geometry');a=np.asarray(im.convert('L'))
   y=a>(127 if a.max()>1 else 0)
   if r['localization']=='1':require(y.any() and math.isclose(float(y.mean()*100),float(rr['mask_area_pct']),abs_tol=1e-9),sid+' mask area');positive+=1
   else:require(not y.any(),sid+' unexpected mask')
  else:require(r['localization']!='1',sid+' missing mask')
  inv.append([sid,ih,mh])
 dest=O/(split+'.csv');tmp=dest.with_suffix('.tmp')
 with tmp.open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 os.replace(tmp,dest);meta={'official_sha':h,'local_sha':sha(dest),'clean_hash_matches':clean,'positive_mask_area_matches':positive,'inventory':inv};dump(O/(split+'_audit.json'),meta);print(split,clean,positive,'audit PASS; positive byte identity not established',flush=True);return rows,meta

def main():
 O.mkdir(parents=True,exist_ok=True);require(sha(E)=='17058efea7f131daf99259c4ed527aea08985716e9d37d6181f75e7145030052','evaluator hash')
 data={s:audit(s) for s in SPECS};require(not ({r['source_id'].casefold() for r in data['val'][0]} & {r['source_id'].casefold() for r in data['test'][0]}),'split overlap')
 if '--audit-only' in sys.argv:return
 import torch
 from run_mef_v3_factorial import check_sources,sel,gate,paired
 check_sources();require(torch.cuda.is_available(),'CUDA required');require(all(r['source_id'].casefold() in paired.PROTECTED for r in data['test'][0]),'test source outside frozen reserve')
 device=torch.device('cuda')
 for split,(rows,meta) in data.items():
  preds=[]
  for arm,seed,kind,epoch,h in CK:
   name=f'{arm}_seed{seed}';ck=ROOT/f'runs/mef_v3_{kind}/{name}/best_epoch{epoch}.pt';require(sha(ck)==h,'checkpoint hash '+name)
   out=O/f'{split}_{name}';out.mkdir(exist_ok=True);mp=out/'infer_run.json';config={'manifest_sha':meta['local_sha'],'inventory_sha':sha(O/(split+'_audit.json')),'checkpoint_sha':h,'runner_sha':sha(__file__),'torch':torch.__version__}
   if mp.exists():require(json.loads(mp.read_text())['config']==config,'resume config mismatch')
   else:require(not list(out.glob('*.npy')),'orphan maps');dump(mp,{'config':config,'status':'running'})
   model=(sel.SelectiveNet if arm=='G5' else sel.BASE_MODEL)(False,False,False).to(device).eval();state=torch.load(ck,map_location='cpu',weights_only=True);require(state['epoch']==epoch,'epoch');model.load_state_dict(state['model'],strict=True);del state
   with torch.no_grad():
    for i,(r,iv) in enumerate(zip(rows,meta['inventory']),1):
     dst=out/(r['id']+'.npy')
     with Image.open(r['image']) as im:
      size=(im.height,im.width)
      if dst.exists():p=np.load(dst,allow_pickle=False)
      else:
       if datetime.now().hour>=17:raise SystemExit(75)
       require(sha(r['image'])==iv[1],'input changed');p=gate.predict(model,im.convert('RGB'),device)
       require(p.shape==size and np.isfinite(p).all() and p.min()>=0 and p.max()<=1,'invalid map')
       tmp=dst.with_suffix('.tmp');
       with tmp.open('wb') as f:np.save(f,p,allow_pickle=False)
       os.replace(tmp,dst)
      require(p.shape==size and np.isfinite(p).all() and p.min()>=0 and p.max()<=1,'invalid existing map')
     if i%200==0:print(split,name,i,len(rows),flush=True)
   dump(mp,{'config':config,'status':'complete','n_records':len(rows)});del model;torch.cuda.empty_cache();preds+=['--pred',f'{name}={out}']
  dest=O/(split+'_eval');require(not dest.exists() or (dest/'run.json').exists(),'partial evaluation directory; inspect before retry')
  if not dest.exists():subprocess.run([sys.executable,str(E),'--manifest',str(O/(split+'.csv')),'--split',split,*preds,'--out',str(dest),'--aggregation','topk','--top-percent','0.1','--pixel-threshold','0.5','--image-threshold','0.5','--bootstrap-ci','1000','--compare-pair','G5_seed42:G0_seed42','--compare-pair','G5_seed43:G0_seed43'],check=True)
if __name__=='__main__':main()
