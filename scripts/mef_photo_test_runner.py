"""FIFO-only frozen photometric extension; run from DIFDL root. No training."""
import csv, json, hashlib, random, os, sys, subprocess, shutil
from pathlib import Path
from datetime import datetime
import numpy as np
from PIL import Image
import mef_official_runner as base
from run_mef_v3_factorial import check_sources, paired, sel, gate
import torch
R=base.ROOT; O=R/'runs/mef_photo_test_v1'; D=O/'data'; E=base.E
CONDS=('clean',)+tuple(gate.NEW_SHIFTS)
sha=base.sha; require=base.require; dump=base.dump; read=base.read

def build():
 rows,meta=base.audit('test'); rows=[(r,v) for r,v in zip(rows,meta['inventory']) if r['condition']=='original'];require(len(rows)==2370,'base count');require(all(r['source_id'].casefold() in paired.PROTECTED for r,v in rows),'source reserve')
 config={'base_manifest_sha':meta['local_sha'],'base_inventory_sha':sha(base.O/'test_audit.json'),'runner_sha':sha(__file__),'gate_sha':sha(gate.__file__),'conditions':list(CONDS),'seed':20261210}
 if D.exists():
  m=json.loads((D/'protocol.json').read_text());require(m['config']==config and sha(D/'manifest.csv')==m['manifest_sha'] and sha(D/'inventory.csv')==m['inventory_sha'],'existing protocol mismatch');return
 tmp=O/'data.building';require(not tmp.exists(),'partial build; inspect before removing');tmp.mkdir();(tmp/'images').mkdir();records=[];inventory=[]
 for i,(r,v) in enumerate(rows):
  require(sha(r['image'])==v[1] and (not r['mask'] or sha(r['mask'])==v[2]),'base changed')
  with Image.open(r['image']) as f:im=f.convert('RGB')
  # Same random draw for all conditions and all members of each source cluster.
  seed=int(hashlib.sha256(('20261210:'+r['source_id']).encode()).hexdigest()[:16],16)
  for c in CONDS:
   sid=r['id']+'__'+c; p=tmp/'images'/(sid+'.png'); trans=im.copy() if c=='clean' else gate.photometric(im,c,random.Random(seed));trans.save(p)
   q=dict(r,id=sid,image=str(D/'images'/p.name),condition=c,ocr='')
   for k in ('control_for','control_id','pair_id'):
    if q.get(k):q[k]+='__'+c
   records.append(q);inventory.append(dict(id=sid,image_sha256=sha(p),mask_sha256=v[2]))
 for name,rr in [('manifest.csv',records),('inventory.csv',inventory)]:
  with (tmp/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
 dump(tmp/'protocol.json',{'config':config,'manifest_sha':sha(tmp/'manifest.csv'),'inventory_sha':sha(tmp/'inventory.csv'),'n_records':len(records),'purpose':'held-out-source stress extension, not independent external dataset','dct':'reencode_qf100','ocr':'fallback_morph','seed_unit':'source_id'});tmp.rename(D)

def main():
 check_sources();O.mkdir(exist_ok=True);require(sha(E)=='17058efea7f131daf99259c4ed527aea08985716e9d37d6181f75e7145030052','evaluator hash');build();rows=read(D/'manifest.csv');inv=read(D/'inventory.csv');require(len(rows)==len(inv)==11850,'record count');require(len({r['id'] for r in rows})==len(rows),'duplicate ids')
 for r,v in zip(rows,inv):require(r['id']==v['id'] and sha(r['image'])==v['image_sha256'] and (not r['mask'] or sha(r['mask'])==v['mask_sha256']),'input integrity')
 if '--build-only' in sys.argv:return
 require(torch.cuda.is_available(),'CUDA');device=torch.device('cuda');pred=[]
 for arm,seed,kind,epoch,h in base.CK:
  name=f'{arm}_seed{seed}';ck=R/f'runs/mef_v3_{kind}/{name}/best_epoch{epoch}.pt';require(sha(ck)==h,'checkpoint hash');out=O/name;out.mkdir(exist_ok=True);mp=out/'infer_run.json';cfg={'protocol_sha':sha(D/'protocol.json'),'checkpoint_sha':h,'torch':torch.__version__}
  if mp.exists():require(json.loads(mp.read_text())['config']==cfg,'resume mismatch')
  else:require(not list(out.glob('*.npy')),'orphan maps');dump(mp,{'config':cfg,'status':'running'})
  model=(sel.SelectiveNet if arm=='G5' else sel.BASE_MODEL)(False,False,False).to(device).eval();state=torch.load(ck,map_location='cpu',weights_only=True);require(state['epoch']==epoch,'epoch');model.load_state_dict(state['model'],strict=True);del state
  with torch.no_grad():
   for i,r in enumerate(rows,1):
    dst=out/(r['id']+'.npy')
    with Image.open(r['image']) as im:
     if dst.exists():p=np.load(dst,allow_pickle=False)
     else:
      if datetime.now().hour>=17:raise SystemExit(75)
      p=gate.predict(model,im.convert('RGB'),device)
     require(p.shape==(im.height,im.width) and np.isfinite(p).all() and p.min()>=0 and p.max()<=1,'invalid map')
     if not dst.exists():
      t=dst.with_suffix('.tmp')
      with t.open('wb') as f:np.save(f,p,allow_pickle=False)
      os.replace(t,dst)
    if i%200==0:print(name,i,len(rows),flush=True)
  dump(mp,{'config':cfg,'status':'complete','n_records':len(rows)});del model;torch.cuda.empty_cache();pred+=['--pred',f'{name}={out}']
 dest=O/'eval';require(not dest.exists() or (dest/'run.json').exists(),'partial eval')
 if not dest.exists():subprocess.run([sys.executable,str(E),'--manifest',str(D/'manifest.csv'),'--split','test',*pred,'--out',str(dest),'--aggregation','topk','--top-percent','0.1','--pixel-threshold','0.5','--image-threshold','0.5','--bootstrap-ci','1000','--compare-pair','G5_seed42:G0_seed42','--compare-pair','G5_seed43:G0_seed43'],check=True)
if __name__=='__main__':main()
