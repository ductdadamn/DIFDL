import sys, tempfile, pathlib, csv, io, types
import numpy as np
from PIL import Image
root=pathlib.Path(tempfile.mkdtemp());pkg=pathlib.Path(__file__).resolve().parent;sys.path.insert(0,str(pkg));dt=root/'DocTamperV1-TrainingSet';dt.mkdir();(dt/'data.mdb').write_bytes(b'mocked')
rng=np.random.default_rng(4); data={b'num-samples':b'4'}
def png(a):
 b=io.BytesIO();Image.fromarray(a).save(b,format='PNG');return b.getvalue()
for i in range(4):
 a=rng.integers(0,256,(64,64,3),dtype=np.uint8);m=np.zeros((64,64),np.uint8)
 if i%2:m[10:25,10:25]=255
 data[f'image-{i:09d}'.encode()]=png(a);data[f'label-{i:09d}'.encode()]=png(m)
class Txn:
 def __enter__(self):return self
 def __exit__(self,*a):pass
 def get(self,k):return data.get(k)
class Env:
 def begin(self,**k):return Txn()
 def close(self):pass
sys.modules['lmdb']=types.SimpleNamespace(open=lambda *a,**k:Env())
rows=[]
for i in range(8):
 split='train' if i<4 else 'val' if i<6 else 'test';a=rng.integers(0,256,(64,64,3),dtype=np.uint8);im=root/f'i{i}.png';Image.fromarray(a).save(im);mask='';op='clean';gen='none'
 if i%2:
  m=np.zeros((64,64),np.uint8);m[10:25,10:25]=255;mask=str(root/f'm{i}.png');Image.fromarray(m).save(mask);op='replacement';gen='srnet'
 rows.append(dict(image=str(im),mask=mask,source_id=str(i),split=split,generator=gen,operation=op))
manifest=root/'manifest.csv'
with manifest.open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
import train_independent as ti
args=['train_independent.py','--manifest',str(manifest),'--dt-lmdb',str(dt),'--out',str(root/'runs'),'--epochs','1','--batch','2','--size','64','--extra','2','--random-init','--allow-cpu'];sys.argv=args
assert ti.main()==0
assert (root/'runs'/'matched_seed42'/'best.pt').is_file();assert (root/'runs'/'hybrid_seed42'/'best.pt').is_file()
import json
for a in ('matched','hybrid'):
 h=json.loads((root/'runs'/f'{a}_seed42'/'history.json').read_text());assert h[0]['train_draws']==6 and h[0]['batches']==3
sys.argv=args+['--resume'];assert ti.main()==0
print('PASS: matched/hybrid end-to-end, equal draws and batches, resume completed arms, mocked LMDB keys. Real LMDB NOT tested.')
