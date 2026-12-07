"""Temporary synthetic data only, checks train/eval/inference plumbing."""
import tempfile,subprocess,sys,csv,json
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np
with tempfile.TemporaryDirectory() as tmp:
 p=Path(tmp);rows=[];rng=np.random.default_rng(42)
 for split in ['train','val','test']:
  for i in range(4):
   a=np.uint8(np.clip(rng.normal(230,2,(128,128)),0,255));im=Image.fromarray(a).convert('RGB');d=ImageDraw.Draw(im);d.text((12,15),'TEST DOCUMENT',fill='black');d.text((15,45),'SAMPLE',fill='black');mask=Image.new('L',im.size);fake=i%2==1
   if fake:d.rectangle((14,70,60,86),fill=(210,210,210));ImageDraw.Draw(mask).rectangle((14,70,60,86),fill=255)
   id=f'{split}_{i}';im.save(p/(id+'.png'));mask.save(p/(id+'_m.png'));rows.append([id+'.png',id+'_m.png',id,split,'toy' if fake else 'none','removal' if fake else 'clean'])
 with (p/'manifest.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['image','mask','source_id','split','generator','operation']);w.writerows(rows)
 def run(args):
  r=subprocess.run([sys.executable,'run.py',*args],capture_output=True,text=True);print(r.stdout);assert r.returncode==0,r.stderr
 run(['train','--manifest',str(p/'manifest.csv'),'--out',str(p/'out'),'--epochs','1','--batch','2','--size','128']);run(['infer','--checkpoint',str(p/'out/best.pt'),'--image',str(p/'test_1.png'),'--out',str(p/'pred')]);assert all((p/'pred'/x).exists() for x in ['mask.png','overlay.png','heatmap.png','prediction.json']);print('PASS: train, validation threshold selection, checkpoint, test and inference output')
