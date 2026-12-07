import argparse,csv,json,random, pathlib, time
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset,DataLoader
from sklearn.metrics import roc_auc_score,average_precision_score
from model import MEFNet,loss_fn

P=pathlib.Path

def read_rows(path):
    path=P(path).resolve(); rows=list(csv.DictReader(path.open(encoding='utf-8-sig',newline=''))); seen={}; images={}
    if not rows: raise ValueError('Empty manifest')
    for r in rows:
        for k in ['image','mask','source_id','split','generator','operation']:
            if k not in r:raise ValueError(f'Missing column {k}')
        if r['split'] not in ('train','val','test') or not r['source_id'].strip():raise ValueError('Invalid split or source_id')
        sid=r['source_id']; prev=seen.setdefault(sid,r['split'])
        if prev!=r['split']:raise ValueError(f'Source leakage: {sid}')
        for k in ['image','mask']:
            if k=='mask' and not r[k].strip():
                if r['operation']!='clean': raise ValueError('Only clean rows may have empty mask')
                continue
            r[k]=str((path.parent/r[k]).resolve());
            if not P(r[k]).is_file():raise FileNotFoundError(r[k])
        if r['image'] in images:raise ValueError('Duplicate image path '+r['image'])
        images[r['image']]=1
    return rows

def prepare(image,mask,size):
    w,h=image.size; factor=min(size/w,size/h,1.0); nw,nh=max(1,round(w*factor)),max(1,round(h*factor));
    im=np.ones((size,size,3),np.float32);im[:nh,:nw]=np.asarray(image.resize((nw,nh),Image.Resampling.BILINEAR),np.float32)/255
    m=np.zeros((size,size),np.float32);v=m.copy();v[:nh,:nw]=1
    if mask is not None:
        if mask.size!=image.size:raise ValueError('Mask/image size mismatch')
        m[:nh,:nw]=(np.asarray(mask.resize((nw,nh),Image.Resampling.NEAREST))>0)
    return torch.from_numpy(im).permute(2,0,1),torch.from_numpy(m)[None],torch.from_numpy(v)[None],(nw,nh,w,h)

class Data(Dataset):
    def __init__(self,rows,size):self.rows=rows;self.size=size
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i];x,y,v,_=prepare(Image.open(r['image']).convert('RGB'),Image.open(r['mask']).convert('L') if r['mask'] else None,self.size)
        if r['operation']=='clean' and y.any():raise ValueError('Nonempty clean mask '+r['image'])
        if r['operation']!='clean' and not y.any():raise ValueError('Forged mask empty after preprocessing '+r['image'])
        return x,y,v,i

@torch.no_grad()
def collect(model,loader,device):
    model.eval();records=[]
    for x,y,v,idx in loader:
        p=model(x.to(device),v.to(device))['mask'].sigmoid().cpu()
        for j,i in enumerate(idx.tolist()):
            pp=p[j][v[j].bool()].numpy();yy=y[j][v[j].bool()].numpy().astype(bool);k=max(1,int(len(pp)*.001));score=float(np.partition(pp,-k)[-k:].mean());r=loader.dataset.rows[i]
            records.append((pp,yy,score,r['generator'],r['operation']))
    return records

def report(records,pt,it):
    f=[];iou=[];labels=[];scores=[];fp_clean=[]
    for p,y,s,_,_ in records:
        pred=p>=pt;tp=int((pred&y).sum());fp=int((pred&~y).sum());fn=int((~pred&y).sum());
        labels.append(int(y.any()));scores.append(s)
        if y.any():f.append(2*tp/max(2*tp+fp+fn,1));iou.append(tp/max(tp+fp+fn,1))
        else:fp_clean.append(float(pred.mean()))
    labels=np.array(labels);scores=np.array(scores);binary=scores>=it; both=len(set(labels))==2
    avg=lambda a:float(np.mean(a)) if len(a) else None
    return dict(n=len(records),forged=int(labels.sum()),clean=int((labels==0).sum()),pixel_f1=avg(f),pixel_iou=avg(iou),clean_pixel_fpr=avg(fp_clean),image_auc=float(roc_auc_score(labels,scores)) if both else None,image_ap=float(average_precision_score(labels,scores)) if both else None,image_fpr=avg(binary[labels==0]),image_tpr=avg(binary[labels==1]))

def thresholds(records):
    if not any(y.any() for _,y,*_ in records) or not any(not y.any() for _,y,*_ in records):raise ValueError('Validation needs clean and forged images')
    pt=max(np.arange(.1,.91,.05),key=lambda t:report(records,t,.5)['pixel_f1']);clean=np.array([s for _,y,s,*_ in records if not y.any()]);
    # Smallest candidate with empirical validation FPR <= 5%, ties conservative.
    candidates=np.unique(np.r_[clean,np.nextafter(clean,np.inf),0.,1.000001]); it=min(t for t in candidates if (clean>=t).mean()<=.05)
    return float(pt),float(it)

def train(a):
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');torch.set_num_threads(min(torch.get_num_threads(),4)); out=P(a.out);out.mkdir(parents=True,exist_ok=True)
    rows=read_rows(a.manifest);groups={s:[r for r in rows if r['split']==s] for s in ['train','val','test']}
    if not all(groups.values()):raise ValueError('Need train/val/test rows')
    if not any(r['operation']=='clean' for r in groups['train']):raise ValueError('Need genuine training samples')
    loaders={s:DataLoader(Data(rs,a.size),batch_size=a.batch,shuffle=s=='train',num_workers=0,pin_memory=device.type=='cuda') for s,rs in groups.items()}
    m=MEFNet(a.pretrained,a.fusion,a.branches).to(device); opt=torch.optim.AdamW(m.parameters(),lr=a.lr);scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda');best=-1.;history=[]
    for epoch in range(1,a.epochs+1):
        m.train();losses=[];start=time.time()
        for x,y,v,_ in loaders['train']:
            x,y,v=[t.to(device) for t in (x,y,v)];opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type,enabled=device.type=='cuda'):loss=loss_fn(m(x,v),y,v)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
            scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(m.parameters(),5.);scaler.step(opt);scaler.update();losses.append(float(loss.detach()))
        rec=collect(m,loaders['val'],device);pt,it=thresholds(rec);met=report(rec,pt,it);row=dict(epoch=epoch,loss=float(np.mean(losses)),sec=time.time()-start,**met);history.append(row);print(json.dumps(row),flush=True)
        if met['pixel_f1']>best:
            best=met['pixel_f1'];torch.save(dict(model=m.state_dict(),pixel_threshold=pt,image_threshold=it,size=a.size,branches=a.branches,fusion=a.fusion,epoch=epoch),out/'best.pt')
        (out/'history.json').write_text(json.dumps(history,indent=2))
    ck=torch.load(out/'best.pt',map_location=device,weights_only=True);m.load_state_dict(ck['model']);rec=collect(m,loaders['test'],device);pt,it=ck['pixel_threshold'],ck['image_threshold'];result={'pixel_threshold':pt,'image_threshold':it,'overall':report(rec,pt,it),'by_generator':{},'by_operation':{}}
    for idx,k in [(3,'by_generator'),(4,'by_operation')]:
        for name in sorted({r[idx] for r in rec}):result[k][name]=report([r for r in rec if r[idx]==name],pt,it)
    (out/'test_metrics.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))

@torch.no_grad()
def infer(a):
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');ck=torch.load(a.checkpoint,map_location=device,weights_only=True);m=MEFNet(False,ck['fusion'],ck['branches']).to(device).eval();m.load_state_dict(ck['model']);im=Image.open(a.image).convert('RGB');x,_,v,(nw,nh,w,h)=prepare(im,None,ck['size']);out=m(x[None].to(device),v[None].to(device));p=out['mask'][0,0,:nh,:nw].sigmoid().cpu().numpy();k=max(1,int(p.size*.001));s=float(np.partition(p.ravel(),-k)[-k:].mean());dest=P(a.out);dest.mkdir(parents=True,exist_ok=True)
    heat=Image.fromarray(np.uint8(p*255)).resize((w,h),Image.Resampling.BILINEAR);heat.save(dest/'heatmap.png');mask=Image.fromarray(np.uint8(p>=ck['pixel_threshold'])*255).resize((w,h),Image.Resampling.NEAREST);mask.save(dest/'mask.png');arr=np.asarray(im,dtype=np.float32);alpha=np.asarray(heat,dtype=np.float32)[...,None]/255*.65;Image.fromarray(np.uint8(arr*(1-alpha)+np.array([255,32,32])*alpha)).save(dest/'overlay.png');r={'score':s,'threshold':ck['image_threshold'],'suspicious':s>=ck['image_threshold'],'note':'Uncalibrated score, not probability of fraud'};(dest/'prediction.json').write_text(json.dumps(r,indent=2));print(r)

if __name__=='__main__':
    parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest='cmd',required=True);t=sub.add_parser('train');t.add_argument('--manifest',required=True);t.add_argument('--out',default='runs/v1');t.add_argument('--size',type=int,default=512);t.add_argument('--batch',type=int,default=2);t.add_argument('--epochs',type=int,default=10);t.add_argument('--lr',type=float,default=1e-4);t.add_argument('--seed',type=int,default=42);t.add_argument('--pretrained',action='store_true');t.add_argument('--branches',choices=['rgb','forensic','all'],default='all');t.add_argument('--fusion',choices=['adaptive','equal'],default='adaptive');i=sub.add_parser('infer');i.add_argument('--checkpoint',required=True);i.add_argument('--image',required=True);i.add_argument('--out',default='prediction');a=parser.parse_args();
    if a.cmd=='train' and (a.size<64 or a.size%32 or a.batch<1 or a.epochs<1):parser.error('size >=64, multiple of 32; batch and epochs >=1')
    train(a) if a.cmd=='train' else infer(a)
