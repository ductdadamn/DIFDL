"""Development-only V5 screening and confirmation. Install in DIFDL/scripts."""
import argparse, gc, json, hashlib, zipfile
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
import torchvision.models as tv
import run_mef_v3_factorial as base
from full_cycle import audit, sha, dump, write_csv
from run import read_rows
sel=base.sel; p2=base.p2
ROOT=Path(__file__).resolve().parents[1]
ARMS={
    'CNF':('cn',True,False),
    'V5L':('cn',True,False),
    'V5F':('cn',True,False),
    'V5LF':('cn',True,False),
}
def block(a,b,k=3):
    return nn.Sequential(nn.Conv2d(a,b,k,padding=k//2,bias=False),nn.GroupNorm(8,b),nn.GELU())
def up(x,y): return F.interpolate(x,size=y.shape[-2:],mode='bilinear',align_corners=False)
class Net(nn.Module):
    def __init__(self,arm,pretrained):
        super().__init__(); self.arm=arm; kind,self.forensic,self.attn=ARMS[arm]; self.kind=kind
        if kind=='r50':
            m=tv.resnet50(weights=tv.ResNet50_Weights.DEFAULT if pretrained else None)
            self.stem=nn.Sequential(m.conv1,m.bn1,m.relu,m.maxpool);self.stages=nn.ModuleList([m.layer1,m.layer2,m.layer3,m.layer4]); dims=[256,512,1024,2048]
        else:
            m=tv.convnext_tiny(weights=tv.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None)
            self.stem=nn.Identity();self.stages=nn.ModuleList([nn.Sequential(m.features[i],m.features[i+1]) for i in (0,2,4,6)]);dims=[96,192,384,768]
        self.proj=nn.ModuleList([block(d,64,1) for d in dims]);self.merge=block(128,64);self.dec=nn.ModuleList([block(128,64) for _ in range(3)])
        self.high=nn.Sequential(nn.Conv2d(3,32,3,stride=2,padding=1),nn.GroupNorm(8,32),nn.GELU());self.finish=block(96,64);self.mask=nn.Conv2d(64,1,1);self.boundary=nn.Conv2d(64,1,1)
        if self.forensic:
            self.res=nn.Sequential(nn.Conv2d(12,32,5,stride=2,padding=2),nn.GroupNorm(8,32),nn.GELU(),nn.Conv2d(32,64,3,stride=2,padding=1),nn.GroupNorm(8,64),nn.GELU(),block(64,64))
            if self.attn:
                self.q=nn.Conv2d(64,64,1);self.k=nn.Conv2d(64,64,1);self.v=nn.Conv2d(64,64,1);self.context=nn.Conv2d(64,64,1)
        if arm in ('V5F','V5LF'):
            import math
            filters=[]
            for u in range(8):
                for v in range(8):
                    if u+v == 0:
                        continue
                    basis=torch.empty(8,8)
                    for i in range(8):
                        for j in range(8):
                            basis[i,j]=(
                                math.cos(math.pi*(2*i+1)*u/16)
                                * math.cos(math.pi*(2*j+1)*v/16)
                                * (0.353553 if u==0 else 0.5)
                                * (0.353553 if v==0 else 0.5)
                            )
                    filters.append(basis)
            self.register_buffer(
                'dct_filters',
                torch.stack(filters)[:,None]
            )
            self.freq=nn.Sequential(
                block(63,64,1),
                block(64,64)
            )
            self.freq_proj=nn.Conv2d(64,64,1)
            nn.init.zeros_(self.freq_proj.weight)
            nn.init.zeros_(self.freq_proj.bias)

        if arm in ('V5L','V5LF'):
            self.local_strength=nn.Parameter(
                torch.tensor(-2.0)
            )

        self.register_buffer('mean',torch.tensor([.485,.456,.406])[None,:,None,None]);self.register_buffer('std',torch.tensor([.229,.224,.225])[None,:,None,None])
    def forward(self,x,valid=None):
        if valid is None:valid=torch.ones_like(x[:,:1])
        mu=(x*valid).sum((2,3),keepdim=True)/valid.sum((2,3),keepdim=True).clamp_min(1);gain=(mu.mean(1,keepdim=True)/mu.clamp_min(.05)).clamp(.5,2);rgb=(x*gain).clamp(0,1)*valid+x*(1-valid)
        if self.arm in ('V5L','V5LF'):
            lum=(rgb[:,0:1]*.299
                 +rgb[:,1:2]*.587
                 +rgb[:,2:3]*.114)

            local=F.avg_pool2d(
                lum*valid,63,1,31,
                count_include_pad=False
            )

            support=F.avg_pool2d(
                valid,63,1,31,
                count_include_pad=False
            )

            local=local/support.clamp_min(1e-4)

            global_lum=(
                (lum*valid).sum((2,3),keepdim=True)
                /valid.sum((2,3),keepdim=True).clamp_min(1)
            )

            correction=(
                global_lum/local.clamp_min(.05)
            ).clamp(.5,2.)

            corrected=(rgb*correction).clamp(0,1)
            strength=torch.sigmoid(self.local_strength)

            rgb=(
                rgb+strength*(corrected-rgb)*valid
            ).clamp(0,1)

        y=self.stem((rgb-self.mean)/self.std);fs=[]
        for stage,proj in zip(self.stages,self.proj):y=stage(y);fs.append(proj(y))
        z=fs[-1]
        for layer,f in zip(self.dec,reversed(fs[:-1])):z=layer(torch.cat([up(z,f),f],1))
        if self.forensic:
            r=self.res(torch.cat([x]+[x-F.avg_pool2d(x,k,1,k//2,count_include_pad=False) for k in (3,5,9)],1)*valid);r=up(r,z)
            if self.arm in ('V5F','V5LF'):
                gray=(x[:,0:1]*.299
                      +x[:,1:2]*.587
                      +x[:,2:3]*.114)

                coeff=F.conv2d(
                    gray*valid,
                    self.dct_filters,
                    stride=8
                )

                coeff=torch.log1p(coeff.abs()*16)
                freq=self.freq(coeff)
                r=r+up(self.freq_proj(freq),r)

            if self.attn:
                # Bounded global cross-attention: visual queries, forensic pooled keys/values.
                q=self.q(z).flatten(2).transpose(1,2);k=self.k(F.adaptive_avg_pool2d(r,(8,8))).flatten(2);v=self.v(F.adaptive_avg_pool2d(r,(8,8))).flatten(2).transpose(1,2)
                ctx=(torch.softmax((q.float()@k.float())/8,dim=-1)@v.float()).transpose(1,2).reshape_as(z).to(z.dtype);r=r+self.context(ctx)
            z=self.merge(torch.cat([z,r],1))
        h=self.high(x);z=self.finish(torch.cat([up(z,h),h],1));return {'mask':up(self.mask(z),x),'boundary':up(self.boundary(z),x),'gate':None}
def score(r):
    m=r['metrics'];return .5*m['clean']['pixel_f1']+.5*sum(m[s]['pixel_f1'] for s in sel.gate.NEW_SHIFTS)/len(sel.gate.NEW_SHIFTS)
def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--out',default='runs/mef_v5_campaign');p.add_argument('--stop-hour',type=int,default=17);p.add_argument('--random-init',action='store_true');a=p.parse_args();a.batch=2;a.size=512;a.lr=1e-4;a.no_amp=False;a.used=0;a.max_epochs_this_run=None;a.allow_cpu=False;a.arm='G3'
    base.check_sources();assert sha(a.manifest)==sel.paired.BASE_MANIFEST_SHA
    rows=read_rows(a.manifest);groups={s:[r for r in rows if r['split']==s] for s in ('train','val')};dev=groups['train']+groups['val'];assert [len(groups[s]) for s in ('train','val')]==[3498,755];assert not any(r['source_id'].casefold() in sel.paired.PROTECTED for r in dev)
    aud=audit(dev,512);assert not aud['invalid'] and not aud['cross_split_exact_duplicates'] and not aud['decoded_exact_duplicates_within_or_across_by_later_split'] and aud['decoded_dataset_digest']==sel.BASE_DIGEST
    assert torch.cuda.is_available();device=torch.device('cuda');out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=True)
    lock={'script':sha(__file__),'manifest':sha(a.manifest),'sources':base.check_sources(),'torch':torch.__version__,'torchvision':p2.torchvision.__version__,'random_init':a.random_init,'arms':list(ARMS),'batch':a.batch,'stop_hour':a.stop_hour};lp=out/'lock.json'
    if lp.exists():assert json.loads(lp.read_text())==lock,'resume mismatch'
    else:
        assert not any(out.iterdir());dump(lp,lock)
    dump(out/'dataset_audit.json',aud);p2.loader=base.loader;p2.SHIFTS=sel.SHIFTS
    def run(arm,seed,epochs,phase):
        d=out/phase/f'{arm}_seed{seed}';d.mkdir(parents=True,exist_ok=True);s=d/'summary.json'
        if s.exists():return json.loads(s.read_text())
        a.epochs=epochs;p2.ARMS[arm]=(False,False,False);p2.Phase2Net=lambda pretrained,refine,reliability:Net(arm,pretrained)
        r=p2.train_arm(a,groups,device,arm,seed,d);gc.collect();torch.cuda.empty_cache();return r
    def export():
        with zipfile.ZipFile(out.parent/'MEF_V5_RESULTS_UPLOAD.zip','w',zipfile.ZIP_DEFLATED) as z:
            for f in out.rglob('*'):
                if f.is_file() and f.suffix in ('.json','.csv'):z.write(f,f.relative_to(out.parent))
    results=[]
    try:
        for arm in ARMS:
            r=run(arm,42,5,'screen')
            if r is None:return 75
            results.append(r)
        winners=sorted(results,key=score,reverse=True)[:2];dump(out/'selection.json',[{'arm':r['name'],'score':score(r)} for r in winners]);final=[]
        for r in winners:
            for seed in (42,43,44):
                t=run(r['name'],seed,25,'confirm')
                if t is None:return 75
                final.append(t)
        write_csv(out/'comparison.csv',[dict(phase=phase,score=score(r),**sel.flatten(r)) for phase,rr in [('screen',results),('confirm',final)] for r in rr]);dump(out/'status.json',{'complete':True,'scope':'development only','winner':max([r['name'] for r in winners],key=lambda n:sum(score(r) for r in final if r['name']==n)/3)})
    finally:export()
    return 0
if __name__=='__main__':raise SystemExit(main())
