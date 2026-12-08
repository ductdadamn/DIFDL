"""MEF-Net V1: independent document manipulation segmentation candidate."""
import math
import torch
from torch import nn
import torch.nn.functional as F


def block(a,b,k=3,s=1):
    return nn.Sequential(nn.Conv2d(a,b,k,s,k//2,bias=False),nn.GroupNorm(8,b),nn.GELU())


def up(x,size): return F.interpolate(x,size=size,mode='bilinear',align_corners=False)

class Forensics(nn.Module):
    def __init__(self,c=32):
        super().__init__()
        kernels=torch.tensor([[[0,0,0,0,0],[0,-1,2,-1,0],[0,2,-4,2,0],[0,-1,2,-1,0],[0,0,0,0,0]], [[-1,2,-2,2,-1],[2,-6,8,-6,2],[-2,8,-12,8,-2],[2,-6,8,-6,2],[-1,2,-2,2,-1]], [[0,0,0,0,0],[0,0,0,0,0],[0,1,-2,1,0],[0,0,0,0,0],[0,0,0,0,0]]],dtype=torch.float32)
        self.register_buffer('srm',(kernels/torch.tensor([4,12,2])[:,None,None])[:,None])
        n=torch.arange(8,dtype=torch.float32); d=torch.cos(math.pi/8*(n[None]+.5)*n[:,None]);d[0]*=1/math.sqrt(8);d[1:]*=.5
        self.register_buffer('dct',d)
        self.res=nn.Sequential(block(3,16,s=2),block(16,c,s=2))
        self.freq=nn.Sequential(block(64,c,1),block(c,c))
        self.merge=block(2*c,c,1)
    def forward(self,x):
        g=(x[:,0:1]*.299+x[:,1:2]*.587+x[:,2:3]*.114)
        r=F.conv2d(F.pad(g,(2,2,2,2),mode='reflect'),self.srm)*255
        r=self.res(r.clamp(-3,3)/3)
        # Decoded-pixel DCT, NOT original JPEG bitstream coefficients.
        with torch.autocast(device_type=x.device.type,enabled=False):
            b,_,h,w=g.shape; p=F.unfold(g.float()-.5,8,stride=8).transpose(1,2).reshape(b,-1,8,8)
            d=self.dct.float(); q=d@p@d.T
            q=torch.sign(q)*torch.log1p(q.abs()*255)
            q=q.reshape(b,h//8,w//8,64).permute(0,3,1,2).contiguous()
        f=up(self.freq(q),r.shape[-2:]); return self.merge(torch.cat([r,f],1))

class MatchEvidence(nn.Module):
    """Fixed patch evidence, followed by learned projection. No OCR required in V1."""
    def __init__(self,c=32):
        super().__init__(); self.peer=nn.Sequential(block(5,c),block(c,c));self.copy=nn.Sequential(block(3,c),block(c,c))
    @torch.no_grad()
    def maps(self,x,valid):
        g=(x[:,0:1]*.299+x[:,1:2]*.587+x[:,2:3]*.114).float(); b,_,h,w=g.shape; gh,gw=h//16,w//16
        p=F.unfold(g,16,stride=16).transpose(1,2).reshape(b,-1,16,16)
        n=p.shape[1]; flat=p.flatten(2); mean=flat.mean(-1); std=flat.std(-1,unbiased=False)
        dx=(p[:,:,:,1:]-p[:,:,:,:-1]).abs().mean((-1,-2));dy=(p[:,:,1:,:]-p[:,:,:-1,:]).abs().mean((-1,-2))
        ink=(p < (mean[:,:,None,None]-.12)).float().mean((-1,-2))
        # candidate peers selected by ink occupancy and brightness, not by target residual.
        style=torch.stack([std,dx,dy,ink],-1); ctx=torch.stack([ink,mean],-1)
        desc=F.normalize(flat-mean[...,None],dim=-1,eps=1e-5)
        v=F.avg_pool2d(valid.float(),16,16).flatten(1)>.99
        pos=torch.stack(torch.meshgrid(torch.arange(gh,device=x.device),torch.arange(gw,device=x.device),indexing='ij'),-1).reshape(-1,2)
        peer,copy=[],[]; k=min(8,n)
        for a in range(0,n,128):
            z=min(a+128,n); far=(pos[a:z,None]-pos[None]).abs().amax(-1)>1
            allowed=far[None]&v[:,None,:]&v[:,a:z,None]
            dist=torch.cdist(ctx[:,a:z],ctx).masked_fill(~allowed,1e6)
            dd,idx=dist.topk(k,largest=False); ok=dd<.10
            peers=style[torch.arange(b,device=x.device)[:,None,None],idx]
            peers=peers.masked_fill(~ok[...,None],float('nan')); med=peers.nanmedian(2).values
            mad=(peers-med[:,:,None]).abs().nanmedian(2).values
            dev=((style[:,a:z]-med).abs()/(mad+.02)).nan_to_num(0).clamp(0,10)/10
            peer.append(torch.cat([dev,ok.float().mean(-1,keepdim=True)],-1))
            sim=(desc[:,a:z]@desc.transpose(1,2)).masked_fill(~(allowed & (std[:,None,:]>.025)&(std[:,a:z,None]>.025)),-1)
            best,ind=sim.max(-1); delta=(pos[ind]-pos[None,a:z]).float()
            # High correlation plus displacement; repeated genuine characters may still match.
            copy.append(torch.stack([best.clamp_min(0),delta[...,0]/max(gh,1)*(best>0),delta[...,1]/max(gw,1)*(best>0)],-1))
        def shape(parts): return torch.cat(parts,1).transpose(1,2).reshape(b,-1,gh,gw)
        return shape(peer),shape(copy)
    def forward(self,x,valid,size):
        p,c=self.maps(x,valid);return up(self.peer(p),size),up(self.copy(c),size)

class MEFNet(nn.Module):
    def __init__(self,pretrained=False,mode='adaptive',branches='all'):
        super().__init__();from torchvision.models import resnet18,ResNet18_Weights
        self.mode=mode;self.branches=branches; c=32
        r=resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.stem=nn.Sequential(r.conv1,r.bn1,r.relu,r.maxpool); self.layers=nn.ModuleList([r.layer1,r.layer2,r.layer3,r.layer4]); self.proj=nn.ModuleList([block(d,c,1) for d in [64,128,256,512]])
        self.rgb=block(4*c,c,1);self.forensic=Forensics(c);self.match=MatchEvidence(c)
        self.gate=nn.Sequential(block(c*4,c),nn.Conv2d(c,4,1));self.high=nn.Sequential(block(3,16,s=2),block(16,16));self.dec=nn.Sequential(block(c+16,32),block(32,32));self.mask=nn.Conv2d(32,1,1);self.boundary=nn.Conv2d(32,1,1)
        self.register_buffer('mean',torch.tensor([.485,.456,.406])[None,:,None,None]);self.register_buffer('std',torch.tensor([.229,.224,.225])[None,:,None,None])
    def forward(self,x,valid=None):
        if x.shape[-2]%32 or x.shape[-1]%32: raise ValueError('Height and width must be multiples of 32')
        if valid is None:valid=torch.ones_like(x[:,:1])
        y=self.stem((x-self.mean)/self.std);size=y.shape[-2:];ps=[]
        for l,p in zip(self.layers,self.proj): y=l(y);ps.append(up(p(y),size))
        rgb=self.rgb(torch.cat(ps,1));zero=torch.zeros_like(rgb)
        f=self.forensic(x) if self.branches!='rgb' else zero
        p,c=self.match(x,valid,size) if self.branches=='all' else (zero,zero)
        fs=[rgb,f,p,c];active={'rgb':[1,0,0,0],'forensic':[1,1,0,0],'all':[1,1,1,1]}[self.branches]
        gate=self.gate(torch.cat(fs,1)) if self.mode=='adaptive' else torch.zeros_like(rgb[:,:4]);gate=gate.masked_fill(~torch.tensor(active,device=x.device,dtype=torch.bool)[None,:,None,None],-1e4).softmax(1)
        fused=sum(z*gate[:,i:i+1] for i,z in enumerate(fs));hi=self.high(x);out=self.dec(torch.cat([up(fused,hi.shape[-2:]),hi],1));return {'mask':up(self.mask(out),x.shape[-2:]),'boundary':up(self.boundary(out),x.shape[-2:]),'gate':gate}


def loss_fn(out,mask,valid):
    z=out['mask'];p=z.sigmoid()*valid;y=mask*valid;v=valid.sum().clamp_min(1)
    bce=(F.binary_cross_entropy_with_logits(z,mask,reduction='none')*valid).sum()/v
    dice=1-((2*(p*y).sum((1,2,3))+1)/(p.sum((1,2,3))+y.sum((1,2,3))+1)).mean()
    bd=F.max_pool2d(mask,3,1,1)+F.max_pool2d(-mask,3,1,1)
    edge=(F.binary_cross_entropy_with_logits(out['boundary'],bd,reduction='none')*valid).sum()/v
    return bce+dice+.2*edge
