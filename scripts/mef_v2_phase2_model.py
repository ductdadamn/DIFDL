"""Receipt localization candidates; all new heads are residual and zero-initialized."""
import torch
from torch import nn
import torch.nn.functional as F
from ablation_model import AblationNet
from model import up
from full_cycle import focal_loss

class Phase2Net(AblationNet):
    def __init__(self, pretrained=False, refine=False, reliability=False):
        super().__init__('A0',pretrained)
        self.refine=refine;self.reliability=reliability
        if refine:
            self.refinement=nn.Sequential(nn.Conv2d(5,8,3,padding=1),nn.GroupNorm(4,8),nn.GELU(),nn.Conv2d(8,8,3,padding=1),nn.GELU(),nn.Conv2d(8,1,1))
            nn.init.zeros_(self.refinement[-1].weight);nn.init.zeros_(self.refinement[-1].bias)
        if reliability:
            self.quality_gate=nn.Sequential(nn.Conv2d(3,16,3,padding=1),nn.GroupNorm(4,16),nn.GELU(),nn.Conv2d(16,4,1))
            nn.init.zeros_(self.quality_gate[-1].weight);nn.init.zeros_(self.quality_gate[-1].bias)
    def forward(self,x,valid=None):
        if not self.reliability:
            out=super().forward(x,valid)
        else:
            if valid is None:valid=torch.ones_like(x[:,:1])
            y=self.stem((x-self.mean)/self.std);size=y.shape[-2:];ps=[]
            for l,p in zip(self.layers,self.proj):y=l(y);ps.append(up(p(y),size))
            rgb=self.rgb(torch.cat(ps,1));f=self.forensic(x);p,c=self.match(x,valid,size)
            fs=[rgb,f,p,c];stacked=torch.cat(fs,1)
            # Local signal proxies, not measured JPEG quality or ground-truth reliability.
            g=(x[:,0:1]*.299+x[:,1:2]*.587+x[:,2:3]*.114).float()
            dx=F.pad((g[:,:,:,1:]-g[:,:,:,:-1]).abs(),(0,1,0,0))
            dy=F.pad((g[:,:,1:,:]-g[:,:,:-1,:]).abs(),(0,0,0,1))
            resid=(g-F.avg_pool2d(g,3,1,1,count_include_pad=False)).abs()
            cues=torch.cat([dx,dy,resid],1)*valid
            cues=F.adaptive_avg_pool2d(cues,size)
            gate=(self.gate(stacked)+self.quality_gate(cues)).softmax(1)
            fused=sum(z*gate[:,i:i+1] for i,z in enumerate(fs));hi=self.high(x);dec=self.dec(torch.cat([up(fused,hi.shape[-2:]),hi],1))
            out={'mask':up(self.mask(dec),x.shape[-2:]),'boundary':up(self.boundary(dec),x.shape[-2:]),'gate':gate}
        if self.refine:
            out['mask']=out['mask']+self.refinement(torch.cat([x,out['mask'].sigmoid(),out['boundary'].sigmoid()],1))
        return out

def area_loss(out,y,v):
    """Focal/Dice/boundary plus small-positive-region term; no weight on empty masks."""
    base=focal_loss(out,y,v);pos=y.float()*v.float();area=pos.sum((1,2,3));frac=area/v.sum((1,2,3)).clamp_min(1)
    ce=F.binary_cross_entropy_with_logits(out['mask'].float(),y.float(),reduction='none')
    per=(ce*pos).sum((1,2,3))/area.clamp_min(1)
    # Fixed batch denominator keeps the extra term zero when no small forged samples occur.
    return base+.25*(per*((area>0)&(frac<=.01))).mean()
