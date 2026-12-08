"""V1.1 controlled ablations; original model.py remains unchanged."""
import torch
from torch import nn
from model import MEFNet, block, up

CONFIGS = {
 'A0': ((1,1,1,1),'adaptive'), 'A1': ((1,0,0,0),'adaptive'),
 'A2': ((1,1,0,0),'adaptive'), 'A3': ((1,1,1,0),'adaptive'),
 'A4': ((1,1,0,1),'adaptive'), 'A5': ((1,0,1,1),'adaptive'),
 'A6': ((1,1,1,1),'equal'), 'A7': ((1,1,1,1),'concat'),
}
class AblationNet(MEFNet):
    def __init__(self, experiment='A0', pretrained=False):
        super().__init__(pretrained=pretrained)
        self.experiment=experiment
        self.active,self.fusion=CONFIGS[experiment]
        if self.fusion=='concat': self.concat=block(128,32,1)
        for module,enabled in [(self.forensic,self.active[1]),(self.match.peer,self.active[2]),(self.match.copy,self.active[3]),(self.gate,self.fusion=='adaptive' and sum(self.active)>1)]:
            if not enabled: module.requires_grad_(False)
    def forward(self,x,valid=None):
        if x.shape[-2]%32 or x.shape[-1]%32: raise ValueError('Height and width must be multiples of 32')
        if valid is None: valid=torch.ones_like(x[:,:1])
        y=self.stem((x-self.mean)/self.std); size=y.shape[-2:]; ps=[]
        for l,p in zip(self.layers,self.proj): y=l(y); ps.append(up(p(y),size))
        rgb=self.rgb(torch.cat(ps,1)); zero=torch.zeros_like(rgb)
        f=self.forensic(x) if self.active[1] else zero
        p=c=zero
        if self.active[2] or self.active[3]:
            # Original maps computes both handcrafted maps. Only active learned projections run.
            pm,cm=self.match.maps(x,valid)
            if self.active[2]: p=up(self.match.peer(pm),size)
            if self.active[3]: c=up(self.match.copy(cm),size)
        fs=[rgb,f,p,c]; stacked=torch.cat(fs,1)
        if self.fusion=='concat':
            fused=self.concat(stacked); gate=None
        else:
            gate=self.gate(stacked) if self.fusion=='adaptive' and sum(self.active)>1 else torch.zeros_like(rgb[:,:4])
            gate=gate.masked_fill(~torch.tensor(self.active,device=x.device,dtype=torch.bool)[None,:,None,None],-1e4).softmax(1)
            fused=sum(z*gate[:,i:i+1] for i,z in enumerate(fs))
        hi=self.high(x); out=self.dec(torch.cat([up(fused,hi.shape[-2:]),hi],1))
        return {'mask':up(self.mask(out),x.shape[-2:]),'boundary':up(self.boundary(out),x.shape[-2:]),'gate':gate}
