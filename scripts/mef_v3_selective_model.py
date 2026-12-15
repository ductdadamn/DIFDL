"""G4: valid-region channel gain normalization for visual paths only.
The forensic, peer and copy paths always receive the original observed RGB.
No added trainable parameters. Not an exact invariant to clipping or spatial illumination.
"""
import torch
from mef_v2_phase2_model import Phase2Net
from model import up

def visual_view(x, valid):
    # Compute image-wide gains in float32, excluding padding; preserve mean intensity.
    xf=x.float(); v=valid.float()
    means=(xf*v).sum((2,3),keepdim=True)/v.sum((2,3),keepdim=True).clamp_min(1.)
    target=means.mean(1,keepdim=True)
    gain=(target/means.clamp_min(.05)).clamp(.5,2.)
    return torch.where(v.bool(),(xf*gain).clamp(0.,1.),xf).to(x.dtype)

class SelectiveNet(Phase2Net):
    def __init__(self,pretrained=False,refine=False,reliability=False):
        if refine or reliability:raise ValueError('G4 only supports S0 configuration')
        super().__init__(pretrained,False,False)
    def forward(self,x,valid=None):
        if x.shape[-2]%32 or x.shape[-1]%32:raise ValueError('multiple of 32 required')
        if valid is None:valid=torch.ones_like(x[:,:1])
        xv=visual_view(x,valid)
        y=self.stem((xv-self.mean)/self.std);size=y.shape[-2:];ps=[]
        for layer,proj in zip(self.layers,self.proj):
            y=layer(y);ps.append(up(proj(y),size))
        rgb=self.rgb(torch.cat(ps,1))
        f=self.forensic(x);pm,cm=self.match.maps(x,valid)
        p=up(self.match.peer(pm),size);c=up(self.match.copy(cm),size)
        fs=[rgb,f,p,c];gate=self.gate(torch.cat(fs,1)).softmax(1)
        fused=sum(z*gate[:,i:i+1] for i,z in enumerate(fs))
        hi=self.high(xv);dec=self.dec(torch.cat([up(fused,hi.shape[-2:]),hi],1))
        return {'mask':up(self.mask(dec),x.shape[-2:]),'boundary':up(self.boundary(dec),x.shape[-2:]),'gate':gate}
