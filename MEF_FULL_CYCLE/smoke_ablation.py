import torch
from model import MEFNet,loss_fn
from ablation_model import AblationNet,CONFIGS

torch.set_num_threads(2);torch.manual_seed(123)
x=torch.rand(2,3,64,64); v=torch.ones_like(x[:,:1]); y=(x[:,:1]>.85).float()
for exp,old_branch,old_fusion in [('A0','all','adaptive'),('A1','rgb','adaptive'),('A2','forensic','adaptive'),('A6','all','equal')]:
    old=MEFNet(False,old_fusion,old_branch).eval();new=AblationNet(exp).eval();new.load_state_dict(old.state_dict())
    with torch.no_grad():
        a=old(x,v);b=new(x,v)
        for k in ('mask','boundary','gate'):torch.testing.assert_close(a[k],b[k],rtol=0,atol=0)
    print(exp,'original output parity PASS')
for exp in CONFIGS:
    m=AblationNet(exp).train();o=m(x,v);l=loss_fn(o,y,v);assert torch.isfinite(l);l.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
    print(exp,'forward/backward PASS')
