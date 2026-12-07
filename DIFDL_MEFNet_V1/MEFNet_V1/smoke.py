import json,torch,time
from model import MEFNet,loss_fn
torch.set_num_threads(4);torch.manual_seed(42);m=MEFNet();x=torch.rand(2,3,128,128);y=torch.zeros(2,1,128,128);y[0,:,30:55,20:60]=1;v=torch.ones_like(y);opt=torch.optim.AdamW(m.parameters(),lr=1e-4);start=time.time();out=m(x,v);loss=loss_fn(out,y,v);loss.backward();opt.step();assert out['mask'].shape==y.shape;assert torch.isfinite(loss);assert torch.allclose(out['gate'].sum(1),torch.ones_like(out['gate'][:,0]),atol=1e-5);assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters());m.eval()
with torch.no_grad():
 for branch in ['rgb','forensic','all']:
  m.branches=branch;o=m(x,v);assert o['mask'].shape==y.shape and torch.isfinite(o['mask']).all()
 m.branches='all';o=m(torch.rand(1,3,512,512));assert o['mask'].shape==(1,1,512,512) and torch.isfinite(o['mask']).all()
r={'status':'PASS','device':'CPU','torch':torch.__version__,'parameters':sum(p.numel() for p in m.parameters()),'train_shape':list(x.shape),'inference_shape':[1,3,512,512],'loss':float(loss.detach()),'elapsed_seconds':time.time()-start,'note':'Random tensors only; not accuracy evaluation.'};print(json.dumps(r,indent=2));open('smoke_result.json','w').write(json.dumps(r,indent=2))
