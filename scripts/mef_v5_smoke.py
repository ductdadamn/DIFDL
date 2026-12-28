import torch
import gc
from mef_v5_campaign import Net, ARMS

assert torch.cuda.is_available()

device=torch.device("cuda")

for arm in ARMS:
    model=Net(arm,False).to(device)
    model.train()

    x=torch.rand(2,3,512,512,device=device)
    valid=torch.ones(2,1,512,512,device=device)

    result=model(x,valid)

    assert result["mask"].shape==(2,1,512,512)
    assert result["boundary"].shape==(2,1,512,512)

    loss=(
        result["mask"].square().mean()
        +result["boundary"].square().mean()
    )

    assert torch.isfinite(loss)
    loss.backward()

    for name,p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(),name

    params=sum(p.numel() for p in model.parameters())

    print(
        arm,
        "PASS",
        "parameters=",params,
        "loss=",float(loss.detach()),
        flush=True
    )

    del model,x,valid,result,loss,p
    gc.collect()
    torch.cuda.empty_cache()

print("ALL V5 ARCHITECTURES PASSED",flush=True)
