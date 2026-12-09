"""Full 768/8/96 training step, including optimizer allocation; run on each GPU."""
import argparse
import torch
from mlbricks import BOLTConfig,BOLTModel
p=argparse.ArgumentParser(); p.add_argument('--device',default='cuda:0'); p.add_argument('--layers',type=int,default=10); p.add_argument('--batch',type=int,default=4); p.add_argument('--context',type=int,default=512); p.add_argument('--lite',action='store_true'); args=p.parse_args()
torch.cuda.set_device(args.device)
torch.cuda.reset_peak_memory_stats()
m=BOLTModel(BOLTConfig(num_hidden_layers=args.layers,lite=args.lite),device=args.device)
opt=torch.optim.AdamW(m.parameters(),lr=3e-4,betas=(.9,.95),weight_decay=.1,fused=True)
scaler=torch.amp.GradScaler('cuda',init_scale=1024)
ids=torch.randint(m.config.vocab_size,(args.batch,args.context+1),device=m.device)
for _ in range(2):
    opt.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.float16):
        out=m(ids[:,:-1],labels=ids[:,1:],labels_are_shifted=True)
    scaler.scale(out.loss).backward(); scaler.unscale_(opt)
    assert torch.isfinite(out.loss) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    torch.nn.utils.clip_grad_norm_(m.parameters(),1.); scaler.step(opt); scaler.update()
    del out
assert all(torch.isfinite(p).all() for p in m.parameters())
torch.cuda.synchronize()
print('PREFLIGHT_PASSED',args.device,'lite',args.lite,'params',m.num_parameters(),'peak_allocated_GiB',torch.cuda.max_memory_allocated()/2**30,'peak_reserved_GiB',torch.cuda.max_memory_reserved()/2**30)
