"""Triton FP32 affine scan, extracted from the V5 benchmark."""
import torch
import triton
import triton.language as tl

@triton.jit
def compose(al,bl,ar,br):
    return ar*al, br+ar*bl

@triton.jit
def scan_fwd(A,B,Y,N:tl.constexpr,DIM:tl.constexpr,BT:tl.constexpr,BD:tl.constexpr):
    batch=tl.program_id(0); d=tl.program_id(1)*BD+tl.arange(0,BD)
    t=tl.arange(0,BT)
    off=(batch*N+t[:,None])*DIM+d[None,:]
    valid=(t[:,None]<N)&(d[None,:]<DIM)
    a=tl.load(A+off,valid,other=1.).to(tl.float32)
    b=tl.load(B+off,valid,other=0.).to(tl.float32)
    _,y=tl.associative_scan((a,b),0,compose)
    tl.store(Y+off,y,valid)

@triton.jit
def scan_bwd(A,Y,G,DA,DB,N:tl.constexpr,DIM:tl.constexpr,BT:tl.constexpr,BD:tl.constexpr):
    batch=tl.program_id(0); d=tl.program_id(1)*BD+tl.arange(0,BD)
    # Scan in reverse order: adj[t] = grad[t] + a[t+1]*adj[t+1].
    t=N-1-tl.arange(0,BT)
    off=(batch*N+t[:,None])*DIM+d[None,:]
    valid=(t[:,None]>=0)&(d[None,:]<DIM)
    a=tl.load(A+off+DIM,valid&(t[:,None]+1<N),other=0.).to(tl.float32)
    g=tl.load(G+off,valid,other=0.).to(tl.float32)
    _,adj=tl.associative_scan((a,g),0,compose)
    prev=tl.load(Y+off-DIM,valid&(t[:,None]>0),other=0.).to(tl.float32)
    tl.store(DA+off,adj*prev,valid); tl.store(DB+off,adj,valid)

class AffineScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx,a,b):
        a=a.contiguous(); b=b.contiguous(); y=torch.empty_like(b)
        B,N,D=a.shape; bd=16
        with torch.cuda.device(a.device):
            scan_fwd[(B,triton.cdiv(D,bd))](a,b,y,N,D,triton.next_power_of_2(N),bd,num_warps=4)
        ctx.save_for_backward(a,y); return y
    @staticmethod
    def backward(ctx,g):
        a,y=ctx.saved_tensors; g=g.contiguous().float(); da=torch.empty_like(a); db=torch.empty_like(a)
        B,N,D=a.shape; bd=16
        with torch.cuda.device(a.device):
            scan_bwd[(B,triton.cdiv(D,bd))](a,y,g,da,db,N,D,triton.next_power_of_2(N),bd,num_warps=4)
        return da,db

