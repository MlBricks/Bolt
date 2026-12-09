"""BOLT V5 and Lite V2 mixer math and parameter layout."""
import math
import torch
from torch import nn
import torch.nn.functional as F

HALF_LIVES=[.125,.5,2,8,32,64]

def scan_raw(a,b):
    step=1
    while step<a.shape[1]:
        a,b=(torch.cat((a[:,:step],a[:,step:]*a[:,:-step]),1),
             torch.cat((b[:,:step],b[:,step:]+a[:,step:]*b[:,:-step]),1))
        step*=2
    return b

def vector_scan(a, b, state=None):
    if state is not None:
        b = torch.cat((b[:, :1] + a[:, :1] * state[:, None], b[:, 1:]), 1)
    if a.shape[1] <= 1024:
        from ._kernels import AffineScan
        y = AffineScan.apply(a, b)
    else:
        # Original benchmark's CUDA tensor scan for longer windows.
        y = scan_raw(a, b)
    return y, y[:, -1]

def rms(x): return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-5)

# Shared, non-persistent rotary table. Grow only when a longer context is requested.
_ROPE_TABLES={}
def rope_cached(x,offset):
    d=x.shape[-1]; end=offset+x.shape[-2]; key=(x.device,d)
    table=_ROPE_TABLES.get(key)
    if table is None or table[0].shape[0]<end:
        length=max(4096,end,0 if table is None else 2*table[0].shape[0])
        with torch.inference_mode(False), torch.no_grad():
            # Build ordinary tensors even if first called during generate().
            pos=torch.arange(length,device=x.device,dtype=torch.float32)
            inv=10000.**(-torch.arange(0,d,2,device=x.device,dtype=torch.float32)/d)
            ang=pos[:,None]*inv[None,:]; table=(ang.cos(),ang.sin())
        _ROPE_TABLES[key]=table
    c,s=(v[offset:end] for v in table)
    xf=x.float(); a,b=xf[...,::2],xf[...,1::2]
    return torch.stack((a*c-b*s,a*s+b*c),dim=-1).flatten(-2).to(x.dtype)

class _Mixer(nn.Module):
    def __init__(self,d,heads,lite=False):
        super().__init__(); self.d=d; self.h=heads; self.hd=d//heads
        if type(lite) is not bool: raise TypeError("lite must be a bool")
        self.lite=lite; self.kind="g2_bolt_lite_v2" if lite else "delta_v5"
        self.kvh=1
        letters='aur' if lite else 'abur'
        self.packed=nn.Linear(d,len(letters)*d)
        if lite: self.learned_write=nn.Parameter(torch.ones(d))
        self.ret=nn.Linear(d,d,bias=False); self.state_norm=nn.Parameter(torch.ones(d)); self.gamma=nn.Parameter(torch.tensor(1.))
        # Same historical A-bias initialization as V5, NOT a runtime half-life schedule.
        hl=torch.tensor(HALF_LIVES if heads==6 else torch.logspace(-.9,1.8,heads).tolist()).repeat_interleave(self.hd)
        with torch.no_grad():
            bias=torch.logit(torch.exp(-math.log(2)/hl).clamp(1e-5,1-1e-5))
            self.packed.bias.zero_(); self.packed.bias[:d].copy_(bias)
        self.gate=nn.Linear(d,heads)
        self.out=nn.Linear(d,d,bias=False)
    def terms(self,x):
        p=self.packed(x).float()
        if self.lite:
            ap,up,rp=p.chunk(3,dim=-1)
            a=ap.sigmoid(); u=.1*up.tanh(); r=rp.tanh()
            decay=a; write=(self.learned_write-a)*u
        else:
            ap,bp,up,rp=p.chunk(4,dim=-1)
            a=ap.sigmoid(); beta=bp.sigmoid(); u=.1*up.tanh(); r=rp.tanh()
            decay=a*(1-beta); write=beta*u
        return decay,write,u,r
    def forward(self,x,cache=None,keep=False):
        B,N,D=x.shape; st,pk,pv=(None,None,None) if cache is None else cache
        offset=0 if pk is None else pk.shape[-2]
        decay,write,u,r=self.terms(x)
        if N==1:
            s=write if st is None else write+decay*st[:,None]
            st=s[:,-1]
        else: s,st=vector_scan(decay,write,st)
        sn=rms(s)*self.state_norm; h=sn*(1+r)
        z=x+self.gamma*self.ret(h.to(x.dtype))
        q=z; k=(x+h).reshape(B,N,self.h,self.hd).mean(2); v=(x+u).reshape(B,N,self.h,self.hd).mean(2)
        dtype=torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else x.dtype
        q=q.to(dtype).reshape(B,N,self.h,self.hd).transpose(1,2)
        k=k.to(dtype).reshape(B,N,self.kvh,self.hd).transpose(1,2)
        v=v.to(dtype).reshape(B,N,self.kvh,self.hd).transpose(1,2)
        q=rope_cached(q,offset); k=rope_cached(k,offset)
        if pk is not None:
            if pk.dtype != k.dtype or pv.dtype != v.dtype:
                raise ValueError("Cache precision changed; use consistent autocast/model precision across cached calls")
            k=torch.cat((pk,k),-2); v=torch.cat((pv,v),-2)
        # Store compact cache; expand only transiently for T4-compatible SDPA.
        kk=k if self.kvh==self.h else k.expand(-1,self.h,-1,-1).contiguous()
        vv=v if self.kvh==self.h else v.expand(-1,self.h,-1,-1).contiguous()
        mask=None
        if offset and N>1:
            mask=torch.arange(k.shape[-2],device=x.device)[None,:] <= (offset+torch.arange(N,device=x.device))[:,None]
        o=F.scaled_dot_product_attention(q,kk,vv,attn_mask=mask,is_causal=(offset==0 and N>1),dropout_p=0.)
        o=o.transpose(1,2)
        o=o*(2*self.gate(z).sigmoid()).unsqueeze(-1).to(o.dtype)
        return self.out(o.reshape(B,N,D)),(st,k,v) if keep else None

