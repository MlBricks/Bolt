import math, hashlib
import torch
from torch import nn
import torch.nn.functional as F
DELTA="delta_v5"; MHA="mha"
D=768; HEADS=8; LAYERS=10; FFN=3072; VOCAB=50257
HALF_LIVES=[.125,.5,2,8,32,64]
USE_TRITON=False
def scan_raw(a,b):
    step=1
    while step<a.shape[1]:
        a,b=(torch.cat((a[:,:step],a[:,step:]*a[:,:-step]),1),
             torch.cat((b[:,:step],b[:,step:]+a[:,step:]*b[:,:-step]),1))
        step*=2
    return b

def vector_scan(a,b,state=None):
    if state is not None:
        b=torch.cat((b[:,:1]+a[:,:1]*state[:,None],b[:,1:]),1)
    if USE_TRITON and a.is_cuda and a.shape[1]<=1024:
        y=AffineScan.apply(a,b)
    else:
        y=scan_raw(a,b)
    return y,y[:,-1]

def rms(x): return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-5)

def rope(x,offset):
    # x [B,H,T,d], adjacent-pair rotary embedding, shared across runs.
    d=x.shape[-1]; assert d%2==0
    pos=torch.arange(offset,offset+x.shape[-2],device=x.device,dtype=torch.float32)
    inv=10000.**(-torch.arange(0,d,2,device=x.device,dtype=torch.float32)/d)
    ang=pos[:,None]*inv[None,:]; c=ang.cos(); s=ang.sin()
    a,b=x.float()[...,::2],x.float()[...,1::2]
    return torch.stack((a*c-b*s,a*s+b*c),dim=-1).flatten(-2).to(x.dtype)

# Shared, non-persistent rotary table. Grow only when a longer context is requested.
_ROPE_TABLES={}
def rope_cached(x,offset):
    d=x.shape[-1]; end=offset+x.shape[-2]; key=(x.device,d)
    table=_ROPE_TABLES.get(key)
    if table is None or table[0].shape[0]<end:
        length=max(4096,end,0 if table is None else 2*table[0].shape[0])
        pos=torch.arange(length,device=x.device,dtype=torch.float32)
        inv=10000.**(-torch.arange(0,d,2,device=x.device,dtype=torch.float32)/d)
        ang=pos[:,None]*inv[None,:]; table=(ang.cos(),ang.sin()); _ROPE_TABLES[key]=table
    c,s=(v[offset:end] for v in table)
    xf=x.float(); a,b=xf[...,::2],xf[...,1::2]
    return torch.stack((a*c-b*s,a*s+b*c),dim=-1).flatten(-2).to(x.dtype)

class Mixer(nn.Module):
    def __init__(self,d,heads,kind):
        super().__init__(); self.d=d; self.h=heads; self.hd=d//heads; self.kind=kind
        self.kvh=1
        assert kind==DELTA
        letters='abur'
        self.packed=nn.Linear(d,len(letters)*d)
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
        if pk is not None: k=torch.cat((pk,k),-2); v=torch.cat((pv,v),-2)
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

class MHAMixer(nn.Module):
    # Conventional learned Q/K/V, independent KV heads, causal softmax.
    def __init__(self,d,heads):
        super().__init__(); self.h=heads; self.hd=d//heads
        self.qkv=nn.Linear(d,3*d); self.out=nn.Linear(d,d,bias=False)
    def forward(self,x,cache=None,keep=False):
        B,N,D=x.shape; pk,pv=(None,None) if cache is None else cache
        offset=0 if pk is None else pk.shape[-2]
        q,k,v=(p.reshape(B,N,self.h,self.hd).transpose(1,2) for p in self.qkv(x).chunk(3,-1))
        q=rope_cached(q,offset); k=rope_cached(k,offset)
        if pk is not None: k=torch.cat((pk,k),-2); v=torch.cat((pv,v),-2)
        mask=None
        if offset and N>1:
            mask=torch.arange(k.shape[-2],device=x.device)[None,:] <= (offset+torch.arange(N,device=x.device))[:,None]
        o=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,is_causal=(offset==0 and N>1),dropout_p=0.)
        return self.out(o.transpose(1,2).reshape(B,N,D)),(k,v) if keep else None

class Block(nn.Module):
    def __init__(self,d,heads,ffn,kind):
        super().__init__(); self.n1=nn.LayerNorm(d); self.n2=nn.LayerNorm(d); self.mix=MHAMixer(d,heads) if kind==MHA else Mixer(d,heads,kind)
        self.ff=nn.Sequential(nn.Linear(d,ffn,bias=False),nn.GELU(approximate='tanh'),nn.Linear(ffn,d,bias=False))
    def forward(self,x,state=None,keep=False):
        y,st=self.mix(self.n1(x),state,keep); x=x+y; return x+self.ff(self.n2(x)),st

class Model(nn.Module):
    def __init__(self,kind,d=D,heads=HEADS,layers=LAYERS,ffn=FFN,vocab=VOCAB,seed=17):
        super().__init__(); self.emb=nn.Embedding(vocab,d); self.blocks=nn.ModuleList([Block(d,heads,ffn,kind) for _ in range(layers)]); self.norm=nn.LayerNorm(d)
        for name,p in self.named_parameters():
            if name.endswith('.mix.packed.weight'):
                letters='abur'
                for block,letter in zip(p.chunk(len(letters),dim=0),letters):
                    original=name.replace('.packed.weight',f'.{letter}.weight')
                    s=int.from_bytes(hashlib.sha256(f'{seed}:{original}'.encode()).digest()[:8],'little')%(2**63-1)
                    nn.init.normal_(block,std=.02,generator=torch.Generator().manual_seed(s))
            elif p.ndim>=2:
                s=int.from_bytes(hashlib.sha256(f'{seed}:{name}'.encode()).digest()[:8],'little')%(2**63-1)
                nn.init.normal_(p,std=.02,generator=torch.Generator().manual_seed(s))
            elif name.endswith('.bias') and not name.endswith(('.mix.packed.bias',)): nn.init.zeros_(p)
    def forward(self,ids,states=None,last_only=False,return_states=False):
        x=self.emb(ids); out=[]
        for i,block in enumerate(self.blocks):
            x,st=block(x,None if states is None else states[i],return_states); out.append(st)
        if last_only: x=x[:,-1:]
        logits=F.linear(self.norm(x),self.emb.weight)
        return (logits,out) if return_states else logits

