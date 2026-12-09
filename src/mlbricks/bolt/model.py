from dataclasses import dataclass
import hashlib
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from .config import BOLTConfig
from ._core import _Mixer
from ._device import resolve_cuda, place
from .attention import validate_cache

@dataclass
class BOLTOutput:
    logits: torch.Tensor
    loss: torch.Tensor | None = None
    past_key_values: tuple | None = None

class _Block(nn.Module):
    def __init__(self, d, heads, ffn, lite=False):
        super().__init__()
        self.n1=nn.LayerNorm(d); self.n2=nn.LayerNorm(d)
        self.mix=_Mixer(d,heads,lite=lite)
        self.ff=nn.Sequential(nn.Linear(d,ffn,bias=False),nn.GELU(approximate='tanh'),nn.Linear(ffn,d,bias=False))
    def forward(self, x, state=None, keep=False):
        y,st=self.mix(self.n1(x),state,keep); x=x+y
        return x+self.ff(self.n2(x)),st

class BOLTModel(nn.Module):
    """CUDA-only causal LM with the V5 or Lite V2 benchmark parameter layout."""
    def __init__(self, config: BOLTConfig, *, device=None):
        super().__init__()
        if not isinstance(config,BOLTConfig):
            raise TypeError('config must be BOLTConfig')
        config.__post_init__()
        target=resolve_cuda(device)
        self.config=config
        d=config.hidden_size
        self.emb=nn.Embedding(config.vocab_size,d)
        self.blocks=nn.ModuleList([_Block(d,config.num_attention_heads,config.intermediate_size,lite=config.lite) for _ in range(config.num_hidden_layers)])
        self.norm=nn.LayerNorm(d)
        # Preserve deterministic benchmark initialization, including parameter names.
        for name,p in self.named_parameters():
            if name.endswith('.mix.packed.weight'):
                letters='aur' if config.lite else 'abur'
                for block,letter in zip(p.chunk(len(letters),dim=0),letters):
                    original=name.replace('.packed.weight',f'.{letter}.weight')
                    seed=int.from_bytes(hashlib.sha256(f'{config.seed}:{original}'.encode()).digest()[:8],'little')%(2**63-1)
                    nn.init.normal_(block,std=.02,generator=torch.Generator().manual_seed(seed))
            elif p.ndim>=2:
                seed=int.from_bytes(hashlib.sha256(f'{config.seed}:{name}'.encode()).digest()[:8],'little')%(2**63-1)
                nn.init.normal_(p,std=.02,generator=torch.Generator().manual_seed(seed))
            elif name.endswith('.bias') and not name.endswith('.mix.packed.bias'):
                nn.init.zeros_(p)
        self.to(target)

    @property
    def device(self):
        return self.emb.weight.device

    def _offset(self, caches, batch):
        if caches is None:
            return 0
        if len(caches)!=len(self.blocks):
            raise ValueError('One cache is required per BOLT block')
        lengths=[validate_cache(c,batch,self.config.hidden_size,self.config.head_dim,self.device) for c in caches]
        if any(c is None for c in caches) or len(set(lengths))!=1:
            raise ValueError('All layer caches must be present and have equal context length')
        return lengths[0]

    def forward(self, input_ids, labels=None, *, past_key_values=None, use_cache=False,
                last_only=False, labels_are_shifted=False):
        ids=place(input_ids,self.emb.weight)
        if ids.ndim!=2 or ids.shape[0]==0 or ids.shape[1]==0 or ids.dtype not in (torch.int32,torch.int64):
            raise ValueError('input_ids must be a nonempty integer tensor [batch, time]')
        offset=self._offset(past_key_values,ids.shape[0])
        if offset+ids.shape[1]>self.config.max_position_embeddings:
            raise ValueError('Context exceeds max_position_embeddings')
        if labels is not None and last_only:
            raise ValueError('last_only cannot be used with labels')
        if labels is not None:
            labels=place(labels,self.emb.weight)
            if labels.shape!=ids.shape or labels.dtype not in (torch.int32,torch.int64):
                raise ValueError('labels must match input_ids shape and have integer dtype')
            if not labels_are_shifted and ids.shape[1]<2:
                raise ValueError('Unshifted labels require at least two input tokens')
        x=self.emb(ids); caches=[]
        for i,block in enumerate(self.blocks):
            x,st=block(x,None if past_key_values is None else past_key_values[i],use_cache)
            if use_cache: caches.append(st)
        if last_only: x=x[:,-1:]
        logits=F.linear(self.norm(x),self.emb.weight)
        loss=None
        if labels is not None:
            pred=logits if labels_are_shifted else logits[:,:-1]
            target=labels if labels_are_shifted else labels[:,1:]
            loss=F.cross_entropy(pred.reshape(-1,self.config.vocab_size).float(),target.reshape(-1).long(),ignore_index=-100)
        return BOLTOutput(logits,loss,tuple(caches) if use_cache else None)

    @torch.inference_mode()
    def generate(self,input_ids,*,max_new_tokens=128,temperature=1.0,top_k=0,top_p=1.0,
                 do_sample=True,eos_token_id=None,use_cache=True,prefill_chunk_size=512):
        if not isinstance(max_new_tokens,int) or max_new_tokens<0 or not isinstance(prefill_chunk_size,int) or prefill_chunk_size<=0:
            raise ValueError('Invalid generation length or prefill_chunk_size')
        if not 0<top_p<=1 or temperature<=0 or not isinstance(top_k,int) or top_k<0:
            raise ValueError('Require temperature > 0, top_k >= 0 and 0 < top_p <= 1')
        ids=place(input_ids,self.emb.weight)
        if ids.ndim!=2 or ids.shape[0]==0 or ids.shape[1]==0 or ids.dtype not in (torch.int32,torch.int64):
            raise ValueError('input_ids must be a nonempty integer tensor [batch, time]')
        if ids.shape[1]+max_new_tokens>self.config.max_position_embeddings:
            raise ValueError('Requested generation exceeds max_position_embeddings')
        if eos_token_id is not None and not 0<=eos_token_id<self.config.vocab_size:
            raise ValueError('Invalid eos_token_id')
        if max_new_tokens==0: return ids
        was_training=self.training; self.eval()
        try:
            cache=None
            if use_cache:
                for start in range(0,ids.shape[1],prefill_chunk_size):
                    out=self(ids[:,start:start+prefill_chunk_size],past_key_values=cache,use_cache=True,last_only=True)
                    cache=out.past_key_values
            else:
                out=self(ids,last_only=True)
            result=ids; finished=torch.zeros(ids.shape[0],dtype=torch.bool,device=ids.device)
            for step in range(max_new_tokens):
                scores=out.logits[:,-1].float()/temperature
                if do_sample:
                    if top_k:
                        k=min(top_k,scores.shape[-1]); cutoff=scores.topk(k).values[:,-1:]
                        scores=scores.masked_fill(scores<cutoff,float('-inf'))
                    if top_p<1:
                        sorted_scores,indices=scores.sort(descending=True)
                        remove=sorted_scores.softmax(-1).cumsum(-1)>top_p
                        remove[:,1:]=remove[:,:-1].clone(); remove[:,0]=False
                        scores=sorted_scores.masked_fill(remove,float('-inf'))
                        next_id=indices.gather(-1,torch.multinomial(scores.softmax(-1),1))
                    else:
                        next_id=torch.multinomial(scores.softmax(-1),1)
                else:
                    next_id=scores.argmax(-1,keepdim=True)
                if eos_token_id is not None:
                    next_id=torch.where(finished[:,None],eos_token_id,next_id)
                    finished |= next_id[:,0]==eos_token_id
                result=torch.cat((result,next_id),dim=1)
                if step==max_new_tokens-1 or (eos_token_id is not None and finished.all().item()): break
                out=self(next_id if use_cache else result,past_key_values=cache,use_cache=use_cache,last_only=True)
                cache=out.past_key_values
            return result
        finally:
            self.train(was_training)

    def num_parameters(self, trainable_only=False):
        return sum(p.numel() for p in self.parameters() if not trainable_only or p.requires_grad)

    def cache_size(self,batch_size=1,context_length=512,dtype=torch.float16):
        if batch_size<=0 or context_length<0: raise ValueError('Invalid cache dimensions')
        c=self.config; b=torch.empty((),dtype=dtype).element_size()
        kv=2*batch_size*c.num_hidden_layers*context_length*c.head_dim*b
        state=4*batch_size*c.num_hidden_layers*c.hidden_size
        mha=kv*c.num_attention_heads
        return dict(kv_bytes=kv,state_bytes=state,total_bytes=kv+state,mha_kv_bytes=mha,
                    kv_reduction_percent=100*(1-1/c.num_attention_heads))

    def save_pretrained(self,path):
        path=Path(path); self.config.save_pretrained(path)
        torch.save({k:v.detach().cpu() for k,v in self.state_dict().items()},path/'model.pt')

    @classmethod
    def from_pretrained(cls,path,*,device=None):
        path=Path(path); model=cls(BOLTConfig.from_pretrained(path),device=device)
        model.load_state_dict(torch.load(path/'model.pt',map_location='cpu',weights_only=True),strict=True)
        model.eval(); return model

    @classmethod
    def from_benchmark_checkpoint(cls,path,config=None,*,device=None):
        """Load original weights.pt or latest.pt; raw weights require explicit config."""
        data=torch.load(path,map_location='cpu',weights_only=True)
        if 'model' in data:
            meta=data.get('config',{})
            kind=meta.get('kind')
            if kind not in (None,'delta_v5','delta_reuse_v5_fused','g2_bolt_lite_v2'):
                raise ValueError('Checkpoint is not a supported BOLT model')
            inferred_lite=any(k.endswith('.mix.learned_write') for k in data['model'])
            if kind is not None and (kind=='g2_bolt_lite_v2') != inferred_lite:
                raise ValueError('Checkpoint kind conflicts with parameter layout')
            if config is not None and config.lite != inferred_lite:
                raise ValueError('Checkpoint variant conflicts with config.lite')
            if config is None:
                if not all(k in meta for k in ('d','heads','layers','ffn')):
                    raise ValueError('Checkpoint lacks dimensions; provide BOLTConfig')
                config=BOLTConfig(hidden_size=meta['d'],num_attention_heads=meta['heads'],num_hidden_layers=meta['layers'],intermediate_size=meta['ffn'],vocab_size=data['model']['emb.weight'].shape[0],seed=meta.get('seed',17),lite=inferred_lite)
            else:
                for key,attr in [('d','hidden_size'),('heads','num_attention_heads'),('layers','num_hidden_layers'),('ffn','intermediate_size')]:
                    if key in meta and meta[key]!=getattr(config,attr): raise ValueError(f'Checkpoint {key} conflicts with config')
            data=data['model']
        if config is None: raise ValueError('Raw weights.pt requires BOLTConfig including exact head count')
        if config.lite != any(k.endswith('.mix.learned_write') for k in data):
            raise ValueError('Checkpoint variant conflicts with config.lite')
        model=cls(config,device=device); model.load_state_dict(data,strict=True); model.eval(); return model
