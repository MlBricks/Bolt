import importlib.util
import pytest
import torch
import torch.nn.functional as F
from mlbricks import Bolt,BOLTConfig,BOLTModel
from mlbricks.bolt import _core
import mlbricks.bolt.model as model_module
import mlbricks.bolt.attention as attention_module
from reference_v5 import Model as Reference
from reference_v5 import DELTA, vector_scan as reference_scan
from reference_lite import Model as LiteReference, LITE

# Local CPU execution is strictly a private test harness, not a runtime backend.
@pytest.fixture
def reference_mode(monkeypatch):
    monkeypatch.setattr(model_module,'resolve_cuda',lambda _:torch.device('cpu'))
    monkeypatch.setattr(attention_module,'resolve_cuda',lambda _:torch.device('cpu'))
    monkeypatch.setattr(model_module,'place',lambda x,p:x.to(p.device))
    monkeypatch.setattr(attention_module,'place',lambda x,p:x.to(p.device))
    monkeypatch.setattr(_core,'vector_scan',reference_scan)
    _core._ROPE_TABLES.clear()
    yield
    _core._ROPE_TABLES.clear()


def cfg(lite=False):
    return BOLTConfig(lite=lite,vocab_size=97,hidden_size=32,num_hidden_layers=2,num_attention_heads=4,intermediate_size=64,max_position_embeddings=128)


def test_config(tmp_path):
    c=BOLTConfig(); assert c.head_dim==96 and c.num_key_value_heads==1 and c.intermediate_size==3072
    c.save_pretrained(tmp_path); assert BOLTConfig.from_pretrained(tmp_path)==c
    with pytest.raises(ValueError): BOLTConfig(hidden_size=30,num_attention_heads=6)
    with pytest.raises(ValueError): BOLTConfig(dropout=.1)


def test_cpu_rejection():
    if torch.cuda.is_available():
        with pytest.raises(ValueError): Bolt(32,4,device='cpu')
    else:
        with pytest.raises(RuntimeError,match='CUDA'): Bolt(32,4)
        with pytest.raises(RuntimeError,match='CUDA'): BOLTModel(cfg())


def check_reference(m,ref,ids):
    assert list(m.state_dict())==list(ref.state_dict())
    for k,v in m.state_dict().items(): torch.testing.assert_close(v,ref.state_dict()[k],rtol=0,atol=0)
    y=m(ids).logits; z=ref(ids)
    torch.testing.assert_close(y,z,rtol=5e-4,atol=5e-5)
    y.square().mean().backward(); z.square().mean().backward()
    for (k,p),(k2,q) in zip(m.named_parameters(),ref.named_parameters()):
        assert k==k2
        torch.testing.assert_close(p.grad,q.grad,rtol=5e-4,atol=5e-5)


def test_reference_parity(reference_mode):
    m=BOLTModel(cfg()); ref=Reference(DELTA,d=32,heads=4,layers=2,ffn=64,vocab=97)
    ids=torch.randint(97,(2,17)); check_reference(m,ref,ids)


def check_cache(m,ids):
    m.eval()
    with torch.no_grad():
        full=m(ids).logits
        first=m(ids[:,:5],use_cache=True); second=m(ids[:,5:11],past_key_values=first.past_key_values,use_cache=True)
        third=m(ids[:,11:],past_key_values=second.past_key_values,use_cache=True)
        torch.testing.assert_close(full,torch.cat([first.logits,second.logits,third.logits],1),rtol=5e-4,atol=5e-5)
        for s,k,v in third.past_key_values:
            assert s.dtype==torch.float32 and k.shape==(2,1,ids.shape[1],8) and v.shape==k.shape
        changed=ids.clone(); changed[:,5:]=(changed[:,5:]+1)%97
        torch.testing.assert_close(full[:,:5],m(changed).logits[:,:5],rtol=5e-4,atol=5e-5)
        out=m(ids,labels=ids)
        torch.testing.assert_close(out.loss,F.cross_entropy(full[:,:-1].reshape(-1,97).float(),ids[:,1:].reshape(-1)))
        out2=m(ids,labels=ids,labels_are_shifted=True)
        torch.testing.assert_close(out2.loss,F.cross_entropy(full.reshape(-1,97).float(),ids.reshape(-1)))


@pytest.mark.parametrize("lite", [False, True])
def test_cache_loss_generation_save(reference_mode,tmp_path,lite):
    m=BOLTModel(cfg(lite)); ids=torch.randint(97,(2,17)); check_cache(m,ids)
    # Prefill via multiple chunks and single-token decode vs full recomputation.
    a=m.generate(ids,max_new_tokens=5,do_sample=False,prefill_chunk_size=7)
    b=m.generate(ids,max_new_tokens=5,do_sample=False,use_cache=False)
    assert torch.equal(a,b) and a.shape==(2,22)
    m.save_pretrained(tmp_path); n=BOLTModel.from_pretrained(tmp_path)
    torch.testing.assert_close(m(ids).logits,n(ids).logits,rtol=0,atol=0)
    weights=tmp_path/'weights.pt'; torch.save(m.state_dict(),weights)
    n=BOLTModel.from_benchmark_checkpoint(weights,cfg(lite))
    with pytest.raises(ValueError,match="variant"): BOLTModel.from_benchmark_checkpoint(weights,cfg(not lite))
    torch.testing.assert_close(m(ids).logits,n(ids).logits,rtol=0,atol=0)
    checkpoint=tmp_path/'latest.pt'; torch.save({'model':m.state_dict(),'config':dict(kind=LITE if lite else 'delta_v5',d=32,heads=4,layers=2,ffn=64,seed=17)},checkpoint)
    n=BOLTModel.from_benchmark_checkpoint(checkpoint)
    assert n.config.lite is lite
    torch.testing.assert_close(m(ids).logits,n(ids).logits,rtol=0,atol=0)
    assert m.cache_size(context_length=17)['kv_bytes']==2*2*17*8*2
    assert m.num_parameters()==sum(p.numel() for p in m.parameters())


@pytest.mark.parametrize("lite", [False, True])
def test_layer_and_rope_inference_then_backward(reference_mode,lite):
    layer=Bolt(32,4,lite=lite); x=torch.randn(2,13,32,requires_grad=True)
    with torch.inference_mode(): layer(x)
    y=layer(x); assert y.shape==x.shape
    y.square().mean().backward(); assert torch.isfinite(x.grad).all()


cuda=pytest.mark.skipif(not torch.cuda.is_available() or importlib.util.find_spec('triton') is None,reason='CUDA + Triton required')

@pytest.mark.cuda
@cuda
def test_cuda_scan_and_grad():
    from mlbricks.bolt._kernels import AffineScan
    for B,N,D in [(2,13,7),(1,1,32),(4,512,768),(2,257,24),(1,1024,96)]:
        a=torch.rand(B,N,D,device='cuda',requires_grad=True); b=torch.randn_like(a,requires_grad=True)
        g=torch.randn_like(a); y=AffineScan.apply(a,b); ref=_core.scan_raw(a,b)+0*a
        torch.testing.assert_close(y,ref,atol=2e-5,rtol=2e-5)
        for u,v in zip(torch.autograd.grad(y,(a,b),g),torch.autograd.grad(ref,(a,b),g)):
            torch.testing.assert_close(u,v,atol=5e-5,rtol=5e-5)

@pytest.mark.cuda
@cuda
@pytest.mark.parametrize("lite", [False, True])
def test_cuda_model_reference_and_cache(lite):
    m=BOLTModel(cfg(lite)); ref=(LiteReference if lite else Reference)(LITE if lite else DELTA,d=32,heads=4,layers=2,ffn=64,vocab=97).to(m.device)
    ids=torch.randint(97,(2,17),device=m.device)
    check_reference(m,ref,ids); check_cache(m,ids)
    assert Bolt(32,4,lite=lite)(torch.randn(2,13,32)).is_cuda
    assert m.generate(ids,max_new_tokens=3,do_sample=False).shape==(2,20)

@pytest.mark.cuda
@cuda
@pytest.mark.parametrize("lite", [False, True])
def test_cuda_fp16_training(lite):
    m=BOLTModel(cfg(lite)); ids=torch.randint(97,(2,17)); opt=torch.optim.AdamW(m.parameters(),lr=3e-4)
    scaler=torch.amp.GradScaler('cuda',init_scale=1024)
    with torch.autocast('cuda',dtype=torch.float16): loss=m(ids,labels=ids).loss
    scaler.scale(loss).backward(); scaler.unscale_(opt)
    assert torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    scaler.step(opt); scaler.update(); assert all(torch.isfinite(p).all() for p in m.parameters())


def test_lite_reference_and_shared_initialization(reference_mode):
    a=BOLTModel(cfg()); b=BOLTModel(cfg(True)); ref=LiteReference(LITE,d=32,heads=4,layers=2,ffn=64,vocab=97)
    ids=torch.randint(97,(2,17)); check_reference(b,ref,ids)
    for k,v in b.state_dict().items():
        if k.endswith('.mix.learned_write'):
            torch.testing.assert_close(v,torch.ones_like(v))
        elif '.mix.packed.' in k:
            chunks=a.state_dict()[k].chunk(4,dim=0)
            torch.testing.assert_close(v,torch.cat([chunks[i] for i in (0,2,3)],0),atol=0,rtol=0)
        else: torch.testing.assert_close(v,a.state_dict()[k],atol=0,rtol=0)
    assert a.num_parameters()-b.num_parameters()==2*32**2
    assert BOLTConfig().lite is False
    with pytest.raises(TypeError): BOLTConfig(lite='false')
