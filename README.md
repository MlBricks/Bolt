# MLBricks BOLT

**CUDA-native causal attention and language models.** This release candidate packages the evolved BOLT architecture tested internally as Delta-BOLT V5. The public name is BOLT. Set `lite=True` to select the exact G2-BOLT Lite V2 recurrence; the default is `lite=False` (Delta-BOLT V5). Both use the shared Triton scan implementation. The original research paper describes BOLT-AD/FD, not this exact implementation; its benchmark numbers must not be attributed to V5.

## Install and validate

Use Linux x86-64, Python 3.10+, an NVIDIA CUDA GPU and a compatible CUDA-enabled PyTorch/Triton installation. The notebook was designed for Tesla T4 (SM75); compatibility of the installed Triton build must be verified. BF16 requires hardware support; use FP16 autocast on T4. No CPU execution backend is exposed.

```bash
pip install -e '.[test,examples]'
python -m pytest -q
```

Run `python examples/preflight.py --device cuda:0` and `python examples/preflight.py --device cuda:0 --lite` on each target GPU before release. For a built wheel use `pip install /path/to/mlbricks_bolt-1.0.0-py3-none-any.whl`. After owner approval, GPU validation and publication, the intended installation is `pip install mlbricks-bolt`.

## Standalone attention

```python
import torch
from mlbricks import Bolt

attention = Bolt(dim=768, num_heads=8)
x = torch.randn(4, 512, 768)
y = attention(x)
print(y.shape) # [4, 512, 768]
```

Constructors automatically initialize on the current CUDA device; optional `device="cuda:1"` selects another GPU. Inputs are transferred internally if needed, outputs remain on CUDA. To avoid repeated host transfers, create tensors on `attention.packed.weight.device` for performance-critical loops. The module does not silently move parameters to CPU. No `.cuda()` call is required.

## Select BOLT Lite

```python
from mlbricks import Bolt, BOLTModel, BOLTConfig
layer = Bolt(dim=768, num_heads=8, lite=True)
model = BOLTModel(BOLTConfig(lite=True))
```

`lite=False` (default) selects BOLT. The flag is saved in `config.json`; old configs default to False. Lite saves exactly DÂ² parameters per layer, has the same compact KV and FP32 recurrent-state sizes, and is a distinct architecture requiring its own trained weights. Do not switch variants on a trained checkpoint or reuse caches across variants.

## Language model

```python
from mlbricks import BOLTModel, BOLTConfig

config = BOLTConfig(
    vocab_size=50257,
    hidden_size=768,
    num_hidden_layers=10,
    num_attention_heads=8,
    intermediate_size=3072,
    max_position_embeddings=65536,
)
model = BOLTModel(config)
```

This is a randomly initialized model, not a pretrained checkpoint. The configuration uses one shared KV head of width 96, tied embeddings, pre-LayerNorm blocks, and GELU FFN. Only zero dropout and tied embeddings are supported in this release, preserving the benchmark. The context limit is a configured maximum, not a measured memory or quality guarantee.

## Training

```python
import torch
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(.9,.95), weight_decay=.1)
scaler = torch.amp.GradScaler('cuda', init_scale=1024)
ids = torch.randint(config.vocab_size, (4,512))
optimizer.zero_grad(set_to_none=True)
with torch.autocast('cuda', dtype=torch.float16):
    loss = model(ids, labels=ids).loss
scaler.scale(loss).backward()
scaler.unscale_(optimizer)
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
scaler.step(optimizer)
scaler.update()
```

`labels=ids` shifts labels internally. For the notebook's already shifted targets use `labels_are_shifted=True`. Label value `-100` is ignored. Pass unpadded contiguous token windows (attention masks, padding-aware batched generation and packed document boundaries are not implemented). Use FP32 parameters and autocast rather than converting the model to half for training.

## Generation and cached decoding

```python
from transformers import AutoTokenizer
import torch
tokenizer = AutoTokenizer.from_pretrained('gpt2')
ids = tokenizer('Artificial intelligence is', return_tensors='pt').input_ids
# Load trained weights before meaningful text generation.
with torch.autocast('cuda', dtype=torch.float16):
    output = model.generate(ids, max_new_tokens=128, temperature=0.8,
                            top_k=50, top_p=0.95,
                            eos_token_id=tokenizer.eos_token_id)
print(tokenizer.decode(output[0].tolist(), skip_special_tokens=True))
```

`generate()` supports greedy (`do_sample=False`) or sampled decoding, EOS stopping, optional cache, and chunked prefill. It returns the prompt plus generated tokens on CUDA and restores the previous training/eval mode. Generation uses the caller's precision; use a consistent autocast context for all steps. All sequences in a batch must be unpadded and start with the same length.

```python
with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
    out = model(ids, use_cache=True, last_only=True)
    next_id = out.logits[:, -1].argmax(-1, keepdim=True)
    out = model(next_id, past_key_values=out.past_key_values,
                use_cache=True, last_only=True)
```

Each layer cache is `(state, key, value)` with state `[B,D]` FP32, keys and values `[B,1,T,D/H]`. Keep precision consistent between cache calls. For standalone layer: `y, cache = attention(x, use_cache=True)` then `attention(x_next, past_key_value=cache, use_cache=True)`. Never reuse a cache for a different batch or unrelated prefix.

## Checkpoints

```python
model.save_pretrained('./bolt-model')
model = BOLTModel.from_pretrained('./bolt-model')
# Exact notebook dimensions/head count are required for a raw state_dict:
model = BOLTModel.from_benchmark_checkpoint('weights.pt', config=config)
# latest.pt with benchmark config metadata also supported:
# model = BOLTModel.from_benchmark_checkpoint('latest.pt')
```

The parameter keys match the V5 depth-sweep worker and the original Lite V2 comparison worker. Raw Lite weights require `config=BOLTConfig(..., lite=True)`; benchmark metadata is recognized automatically. `from_benchmark_checkpoint` loads model weights only, not optimizer/scaler or progress. Use only trusted checkpoints. `save_pretrained` writes config.json and model.pt; not a Hugging Face Transformers model registration.

## Cache statistics

```python
print(model.num_parameters())
print(model.cache_size(batch_size=1, context_length=65536, dtype=torch.float16))
```

For 768 channels, eight heads and ten layers, logical growing KV storage is 87.5% lower than equal-depth MHA; at 64 heads the KV-only reduction is 98.4375%. Constant-size FP32 recurrence is additional. Temporary attention expansion, allocator and weights are excluded. The exact notebook SDPA path expands K/V transiently across heads, and the cache grows via concatenation; no claim of constant-time decoding or measured speedup is made.

## Architecture and implementation

- Packed `a,b,u,r` projections; decay `sigmoid(a)*(1-sigmoid(b))`, write `sigmoid(b)*0.1*tanh(u)`.
- Lite: packed `a,u,r`; decay `sigmoid(a)`, write `(learned_write-sigmoid(a))*0.1*tanh(u)`, with learned write vector initialized to ones.
- FP32 affine recurrent state, RMS normalization, read gate and learned return projection.
- Query from recurrently enhanced input; compact K/V via head averaging, adjacent-pair RoPE, causal softmax and adaptive output-head gate.
- Triton associative forward and reverse-gradient scans for windows up to 1024 tokens; the original benchmark's native CUDA tensor scan for longer windows; single-token recurrent update for decode.
- No CPU fallback; no public backend selector. GPU kernels remain subject to device/compiler validation.

See `PROVENANCE.md` for exact source provenance and `tests/` for parity checks. No pretrained weights are distributed. The original paper is cited in `CITATION.cff` as prior work; new experimental claims require V5 results.

## Namespace and release checklist

This source tree exports `Bolt`, `BOLTModel`, `BOLTConfig` and `BOLTOutput` from `mlbricks`. If another MLBricks distribution owns `mlbricks/__init__.py`, merge these exports into that canonical package before releasing to avoid overlapping file ownership; `extend_path` alone cannot prevent wheel installation/uninstallation collisions. Use a clean environment to validate the standalone distribution. Package name availability is not confirmed. BOLT is licensed under PolyForm Noncommercial 1.0.0. See `RELEASE_CHECKLIST.md`.


## License

Copyright (c) 2026 MLBRICKS PRIVATE LIMITED.

BOLT and BOLT Lite are distributed under the PolyForm
Noncommercial License 1.0.0.

Commercial use outside the permissions granted by
this license requires a separate commercial license.

Commercial licensing inquiries:
contact@mlbricks.io

Website: https://mlbricks.io

See LICENSE for complete terms.
