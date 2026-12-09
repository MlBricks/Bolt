# Implementation provenance

Derived from `MLBricks_DeltaBOLT_D768_H8_HD96_Depth_Sweep_200M_T4x2.ipynb`, embedded worker source SHA-256: `18ac6b5990a0a9c367ffc1f866925d96a1c60e8931add95c24477b596ed3af13`.

The packed `abur` projections, retention bias initialization, recurrent update, RMS readout, return projection, head-average keys/values, adjacent-pair RoPE, sigmoid output gates, SDPA expansion and FP32 Triton forward/reverse scans are retained. The block and tied embedding model preserve checkpoint parameter names. The public wrapper adds device placement, configuration, labels, cached generation, and serialization. A RoPE cache safety fix prevents inference-mode tensors from being reused by autograd. The long-window (>1024 tokens) CUDA PyTorch associative scan is retained. No new quality/speed claims are made.

Triton launch wrappers explicitly select the tensor CUDA device for multi-GPU correctness; kernel equations are unchanged.

Lite variant derived from `MLBricks_Delta_BOLT_vs_G2_BOLT_Lite_100M_T4x2.ipynb`, worker SHA-256 `254d782f53093f14554b4ebdf0bd0456dba31121aba12566ed237a9ad40387fc`. Exact Lite V2 `aur` packed projections, learned_write vector, retention/write equations and seeded parameter initialization retained. Lite now shares the existing Triton affine scan (original comparison used native PyTorch custom autograd); CUDA parity pending.
