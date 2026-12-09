import torch
from ._core import _Mixer
from ._device import resolve_cuda, place
from .config import validate_heads


def validate_cache(cache, batch, dim, hd, device):
    if cache is None:
        return 0
    if not isinstance(cache, (tuple, list)) or len(cache) != 3:
        raise ValueError('A BOLT layer cache must be (state, key, value)')
    state, k, v = cache
    if not all(isinstance(t, torch.Tensor) and t.device == device for t in cache):
        raise ValueError('Cache tensors must be on the layer device')
    if state.shape != (batch,dim) or state.dtype != torch.float32:
        raise ValueError('Invalid FP32 recurrent state shape or dtype')
    if k.ndim != 4 or k.shape[:2] != (batch,1) or k.shape[-1] != hd or v.shape != k.shape or k.dtype != v.dtype:
        raise ValueError('Invalid compact KV cache shape or dtype')
    return k.shape[-2]


class Bolt(_Mixer):
    """CUDA-native causal BOLT layer; the default forward returns [B,T,D]."""
    def __init__(self, dim: int, num_heads: int, *, lite: bool = False, device=None):
        validate_heads(dim, num_heads)
        if type(lite) is not bool: raise TypeError("lite must be a bool")
        target = resolve_cuda(device)
        # Initialize in FP32 as in the benchmark, then transfer internally.
        super().__init__(dim, num_heads, lite=lite)
        self.to(target)

    def forward(self, x, past_key_value=None, use_cache=False):
        x = place(x, self.packed.weight)
        if x.ndim != 3 or x.shape[-1] != self.d or x.shape[0] == 0 or x.shape[1] == 0 or not x.is_floating_point():
            raise ValueError(f'x must be a nonempty floating tensor [batch, time, {self.d}]')
        if not torch.is_autocast_enabled('cuda'):
            x = x.to(self.packed.weight.dtype)
        validate_cache(past_key_value, x.shape[0], self.d, self.hd, x.device)
        y, cache = super().forward(x, past_key_value, use_cache)
        return (y, cache) if use_cache else y
