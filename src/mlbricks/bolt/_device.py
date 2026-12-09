import importlib.util
import torch


def resolve_cuda(device=None):
    if not torch.cuda.is_available():
        raise RuntimeError('MLBricks BOLT requires an NVIDIA CUDA GPU and CUDA-enabled PyTorch. No CPU fallback is provided.')
    d = torch.device('cuda' if device is None else device)
    if d.type != 'cuda':
        raise ValueError('BOLT supports CUDA devices only')
    index = torch.cuda.current_device() if d.index is None else d.index
    if not 0 <= index < torch.cuda.device_count():
        raise ValueError(f'CUDA device {index} is unavailable')
    if torch.cuda.get_device_capability(index) < (7,5):
        raise RuntimeError('BOLT requires a GPU with compute capability 7.5 or newer; verify compatibility with installed Triton')
    if importlib.util.find_spec('triton') is None:
        raise RuntimeError('Triton is required. Install mlbricks-bolt and a compatible CUDA-enabled PyTorch/Triton pair.')
    return torch.device('cuda', index)


def place(x, parameter):
    if parameter.device.type != 'cuda':
        raise RuntimeError('BOLT parameters must remain on CUDA')
    if not isinstance(x, torch.Tensor):
        raise TypeError('Expected a torch.Tensor')
    return x.to(device=parameter.device, non_blocking=True)
