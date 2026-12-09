import torch
from mlbricks import Bolt, BOLTModel, BOLTConfig

attention = Bolt(dim=768, num_heads=8)
x = torch.randn(4, 512, 768)
with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
    y = attention(x)
print('Attention:', y.shape, y.device)
model = BOLTModel(BOLTConfig())
print('Parameters:', model.num_parameters())
print('Cache:', model.cache_size(context_length=65536))
