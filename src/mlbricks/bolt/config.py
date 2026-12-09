from dataclasses import dataclass, asdict
import json
from pathlib import Path


def validate_heads(dim, heads):
    if not isinstance(dim, int) or not isinstance(heads, int) or dim <= 0 or heads <= 0 or dim % heads or (dim // heads) % 2:
        raise ValueError('dim must be positive and divisible by num_heads, with an even head dimension for RoPE')

@dataclass
class BOLTConfig:
    vocab_size: int = 50257
    hidden_size: int = 768
    num_hidden_layers: int = 10
    num_attention_heads: int = 8
    intermediate_size: int | None = None
    max_position_embeddings: int = 65536
    tie_word_embeddings: bool = True
    dropout: float = 0.0
    seed: int = 17
    lite: bool = False

    def __post_init__(self):
        if type(self.lite) is not bool:
            raise TypeError("lite must be a bool")
        validate_heads(self.hidden_size, self.num_attention_heads)
        if self.intermediate_size is None:
            self.intermediate_size = 4 * self.hidden_size
        for key in ('vocab_size','num_hidden_layers','intermediate_size','max_position_embeddings'):
            if not isinstance(getattr(self, key), int) or getattr(self,key) <= 0:
                raise ValueError(f'{key} must be a positive integer')
        if not self.tie_word_embeddings or self.dropout != 0.0:
            raise ValueError('BOLT 1.0 preserves the benchmark: tied embeddings and zero dropout')

    @property
    def head_dim(self):
        return self.hidden_size // self.num_attention_heads

    @property
    def num_key_value_heads(self):
        return 1

    def to_dict(self):
        return asdict(self)

    def save_pretrained(self, path):
        path = Path(path); path.mkdir(parents=True, exist_ok=True)
        (path / 'config.json').write_text(json.dumps(self.to_dict(), indent=2) + '\n')

    @classmethod
    def from_pretrained(cls, path):
        return cls(**json.loads((Path(path) / 'config.json').read_text()))
