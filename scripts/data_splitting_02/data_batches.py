import json
from pathlib import Path

import torch

from scripts.tokenizer_01.reusable_functions import encode

data_dir = Path(__file__).parent.parent.parent / "data"
text = (data_dir / "TinyShakespeare.txt").read_text(encoding="utf-8")
chars = json.loads((data_dir / "vocab.json").read_text(encoding="utf-8"))

data = torch.tensor(encode(text, chars), dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]  # 90% / 10%

block_size = 8  # characters the model sees
batch_size = 4  # sequences processed together

def get_batch(source):
    starts = torch.randint(len(source) - block_size, (batch_size,))
    x = torch.stack([source[i:i+block_size] for i in starts])
    y = torch.stack([source[i+1:i+block_size+1] for i in starts])
    return x, y

x, y = get_batch(train_data)
print(x.shape, y.shape)
print(x[0])
print(y[0])