import json, string
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from scripts.tokenizer_01.char_tokenizer import Tokenizer
from scripts.transformers_06.model import GheremiahAI

torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    cfg = dict(block_size=256, n_embd=256, n_head=8, n_layer=6)
    batch_size, steps = 64, 5000
else:
    cfg = dict(block_size=64, n_embd=64, n_head=4, n_layer=3)
    batch_size, steps = 16, 1000

text = Path("data/TinyStoriesV2-GPT4-valid.txt").read_text(encoding="utf-8")
chars = sorted(set(text) | set(string.printable))  # covers chat markers
Path("data/stories_vocab.json").write_text(json.dumps(chars), encoding="utf-8")
tok = Tokenizer("data/stories_vocab.json")

# Store tokens compactly (1-2 bytes each) instead of a huge Python int list.
if tok.vocab_size <= 256:
    dtype = np.uint8
elif tok.vocab_size <= 65536:
    dtype = np.uint16
else:
    dtype = np.int32
ids = np.fromiter((tok.stoi[c] for c in text), dtype=dtype, count=len(text))
data = torch.from_numpy(ids)
del ids, text

n = int(0.9 * len(data))
splits = {"train": data[:n], "val": data[n:]}
size = cfg["block_size"]

def loss_on(name):
    d = splits[name]
    starts = torch.randint(len(d) - size, (batch_size,))
    x = torch.stack([d[i:i+size] for i in starts]).long().to(device)
    y = torch.stack([d[i+1:i+size+1] for i in starts]).long().to(device)
    return F.cross_entropy(model(x).view(-1, tok.vocab_size), y.view(-1))

model = GheremiahAI(tok.vocab_size, **cfg).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
Path("checkpoints").mkdir(exist_ok=True)

for step in range(steps + 1):
    loss = loss_on("train")
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 250 == 0:
        with torch.no_grad():
            val = sum(loss_on("val").item() for _ in range(20)) / 20
        print(step, "train", loss.item(), "val", val, flush=True)
        torch.save({"cfg": cfg, "model": model.state_dict()}, "checkpoints/gheremiah_lm_v2.pt")