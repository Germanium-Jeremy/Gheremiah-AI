import json
from pathlib import Path
import torch
from torch.nn import functional as F
from scripts.data_splitting_02.data_batches import train_data, val_data, get_batch, block_size
from scripts.transformers_06.model import GheremiahAI

torch.manual_seed(42)
vocab_size = len(json.loads(Path("data/vocab.json").read_text(encoding="utf-8")))
model = GheremiahAI(vocab_size, block_size)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)

def loss_on(source):
    x, y = get_batch(source)
    return F.cross_entropy(model(x).view(-1, vocab_size), y.view(-1))

@torch.no_grad()
def estimate_loss(source, n=50):
    return sum(loss_on(source).item() for _ in range(n)) / n

Path("checkpoints").mkdir(exist_ok=True)
for step in range(6001):
    loss = loss_on(train_data)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 500 == 0:
        print(step, "train", estimate_loss(train_data), "val", estimate_loss(val_data))
        torch.save(model.state_dict(), "checkpoints/gheremiah_lm.pt")