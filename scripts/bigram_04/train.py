import torch
import json
from pathlib import Path
import torch.nn as nn
from torch.nn import functional as F
from scripts.data_splitting_02.data_batches import train_data, val_data, get_batch

torch.manual_seed(42)

vocab_size = len(json.loads(Path("data/vocab.json").read_text(encoding="utf-8"))) # Get vocab size from vocab.json
table = nn.Embedding(vocab_size, vocab_size)  # row = current char, columns = next-char scores
optimizer = torch.optim.AdamW(table.parameters(), lr=0.01)

@torch.no_grad()  # only measuring, not learning
def estimate_loss(source, n=200):
    losses = []
    for _ in range(n):
        x, y = get_batch(source)
        logits = table(x)
        loss = F.cross_entropy(logits.view(-1, vocab_size), y.view(-1))
        losses.append(loss.item())
    return sum(losses) / n

for step in range(3001):
    x, y = get_batch(train_data)
    logits = table(x)  # predict
    loss = F.cross_entropy(logits.view(-1, vocab_size), y.view(-1))  # mistake
    optimizer.zero_grad()
    loss.backward()   # gradients
    optimizer.step()  # adjust
    if step % 500 == 0:
        print(step, "train", estimate_loss(train_data), "val", estimate_loss(val_data))