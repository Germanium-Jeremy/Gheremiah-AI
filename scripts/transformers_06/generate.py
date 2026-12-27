import json
from pathlib import Path
import torch
from torch.nn import functional as F
from scripts.data_splitting_02.data_batches import block_size
from scripts.transformers_06.model import GheremiahAI

chars = json.loads(Path("data/vocab.json").read_text(encoding="utf-8"))
model = GheremiahAI(len(chars), block_size)
model.load_state_dict(torch.load("checkpoints/gheremiah_lm.pt"))
model.eval()

idx = torch.tensor([[chars.index("\n")]])  # start with a new line
with torch.no_grad():
    for _ in range(300):
        logits = model(idx[:, -block_size:])[:, -1, :]  # last position
        probs = F.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, 1)  # sampling
        idx = torch.cat([idx, next_id], dim=1)

print("".join(chars[i] for i in idx[0].tolist()))