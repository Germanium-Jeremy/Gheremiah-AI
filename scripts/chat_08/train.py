from pathlib import Path
import torch
from torch.nn import functional as F
from scripts.tokenizer_01.char_tokenizer import Tokenizer
from scripts.transformers_06.model import GheremiahAI

def clean(line):
    line = line.strip()
    if line.startswith("User:"):
        return "User:" + line[5:].lower()
    return line

device = "cuda" if torch.cuda.is_available() else "cpu"
tok = Tokenizer("data/stories_vocab.json")
ckpt = torch.load("checkpoints/gheremiah_lm_v2.pt", map_location=device)
model = GheremiahAI(tok.vocab_size, **ckpt["cfg"]).to(device)
model.load_state_dict(ckpt["model"])  # start from the story model

lines = Path("data/chat.txt").read_text(encoding="utf-8").splitlines()
text = text = "\n".join(clean(l) for l in lines if l.strip()) + "\n"
data = torch.tensor(tok.encode(text), dtype=torch.long)
size = ckpt["cfg"]["block_size"]

optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

for step in range(2001):
    starts = torch.randint(len(data) - size, (16,))
    x = torch.stack([data[i:i+size] for i in starts]).to(device)
    y = torch.stack([data[i+1:i+size+1] for i in starts]).to(device)
    loss = F.cross_entropy(model(x).view(-1, tok.vocab_size), y.view(-1))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 100 == 0:
        print(step, loss.item())

torch.save({"cfg": ckpt["cfg"], "model": model.state_dict()}, "checkpoints/gheremiah_chat.pt")