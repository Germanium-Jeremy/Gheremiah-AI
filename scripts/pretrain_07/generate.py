import torch
from torch.nn import functional as F
from scripts.tokenizer_01.char_tokenizer import Tokenizer
from scripts.transformers_06.model import GheremiahAI

tok = Tokenizer("data/stories_vocab.json")
ckpt = torch.load("checkpoints/gheremiah_lm_v2.pt", map_location="cpu")
model = GheremiahAI(tok.vocab_size, **ckpt["cfg"])
model.load_state_dict(ckpt["model"])
model.eval()

idx = torch.tensor([tok.encode("Once upon a time in China")])
with torch.no_grad():
    for _ in range(300):
        logits = model(idx[:, -ckpt["cfg"]["block_size"]:])[:, -1, :]
        idx = torch.cat([idx, torch.multinomial(F.softmax(logits, dim=-1), 1)], dim=1)
print(tok.decode(idx[0].tolist()))