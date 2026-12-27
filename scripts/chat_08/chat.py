import torch
from torch.nn import functional as F
from scripts.tokenizer_01.char_tokenizer import Tokenizer
from scripts.transformers_06.model import GheremiahAI

tok = Tokenizer("data/stories_vocab.json")
ckpt = torch.load("checkpoints/gheremiah_chat.pt", map_location="cpu")
model = GheremiahAI(tok.vocab_size, **ckpt["cfg"])
model.load_state_dict(ckpt["model"])
model.eval()

while (msg := input("You: ")) != "quit":
    prompt = f"User: {msg.strip().lower()}\nBot:"
    idx = torch.tensor([tok.encode(prompt)])
    reply = ""
    with torch.no_grad():
        while len(reply) < 200 and "<end>" not in reply:
            logits = model(idx[:, -ckpt["cfg"]["block_size"]:])[:, -1, :]
            next_id = torch.multinomial(F.softmax(logits / 0.5, dim=-1), 1)
            idx = torch.cat([idx, next_id], dim=1)
            reply += tok.decode(next_id[0].tolist())
    print("Bot:", reply.split("<end>")[0].strip())