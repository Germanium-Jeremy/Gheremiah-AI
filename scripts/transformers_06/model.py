import torch
import torch.nn as nn
from scripts.transformers_06.block import Block

class GheremiahAI(nn.Module):
    def __init__(self, vocab_size, block_size, n_embd=64, n_head=4, n_layer=3):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, n_embd)  # which character
        self.pos = nn.Embedding(block_size, n_embd)  # which position
        self.blocks = nn.Sequential(
            *[Block(n_embd, n_head, block_size) for _ in range(n_layer)]
        )
        self.ln = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size)    # next-char scores

    def forward(self, idx):

        positions = torch.arange(idx.shape[1], device=idx.device)
        x = self.tok(idx) + self.pos(positions)
        return self.head(self.ln(self.blocks(x)))