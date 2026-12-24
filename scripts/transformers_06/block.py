import torch
import torch.nn as nn
from scripts.transformers_06.attention import MultiHead

class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),  # widen
            nn.ReLU(),                      # negatives become 0
            nn.Linear(4 * n_embd, n_embd),  # shrink back
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, n_embd, n_head, block_size):
        super().__init__()
        self.attn = MultiHead(n_embd, n_head, block_size)
        self.ff = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))  # share
        x = x + self.ff(self.ln2(x))    # process
        return x

if __name__ == "__main__":
    x = torch.randn(32, 32, 32)
    print(Block(32, 4, 32)(x).shape)