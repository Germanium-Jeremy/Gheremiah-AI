import torch
import torch.nn as nn
from torch.nn import functional as F

class Head(nn.Module):
    def __init__(self, n_embd, head_size, block_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size))) # Builds a grid that says who can see who (lower triangular matrix)

    def forward(self, x):
        T = x.shape[1]  # sequence length
        k, q, v = self.key(x), self.query(x), self.value(x)
        scores = q @ k.transpose(-2, -1) / k.shape[-1] ** 0.5  # relevance
        scores = scores.masked_fill(self.mask[:T, :T] == 0, float("-inf"))  # no peeking ahead
        weights = F.softmax(scores, dim=-1)  # each row sums to 1
        return weights @ v  # weighted mix of values

class MultiHead(nn.Module):
    def __init__(self, n_embd, n_head, block_size):
        super().__init__()
        head_size = n_embd // n_head
        self.heads = nn.ModuleList(
            [Head(n_embd, head_size, block_size) for _ in range(n_head)]
        )
        self.proj = nn.Linear(n_embd, n_embd)  # blends the heads' findings

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)  # join side by side
        return self.proj(out)

if __name__ == "__main__":
    x = torch.randn(4, 8, 32)  # batch, characters, numbers per character
    print(Head(32, 16, 8)(x).shape) 
    print(MultiHead(32, 4, 8)(x).shape) 