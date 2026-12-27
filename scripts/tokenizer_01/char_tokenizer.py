import json
from pathlib import Path

class Tokenizer:
    def __init__(self, path):
        self.chars = json.loads(Path(path).read_text(encoding="utf-8"))
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.vocab_size = len(self.chars)

    def encode(self, text):
        missing = sorted(set(text) - set(self.stoi))
        if missing:
            raise ValueError(f"Characters not in vocabulary: {missing!r}")
        return [self.stoi[c] for c in text]

    def decode(self, ids):
        return "".join(self.chars[i] for i in ids)