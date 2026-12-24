import json
from pathlib import Path
from reusable_functions import build_vocab, encode, decode

data = Path(__file__).parent.parent.parent / "data"
text = (data / "TinyShakespeare.txt").read_text(encoding="utf-8")

chars = build_vocab(text)
assert decode(encode(text, chars), chars) == text  # nothing lost

# # save so later steps use the same numbers
(data / "vocab.json").write_text(json.dumps(chars), encoding="utf-8")
print("Vocab size:", len(chars))
print(encode("hello", chars))