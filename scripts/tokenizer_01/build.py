import json
from pathlib import Path

from scripts.tokenizer_01.reusable_functions import build_vocab, decode, encode

data = Path(__file__).parent.parent.parent / "data"
text = (data / "TinyShakespeare.txt").read_text(encoding="utf-8")

chars = build_vocab(text) # unique characters in the text
assert decode(encode(text, chars), chars) == text  # roundtrip test. Converts text to numbers and back to text to see if the original text is preserved. If not, there is a bug in the encode or decode functions.

# # save so later steps use the same numbers
(data / "vocab.json").write_text(json.dumps(chars), encoding="utf-8")
print("Vocab size:", len(chars))
print(encode("hello", chars))