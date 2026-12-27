import numpy as np
import onnxruntime as ort
from scripts.tokenizer_01.char_tokenizer import Tokenizer

# tok = Tokenizer("data/stories_vocab.json")
tok = Tokenizer("data/stories_vocab_colab.json")
# session = ort.InferenceSession("checkpoints/gheremiah_ai.onnx")
session = ort.InferenceSession("checkpoints/gheremiah_ai_colab.onnx")
size = session.get_inputs()[0].shape[1]
size = size if isinstance(size, int) else 64  # your local block_size
rng = np.random.default_rng()

while (msg := input("You: ")) != "quit":
    ids = tok.encode(f"User: {msg.strip().lower()}\nBot:")
    reply = ""
    while len(reply) < 200 and "<end>" not in reply:
        x = np.array([ids[-size:]], dtype=np.int64)
        logits = session.run(None, {"idx": x})[0][0, -1] / 0.5

        probs = np.exp(logits - logits.max())
        next_id = int(rng.choice(len(probs), p=probs / probs.sum()))
        ids.append(next_id)
        reply += tok.decode([next_id])
    print("Bot:", reply.split("<end>")[0].strip())