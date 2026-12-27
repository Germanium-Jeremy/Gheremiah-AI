import argparse

import numpy as np
import onnxruntime as ort

from scripts.chat_08.memory import MemoryStore
from scripts.chat_08.prompt import build_prompt, normalize_user_message
from scripts.tokenizer_01.char_tokenizer import Tokenizer


def sample_reply(session, tok, prompt_ids, block_size, rng, max_new=200, temperature=0.5):
    ids = list(prompt_ids)
    pieces = []
    for _ in range(max_new):
        x = np.array([ids[-block_size:]], dtype=np.int64)
        logits = session.run(None, {"idx": x})[0][0, -1] / temperature
        probs = np.exp(logits - logits.max())
        next_id = int(rng.choice(len(probs), p=probs / probs.sum()))
        ids.append(next_id)
        pieces.append(tok.decode([next_id]))
        if "<end>" in "".join(pieces):
            break
    return "".join(pieces).split("<end>")[0].strip()


def main():
    parser = argparse.ArgumentParser(description="Chat with the exported ONNX model")
    parser.add_argument("--model", default="checkpoints/gheremiah_ai.onnx")
    parser.add_argument("--tokenizer", default="data/stories_vocab.json")
    parser.add_argument("--memory", default="data/memory.json")
    args = parser.parse_args()

    tok = Tokenizer(args.tokenizer)
    session = ort.InferenceSession(args.model)
    shape = session.get_inputs()[0].shape[1]
    block_size = shape if isinstance(shape, int) else 64
    rng = np.random.default_rng()
    store = MemoryStore(args.memory)
    history = []

    while (msg := input("You: ")) != "quit":
        if msg.startswith("/"):
            print("Use scripts.chat_08.chat for memory and history commands.")
            continue
        memories = [entry["text"] for entry in store.retrieve(msg)]
        prompt = build_prompt(
            history,
            msg,
            memory_entries=memories,
            max_tokens=block_size,
            encode=lambda text: tok.encode(text),
        )
        reply = sample_reply(session, tok, tok.encode(prompt), block_size, rng)
        print("Bot:", reply)
        history.append((normalize_user_message(msg), reply))


if __name__ == "__main__":
    main()
