import argparse
import json
import tempfile
from pathlib import Path

import torch

from scripts.chat_08.chat import generate_reply
from scripts.chat_08.memory import MemoryStore
from scripts.chat_08.prompt import build_prompt, normalize_user_message
from scripts.tokenizer_01.char_tokenizer import Tokenizer
from scripts.transformers_06.model import GheremiahAI


def main():
    parser = argparse.ArgumentParser(description="Run the fixed conversation tests")
    parser.add_argument("--checkpoint", default="checkpoints/gheremiah_chat.pt")
    parser.add_argument("--tokenizer", default="data/stories_vocab.json")
    parser.add_argument("--tests", default="data/chat_tests.json")
    parser.add_argument("--temperature", type=float, default=0.5)
    args = parser.parse_args()

    tok = Tokenizer(args.tokenizer)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model = GheremiahAI(tok.vocab_size, **ckpt["cfg"])
    model.load_state_dict(ckpt["model"])
    model.eval()
    block_size = ckpt["cfg"]["block_size"]
    scenarios = json.loads(Path(args.tests).read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory() as tmp:
        for scenario in scenarios:
            store = MemoryStore(Path(tmp) / f"{scenario['name']}.json")
            for memory in scenario.get("memories", []):
                store.add(memory)
            history = []
            print(f"[{scenario['name']}]")
            for turn in scenario["turns"]:
                memories = [entry["text"] for entry in store.retrieve(turn)]
                prompt = build_prompt(
                    history,
                    turn,
                    memory_entries=memories,
                    max_tokens=block_size,
                    encode=lambda text: tok.encode(text),
                )
                reply = generate_reply(
                    model, tok, tok.encode(prompt), block_size, temperature=args.temperature
                )
                print(f"User: {turn}")
                print(f"Bot: {reply}")
                history.append((normalize_user_message(turn), reply))


if __name__ == "__main__":
    main()
