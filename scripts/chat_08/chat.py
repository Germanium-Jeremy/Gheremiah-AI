import argparse

import torch
from torch.nn import functional as F

from scripts.chat_08.memory import MemoryStore
from scripts.chat_08.prompt import build_prompt, normalize_user_message
from scripts.tokenizer_01.char_tokenizer import Tokenizer
from scripts.transformers_06.model import GheremiahAI

MAX_NEW_CHARS = 200
TEMPERATURE = 0.5
MAX_HISTORY_TURNS = 50


def generate_reply(model, tok, prompt_ids, block_size, max_new=MAX_NEW_CHARS, temperature=TEMPERATURE):
    idx = torch.tensor([prompt_ids], dtype=torch.long)
    pieces = []
    with torch.no_grad():
        for _ in range(max_new):
            logits = model(idx[:, -block_size:])[:, -1, :]
            next_id = torch.multinomial(F.softmax(logits / temperature, dim=-1), 1)
            idx = torch.cat([idx, next_id], dim=1)
            pieces.append(tok.decode(next_id[0].tolist()))
            if "<end>" in "".join(pieces):
                break
    text = "".join(pieces)
    return text.split("<end>")[0].strip()


def print_help():
    print("Commands:")
    print("  /remember <text>   save a memory")
    print("  /memories          list saved memories")
    print("  /edit <id> <text>  correct a memory")
    print("  /forget <id>       delete a memory")
    print("  /history           show recent conversation turns")
    print("  /clear             clear recent conversation turns")
    print("  /quit              exit")


def handle_command(command, store, history):
    parts = command.strip().split(maxsplit=2)
    name = parts[0].lower()
    if name == "/remember":
        text = command.strip()[len("/remember"):].strip()
        if not text:
            print("Usage: /remember <text>")
            return True
        entry = store.add(text)
        print(f"Saved memory {entry['id']}.")
    elif name in ("/memories", "/memory"):
        entries = store.list()
        if not entries:
            print("No memories saved.")
        for entry in entries:
            print(f"{entry['id']}: {entry['text']}")
    elif name == "/edit":
        if len(parts) < 3:
            print("Usage: /edit <id> <text>")
            return True
        try:
            entry = store.edit(int(parts[1]), parts[2])
            print(f"Updated memory {entry['id']}.")
        except (ValueError, KeyError) as exc:
            print(f"Could not edit memory: {exc}")
    elif name == "/forget":
        if len(parts) != 2:
            print("Usage: /forget <id>")
            return True
        try:
            entry_id = int(parts[1])
        except ValueError:
            print("Memory id must be a number.")
            return True
        print(f"Deleted memory {entry_id}." if store.delete(entry_id) else f"No memory with id {entry_id}.")
    elif name == "/history":
        if not history:
            print("No conversation history.")
        for user, assistant in history:
            print(f"User: {user}")
            print(f"Bot: {assistant}")
    elif name == "/clear":
        history.clear()
        print("Conversation history cleared.")
    elif name in ("/help", "/?"):
        print_help()
    elif name in ("/quit", "/exit"):
        return False
    else:
        print("Unknown command. Use /help.")
    return True


def run_chat(model, tok, cfg, checkpoint_path, memory_path):
    block_size = cfg["block_size"]
    store = MemoryStore(memory_path)
    history = []
    print(f"Loaded {checkpoint_path}. Type /help for commands.")
    while True:
        try:
            msg = input("You: ")
        except EOFError:
            break
        if msg.strip() in ("quit", "/quit", "/exit"):
            break
        if msg.startswith("/"):
            if not handle_command(msg, store, history):
                break
            continue
        if not msg.strip():
            continue
        memories = [entry["text"] for entry in store.retrieve(msg)]
        try:
            prompt = build_prompt(
                history,
                msg,
                memory_entries=memories,
                max_tokens=block_size,
                encode=lambda text: tok.encode(text),
            )
            prompt_ids = tok.encode(prompt)
        except ValueError as exc:
            print(f"Cannot encode message: {exc}")
            continue
        reply = generate_reply(model, tok, prompt_ids, block_size)
        print("Bot:", reply)
        history.append((normalize_user_message(msg), reply))
        if len(history) > MAX_HISTORY_TURNS:
            history = history[-MAX_HISTORY_TURNS:]


def main():
    parser = argparse.ArgumentParser(description="Chat with the from-scratch model")
    parser.add_argument("--checkpoint", default="checkpoints/gheremiah_chat.pt")
    parser.add_argument("--tokenizer", default="data/stories_vocab.json")
    parser.add_argument("--memory", default="data/memory.json")
    args = parser.parse_args()

    tok = Tokenizer(args.tokenizer)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model = GheremiahAI(tok.vocab_size, **ckpt["cfg"])
    model.load_state_dict(ckpt["model"])
    model.eval()
    run_chat(model, tok, ckpt["cfg"], args.checkpoint, args.memory)


if __name__ == "__main__":
    main()
