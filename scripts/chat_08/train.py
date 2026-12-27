import argparse
import json
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from scripts.chat_08.conversations import read_conversations, split_conversations
from scripts.tokenizer_01.char_tokenizer import Tokenizer
from scripts.transformers_06.model import GheremiahAI

STEPS = 2000
BATCH_SIZE = 16
EVAL_EVERY = 100


def conversation_to_ids(tok, messages):
    ids = []
    mask = []

    def add(text, is_target):
        encoded = tok.encode(text)
        ids.extend(encoded)
        mask.extend([is_target] * len(encoded))

    for message in messages:
        if message["role"] == "user":
            add(f"User: {message['content']}\n", False)
        elif message["role"] == "assistant":
            add("Bot:", False)
            add(f" {message['content']}\n<end>", True)
            add("\n", False)
        else:
            raise ValueError(f"Unsupported role: {message['role']}")
    return ids, mask


def encode_dataset(tok, conversations):
    encoded = []
    for conversation in conversations:
        ids, mask = conversation_to_ids(tok, conversation)
        if len(ids) > 1 and any(mask[1:]):
            encoded.append((ids, mask))
    if not encoded:
        raise ValueError("No assistant target tokens found in conversation data")
    return encoded


def sample_batch(dataset, size, batch_size, rng=random):
    xs, ys, ms = [], [], []
    for _ in range(batch_size):
        ids, mask = dataset[rng.randrange(len(dataset))]
        if len(ids) > size + 1:
            start = rng.randrange(0, len(ids) - size)
            chunk_ids = ids[start:start + size + 1]
            chunk_mask = mask[start:start + size + 1]
        else:
            chunk_ids = ids
            chunk_mask = mask
        x = [0] * size
        y = [0] * size
        m = [0] * size
        for i in range(len(chunk_ids) - 1):
            x[i] = chunk_ids[i]
            y[i] = chunk_ids[i + 1]
            m[i] = 1 if chunk_mask[i + 1] else 0
        xs.append(x)
        ys.append(y)
        ms.append(m)
    return (
        torch.tensor(xs, dtype=torch.long),
        torch.tensor(ys, dtype=torch.long),
        torch.tensor(ms, dtype=torch.bool),
    )


def masked_cross_entropy(logits, targets, mask):
    losses = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none")
    mask = mask.reshape(-1)
    return (losses * mask).sum(), mask.sum().clamp_min(1)


def iter_eval_windows(dataset, size):
    for ids, mask in dataset:
        n = len(ids)
        if n <= size + 1:
            yield ids, mask
        else:
            for start in range(0, n - 1, size):
                yield ids[start:start + size + 1], mask[start:start + size + 1]


def evaluate(model, dataset, size, device, batch_size=32):
    model.eval()
    total_loss = 0.0
    total_count = 0
    xs, ys, ms = [], [], []
    with torch.no_grad():
        for chunk_ids, chunk_mask in iter_eval_windows(dataset, size):
            x = [0] * size
            y = [0] * size
            m = [0] * size
            for i in range(len(chunk_ids) - 1):
                x[i] = chunk_ids[i]
                y[i] = chunk_ids[i + 1]
                m[i] = 1 if chunk_mask[i + 1] else 0
            xs.append(x)
            ys.append(y)
            ms.append(m)
            if len(xs) == batch_size:
                loss_sum, count = masked_cross_entropy(
                    model(torch.tensor(xs, dtype=torch.long, device=device)),
                    torch.tensor(ys, dtype=torch.long, device=device),
                    torch.tensor(ms, dtype=torch.bool, device=device),
                )
                total_loss += loss_sum.item()
                total_count += count.item()
                xs, ys, ms = [], [], []
        if xs:
            loss_sum, count = masked_cross_entropy(
                model(torch.tensor(xs, dtype=torch.long, device=device)),
                torch.tensor(ys, dtype=torch.long, device=device),
                torch.tensor(ms, dtype=torch.bool, device=device),
            )
            total_loss += loss_sum.item()
            total_count += count.item()
    model.train()
    return total_loss / max(total_count, 1)


def load_dataset(tok, train_path, val_path=None, val_ratio=0.1, seed=42):
    train_conversations = read_conversations(train_path)
    if val_path:
        val_conversations = read_conversations(val_path)
        source = {"train_file": str(train_path), "val_file": str(val_path)}
    else:
        train_conversations, val_conversations = split_conversations(train_conversations, val_ratio=val_ratio, seed=seed)
        source = {"train_file": str(train_path), "val_file": f"{train_path} (held-out conversations)"}
    train_data = encode_dataset(tok, train_conversations)
    val_data = encode_dataset(tok, val_conversations)
    source.update({
        "train_conversations": len(train_conversations),
        "val_conversations": len(val_conversations),
        "train_tokens": sum(len(ids) for ids, _ in train_data),
        "val_tokens": sum(len(ids) for ids, _ in val_data),
    })
    return train_data, val_data, source


def main():
    parser = argparse.ArgumentParser(description="Train the chat model on User:/Bot: conversations")
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--eval-every", type=int, default=EVAL_EVERY)
    parser.add_argument("--data", default="data/chat.txt")
    parser.add_argument("--val-data", default=None)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--tokenizer", default="data/stories_vocab.json")
    parser.add_argument("--pretrained", default="checkpoints/gheremiah_lm_v2.pt")
    parser.add_argument("--out", default="checkpoints/gheremiah_chat.pt")
    parser.add_argument("--metrics-out", default="checkpoints/chat_metrics.json")
    args = parser.parse_args()

    torch.manual_seed(42)
    random.seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = Tokenizer(args.tokenizer)
    ckpt = torch.load(args.pretrained, map_location=device)
    cfg = ckpt["cfg"]
    if ckpt["model"]["head.weight"].shape[0] != tok.vocab_size:
        raise ValueError("Tokenizer vocabulary size does not match the pretrained checkpoint")
    model = GheremiahAI(tok.vocab_size, **cfg).to(device)
    model.load_state_dict(ckpt["model"])

    val_path = args.val_data
    if val_path is None and Path("data/chat_val.txt").exists() and args.data == "data/chat.txt":
        val_path = "data/chat_val.txt"
    train_data, val_data, source = load_dataset(tok, args.data, val_path=val_path, val_ratio=args.val_ratio)
    size = cfg["block_size"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    rng = random.Random(42)
    history = []
    best_val = float("inf")
    out_path = Path(args.out)
    out_path.parent.mkdir(exist_ok=True)
    metrics_path = Path(args.metrics_out)
    metrics_path.parent.mkdir(exist_ok=True)

    for step in range(args.steps + 1):
        x, y, mask = sample_batch(train_data, size, args.batch_size, rng)
        x, y, mask = x.to(device), y.to(device), mask.to(device)
        logits = model(x)
        loss_sum, count = masked_cross_entropy(logits, y, mask)
        loss = loss_sum / count
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % args.eval_every == 0:
            val_loss = evaluate(model, val_data, size, device)
            record = {"step": step, "train_loss": loss.item(), "val_loss": val_loss}
            history.append(record)
            print(step, "train", loss.item(), "val", val_loss)
            result = {
                "cfg": cfg,
                "source": source,
                "tokenizer": args.tokenizer,
                "history": history,
            }
            metrics_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
            if val_loss < best_val:
                best_val = val_loss
                torch.save({
                    "cfg": cfg,
                    "model": model.state_dict(),
                    "tokenizer": args.tokenizer,
                    "source": source,
                    "validation": record,
                }, out_path)


if __name__ == "__main__":
    main()
