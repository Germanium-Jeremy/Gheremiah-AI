import random
import re
from pathlib import Path

ROLE_ALIASES = {
    "user": "user",
    "prompter": "user",
    "human": "user",
    "assistant": "assistant",
    "bot": "assistant",
}


def clean_content(content):
    return " ".join(str(content).split())


def normalize_messages(messages, lowercase_user=True):
    normalized = []
    for message in messages:
        role = ROLE_ALIASES.get(message["role"])
        if role is None:
            raise ValueError(f"Unsupported role: {message['role']}")
        content = clean_content(message["content"])
        if role == "user" and lowercase_user:
            content = content.lower()
        normalized.append({"role": role, "content": content})
    return normalized


def serialize_conversation(messages, lowercase_user=False):
    if not messages:
        raise ValueError("Conversation has no messages")
    messages = normalize_messages(messages, lowercase_user=lowercase_user)
    lines = []
    expecting_assistant = False

    for message in messages:
        role = message["role"]
        content = message["content"]

        if role == "user" and not expecting_assistant:
            lines.append(f"User: {content}")
            expecting_assistant = True
        elif role == "assistant" and expecting_assistant:
            lines.extend((f"Bot: {content}", "<end>"))
            expecting_assistant = False
        else:
            raise ValueError(f"Unexpected role/order in conversation: {role}")

    if expecting_assistant:
        raise ValueError("Conversation ends with a user message without an assistant reply")

    return "\n".join(lines) + "\n"


def _parse_block(block):
    messages = []
    expecting = "user"
    for raw_line in block.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if expecting == "user":
            if not line.startswith("User:"):
                raise ValueError(f"Expected a User line, got: {line!r}")
            messages.append({"role": "user", "content": clean_content(line[len("User:"):])})
            expecting = "assistant"
        elif expecting == "assistant":
            if not line.startswith("Bot:"):
                raise ValueError(f"Expected a Bot line, got: {line!r}")
            messages.append({"role": "assistant", "content": clean_content(line[len("Bot:"):])})
            expecting = "end"
        else:
            if line != "<end>":
                raise ValueError(f"Expected <end>, got: {line!r}")
            expecting = "user"
    if expecting != "user":
        raise ValueError("Conversation is missing a complete final turn")
    if not messages:
        raise ValueError("Empty conversation block")
    return messages


def parse_conversations(text, split_each_turn=False):
    stripped = text.strip()
    if not stripped:
        return []
    has_blocks = bool(re.search(r"\n\s*\n", stripped))
    if has_blocks:
        blocks = [b for b in re.split(r"\n\s*\n", stripped) if b.strip()]
        return [_parse_block(block) for block in blocks]
    if split_each_turn:
        chunks = re.split(r"(?m)(?=^User:)", stripped)
        return [_parse_block(chunk) for chunk in chunks if chunk.strip()]
    return [_parse_block(stripped)]


def read_conversations(path, lowercase_user=True):
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    conversations = parse_conversations(text, split_each_turn="\n\n" not in text)
    return [normalize_messages(c, lowercase_user=lowercase_user) for c in conversations]


def write_conversations(path, conversations, lowercase_user=True):
    blocks = [serialize_conversation(c, lowercase_user=lowercase_user).rstrip("\n") for c in conversations]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n\n".join(blocks) + ("\n" if blocks else ""), encoding="utf-8")


def write_serialized_conversations(path, serialized):
    blocks = [text.rstrip("\n") for text in serialized]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n\n".join(blocks) + ("\n" if blocks else ""), encoding="utf-8")


def dedupe(serialized):
    seen = set()
    unique = []
    for text in serialized:
        key = text.strip()
        if key and key not in seen:
            seen.add(key)
            unique.append(text)
    return unique


def split_conversations(conversations, val_ratio=0.1, seed=42):
    if len(conversations) < 2:
        raise ValueError("Need at least two conversations to create a train/validation split")
    indices = list(range(len(conversations)))
    random.Random(seed).shuffle(indices)
    val_count = max(1, int(round(len(conversations) * val_ratio)))
    val_count = min(val_count, len(conversations) - 1)
    val_indices = set(indices[:val_count])
    train = [c for i, c in enumerate(conversations) if i not in val_indices]
    val = [c for i, c in enumerate(conversations) if i in val_indices]
    return train, val


def oasst_paths(rows):
    by_id = {}
    children = {}
    for row in rows:
        message_id = row["message_id"]
        by_id[message_id] = row
        parent_id = row.get("parent_id")
        children.setdefault(parent_id, []).append(message_id)

    paths = []

    def walk(message_id, path):
        row = by_id[message_id]
        message = {"role": row["role"], "content": row.get("text", row.get("content", ""))}
        path = path + [message]
        kids = children.get(message_id, [])
        if not kids:
            paths.append(path)
        else:
            for kid in kids:
                walk(kid, path)

    roots = []
    for row in rows:
        parent_id = row.get("parent_id")
        if parent_id is None or parent_id not in by_id:
            roots.append(row["message_id"])
    for root in roots:
        walk(root, [])
    return paths
