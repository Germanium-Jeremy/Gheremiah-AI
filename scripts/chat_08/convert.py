import argparse
import json
from pathlib import Path

from scripts.chat_08.conversations import (
    dedupe,
    oasst_paths,
    serialize_conversation,
    write_serialized_conversations,
)


def load_rows(path):
    path = Path(path)
    if path.suffix == ".jsonl":
        rows = []
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                rows.append(json.loads(line))
        return rows
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(data, dict):
        data = data.get("messages") or data.get("records") or [data]
    return data


def convert_rows(rows, drop_roles=(), lowercase_user=True):
    is_oasst = bool(rows) and all("message_id" in row for row in rows)
    candidates = oasst_paths(rows) if is_oasst else [row.get("messages", row) for row in rows]
    drop = set(drop_roles)
    serialized = []
    skipped = 0
    dropped_messages = 0
    skip_reasons = {}
    for index, messages in enumerate(candidates):
        if not isinstance(messages, list):
            skipped += 1
            skip_reasons["missing messages list"] = skip_reasons.get("missing messages list", 0) + 1
            continue
        filtered = []
        for message in messages:
            if not isinstance(message, dict) or "role" not in message:
                filtered = None
                break
            if message["role"] in drop:
                dropped_messages += 1
                continue
            filtered.append(message)
        if filtered is None:
            skipped += 1
            skip_reasons["invalid message"] = skip_reasons.get("invalid message", 0) + 1
            continue
        try:
            serialized.append(serialize_conversation(filtered, lowercase_user=lowercase_user))
        except ValueError as exc:
            skipped += 1
            reason = str(exc)
            skip_reasons[reason] = skip_reasons.get(reason, 0) + 1
    return dedupe(serialized), {
        "converted": len(serialized),
        "skipped": skipped,
        "dropped_messages": dropped_messages,
        "skip_reasons": skip_reasons,
    }


def main():
    parser = argparse.ArgumentParser(description="Convert message datasets to the User:/Bot: format")
    parser.add_argument("input", help="JSON or JSONL file with messages or OASST1 message trees")
    parser.add_argument("output", help="Output conversation file")
    parser.add_argument("--drop-roles", default="system,tool", help="Roles to remove before converting")
    parser.add_argument("--keep-user-case", action="store_true", help="Do not lowercase user messages")
    args = parser.parse_args()

    rows = load_rows(args.input)
    drop_roles = [role.strip() for role in args.drop_roles.split(",") if role.strip()]
    serialized, stats = convert_rows(rows, drop_roles=drop_roles, lowercase_user=not args.keep_user_case)
    write_serialized_conversations(args.output, serialized)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
