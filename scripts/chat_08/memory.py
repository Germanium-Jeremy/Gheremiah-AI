import json
import re
from datetime import datetime, timezone
from pathlib import Path


def _words(text):
    return set(re.findall(r"[a-z0-9']+", text.lower()))


class MemoryStore:
    def __init__(self, path="data/memory.json"):
        self.path = Path(path)
        self.entries = []
        self.next_id = 1
        self.load()

    def load(self):
        if not self.path.exists():
            return
        data = json.loads(self.path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            self.entries = data.get("entries", [])
            self.next_id = data.get("next_id", 1)
        else:
            self.entries = data
        if self.entries:
            self.next_id = max(self.next_id, max(entry["id"] for entry in self.entries) + 1)

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"next_id": self.next_id, "entries": self.entries}
        temp = self.path.with_suffix(self.path.suffix + ".tmp")
        temp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        temp.replace(self.path)

    def add(self, text):
        text = " ".join(str(text).split())
        if not text:
            raise ValueError("Memory text cannot be empty")
        entry = {
            "id": self.next_id,
            "text": text,
            "created": datetime.now(timezone.utc).isoformat(),
        }
        self.next_id += 1
        self.entries.append(entry)
        self.save()
        return entry

    def list(self):
        return list(self.entries)

    def get(self, entry_id):
        for entry in self.entries:
            if entry["id"] == entry_id:
                return entry
        return None

    def edit(self, entry_id, text):
        text = " ".join(str(text).split())
        if not text:
            raise ValueError("Memory text cannot be empty")
        entry = self.get(entry_id)
        if entry is None:
            raise KeyError(f"No memory with id {entry_id}")
        entry["text"] = text
        entry["updated"] = datetime.now(timezone.utc).isoformat()
        self.save()
        return entry

    def delete(self, entry_id):
        for index, entry in enumerate(self.entries):
            if entry["id"] == entry_id:
                del self.entries[index]
                self.save()
                return True
        return False

    def clear(self):
        self.entries = []
        self.save()

    def retrieve(self, query, limit=5):
        query_text = query.lower()
        query_words = _words(query)
        scored = []
        for entry in self.entries:
            text = entry["text"]
            overlap = len(query_words & _words(text))
            substring = 1 if text.lower() in query_text else 0
            score = overlap + substring
            if score > 0:
                scored.append((score, entry["id"], entry))
        scored.sort(key=lambda item: (-item[0], -item[1]))
        return [entry for _, _, entry in scored[:limit]]
