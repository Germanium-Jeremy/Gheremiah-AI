import json
import tempfile
import unittest
from pathlib import Path

from scripts.chat_08.conversations import (
    oasst_paths,
    parse_conversations,
    read_conversations,
    serialize_conversation,
    split_conversations,
    write_conversations,
)
from scripts.chat_08.convert import convert_rows
from scripts.chat_08.memory import MemoryStore
from scripts.chat_08.prompt import build_prompt
from scripts.chat_08.train import conversation_to_ids, sample_batch
from scripts.tokenizer_01.char_tokenizer import Tokenizer


def write_tokenizer(path, text):
    chars = sorted(set(text))
    Path(path).write_text(json.dumps(chars), encoding="utf-8")
    return Tokenizer(path)


class ConversationTests(unittest.TestCase):
    def test_serialize_preserves_multiturn_order(self):
        messages = [
            {"role": "user", "content": "  My dog's\nname is Miso. "},
            {"role": "assistant", "content": "I'll remember that."},
            {"role": "prompter", "content": "What is my dog's name?"},
            {"role": "bot", "content": "Miso."},
        ]
        text = serialize_conversation(messages)
        self.assertEqual(
            text,
            "User: My dog's name is Miso.\n"
            "Bot: I'll remember that.\n"
            "<end>\n"
            "User: What is my dog's name?\n"
            "Bot: Miso.\n"
            "<end>\n",
        )

    def test_serialize_rejects_bad_order_and_roles(self):
        with self.assertRaises(ValueError):
            serialize_conversation([{"role": "assistant", "content": "Hi"}])
        with self.assertRaises(ValueError):
            serialize_conversation([
                {"role": "user", "content": "Hi"},
                {"role": "user", "content": "Again"},
            ])
        with self.assertRaises(ValueError):
            serialize_conversation([{"role": "user", "content": "Hi"}])
        with self.assertRaises(ValueError):
            serialize_conversation([
                {"role": "system", "content": "Be nice"},
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
            ])

    def test_parse_blocks_and_legacy_turns(self):
        multi = (
            "User: Hi\nBot: Hello!\n<end>\nUser: Bye\nBot: Goodbye!\n<end>\n"
            "\n"
            "User: Hi\nBot: Hi there!\n<end>\n"
        )
        conversations = parse_conversations(multi)
        self.assertEqual(len(conversations), 2)
        self.assertEqual(len(conversations[0]), 4)
        self.assertEqual(len(conversations[1]), 2)

        legacy = "User: Hi\nBot: Hello!\n<end>\nUser: Bye\nBot: Goodbye!\n<end>\n"
        legacy_conversations = parse_conversations(legacy, split_each_turn=True)
        self.assertEqual(len(legacy_conversations), 2)

    def test_read_write_roundtrip_and_split(self):
        conversations = [
            [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello!"},
                {"role": "user", "content": "Bye"},
                {"role": "assistant", "content": "Goodbye!"},
            ],
            [{"role": "user", "content": "One"}, {"role": "assistant", "content": "Two"}],
            [{"role": "user", "content": "Three"}, {"role": "assistant", "content": "Four"}],
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "chat.txt"
            write_conversations(path, conversations, lowercase_user=True)
            loaded = read_conversations(path)
        self.assertEqual(loaded[0][0]["content"], "hi")
        self.assertEqual(loaded[0][2]["content"], "bye")
        train, val = split_conversations(loaded, val_ratio=0.34, seed=1)
        self.assertTrue(train and val)
        self.assertEqual(len(train) + len(val), len(loaded))
        serialized = {serialize_conversation(c) for c in loaded}
        for conversation in train + val:
            self.assertIn(serialize_conversation(conversation), serialized)

    def test_oasst_paths_do_not_concatenate_siblings(self):
        rows = [
            {"message_id": "0", "parent_id": None, "role": "prompter", "text": "Hi"},
            {"message_id": "1", "parent_id": "0", "role": "assistant", "text": "Hello"},
            {"message_id": "2", "parent_id": "1", "role": "prompter", "text": "How are you?"},
            {"message_id": "3", "parent_id": "2", "role": "assistant", "text": "Fine"},
            {"message_id": "4", "parent_id": "2", "role": "assistant", "text": "Great"},
        ]
        paths = oasst_paths(rows)
        self.assertEqual(len(paths), 2)
        for path in paths:
            self.assertEqual([m["content"] for m in path[:3]], ["Hi", "Hello", "How are you?"])
            self.assertIn(path[3]["content"], ("Fine", "Great"))
            self.assertEqual(len(path), 4)

    def test_convert_rows_reports_skips_and_dedupes(self):
        rows = [
            {"messages": [
                {"role": "system", "content": "Dropped explicitly"},
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
            ]},
            {"messages": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
            ]},
            {"messages": [
                {"role": "assistant", "content": "Wrong start"},
            ]},
        ]
        serialized, stats = convert_rows(rows, drop_roles={"system"})
        self.assertEqual(len(serialized), 1)
        self.assertEqual(stats["dropped_messages"], 1)
        self.assertEqual(stats["skipped"], 1)


class TokenizerAndTrainingTests(unittest.TestCase):
    def test_unknown_character_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "vocab.json"
            Path(path).write_text(json.dumps(list("abc")), encoding="utf-8")
            tok = Tokenizer(path)
            self.assertEqual(tok.decode(tok.encode("abc")), "abc")
            with self.assertRaises(ValueError):
                tok.encode("abd")

    def test_mask_only_assistant_response_and_end(self):
        text = "User: hi\nBot: hello\n<end>\n"
        with tempfile.TemporaryDirectory() as tmp:
            tok = write_tokenizer(Path(tmp) / "vocab.json", text)
        ids, mask = conversation_to_ids(tok, [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ])
        masked_text = "".join(tok.chars[i] for i, m in zip(ids, mask) if m)
        self.assertEqual(masked_text, " hello\n<end>")
        self.assertFalse(mask[0])
        self.assertFalse(any(m for i, m in zip(ids, mask) if i == tok.stoi["U"]))

    def test_sample_batch_pads_and_masks(self):
        with tempfile.TemporaryDirectory() as tmp:
            tok = write_tokenizer(Path(tmp) / "vocab.json", "User: hi\nBot: hello\n<end>\n")
        ids, mask = conversation_to_ids(tok, [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ])
        x, y, m = sample_batch([(ids, mask)], size=64, batch_size=2)
        self.assertEqual(tuple(x.shape), (2, 64))
        self.assertEqual(int(m.sum()), 2 * int(sum(mask[1:])))


class PromptAndMemoryTests(unittest.TestCase):
    def test_prompt_building_trims_oldest_complete_turns(self):
        history = [("first", "reply one"), ("second", "reply two")]
        prompt = build_prompt(
            history,
            " Query? ",
            memory_entries=["My dog's name is Miso."],
            max_tokens=90,
            encode=lambda text: text,
        )
        self.assertIn("Memory:\n- My dog's name is Miso.\n", prompt)
        self.assertNotIn("User: first", prompt)
        self.assertIn("User: second\nBot: reply two\n<end>\n", prompt)
        self.assertTrue(prompt.endswith("User: query?\nBot:"))
        self.assertLessEqual(len(prompt), 90)

    def test_memory_store_persists_crud_and_retrieves(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(Path(tmp) / "memory.json")
            first = store.add("My dog's name is Miso.")
            second = store.add("My favorite color is blue.")
            self.assertEqual(store.retrieve("What is my dog's name?")[0]["id"], first["id"])
            self.assertEqual(store.retrieve("Tell me about the weather"), [])

            reloaded = MemoryStore(Path(tmp) / "memory.json")
            self.assertEqual(len(reloaded.list()), 2)
            reloaded.edit(second["id"], "My favorite color is green.")
            self.assertTrue(reloaded.delete(first["id"]))
            final = MemoryStore(Path(tmp) / "memory.json")
            self.assertEqual([e["text"] for e in final.list()], ["My favorite color is green."])
            self.assertFalse(final.delete(999))


if __name__ == "__main__":
    unittest.main()
