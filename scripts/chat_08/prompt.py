from scripts.chat_08.conversations import clean_content


def normalize_user_message(text):
    return clean_content(text).lower()


def format_memory(entries):
    entries = [clean_content(entry) for entry in entries if clean_content(entry)]
    if not entries:
        return ""
    return "Memory:\n" + "".join(f"- {entry}\n" for entry in entries)


def format_turn(user, assistant):
    return f"User: {clean_content(user)}\nBot: {clean_content(assistant)}\n<end>\n"


def build_prompt(history, user, memory_entries=(), max_tokens=256, encode=None):
    if encode is None:
        encode = lambda text: text
    memory_entries = list(memory_entries)
    user_text = normalize_user_message(user)

    def assemble(kept, memories):
        memory = format_memory(memories)
        turns = "".join(format_turn(u, a) for u, a in kept)
        return f"{memory}{turns}User: {user_text}\nBot:"

    while memory_entries and len(encode(assemble([], memory_entries))) > max_tokens:
        memory_entries.pop()
    suffix_length = len(encode("User: \nBot:"))
    if suffix_length >= max_tokens:
        raise ValueError("Context budget is too small for a user prompt")
    available = max_tokens - len(encode(format_memory(memory_entries)))
    available -= len(encode("User: \nBot:"))
    if len(encode(user_text)) > available:
        user_text = user_text[-max(available, 0):]

    kept = []
    for turn in reversed(history):
        candidate = [turn] + kept
        trial = assemble(candidate, memory_entries)
        if len(encode(trial)) <= max_tokens:
            kept = candidate
        else:
            break
    return assemble(kept, memory_entries)
