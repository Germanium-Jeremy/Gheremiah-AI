def build_vocab(text):
    return sorted(set(text))  # unique characters

def encode(text, chars):
    stoi = {c: i for i, c in enumerate(chars)}  # char -> number
    return [stoi[c] for c in text]

def decode(ids, chars):
    return "".join(chars[i] for i in ids)  # numbers -> text