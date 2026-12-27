# GHEREMIAH AI

A small language model built from scratch to hold simple conversations in plain English, and to learn how such models work. It will later be improved to be more like modern LLMs.

## Goals
- Understand each step: what we do and why.
- Train our own model, with no pretrained weights.
- Chat with it, then export it to ONNX.

**Expectations:** simple, mostly readable replies. It will not know many facts or reason reliably.

## Setup
- Local PC: 8 GB RAM, no GPU. Used for learning and small experiments.
- Google Colab (free GPU when available, not guaranteed): used for longer training.
- Python, PyTorch, Jupyter notebooks (VS Code, optionally with the Colab extension).

```bash
pip install torch notebook onnx onnxscript onnxruntime
```

## Roadmap

### 1. Tokenizer
Turn text into numbers and back, because models only do maths.
We start with one number per character.
**Done when:** `decode(encode(text)) == text`.

### 2. Data split
Keep about 90% for training and 10% for validation.
The held-back part shows whether the model is learning or only memorising.

### 3. Batches
Cut text into short sequences. The target is the input shifted by one character.
For "hello": input `hell`, target `ello`.

### 4. Bigram model
Predict the next character from the current one only.
It is weak, but it lets us build the whole training loop.

### 5. Training
1. Predict.
2. Measure the mistake (**loss**).
3. Find which way to adjust each number (**gradients**, where calculus comes in; PyTorch calculates them).
4. Adjust (**optimizer**).
5. Repeat.

**Done when:** training and validation loss both go down.

### 6. Transformer
Add embeddings, positions, **attention** (letting characters use earlier context), and stacked layers.
**Done when:** it beats the bigram model's validation loss.

### 7. Pretraining
Train on TinyStories to learn basic English. Use a subset that fits in memory.

### 8. Chat training
Continue training on conversations in one fixed format:

```
User: Hi there.
Bot: Hello! How are you?
<end>
```

The model learns to reply after `Bot:` and to stop at `<end>`. Multi-turn
conversations keep all turns in order, blank lines separate conversations, and
training loss is masked to assistant replies plus `<end>`. A held-out validation
set is reported separately (`data/chat_val.txt` when present, otherwise a
conversation-level split of `data/chat.txt`), and the best checkpoint is saved
with its tokenizer, source, and validation results.

Convert message datasets with `python -m scripts.chat_08.convert input.jsonl data/chat_new.txt`.

### 9. Testing
Ask the same set of questions after each run and compare replies:

```bash
python -m scripts.chat_08.evaluate_tests
python -m unittest discover -s tests
```

The chat runtime sends recent complete turns and stops at `<end>`. Selected
memories persist in `data/memory.json` and can be managed inside the chat:
`/remember <text>`, `/memories`, `/edit <id> <text>`, `/forget <id>`, `/clear`, `/quit`.

### 10. Export
Use `torch.onnx.export`, then check the result with ONNX Runtime.
The tokenizer and reply loop must be provided separately.

## Data
| Dataset | Purpose |
|---|---|
| TinyShakespeare | Practice (steps 1 to 6) |
| TinyStories | Basic English (step 7) |
| A simple conversation set (to be chosen) | Chat (step 8) |

## Considerations
- Choose the final tokenizer and chat markers before step 7. The tokenizer must cover all characters in the later datasets.
- Save checkpoints often; Colab sessions can end without much warning.
- A Colab runtime cannot automatically see local files.
- Check each dataset's licence before sharing a model.

## Progress
- [x] Setup
- [x] Tokenizer
- [x] Data split and batches
- [x] Bigram model and training
- [x] Transformer
- [x] Pretraining
- [x] Chat training
- [x] Testing
- [x] ONNX export