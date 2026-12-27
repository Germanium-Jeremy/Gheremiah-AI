# Improving the from-scratch chat language model

This guide focuses on improving the existing model without replacing its architecture with a pretrained model. It covers conversational training, datasets, how to preserve the current `User:` / `Bot:` format, and a separate mechanism for remembering selected messages.

## Current pipeline

The project trains a character-level causal Transformer from scratch:

1. [`scripts/pretrain_07/train.py`](../scripts/pretrain_07/train.py) trains on TinyStories. The Colab notebook downloads a larger slice of the training corpus, builds the character vocabulary, and increases the training steps.
2. [`scripts/chat_08/train.py`](../scripts/chat_08/train.py) loads the story checkpoint and continues next-character training on `data/chat.txt`.
3. [`scripts/chat_08/chat.py`](../scripts/chat_08/chat.py) prompts the model with the current user message and samples characters until it produces `<end>` or reaches its output limit.
4. [`scripts/transformers_06/model.py`](../scripts/transformers_06/model.py), [`block.py`](../scripts/transformers_06/block.py), and [`attention.py`](../scripts/transformers_06/attention.py) define the embedding, positional encoding, causal attention, feed-forward layers, and output head.
5. [`scripts/tokenizer_01/char_tokenizer.py`](../scripts/tokenizer_01/char_tokenizer.py) maps one character to each token. `<end>` is currently spelled as ordinary characters, not represented as a dedicated token.
6. [`colab/colab_pipeline.ipynb`](../colab/colab_pipeline.ipynb) runs pretraining and chat training on a CUDA GPU, exports ONNX, and packages the artifacts.

The model's current context is 256 characters on the Colab GPU configuration. The runtime sends only the latest user message, so it has no access to earlier turns. The chat training loop reports training loss but does not measure held-out chat loss. These are important limitations, not just matters of sampling settings.

On CUDA, the current configuration is six Transformer blocks, eight attention heads, and a 256-dimensional embedding; the CPU fallback is three blocks, four heads, and 64 dimensions. The model uses learned positional embeddings, causal self-attention, and feed-forward layers. This guide keeps that from-scratch design: improve the data, tokenizer, training objective, evaluation, and runtime first, then change architecture through measured experiments.

## Recommended improvement sequence

### 1. Make training examples represent conversations

The existing `data/chat.txt` format is a useful starting point:

```text
User: Hi
Bot: Hello!
<end>
User: How are you?
Bot: I'm doing well. How can I help?
<end>
```

Continue using `User:` and `Bot:` so the model learns the format it sees at inference time. For multi-turn data, preserve all turns in order. `<end>` marks the end of each assistant response; the next user turn may follow it. End every conversation cleanly and keep examples from different conversations separate during batch sampling.

For a conversation with messages such as `user, assistant, user, assistant`, serialize each pair in sequence rather than extracting isolated adjacent pairs and losing their history. A simple converter for datasets that contain only alternating user and assistant messages is:

```python
def serialize_conversation(messages):
    lines = []
    expecting_assistant = False

    for message in messages:
        role = message["role"]
        if role in ("prompter", "human"):
            role = "user"
        content = " ".join(message["content"].split())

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
```

Real datasets may include `system` messages, tool messages, or branching replies. Decide explicitly how to handle them: for example, add a `System:` role to the format and train the model to recognize it, or filter such records. Do not silently drop or reorder messages. For a branching conversation tree, each root-to-leaf path is a separate training conversation; sibling replies must not be concatenated as if both happened.

Where practical, train on one assistant response at a time using the preceding conversation as context. Compute loss on the assistant response and its `<end>` marker, not on the user text. This preserves user messages as conditioning context without spending the training objective on predicting them. If training whole serialized conversations instead, use a document-aware sampler or explicit conversation boundaries so a training window does not accidentally cross from one unrelated conversation into another.

### 2. Improve the tokenizer and context budget

Character tokens make names and ordinary words expensive in context. A subword tokenizer trained on the project's own permitted training corpus would let a fixed context cover substantially more dialogue. This still supports a model built from scratch: the tokenizer is part of the project, not a pretrained model.

If retaining the character tokenizer for now:

- Make encoding fail visibly on unknown characters instead of silently dropping them.
- Check that every training and inference character is covered by the vocabulary.
- Keep capitalization and punctuation handling consistent between preprocessing and inference.

As a later format-compatible step, map visible markers such as `<end>` to dedicated token IDs. This avoids having a stop marker split across several character predictions. Changing tokenization requires rebuilding the vocabulary and training compatible model weights.

Increase `block_size` only when the GPU memory budget allows it, and measure the effect. A larger character context consumes more memory and compute; switching to subwords is usually a more effective first step.

### 3. Add suitable data and protect the evaluation split

TinyStories is useful for learning basic text generation, but story text alone does not teach the model how to handle varied dialogue, follow-ups, or conversational style. Mix in appropriate conversational data, retain conversation boundaries, and evaluate on held-out conversations that were not used for training. Avoid repeatedly copying a small personal dataset into the training corpus as a substitute for memory.

Before training on or redistributing any dataset, review its current dataset card, license, and underlying-data terms. “Publicly downloadable” does not mean unrestricted use. The dataset descriptions and license identifiers below were checked on December 27, 2026; recheck them before use or release.

| Dataset | Useful for | License and cautions |
|---|---|---|
| [OpenAssistant Conversations (OASST1)](https://huggingface.co/datasets/OpenAssistant/oasst1) | Human-generated, human-annotated assistant conversations with message trees and role labels. The card lists 84,437 train and 4,401 validation messages. Good candidate for learning varied follow-ups, provided the tree structure is reconstructed correctly. | Apache-2.0. Filter unsuitable records and preserve each root-to-leaf path as an independent example. |
| [UltraChat 200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) | Large, multi-turn examples across many topics. Useful for breadth and for testing a more scalable data pipeline. | MIT on the dataset card. The conversations were generated by ChatGPT, and the dataset is large; inspect quality, length, and upstream terms before use. |
| [Everyday Conversations for LLMs](https://huggingface.co/datasets/HuggingFaceTB/everyday-conversations-llama3.1-2k) | Small, short multi-turn conversations on everyday and elementary-science topics. This is the dataset already used in the Colab notebook; it can remain a small source for greetings and basic exchanges. | Apache-2.0 on the card. It is generated by Llama 3.1 70B and has intentionally repetitive greeting patterns, so do not use it as the only conversational source. |
| [No Robots](https://huggingface.co/datasets/HuggingFaceH4/no_robots) | Human-written instruction demonstrations; useful as a possible supplementary source for assistant response style, but mostly single-turn rather than natural conversation. | CC BY-NC 4.0, which is non-commercial. Exclude it if your intended use is commercial or the license is otherwise incompatible. |

For every source, keep the original train/test or train/validation split where available. If creating a new split, split by conversation (not by randomly sampled character windows) before serialization. Remove exact duplicates across splits. Track the source and license of each record so the training mixture can be audited later.

### 4. Validate conversational behavior, not just training loss

Add a held-out chat validation set and report its loss separately from training loss. Keep a small, fixed set of manual conversation tests that cover:

- Greetings, short answers, and changes of topic.
- Follow-up questions that depend on earlier turns.
- Requests for clarification and corrections.
- Consistent tone and non-repetitive responses.
- Appropriate uncertainty when the training data does not support an answer.

Compare generated answers at the same prompts after each run. A lower character-level loss is useful diagnostic evidence, but it does not by itself establish realistic dialogue or factual accuracy. Save the tokenizer, model configuration, dataset versions, and validation results alongside each checkpoint so a run can be reproduced.

### 5. Add explicit conversation history and message memory at runtime

Conversation history and durable memory solve different problems:

- **Recent history** is the last few turns, supplied directly as model context.
- **Durable memory** is a small set of selected facts or messages saved outside the model and retrieved when relevant.

For inference, build the prompt from recent serialized history plus the new user turn:

```text
User: Hi
Bot: Hello!
<end>
User: My dog's name is Miso.
Bot: I'll remember that.
<end>
User: What is my dog's name?
Bot:
```

Generate until `<end>`, display the answer without the marker, then append `Bot: {answer}\n<end>` to the in-memory transcript. On the next turn, include the prior turns within the context budget. When the transcript is too long, remove or summarize complete oldest turns rather than cutting through a message.

For selected messages that should persist across sessions, save the exact text (or a user-approved concise fact) in a small local store such as SQLite or JSON. Retrieve relevant entries and include them in the prompt under an explicit `Memory:` heading. Keep retrieval separate from training: a saved message can then be edited or forgotten without retraining the model. Provide controls to inspect, correct, and delete memory entries, and avoid saving sensitive details without clear user intent. For exact quotes, retrieve the stored text rather than relying on generated recall.

## Colab and related implementation files

- [`colab/colab_pipeline.ipynb`](../colab/colab_pipeline.ipynb) configures `STORY_MB`, `PRETRAIN_STEPS`, and `CHAT_STEPS`, downloads the data, modifies step counts in the checked-out scripts, runs training, and packages artifacts. Keep the notebook's step-count patch patterns synchronized with the training scripts. A runtime that has already cloned the repository will not automatically fetch newer commits.
- [`scripts/pretrain_07/train.py`](../scripts/pretrain_07/train.py) chooses the model dimensions and batch size based on CUDA availability. It currently stores the encoded corpus as a Python list before creating a tensor; consider compact or streaming storage if the larger Colab corpus causes memory pressure.
- [`scripts/chat_08/train.py`](../scripts/chat_08/train.py) is where to add conversation-aware sampling, assistant-target loss masking, held-out validation, and chat checkpoint selection.
- [`scripts/chat_08/chat.py`](../scripts/chat_08/chat.py) is where to add recent-turn context, context trimming, and memory retrieval.
- [`scripts/tokenizer_01/char_tokenizer.py`](../scripts/tokenizer_01/char_tokenizer.py) is the current tokenizer implementation. Any tokenizer change must be applied consistently to training, inference, and exported model artifacts.
- [`scripts/export_10/export.py`](../scripts/export_10/export.py) exports the PyTorch chat checkpoint. Confirm that the exported model and vocabulary filenames match the runtime that will load them; [`scripts/export_10/chat_onnx.py`](../scripts/export_10/chat_onnx.py) currently refers to `_colab`-suffixed artifact names.

## Practical first milestone

Without changing the model architecture, a useful first iteration is:

1. Add a converter that preserves complete multi-turn conversations and validates role order.
2. Add conversation-level train/validation separation and report both chat losses.
3. Train with the current format, masking loss to assistant responses if feasible.
4. Update chat inference to pass recent turns and stop on `<end>`.
5. Add a small persistent store for explicitly selected memories and test recall across a fresh chat session.
6. Compare fixed conversation tests before and after the change.

This makes the current from-scratch model more conversational while keeping the model weights responsible for language generation and an explicit, editable store responsible for remembering selected messages.
