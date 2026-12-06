"""SST-2 scoring for Inkling 2 Mini by label-word log-probabilities (Step 15b).

A sentence is scored by the next-token log-probabilities of " negative" and " positive" after a
prompt that ends in "Sentiment:". Both words are single tokens in the Inkling 2 tokenizer
(151180 " positive", 152085 " negative"); ``label_token_ids`` checks this and, should a word
ever split, uses its first token and says so. margin = logp(" positive") - logp(" negative");
the prediction is positive when margin > 0 (ties counted).

Two prompt formats, chosen in Part 3 on ``prompt-selection-500`` (SST-2 train rows), never on
a test set:
  raw   few-shot text, no chat template: instruction, k labeled demonstrations, the review, "Sentiment:"
  chat  the chat template with reasoning effort "none" (0.0, the template's minimum), then the
        model turn opened in the text slot and pre-filled with "Sentiment:", so no reasoning is generated

Data: the TinyBERT splits, rebuilt with the existing loaders (data.sst2, tinybert_sources) from
the Step 10a files and checked against the SHA-256 of each set recorded in
results/tinybert-sst2-clean-twotest-seed42/test_sets.json.
"""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from fault_lora.data.sst2 import normalize_sentence, proportional_stratified_split, read_setfit_sst2, read_sst2
from fault_lora.evaluation.tinybert_sources import (ORIGINAL_TEST_PREFIX, VALIDATION_TEST_PREFIX, filter_second_test,
                                                    test_set_sha256)

LABEL_NAMES = ("negative", "positive")
LABEL_WORDS = (" negative", " positive")      # index = SST-2 label
INSTRUCTION = "Classify the sentiment of each movie review as positive or negative."
ANSWER_PREFIX = "Sentiment:"
CHAT_MODEL_TEXT = "<|message_model|><|content_text|>"
REFERENCE_RUN = "results/tinybert-sst2-clean-twotest-seed42"
STEP10A_RUN = "results/tinybert-sst2-clean-seed42"
PROMPT_SELECTION_SIZE = 500
DEMO_PER_LABEL = 2
SPLIT_SEED = 1515
FORMATS = ("raw", "chat")


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_sst2_sets(root, cache_dir="results/inkling2/hf-datasets-cache", reference_root=None):
    """The TinyBERT selection and test sets (hash-checked), plus Inkling-only splits of the TinyBERT training rows.

    Training rows (62,349) are split, with a fixed seed, into prompt-selection-500 (Part 3 picks the prompt
    format there), 2 demonstrations per label for the raw few-shot prompt, and the LoRA training pool (the rest).

    ``root`` holds the downloaded dataset files (the manifest's paths are relative to it). ``reference_root`` holds
    the TinyBERT run records (manifest, test_sets, splits); default ``root``. On HPC it is the committed,
    byte-identical copies in hpc/sst2_reference.
    """
    root = Path(root)
    reference = root if reference_root is None else Path(reference_root)
    manifest = json.loads((reference / REFERENCE_RUN / "manifest.json").read_text())["source_artifacts"]
    recorded = json.loads((reference / REFERENCE_RUN / "test_sets.json").read_text())
    split = json.loads((reference / STEP10A_RUN / "splits.json").read_text())
    for key, item in manifest.items():
        if key.startswith(("dataset/", "second_test/")) and _sha256(root / item["path"]) != item["sha256"]:
            raise ValueError(f"Downloaded file changed: {key}")
    snapshot = lambda key, name: root / manifest[key]["path"][: -len(name)]
    sst2, label_names = read_sst2(snapshot("dataset/data/train-00000-of-00001.parquet", "data/train-00000-of-00001.parquet"), root / cache_dir)
    if tuple(label_names) != LABEL_NAMES:
        raise ValueError(f"Label names {label_names} differ from {LABEL_NAMES}")
    second = filter_second_test(read_setfit_sst2(snapshot("second_test/test.jsonl", "test.jsonl")), sst2, list(LABEL_NAMES))
    train = sst2["train"]
    pick = lambda indices: ([train["sentences"][i] for i in indices], [train["labels"][i] for i in indices])
    validation = sst2["validation"]
    datasets = {"selection": pick(split["selection"]),
                f"{VALIDATION_TEST_PREFIX}-{len(validation['labels'])}": (validation["sentences"], validation["labels"]),
                f"{ORIGINAL_TEST_PREFIX}-{len(second['labels'])}": (second["sentences"], second["labels"])}
    for name, (sentences, labels) in datasets.items():
        if name not in recorded or test_set_sha256(sentences, labels) != recorded[name]["sha256"]:
            raise ValueError(f"{name} differs from the TinyBERT set recorded in {REFERENCE_RUN}")
    pool = list(split["train"])
    carve = proportional_stratified_split([train["labels"][i] for i in pool], PROMPT_SELECTION_SIZE, SPLIT_SEED)
    prompt_selection = [pool[i] for i in carve["selection"]]
    rest = [pool[i] for i in carve["train"]]
    rng = np.random.default_rng(SPLIT_SEED)
    demos = []
    for label in (0, 1):
        candidates = [i for i in rest if train["labels"][i] == label]
        demos += [candidates[j] for j in rng.permutation(len(candidates))[:DEMO_PER_LABEL]]
    demos = sorted(demos, key=lambda i: (rng.random(), i))       # mixed label order, fixed by the seed
    lora_train = sorted(set(rest) - set(demos))
    datasets[f"prompt-selection-{PROMPT_SELECTION_SIZE}"] = pick(sorted(prompt_selection))
    return {"datasets": datasets, "demonstrations": list(zip(*pick(demos))), "demonstration_rows": demos,
            "lora_train": pick(lora_train), "lora_train_rows": lora_train, "prompt_selection_rows": sorted(prompt_selection),
            "test_names": [n for n in datasets if n.startswith((VALIDATION_TEST_PREFIX, ORIGINAL_TEST_PREFIX))],
            "hashes": {name: test_set_sha256(*value) for name, value in datasets.items()}}


def label_token_ids(tokenizer):
    """First token of each label word; reports whether any word splits."""
    ids, split = [], {}
    for word in LABEL_WORDS:
        tokens = tokenizer.encode(word, add_special_tokens=False)
        ids.append(tokens[0])
        split[word] = tokens
    return ids, {"rule": "first token" if any(len(t) > 1 for t in split.values()) else "single token", "tokens": split}


def raw_prompt(sentence, demonstrations):
    shots = "".join(f"Review: {normalize_sentence(s)}\n{ANSWER_PREFIX} {LABEL_NAMES[label]}\n\n" for s, label in demonstrations)
    return f"{INSTRUCTION}\n\n{shots}Review: {normalize_sentence(sentence)}\n{ANSWER_PREFIX}"


def chat_prompt(sentence, tokenizer):
    messages = [{"role": "user", "content": f"{INSTRUCTION} Answer with one word.\n\nReview: {normalize_sentence(sentence)}"}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, reasoning_effort="none")
    return text + CHAT_MODEL_TEXT + ANSWER_PREFIX


def prompt_ids(sentences, tokenizer, prompt_format, demonstrations=()):
    if prompt_format == "raw":
        texts = [raw_prompt(s, demonstrations) for s in sentences]
    elif prompt_format == "chat":
        texts = [chat_prompt(s, tokenizer) for s in sentences]
    else:
        raise ValueError(f"prompt_format must be one of {FORMATS}")
    return [tokenizer.encode(t, add_special_tokens=False) for t in texts]


def left_pad(sequences, pad_id, device=None):
    width = max(len(s) for s in sequences)
    ids = torch.full((len(sequences), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(sequences), width), dtype=torch.long)
    for row, seq in enumerate(sequences):
        ids[row, width - len(seq):] = torch.tensor(seq, dtype=torch.long)
        mask[row, width - len(seq):] = 1
    positions = (mask.cumsum(-1) - 1).clamp(min=0)
    return ids.to(device), mask.to(device), positions.to(device)


def label_logits(model, sequences, label_ids, pad_id, device=None):
    """Next-token logits of the label tokens after each prompt, [batch, 2]; differentiable."""
    ids, mask, positions = left_pad(sequences, pad_id, device)
    out = model(input_ids=ids, attention_mask=mask, position_ids=positions, logits_to_keep=1, use_cache=False)
    return out.logits[:, -1, :].float(), torch.tensor(label_ids, device=out.logits.device)


def label_logprobs(model, sequences, label_ids, pad_id, device=None):
    logits, labels = label_logits(model, sequences, label_ids, pad_id, device)
    return torch.log_softmax(logits, dim=-1)[:, labels]


@dataclass
class ScoreResult:
    accuracy: float
    margins: list
    predictions: list
    ties: int
    num_examples: int


@torch.no_grad()
def score(model, sequences, labels, label_ids, pad_id, *, batch_size=16, device=None):
    """Accuracy and per-example margin (logp positive - logp negative), in input order. Batches by length."""
    order = sorted(range(len(sequences)), key=lambda i: len(sequences[i]))
    margins = [0.0] * len(sequences)
    for start in range(0, len(order), batch_size):
        chunk = order[start:start + batch_size]
        lp = label_logprobs(model, [sequences[i] for i in chunk], label_ids, pad_id, device)
        for i, value in zip(chunk, (lp[:, 1] - lp[:, 0]).tolist()):
            margins[i] = value
    predictions = [1 if m > 0 else 0 for m in margins]
    correct = sum(p == y for p, y in zip(predictions, labels))
    return ScoreResult(correct / len(labels), margins, predictions, sum(m == 0 for m in margins), len(labels))
