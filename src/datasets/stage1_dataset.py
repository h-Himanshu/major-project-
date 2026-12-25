from pathlib import Path

import pandas as pd
from datasets import Dataset

from src.utils.text import parse_list


BIO_LABELS = ["O", "B-ERR", "I-ERR", "B-MISS"]
LABEL2ID = {label: index for index, label in enumerate(BIO_LABELS)}
ID2LABEL = {index: label for label, index in LABEL2ID.items()}


def load_stage1_split(file_path: Path, split_name: str) -> Dataset:
    df = pd.read_csv(file_path, encoding="utf-8-sig")
    required = {"tokens", "bio_tags"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{split_name}: missing columns {sorted(missing)}")

    tokens_list = []
    tags_list = []
    for row_index, row in df.iterrows():
        tokens = [str(token) for token in parse_list(row["tokens"])]
        tags = [str(tag) for tag in parse_list(row["bio_tags"])]

        if len(tokens) != len(tags):
            raise ValueError(
                f"{split_name}, row {row_index}: token and tag lengths differ"
            )
        if not tokens:
            raise ValueError(f"{split_name}, row {row_index}: empty sentence")

        invalid = set(tags) - set(BIO_LABELS)
        if invalid:
            raise ValueError(
                f"{split_name}, row {row_index}: invalid labels {invalid}"
            )

        for index, tag in enumerate(tags):
            if tag == "I-ERR" and (
                index == 0 or tags[index - 1] not in ("B-ERR", "I-ERR")
            ):
                raise ValueError(
                    f"{split_name}, row {row_index}: invalid I-ERR transition"
                )

        tokens_list.append(tokens)
        tags_list.append(tags)

    return Dataset.from_dict({
        "tokens": tokens_list,
        "bio_tags": tags_list,
    })


def tokenize_stage1(examples, tokenizer, max_length):
    tokenized = tokenizer(
        examples["tokens"],
        is_split_into_words=True,
        truncation=True,
        max_length=max_length,
    )
    aligned_labels = []

    for batch_index, word_labels in enumerate(examples["bio_tags"]):
        word_ids = tokenized.word_ids(batch_index=batch_index)
        labels = []
        previous_word_id = None
        represented = set()

        for word_id in word_ids:
            if word_id is None:
                labels.append(-100)
            elif word_id != previous_word_id:
                labels.append(LABEL2ID[word_labels[word_id]])
                represented.add(word_id)
            else:
                labels.append(-100)
            previous_word_id = word_id

        if represented != set(range(len(word_labels))):
            raise ValueError("Sentence was truncated. Increase max_length.")
        aligned_labels.append(labels)

    tokenized["labels"] = aligned_labels
    return tokenized
