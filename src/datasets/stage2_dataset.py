import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer

from src.utils.text import parse_list


BIO_LABELS = ["O", "B-ERR", "I-ERR", "B-MISS"]
BIO_LABEL2ID = {label: index for index, label in enumerate(BIO_LABELS)}
CLASS_LABELS = [
    "spelling",
    "agreement",
    "vibhakti",
    "word_order",
    "missing_word",
]
CLASS_LABEL2ID = {label: index for index, label in enumerate(CLASS_LABELS)}


def normalize_error_type(value: str) -> str:
    value = str(value).strip().lower().replace("-", " ").replace("_", " ")
    value = " ".join(value.split())
    aliases = {
        "word order": "word_order",
        "word order error": "word_order",
        "missing": "missing_word",
        "missing word": "missing_word",
        "missing word error": "missing_word",
        "agreement error": "agreement",
        "spelling error": "spelling",
        "vibhakti error": "vibhakti",
    }
    return aliases.get(value, value)


def load_stage2_records(file_path: Path, split_name: str) -> list:
    df = pd.read_csv(file_path, encoding="utf-8-sig")
    required = {"tokens", "bio_tags", "error_spans"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{split_name}: missing columns {sorted(missing)}")

    records = []
    for row_index, row in df.iterrows():
        tokens = [str(token) for token in parse_list(row["tokens"])]
        tags = [str(tag) for tag in parse_list(row["bio_tags"])]
        spans = parse_list(row["error_spans"])

        if len(tokens) != len(tags):
            raise ValueError(
                f"{split_name}, row {row_index}: token and tag lengths differ"
            )
        if len(spans) > 1:
            raise ValueError(
                f"{split_name}, row {row_index}: multiple error spans"
            )

        cls_label = -100
        span_start = -1
        span_end = -1
        is_missing = False
        if spans:
            error_type = normalize_error_type(spans[0]["type"])
            if error_type not in CLASS_LABEL2ID:
                raise ValueError(
                    f"{split_name}, row {row_index}: unknown type {error_type}"
                )
            cls_label = CLASS_LABEL2ID[error_type]
            span_start = int(spans[0]["start"])
            span_end = int(spans[0]["end"])
            is_missing = error_type == "missing_word"

        records.append({
            "tokens": tokens,
            "bio_tags": tags,
            "cls_label": cls_label,
            "span_start": span_start,
            "span_end": span_end,
            "is_missing": is_missing,
        })
    return records


class Stage2Dataset(Dataset):
    def __init__(self, records, tokenizer, max_length=128):
        self.examples = []

        for record in records:
            encoded = tokenizer(
                record["tokens"],
                is_split_into_words=True,
                truncation=True,
                max_length=max_length,
            )
            word_ids = encoded.word_ids()
            labels = []
            span_mask = []
            previous_word_id = None

            for word_id in word_ids:
                if word_id is None:
                    labels.append(-100)
                    span_mask.append(0)
                else:
                    if word_id != previous_word_id:
                        labels.append(
                            BIO_LABEL2ID[record["bio_tags"][word_id]]
                        )
                    else:
                        labels.append(-100)

                    selected = False
                    if record["cls_label"] != -100:
                        if record["is_missing"]:
                            selected = word_id == record["span_start"]
                        else:
                            selected = (
                                record["span_start"]
                                <= word_id
                                < record["span_end"]
                            )
                    span_mask.append(int(selected))
                    previous_word_id = word_id

            represented = {
                word_id for word_id in word_ids if word_id is not None
            }
            if represented != set(range(len(record["tokens"]))):
                raise ValueError("Sentence truncation detected")
            if record["cls_label"] != -100 and sum(span_mask) == 0:
                raise ValueError("No subword was selected for classification")

            self.examples.append({
                "input_ids": encoded["input_ids"],
                "attention_mask": encoded["attention_mask"],
                "labels": labels,
                "span_mask": span_mask,
                "cls_label": record["cls_label"],
            })

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]


class Stage2Collator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features):
        batch = self.tokenizer.pad(
            [
                {
                    "input_ids": feature["input_ids"],
                    "attention_mask": feature["attention_mask"],
                }
                for feature in features
            ],
            padding=True,
            return_tensors="pt",
        )
        max_length = batch["input_ids"].shape[1]
        labels = []
        span_masks = []
        cls_labels = []

        for feature in features:
            padding = max_length - len(feature["labels"])
            labels.append(feature["labels"] + [-100] * padding)
            span_masks.append(feature["span_mask"] + [0] * padding)
            cls_labels.append(feature["cls_label"])

        batch["labels"] = torch.tensor(labels, dtype=torch.long)
        batch["span_mask"] = torch.tensor(span_masks, dtype=torch.float)
        batch["cls_labels"] = torch.tensor(cls_labels, dtype=torch.long)
        return batch
