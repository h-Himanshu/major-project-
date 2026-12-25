import argparse
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.paths import PROCESSED_DATA_DIR, RAW_DATA_DIR


MISSING_TYPES = {"missing_word", "missing"}


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", str(text))
    return " ".join(text.split()).casefold()


def normalize_type(value: str) -> str:
    return re.sub(r"[\s\-]+", "_", str(value).strip().lower())


def add_bio_tags(source: str, spans: list) -> tuple[list, list]:
    tokens = source.split()
    tags = ["O"] * len(tokens)

    for span in spans:
        start = int(span["start"])
        end = int(span["end"])
        if not 0 <= start < end <= len(tokens):
            raise ValueError(f"Span [{start}, {end}) is outside the sentence")
        if any(tag != "O" for tag in tags[start:end]):
            raise ValueError("Overlapping error spans")

        if normalize_type(span["type"]) in MISSING_TYPES:
            tags[start] = "B-MISS"
        else:
            tags[start:end] = ["B-ERR"] + ["I-ERR"] * (end - start - 1)

    return tokens, tags


def prepare_stage1(input_file: Path = None, output_dir: Path = None) -> pd.DataFrame:
    input_file = input_file or RAW_DATA_DIR / "corpus.csv"
    output_dir = output_dir or PROCESSED_DATA_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_file, encoding="utf-8-sig")
    required = {"id", "source", "reference", "error_spans"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    records = []
    rejected = []
    for _, row in df.iterrows():
        try:
            source = str(row["source"]).strip()
            reference = str(row["reference"]).strip()
            if not source or not reference:
                raise ValueError("Empty source or reference")

            spans = row["error_spans"]
            if pd.isna(spans) or not str(spans).strip():
                spans = []
            elif isinstance(spans, str):
                spans = json.loads(spans)
            if not isinstance(spans, list):
                raise ValueError("error_spans is not a list")

            tokens, tags = add_bio_tags(source, spans)
            records.append({
                "id": row["id"],
                "source": source,
                "reference": reference,
                "error_spans": spans,
                "tokens": tokens,
                "bio_tags": tags,
                "types": [normalize_type(span["type"]) for span in spans],
                "src_normalized": normalize(source),
                "ref_normalized": normalize(reference),
            })
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
            rejected.append({"id": row["id"], "reason": str(error)})

    prepared = pd.DataFrame(records)
    if prepared.empty:
        raise ValueError("No valid rows remained after validation")

    pd.DataFrame(rejected).to_csv(
        output_dir / "rejected_rows.csv", index=False, encoding="utf-8-sig"
    )

    prepared["signature"] = prepared["types"].apply(
        lambda types: tuple(sorted(types))
    )
    conflicts = prepared[
        prepared.groupby(["src_normalized", "ref_normalized"])["signature"].transform(
            "nunique"
        ) > 1
    ]
    if len(conflicts):
        conflicts.to_csv(
            output_dir / "conflicting_annotations.csv",
            index=False,
            encoding="utf-8-sig",
        )

    before = len(prepared)
    prepared = prepared.drop_duplicates(
        ["src_normalized", "ref_normalized"]
    ).reset_index(drop=True)
    print(f"Removed {before - len(prepared)} duplicate sentence pairs")
    return prepared


def save_processed_splits(prepared: pd.DataFrame, output_dir: Path = None, seed: int = 42):
    output_dir = output_dir or PROCESSED_DATA_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(prepared))
    train_end = int(len(prepared) * 0.8)
    validation_end = train_end + int(len(prepared) * 0.1)
    splits = np.full(len(prepared), "test", dtype=object)
    splits[indices[:train_end]] = "train"
    splits[indices[train_end:validation_end]] = "validation"
    prepared["split"] = splits

    save_columns = [
        "id", "source", "reference", "error_spans",
        "tokens", "bio_tags", "split",
    ]
    for split_name in ["train", "validation", "test"]:
        part = prepared[prepared["split"] == split_name].copy()
        part["error_spans"] = part["error_spans"].apply(
            lambda value: json.dumps(value, ensure_ascii=False)
        )
        part["tokens"] = part["tokens"].apply(
            lambda value: json.dumps(value, ensure_ascii=False)
        )
        part["bio_tags"] = part["bio_tags"].apply(
            lambda value: json.dumps(value, ensure_ascii=False)
        )
        part[save_columns].to_csv(
            output_dir / f"{split_name}_bio.csv",
            index=False,
            encoding="utf-8-sig",
        )


def main():
    parser = argparse.ArgumentParser(description="Prepare Stage 1 data")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    prepared = prepare_stage1(args.input, args.output)
    save_processed_splits(prepared, args.output, args.seed)
    print(f"Prepared {len(prepared)} rows")


if __name__ == "__main__":
    main()
