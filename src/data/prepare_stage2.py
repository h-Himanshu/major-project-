import argparse
from pathlib import Path

import pandas as pd

from src.utils.paths import SPLIT_DATA_DIR
from src.utils.text import parse_list


def prepare_stage2(input_dir: Path = None, output_dir: Path = None):
    input_dir = input_dir or SPLIT_DATA_DIR
    output_dir = output_dir or SPLIT_DATA_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    for split_name in ["train", "validation", "test"]:
        input_file = input_dir / f"{split_name}_bio.csv"
        if not input_file.exists():
            raise FileNotFoundError(input_file)

        df = pd.read_csv(input_file, encoding="utf-8-sig")
        required = {"id", "source", "error_spans"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"{input_file.name}: missing {sorted(missing)}")

        df["error_type"] = df["error_spans"].apply(
            lambda value: [
                span["type"] for span in parse_list(value)
                if span.get("type")
            ]
        )
        df[["id", "source", "error_spans", "error_type"]].to_csv(
            output_dir / f"{split_name}_stage2.csv",
            index=False,
            encoding="utf-8-sig",
        )
        print(f"{split_name}: {len(df)} rows")


def main():
    parser = argparse.ArgumentParser(description="Prepare Stage 2 data")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    prepare_stage2(args.input, args.output)


if __name__ == "__main__":
    main()
