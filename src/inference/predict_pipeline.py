import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForTokenClassification, AutoTokenizer

from src.datasets.stage1_dataset import BIO_LABELS
from src.utils.paths import MODEL_DIR


class ErrorPredictionPipeline:
    def __init__(self, model_name="FacebookAI/xlm-roberta-base"):
        self.model_name = model_name
        self.stage1_dir = MODEL_DIR / "stage1"
        if not self.stage1_dir.exists():
            raise FileNotFoundError(
                f"Stage 1 model not found: {self.stage1_dir}"
            )

        self.tokenizer = AutoTokenizer.from_pretrained(self.stage1_dir)
        base_model = AutoModelForTokenClassification.from_pretrained(
            model_name,
            num_labels=len(BIO_LABELS),
        )
        self.model = PeftModel.from_pretrained(
            base_model,
            self.stage1_dir,
        )
        self.model.eval()

    def predict(self, sentence: str) -> list:
        words = sentence.split()
        if not words:
            return []

        encoded = self.tokenizer(
            words,
            is_split_into_words=True,
            return_tensors="pt",
            truncation=True,
            max_length=128,
        )
        with torch.no_grad():
            logits = self.model(**encoded).logits
            prediction_ids = logits.argmax(dim=-1)[0].tolist()

        labels = {}
        for word_id, prediction_id in zip(
            encoded.word_ids(), prediction_ids
        ):
            if word_id is not None and word_id not in labels:
                labels[word_id] = BIO_LABELS[prediction_id]

        return [
            {"word": word, "label": labels.get(index, "O")}
            for index, word in enumerate(words)
        ]


def main():
    parser = argparse.ArgumentParser(description="Predict Nepali grammar errors")
    parser.add_argument("--text", required=True)
    args = parser.parse_args()

    pipeline = ErrorPredictionPipeline()
    for result in pipeline.predict(args.text):
        if result["label"] != "O":
            print(f"{result['word']}: {result['label']}")


if __name__ == "__main__":
    main()
