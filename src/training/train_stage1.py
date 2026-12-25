import argparse
import inspect
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from transformers import (
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
)

from src.datasets.stage1_dataset import (
    load_stage1_split,
    tokenize_stage1,
)
from src.evaluation.metrics import extract_spans, calculate_prf
from src.models.stage1_model import create_stage1_model
from src.utils.paths import CONFIG_DIR, SPLIT_DATA_DIR, MODEL_DIR, OUTPUT_DIR


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_metrics(eval_pred, id2label):
    predictions = eval_pred.predictions
    if isinstance(predictions, tuple):
        predictions = predictions[0]
    predicted_ids = np.argmax(predictions, axis=-1)

    gold_err = set()
    predicted_err = set()
    gold_miss = set()
    predicted_miss = set()

    for row, label_row in enumerate(eval_pred.label_ids):
        valid = label_row != -100
        gold = [id2label[int(value)] for value in label_row[valid]]
        predicted = [
            id2label[int(value)]
            for value in predicted_ids[row][valid]
        ]

        for span in extract_spans(gold):
            if span[0] == "ERR":
                gold_err.add((row,) + span)
            else:
                gold_miss.add((row,) + span)
        for span in extract_spans(predicted):
            if span[0] == "ERR":
                predicted_err.add((row,) + span)
            else:
                predicted_miss.add((row,) + span)

    err_tp = len(gold_err & predicted_err)
    err_fp = len(predicted_err - gold_err)
    err_fn = len(gold_err - predicted_err)
    miss_tp = len(gold_miss & predicted_miss)
    miss_fp = len(predicted_miss - gold_miss)
    miss_fn = len(gold_miss - predicted_miss)

    err_precision, err_recall, err_f05 = calculate_prf(
        err_tp, err_fp, err_fn
    )
    miss_precision, miss_recall, miss_f05 = calculate_prf(
        miss_tp, miss_fp, miss_fn
    )
    return {
        "err_span_precision": err_precision,
        "err_span_recall": err_recall,
        "err_span_f0_5": err_f05,
        "miss_precision": miss_precision,
        "miss_recall": miss_recall,
        "miss_f0_5": miss_f05,
        "err_span_tp": err_tp,
        "err_span_fp": err_fp,
        "err_span_fn": err_fn,
        "miss_tp": miss_tp,
        "miss_fp": miss_fp,
        "miss_fn": miss_fn,
    }


def main():
    parser = argparse.ArgumentParser(description="Train Stage 1 detection model")
    parser.add_argument("--config", type=Path, default=CONFIG_DIR / "stage1.yaml")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    set_seed(config["seed"])
    tokenizer = AutoTokenizer.from_pretrained(config["model_name"])

    train_data = load_stage1_split(
        SPLIT_DATA_DIR / "train_bio.csv", "Train"
    )
    validation_data = load_stage1_split(
        SPLIT_DATA_DIR / "validation_bio.csv", "Validation"
    )
    test_data = load_stage1_split(
        SPLIT_DATA_DIR / "test_bio.csv", "Test"
    )

    def tokenize(examples):
        return tokenize_stage1(examples, tokenizer, config["max_length"])

    train_data = train_data.map(
        tokenize,
        batched=True,
        remove_columns=train_data.column_names,
    )
    validation_data = validation_data.map(
        tokenize,
        batched=True,
        remove_columns=validation_data.column_names,
    )
    test_data = test_data.map(
        tokenize,
        batched=True,
        remove_columns=test_data.column_names,
    )

    model = create_stage1_model(config["model_name"], config["lora"])
    model.print_trainable_parameters()

    output_dir = MODEL_DIR / "stage1"
    checkpoint_dir = OUTPUT_DIR / "stage1"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    parameters = inspect.signature(TrainingArguments.__init__).parameters
    argument_names = {}
    if "eval_strategy" in parameters:
        argument_names["eval_strategy"] = "epoch"
    elif "evaluation_strategy" in parameters:
        argument_names["evaluation_strategy"] = "epoch"

    if "warmup_ratio" in parameters:
        warmup_arguments = {"warmup_ratio": 0.1}
    elif "warmup_steps" in parameters:
        warmup_arguments = {"warmup_steps": 100}
    else:
        raise RuntimeError("TrainingArguments has no supported warmup setting.")

    training_args = TrainingArguments(
        output_dir=str(checkpoint_dir),
        num_train_epochs=config["epochs"],
        per_device_train_batch_size=config["train_batch_size"],
        per_device_eval_batch_size=config["eval_batch_size"],
        gradient_accumulation_steps=2,
        learning_rate=config["learning_rate"],
        weight_decay=config["weight_decay"],
        lr_scheduler_type="cosine",
        logging_steps=100,
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_err_span_f0_5",
        greater_is_better=True,
        save_total_limit=2,
        fp16=torch.cuda.is_available(),
        seed=config["seed"],
        data_seed=config["seed"],
        report_to="none",
        **warmup_arguments,
        **argument_names,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=validation_data,
        data_collator=DataCollatorForTokenClassification(tokenizer),
        compute_metrics=lambda result: compute_metrics(
            result,
            model.config.id2label,
        ),
    )
    trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    test_results = trainer.evaluate(test_data)
    print(test_results)
    print(f"Stage 1 model saved to {output_dir}")


if __name__ == "__main__":
    main()
