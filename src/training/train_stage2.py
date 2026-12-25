import argparse
import inspect
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from transformers import (
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

from src.datasets.stage2_dataset import (
    Stage2Collator,
    Stage2Dataset,
    load_stage2_records,
)
from src.models.stage2_model import (
    JointStage2Model,
    load_stage1_detection_model,
)
from src.utils.paths import CONFIG_DIR, SPLIT_DATA_DIR, MODEL_DIR, OUTPUT_DIR


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser(description="Train Stage 2 classification")
    parser.add_argument("--config", type=Path, default=CONFIG_DIR / "stage2.yaml")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    set_seed(config["seed"])

    stage1_dir = MODEL_DIR / "stage1"
    if not stage1_dir.exists():
        raise FileNotFoundError(
            f"Stage 1 model not found at {stage1_dir}. "
            "Run src/training/train_stage1.py first."
        )

    tokenizer = AutoTokenizer.from_pretrained(stage1_dir)
    train_records = load_stage2_records(
        SPLIT_DATA_DIR / "train_bio.csv", "Train"
    )
    validation_records = load_stage2_records(
        SPLIT_DATA_DIR / "validation_bio.csv", "Validation"
    )
    test_records = load_stage2_records(
        SPLIT_DATA_DIR / "test_bio.csv", "Test"
    )

    train_dataset = Stage2Dataset(
        train_records, tokenizer, config["max_length"]
    )
    validation_dataset = Stage2Dataset(
        validation_records, tokenizer, config["max_length"]
    )
    test_dataset = Stage2Dataset(
        test_records, tokenizer, config["max_length"]
    )
    collator = Stage2Collator(tokenizer)

    detection_model = load_stage1_detection_model(
        config["model_name"], stage1_dir
    )
    model = JointStage2Model(
        detection_model,
        detection_weight=config["detection_loss_weight"],
        classification_weight=config["classification_loss_weight"],
    )

    output_dir = OUTPUT_DIR / "stage2"
    output_dir.mkdir(parents=True, exist_ok=True)
    parameters = inspect.signature(TrainingArguments.__init__).parameters
    strategy = (
        {"eval_strategy": "epoch"}
        if "eval_strategy" in parameters
        else {"evaluation_strategy": "epoch"}
    )

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=config["epochs"],
        per_device_train_batch_size=config["train_batch_size"],
        per_device_eval_batch_size=config["eval_batch_size"],
        learning_rate=config["learning_rate"],
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        seed=config["seed"],
        data_seed=config["seed"],
        fp16=torch.cuda.is_available(),
        report_to="none",
        **strategy,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=collator,
    )
    trainer.train()

    model_dir = MODEL_DIR / "stage2"
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.classifier.state_dict(), model_dir / "classifier.pt")
    detection_model.save_pretrained(model_dir / "stage1_adapter")
    tokenizer.save_pretrained(model_dir)
    print(trainer.evaluate(test_dataset))
    print(f"Stage 2 model saved to {model_dir}")


if __name__ == "__main__":
    main()
