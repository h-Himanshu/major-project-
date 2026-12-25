from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForTokenClassification

from src.datasets.stage1_dataset import BIO_LABELS, ID2LABEL, LABEL2ID


def create_stage1_model(model_name: str, lora_config: dict):
    model = AutoModelForTokenClassification.from_pretrained(
        model_name,
        num_labels=len(BIO_LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    peft_config = LoraConfig(
        task_type=TaskType.TOKEN_CLS,
        r=lora_config["r"],
        lora_alpha=lora_config["lora_alpha"],
        lora_dropout=lora_config["lora_dropout"],
        target_modules=["query", "key", "value"],
        modules_to_save=["classifier"],
        bias="none",
    )
    return get_peft_model(model, peft_config)
