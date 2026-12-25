import torch
import torch.nn as nn
from peft import PeftModel
from transformers import AutoModelForTokenClassification

from src.datasets.stage2_dataset import (
    BIO_LABELS,
    BIO_LABEL2ID,
    CLASS_LABELS,
)


class JointStage2Model(nn.Module):
    def __init__(self, detection_model, detection_weight=1.0, classification_weight=1.0):
        super().__init__()
        self.detection_model = detection_model
        self.detection_weight = detection_weight
        self.classification_weight = classification_weight
        hidden_size = detection_model.config.hidden_size

        self.classifier = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, len(CLASS_LABELS)),
        )
        self.detection_loss = nn.CrossEntropyLoss(ignore_index=-100)
        self.classification_loss = nn.CrossEntropyLoss()

    def forward(
        self,
        input_ids,
        attention_mask,
        labels=None,
        span_mask=None,
        cls_labels=None,
        **kwargs,
    ):
        outputs = self.detection_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )
        hidden_states = outputs.hidden_states[-1]
        weights = span_mask.unsqueeze(-1)
        pooled = (hidden_states * weights).sum(dim=1)
        pooled = pooled / weights.sum(dim=1).clamp(min=1.0)
        classification_logits = self.classifier(pooled)

        total_loss = None
        if labels is not None:
            detection_loss = self.detection_loss(
                outputs.logits.reshape(-1, len(BIO_LABELS)),
                labels.reshape(-1),
            )
            valid = cls_labels != -100
            if valid.any():
                classification_loss = self.classification_loss(
                    classification_logits[valid],
                    cls_labels[valid],
                )
            else:
                classification_loss = classification_logits.sum() * 0.0

            total_loss = (
                self.detection_weight * detection_loss
                + self.classification_weight * classification_loss
            )

        return {
            "loss": total_loss,
            "logits": (outputs.logits, classification_logits),
        }


def load_stage1_detection_model(model_name, stage1_adapter):
    base_model = AutoModelForTokenClassification.from_pretrained(
        model_name,
        num_labels=len(BIO_LABELS),
        id2label={index: label for index, label in enumerate(BIO_LABELS)},
        label2id=BIO_LABEL2ID,
        output_hidden_states=True,
    )
    base_model.config.output_hidden_states = True
    return PeftModel.from_pretrained(
        base_model,
        stage1_adapter,
        is_trainable=True,
    )
