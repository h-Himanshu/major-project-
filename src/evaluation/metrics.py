import numpy as np


def extract_spans(tags):
    spans = set()
    current_start = None
    current_type = None

    def close_span(end):
        nonlocal current_start, current_type
        if current_start is not None:
            spans.add((current_type, current_start, end))
        current_start = None
        current_type = None

    for index, tag in enumerate(tags):
        if tag == "B-ERR":
            close_span(index)
            current_start = index
            current_type = "ERR"
        elif tag == "I-ERR":
            if current_type != "ERR":
                close_span(index)
                current_start = index
                current_type = "ERR"
        elif tag == "B-MISS":
            close_span(index)
            spans.add(("MISS", index, index + 1))
        else:
            close_span(index)
    close_span(len(tags))
    return spans


def calculate_prf(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    beta_squared = 0.25
    f05 = (
        (1 + beta_squared) * precision * recall
        / (beta_squared * precision + recall)
        if precision + recall else 0.0
    )
    return precision, recall, f05
