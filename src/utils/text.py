import ast
import json
from typing import Any

import numpy as np
import pandas as pd


def parse_list(value: Any) -> list:
    if isinstance(value, list):
        return value
    if isinstance(value, np.ndarray):
        return value.tolist()
    if pd.isna(value):
        return []
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return ast.literal_eval(value)
    raise TypeError(f"Unexpected list format: {type(value)}")
