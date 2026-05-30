from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def save_to_csv(data: dict[str, Any], output_path: Path, filename_prefix: str):
    """
    Saves dictionary to CSV. Automatically flattens 2D arrays (like X)
    into separate columns (X_0, X_1).
    """
    flat_data = {}

    for key, value in data.items():
        if isinstance(value, np.ndarray) and value.ndim > 1:
            for i in range(value.shape[1]):
                flat_data[f"{key}_{i}"] = value[:, i]
        else:
            flat_data[key] = value

    df = pd.DataFrame(flat_data)

    output_file = output_path / f"{filename_prefix}.csv"
    df.to_csv(output_file, index=False)
    print(f"Saved {len(df)} samples to {output_file}")
