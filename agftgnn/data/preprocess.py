import numpy as np
import pandas as pd


def preprocess(frame, train_rows, categorical_names=(), max_categories=512):
    """Fit column statistics and vocabularies using training rows only."""
    features = np.empty(frame.shape, dtype=np.float32)
    categorical_codes = []
    cardinalities = []
    numeric_columns = []
    for column, name in enumerate(frame.columns):
        series = frame[name]
        if name in categorical_names:
            values = series.astype("string")
            counts = values.iloc[train_rows].value_counts().iloc[:max_categories]
            vocabulary = pd.Series(np.arange(2, len(counts) + 2), index=counts.index)
            codes = values.map(vocabulary).fillna(1).to_numpy(dtype=np.int32)
            codes[values.isna().to_numpy()] = 0
            categorical_codes.append(codes)
            cardinalities.append(len(counts) + 2)
            frequencies = values.map(counts / len(train_rows)).fillna(0)
            features[:, column] = frequencies.to_numpy(dtype=np.float32)
            continue

        values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float32, copy=True)
        reference = values[train_rows]
        finite = np.isfinite(reference)
        fill = np.median(reference[finite]) if finite.any() else 0.0
        reference[~finite] = fill
        values[~np.isfinite(values)] = fill
        mean = reference.mean(dtype=np.float64)
        scale = reference.std(dtype=np.float64)
        features[:, column] = (values - mean) / (scale if scale > 1e-8 else 1.0)
        numeric_columns.append(column)
    codes = np.column_stack(categorical_codes) if categorical_codes else None
    return features, codes, tuple(cardinalities), tuple(numeric_columns)
