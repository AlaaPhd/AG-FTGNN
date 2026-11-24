import csv
from math import isfinite

from .style import DATASET_NAMES, METRICS
from .table import numeric_cell, write_table


def literature_report(target, dataset, source, rows, n_seeds):
    proposed = next((row for row in rows if row["model"] == "agftgnn"), None)
    if proposed is None:
        raise ValueError("A literature comparison needs an AG-FTGNN result.")
    measures = [*METRICS, "pr_auc"]
    rendered = []
    with source.open(newline="", encoding="utf-8-sig") as file:
        for record in csv.DictReader(file):
            if not record.get("method"):
                raise ValueError("Give each published method a name in the method column.")
            cells = [(record["method"], None, False)]
            for key in measures:
                raw = (record.get(key) or "").strip()
                value = float(raw) if raw not in ("", "-", "–", "—", "--") else None
                if value is not None and not isfinite(value):
                    raise ValueError(f"Non-finite literature value in {key}.")
                cells.append(numeric_cell(value, None, None, 4))
            rendered.append(cells)
    rendered.append([("AG-FTGNN", None, True)] + [
        numeric_cell(proposed.get(key), proposed.get(f"{key}_sd"), None, 4)
        for key in measures
    ])
    caption = (f"Contextual literature comparison on {DATASET_NAMES[dataset]}. "
               "Reported protocols can differ. A dash indicates an unavailable value. "
               "AP and PR–AUC are listed separately.")
    if n_seeds > 1:
        caption += f" AG-FTGNN reports mean and sample standard deviation over {n_seeds} seeds."
    write_table(target, f"{dataset}_literature_comparison", caption,
                ["Method", *METRICS.values(), "PR–AUC"], rendered, 1)
