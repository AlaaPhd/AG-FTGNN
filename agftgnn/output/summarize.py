import csv
import json
from collections import defaultdict
from statistics import mean, stdev

from .write_csv import write_csv


def summarize(directories, output):
    measures = ("accuracy", "precision", "recall", "f1", "mcc", "roc_auc", "ap")
    allowed_to_vary = {"seed", "out", "data", "identity", "split_file", "no_plots"}
    groups = defaultdict(dict)
    protocols = {}
    for directory in directories:
        manifest = json.loads((directory / "run.json").read_text(encoding="utf-8"))
        args = manifest["arguments"]
        group = (args["dataset"], args["condition"], manifest["split_id_sha256"])
        settings = {key: value for key, value in args.items() if key not in allowed_to_vary}
        signature = (settings, manifest["device"], manifest["amp_dtype"], manifest["inputs"],
                     manifest["packages"])
        if protocols.setdefault(group, signature) != signature:
            raise ValueError(f"Different settings or environments within group {group[:2]}.")
        with (directory / "holdout_metrics.csv").open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                key, seed = (*group, row["model"]), int(row["seed"])
                if seed in groups[key]:
                    raise ValueError(f"Duplicate seed {seed} for {key[:2]} / {key[-1]}.")
                groups[key][seed] = row

    summary = []
    for (dataset, condition, split_id, model), trials in sorted(groups.items()):
        row = {"dataset": dataset, "condition": condition, "split_id": split_id,
               "model": model, "n_seeds": len(trials), "seeds": " ".join(map(str, sorted(trials)))}
        for metric in measures:
            values = [float(trial[metric]) for trial in trials.values()]
            row[f"{metric}_mean"] = mean(values)
            row[f"{metric}_sd"] = stdev(values) if len(values) > 1 else None
        summary.append(row)
    if not summary:
        raise ValueError("No holdout metrics were found.")
    write_csv(output, summary)
