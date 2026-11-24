import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from .metrics import metrics
from .plots import plots
from .sensitivity_report import sensitivity_report
from .style import METRICS, MODEL_ORDER, holdout_description, representation_name
from .table import performance_table
from .write_csv import write_csv


@dataclass
class SavedRun:
    directory: Path
    metadata: dict
    records: list[dict]

    @property
    def args(self):
        return self.metadata["arguments"]

    @property
    def seed(self):
        return int(self.args["seed"])


def read_run(directory):
    metadata = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    with (directory / "holdout_metrics.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    names = [row["model"] for row in rows]
    if not names or len(names) != len(set(names)) or any(name not in MODEL_ORDER for name in names):
        raise ValueError(f"Unexpected or duplicate model rows in {directory}.")
    if any(int(row["seed"]) != int(metadata["arguments"]["seed"]) for row in rows):
        raise ValueError(f"The seed in the holdout table differs from run.json in {directory}.")
    return SavedRun(directory, metadata, rows)


def read_predictions(run, reference):
    results = []
    for row in run.records:
        name = row["model"]
        with np.load(run.directory / f"holdout_{name}.npz", allow_pickle=False) as saved:
            labels, ids, scores = (saved[key] for key in ("y_true", "ids", "y_score"))
            cutoff = float(saved["threshold"])
            if not np.isfinite(scores).all() or not np.isfinite(cutoff):
                raise ValueError(f"Invalid model scores or threshold in {run.directory}.")
            if not np.array_equal(np.unique(labels), [0, 1]):
                raise ValueError(f"Holdout requires both binary labels in {run.directory}.")
            if labels.ndim != 1 or ids.shape != labels.shape or scores.shape != labels.shape:
                raise ValueError(f"Unexpected holdout array shapes for {name} in {run.directory}.")
            if reference is None:
                reference = (ids, labels)
            if not np.array_equal(reference[0], ids) or not np.array_equal(reference[1], labels):
                raise ValueError(f"Different holdout records or labels for {name} in {run.directory}.")
            values, predictions = metrics(labels, scores, cutoff)
            if "y_pred" in saved and not np.array_equal(predictions, saved["y_pred"]):
                raise ValueError(f"Saved decisions differ from scores and threshold in {run.directory}.")
        for key in (*METRICS, "threshold", "tn", "fp", "fn", "tp"):
            if not np.isclose(float(row[key]), values[key], rtol=0, atol=1e-12):
                raise ValueError(f"{key} for {name} disagrees with saved predictions in {run.directory}.")
        results.append(({"model": name, **values}, scores))
    return results, reference


def read_sensitivity(run):
    path = run.directory / "sensitivity.csv"
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as file:
        return [{**row, "condition": run.args["condition"]} for row in csv.DictReader(file)]


def report_group(target, runs, dataset, seed, reference):
    target.mkdir()
    trials = defaultdict(list)
    point_rows = []
    for run in sorted(runs, key=lambda item: item.seed):
        results, reference = read_predictions(run, reference)
        for row, _ in results:
            trials[row["model"]].append(row)
        if run.seed == seed:
            point_rows = results
            representative = run
    rows = []
    for model in sorted(trials, key=MODEL_ORDER.__getitem__):
        row = {"model": model, "n_seeds": len(runs),
               "seeds": " ".join(str(run.seed) for run in sorted(runs, key=lambda item: item.seed))}
        for key in METRICS:
            values = [trial[key] for trial in trials[model]]
            row[key] = mean(values)
            if len(values) > 1:
                row[f"{key}_sd"] = stdev(values)
        rows.append(row)

    meta = representative.metadata
    description = holdout_description(dataset, meta["split"], representative.args["condition"],
                                      representative.args.get("pca_components"))
    plural = (f"Mean and sample standard deviation across {len(runs)} seeds "
              f"({', '.join(str(run.seed) for run in sorted(runs, key=lambda item: item.seed))}).")
    detail = plural if len(runs) > 1 else f"Seed {seed}."
    performance_table(target, dataset, rows, f"Performance on {description}. {detail}")
    write_csv(target / "performance_summary.csv", rows)
    plots(target, reference[1], point_rows, dataset, f"{description} for seed {seed}")
    sensitivity = read_sensitivity(representative)
    sensitivity_report(target, dataset, sensitivity, seed)
    return rows, sensitivity, reference


def report_saved(directories, target, figure_seed, literature=None):
    runs = [read_run(directory) for directory in directories]
    first = runs[0]
    dataset = first.args["dataset"]
    groups = defaultdict(list)
    ignored = {"seed", "out", "data", "identity", "split_file", "no_plots", "hash_inputs",
               "condition", "pca_components", "smote_ratio", "models"}
    settings = {key: value for key, value in first.args.items() if key not in ignored}
    first_inputs = [(item["name"], item["bytes"]) for item in first.metadata["inputs"]]
    environment_keys = ("device", "gpu", "amp_dtype", "packages")
    environment = [first.metadata.get(key) for key in environment_keys]
    hashes = {}
    for run in runs:
        metadata = run.metadata
        args = run.args
        if (metadata["split_id_sha256"] != first.metadata["split_id_sha256"]
                or [(item["name"], item["bytes"]) for item in metadata["inputs"]] != first_inputs
                or {key: value for key, value in args.items() if key not in ignored} != settings):
            raise ValueError("Use the same dataset, split and experiment settings for this report.")
        if [metadata.get(key) for key in environment_keys] != environment:
            raise ValueError("Use matching device, precision and package versions across runs.")
        for item in metadata["inputs"]:
            digest = item.get("sha256")
            if digest and hashes.setdefault(item["name"], digest) != digest:
                raise ValueError("Input file hashes differ across runs.")
        groups[args["condition"], args.get("pca_components")].append(run)

    if len({r.args["smote_ratio"] for r in runs if r.args["condition"] == "smote"}) > 1:
        raise ValueError("Use a single SMOTE ratio within a comparison.")
    models = {row["model"] for row in first.records}
    seeds = {run.seed for run in next(iter(groups.values()))}
    for group in groups.values():
        if len(group) != len(seeds) or {run.seed for run in group} != seeds:
            raise ValueError("Every configuration needs the same seeds, each supplied once.")
        if any({row["model"] for row in run.records} != models for run in group):
            raise ValueError("Every run needs the same set of models.")
    seed = figure_seed if figure_seed is not None else (42 if 42 in seeds else min(seeds))
    if seed not in seeds:
        raise ValueError(f"No completed run for figure seed {seed}.")

    group_order = sorted(groups, key=lambda key: (key[0] != "original", key[1] or -1))
    if len({key[0] for key in groups}) > 1 and len({key[1] for key in groups}) > 1:
        raise ValueError("Use separate reports for the SMOTE and PCA comparisons.")
    if literature is not None and len(groups) != 1:
        raise ValueError("Choose one configuration for a literature comparison.")

    reference, comparisons, k_rows = None, [], []
    for condition, components in group_order:
        representation = representation_name(dataset, components)
        variant = ("SMOTE" if condition == "smote" else "Original")
        subfolder = representation.lower() + "_" + condition if len(groups) > 1 else "figures_and_tables"
        rows, sensitivity, reference = report_group(target / subfolder, groups[condition, components],
                                                     dataset, seed, reference)
        comparisons.extend({**row, "condition": variant, "representation": representation}
                           for row in rows)
        k_rows.extend(sensitivity)

    if len(groups) > 1:
        from .comparison_report import comparison_report

        comparison_report(target, dataset, comparisons, k_rows, seed, len(seeds))
    if literature is not None:
        from .literature_report import literature_report

        literature_report(target, dataset, literature, comparisons, len(seeds))
