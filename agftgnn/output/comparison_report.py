from .experiment_figures import experiment_figures
from .sensitivity_report import sensitivity_report
from .style import DATASET_NAMES
from .table import performance_table
from .write_csv import write_csv


def comparison_report(target, dataset, rows, sensitivity, seed, n_seeds):
    condition_comparison = len({row["condition"] for row in rows}) > 1
    variant = "condition" if condition_comparison else "representation"
    stem = f"{dataset}_{'smote' if condition_comparison else 'pca'}_comparison"
    label = DATASET_NAMES[dataset]
    caption = (f"Original versus SMOTE training on the {label} holdout." if condition_comparison
               else f"Effect of input dimensionality on the {label} holdout.")
    caption += (f" Mean and sample standard deviation across {n_seeds} seeds."
                if n_seeds > 1 else f" Seed {seed}.")
    normalized = [{**row, "variant": row[variant]} for row in rows]
    performance_table(target, dataset, normalized, caption, stem=stem, variant=variant.title())
    write_csv(target / f"{stem}.csv", rows)
    if condition_comparison:
        sensitivity_report(target, dataset, sensitivity, seed)
    else:
        experiment_figures(target, f"{dataset}_dimension_performance", rows,
                           "representation", "Input representation",
                           ("f1", "roc_auc", "ap"), "model", dataset)
