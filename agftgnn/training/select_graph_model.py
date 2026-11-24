from ..output.metrics import metrics
from ..output.threshold import threshold
from .fit_neural import fit_neural
from .fit_result import FitResult


def select_graph_model(name, dataset, plan, args, device, dtype, history, sensitivity,
                       pretrained=None):
    best = None
    labels = dataset.labels[dataset.validation]
    for k in args.k:
        print(f"{name} | k = {k}", flush=True)
        candidate = FitResult(
            *fit_neural(name, dataset, plan.use(k), args, device, dtype, pretrained),
            k=k,
        )
        history.extend({"model": name, "k": k, **row} for row in candidate.history)
        cutoff = threshold(labels, candidate.validation_scores)
        validation_metrics, _ = metrics(labels, candidate.validation_scores, cutoff)
        sensitivity.append({"model": name, "k": k, "validation_ap": candidate.validation_ap,
                            "validation_f1": validation_metrics["f1"],
                            "validation_roc_auc": validation_metrics["roc_auc"],
                            "validation_threshold": cutoff, "best_step": candidate.step,
                            "fit_seconds": candidate.seconds})
        if best is None or candidate.validation_ap > best.validation_ap + 1e-12:
            best = candidate
    for row in sensitivity:
        if row["model"] == name:
            row["selected"] = row["k"] == best.k
    return best
