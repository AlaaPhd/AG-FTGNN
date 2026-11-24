from time import perf_counter

import numpy as np
import torch

from ..training.predict import predict
from .metrics import metrics
from .style import holdout_description
from .table import performance_table
from .threshold import threshold
from .write_csv import write_csv


def finalize(target, dataset, fits, graphs, sensitivity, args, device, dtype):
    validation_rows, final_rows, figure_data = [], [], []
    val = dataset.validation
    for name, fit in fits.items():
        model = fit.model
        cutoff = threshold(dataset.labels[val], fit.validation_scores)
        val_scores, _ = metrics(dataset.labels[val], fit.validation_scores, cutoff)
        if name == "xgb":
            checkpoint = target / f"{name}.ubj"
            model.save_model(checkpoint)
            parameter_count = None
        else:
            checkpoint = target / f"{name}.pt"
            state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
            torch.save(state, checkpoint)
            parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        search_time = sum(row["fit_seconds"] for row in sensitivity if row["model"] == name)
        details = {
            "model": name, "seed": args.seed, "k": fit.k, "best_step": fit.step,
            "selected_fit_seconds": fit.seconds, "candidate_fit_seconds": search_time or fit.seconds,
            "trainable_parameters": parameter_count,
            "checkpoint_bytes": checkpoint.stat().st_size,
        }
        validation_rows.append({**details, **val_scores})
        np.savez_compressed(target / f"validation_{name}.npz", ids=dataset.ids[val],
                            y_true=dataset.labels[val], y_score=fit.validation_scores,
                            threshold=cutoff)
        if args.validation_only:
            continue

        test = dataset.test
        start = perf_counter()
        if name == "xgb":
            scores = model.inplace_predict(dataset.features[test])
        else:
            neighbors = graphs[name].use(fit.k) if name in graphs else None
            scores = predict(model, dataset, test, neighbors, args.batch_size, device, dtype)
        seconds = perf_counter() - start
        if not np.isfinite(scores).all():
            raise RuntimeError(f"{name} generated non-finite holdout scores.")
        test_metrics, predictions = metrics(dataset.labels[test], scores, cutoff)
        row = {**details, "validation_ap": fit.validation_ap, "holdout_predict_seconds": seconds,
               **test_metrics}
        final_rows.append(row)
        figure_data.append((row, scores))
        np.savez_compressed(target / f"holdout_{name}.npz", ids=dataset.ids[test],
                            y_true=dataset.labels[test], y_score=scores,
                            y_pred=predictions, threshold=cutoff)
        print(f"{name} | holdout AP {row['ap']:.5f} | F1 {row['f1']:.5f}", flush=True)

    write_csv(target / "validation_metrics.csv", validation_rows)
    if final_rows:
        write_csv(target / "holdout_metrics.csv", final_rows)
        description = holdout_description(args.dataset, dataset.split_name, args.condition,
                                          args.pca_components)
        performance_table(target, args.dataset, final_rows,
                          f"Performance on {description}. Seed {args.seed}.")
        if not args.no_plots:
            from .plots import plots

            plots(target, dataset.labels[dataset.test], figure_data, args.dataset,
                  f"{description} for seed {args.seed}")
