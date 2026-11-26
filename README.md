# AG-FTGNN

## AG-FTGNN: An Adaptive Gated Framework for Financial Fraud Detection

**AG-FTGNN** combines an FT-Transformer and a graph neural network for fraud detection in transaction records and financial networks. The FT-Transformer learns interactions among tabular features. The graph branch uses GraphSAGE to aggregate information from neighboring records or nodes. A trainable gate combines the two representations for each record and feature before classification.

The implementation supports three fraud benchmarks, three baseline models, and experiments on feature dimensionality, class imbalance, and graph neighborhood size.

---

## Overview

The two branches encode different sources of information about the same transaction or node. Dataset-specific graph construction determines which neighbors contribute information to the graph branch.

```mermaid
flowchart TD
    T["Tabular features"] --> FT["FT-Transformer"]
    G["Node features and graph edges"] --> GS["GraphSAGE"]
    FT --> F["Project and combine features with an adaptive gate"]
    GS --> F
    F --> C["Binary classifier"]
```

## Main Features

- FT-Transformer for numeric and categorical features
- GraphSAGE with mean neighbor aggregation
- Sample-dependent, feature-wise gated fusion
- Similarity, observed-edge, and temporal graphs
- Training-only PCA and European training-only SMOTE
- Validation-based checkpoint, neighborhood, and threshold selection
- Multi-seed comparisons and export of paper tables and figures

## Input Representation

The European loader uses 30 numeric inputs consisting of `Time`, `V1` through `V28`, and `Amount`. It reads the fraud label from `Class` and removes exact duplicate rows before splitting. The DGraph-Fin loader reads node features, labels, edges, and split masks from the NPZ archive. The IEEE-CIS loader joins transactions and identities by `TransactionID` and uses `isFraud` as the label.

Numeric preprocessing uses statistics fitted on the training partition. For IEEE-CIS, category vocabularies and frequency encodings are also derived from the training partition.

## Benchmark Tasks

| Dataset | Prediction unit | Evaluation split |
| --- | --- | --- |
| European Credit Card Fraud Detection | Transaction | Stratified by default. The benchmark examples use `--split chronological`. |
| DGraph-Fin | Node | Training, validation, and holdout masks supplied in `dgraphfin.npz`. |
| IEEE-CIS Fraud Detection | Transaction | Chronological by default. |

The DGraph-Fin graph is transductive. Background and holdout nodes can contribute features during message passing. Supervision uses labeled training nodes, and holdout labels are used for final evaluation.

## AG-FTGNN Architecture

### Tabular Branch

The FT-Transformer maps each input feature to a token and uses attention to learn interactions among features. The branch returns a single representation from its classification token.

### Graph Branch

Two GraphSAGE layers aggregate neighbor features by taking their mean. Graph construction depends on the dataset.

| Dataset | Graph construction |
| --- | --- |
| European Credit Card | AG-FTGNN searches for neighbors in embeddings from a training-fitted FT-Transformer. The GraphSAGE baseline uses standardized numeric features for neighbor search. |
| DGraph-Fin | Uses the observed network edges provided in the NPZ archive. |
| IEEE-CIS | Links a transaction to strictly earlier training records with the same card and address key. |

### Adaptive Gated Fusion

The two branch representations are projected to a shared width. The gate uses both projected representations to produce a weight vector `g` with values between 0 and 1. The classifier receives the fused representation `g * h_tabular + (1 - g) * h_graph`.

## Training Objective and Model Selection

The neural models use binary cross-entropy with logits. Validation average precision (AP) selects checkpoints and graph neighborhood sizes when multiple candidates are tested. The classification threshold is chosen to maximize validation F1-score. Holdout predictions are scored after model selection.

| Setting | Default |
| --- | --- |
| Model width | 32 |
| Transformer attention heads | 4 |
| Transformer blocks | 2 |
| Maximum training epochs | 12 |
| Early-stopping patience | 3 epochs |
| Neighborhood candidates | European: 3, 5, and 10. DGraph-Fin: 8. IEEE-CIS: 4. |

## Class Imbalance and Feature Dimensionality

The base run uses the original training distribution and the full feature representation. For European data, `--condition smote` applies oversampling to the training partition. For European and IEEE-CIS data, `--pca-components N` fits PCA on numeric training features.

## Neighborhood Sensitivity

Use `--k 3 5 10 15` to compare neighborhood sizes. The runner saves the validation metrics for each candidate in `sensitivity.csv`. Add `--validation-only` to focus the experiment on validation performance.

## Baselines

| Model | CLI identifier | Role |
| --- | --- | --- |
| XGBoost | `xgb` | Boosted-tree baseline |
| FT-Transformer | `ft` | Standalone tabular neural baseline |
| GraphSAGE | `sage` | Graph-only baseline, named Temporal GNN on IEEE-CIS |
| AG-FTGNN | `agftgnn` | Proposed adaptive gated model |

## Experimental Questions

1. How does AG-FTGNN compare with tree-based, tabular neural, and graph-only baselines on each dataset?
2. How do PCA and training-only SMOTE affect holdout performance?
3. How sensitive is performance to the size of the graph neighborhood?

## Evaluation Metrics

Reports include precision, recall, F1-score, Matthews correlation coefficient (MCC), ROC-AUC, average precision (AP), accuracy, and confusion-matrix counts. Precision, recall, F1-score, MCC, and accuracy use the selected classification threshold. ROC-AUC and AP use the prediction scores.

## Experimental Reproducibility

- Set `--seed` for the model run, `--split-seed` for data splitting, and `--graph-seed` for graph sampling.
- Use `--split-file` with an archived `splits.npz` to replay the recorded partition on the matching data.
- Keep the input files, split, model list, and device settings matched across runs.
- Use `--hash-inputs` to record SHA-256 fingerprints in `run.json`.
- Record the figure seed when comparing a single-seed plot with a multi-seed table.

---

## Project Structure

Paths below are relative to the `AG_FTGNN_Colab/` project folder.

**Python package**

- `agftgnn/data/` handles dataset loading, preprocessing, PCA, and SMOTE.
- `agftgnn/graph/` builds similarity, observed-edge, and temporal graphs.
- `agftgnn/models/` implements FT-Transformer, GraphSAGE, and adaptive gating.
- `agftgnn/training/` handles model fitting and prediction.
- `agftgnn/output/` calculates metrics and generates plots and paper tables.
- `agftgnn/arguments.py` defines the command-line settings.
- `agftgnn/run.py` coordinates the experiment workflow.

**Project files**

- `AG_FTGNN_Colab.ipynb` provides the Google Colab workflow.
- `prepare_dgraph.py` converts compatible DGraph-Fin CSV exports to NPZ.
- `run_experiment.py` trains and evaluates models for one seed.
- `summarize_runs.py` summarizes results across seeds.
- `report_results.py` generates tables and figures from saved predictions.
- `requirements.txt` lists the Python dependencies.
- `README.md` documents the project.

## Installation

Run the following Bash commands from the directory containing `run_experiment.py`.

```bash
conda create --name ag-ftgnn python=3.11 -y
conda activate ag-ftgnn
python -m pip install -r requirements.txt
```

The default `--device auto` selects CUDA when available and CPU otherwise. The [Colab notebook](AG_FTGNN_Colab.ipynb) contains setup, experiment, and reporting cells.

## Dataset Setup

Place the inputs in `data/` or pass their paths directly to the runner.

| Dataset | Required files | Source |
| --- | --- | --- |
| European Credit Card | `creditcard.csv` | [Kaggle dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) |
| DGraph-Fin | `dgraphfin.npz` | [DGraph dataset portal](https://dgraph.xinye.com/dataset) |
| IEEE-CIS | `train_transaction.csv` and `train_identity.csv` | [Kaggle competition data](https://www.kaggle.com/competitions/ieee-fraud-detection/data) |

If you have compatible DGraph-Fin node and edge CSV exports, place `dgraph_fin_nodes.csv` and `dgraph_fin_edges.csv` in `data/`. The converter uses their supplied node IDs and split assignments.

```bash
python prepare_dgraph.py data
```

## Running the Experiments

### Quick Validation

Use a one-epoch training limit to check the pipeline on the European dataset. This run exports validation metrics and predictions.

```bash
python run_experiment.py european \
  --data data/creditcard.csv --split chronological \
  --models agftgnn --epochs 1 --k 3 --seed 42 \
  --validation-only --no-plots --out results/european/validation_demo
```

### Multi-Seed Benchmark

This example evaluates all four models on DGraph-Fin across seeds 42–51. Use a new output path for each run.

```bash
for seed in {42..51}; do
  python run_experiment.py dgraph \
    --data data/dgraphfin.npz --models agftgnn ft sage xgb \
    --seed "$seed" --no-plots \
    --out "results/dgraph/benchmark/seed_${seed}" || exit 1
done

python report_results.py results/dgraph/benchmark/seed_* \
  --figure-seed 42 --out reports/dgraph/benchmark
```

For an IEEE-CIS run, pass the identity file alongside the transaction file.

```bash
python run_experiment.py ieee \
  --data data/train_transaction.csv --identity data/train_identity.csv \
  --models agftgnn --seed 42 --out results/ieee/agftgnn/seed_42
```

## Output

| Path | Contents |
| --- | --- |
| `run.json`, `splits.npz` | Experiment settings and partition indices |
| `training_history.csv`, `sensitivity.csv` | Training history and neighborhood validation results |
| `validation_metrics.csv`, `holdout_metrics.csv` | Metrics, decision thresholds, and classification counts for completed stages |
| `validation_*.npz`, `holdout_*.npz` | Record IDs, labels, and prediction scores |
| `*.pt`, `*.ubj` | Saved neural model weights and XGBoost models |
| `reports/dgraph/benchmark/figures_and_tables/` | Mean and sample standard deviation, LaTeX and HTML tables, ROC and precision–recall curves, and confusion matrices |

## Example Ablation

Run the European benchmark twice with the same split, model, and seed to compare the full representation against PCA-19.

```bash
python run_experiment.py european \
  --data data/creditcard.csv --split chronological \
  --models agftgnn --seed 42 --out results/european/ablation/full/seed_42

python run_experiment.py european \
  --data data/creditcard.csv --split chronological --pca-components 19 \
  --models agftgnn --seed 42 --out results/european/ablation/pca19/seed_42

python report_results.py results/european/ablation/full/seed_42 \
  results/european/ablation/pca19/seed_42 \
  --figure-seed 42 --out reports/european/pca_example
```

## Reported Results

Mean AG-FTGNN holdout scores across ten seeds (42–51).

| Dataset | Precision | Recall | F1-score | MCC | ROC-AUC | AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| European Credit Card | 0.9026 | 0.6635 | 0.7628 | 0.7726 | 0.9755 | 0.7655 |
| DGraph-Fin | 0.0576 | 0.1859 | 0.0877 | 0.0828 | 0.7800 | 0.0439 |
| IEEE-CIS | 0.4761 | 0.4152 | 0.4430 | 0.4257 | 0.8446 | 0.4286 |

AG-FTGNN achieved the highest mean F1-score and AP on DGraph-Fin. On IEEE-CIS, it led the neural models in both measures, and XGBoost led the full comparison. XGBoost achieved the highest mean AP on the European dataset.

The example commands use the code package's defaults unless a setting is specified. Use the archived `run.json` and split file for the exact configuration of a reported experiment.

## Citation

If you use this code in academic work, cite the associated AG-FTGNN manuscript and the dataset releases used in your experiments.

## License

The software license is unspecified in the available code package. Dataset access and use follow the terms of the respective providers.

## Contact

Use the repository's GitHub Issues section for questions about the code or experiment setup.
