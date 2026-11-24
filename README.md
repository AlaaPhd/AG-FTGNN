AG-FTGNN for Financial Fraud Detection
AG-FTGNN is an Adaptive Gated FT-Transformer–Graph Neural Network for detecting fraud in transaction records and financial graphs. It combines two views of each record. An FT-Transformer learns interactions among tabular features, and GraphSAGE aggregates features from neighboring records or nodes. A trainable gate sets the weight of each branch for every record and feature before classification.

The project evaluates AG-FTGNN against XGBoost, FT-Transformer, and a standalone GraphSAGE model. The manuscript calls this baseline Graph-only and uses Temporal GNN for IEEE-CIS.
Datasets
Keep the dataset files in a local data/ folder or pass their paths directly to the training script. Obtain each dataset under its provider’s access terms.
Dataset	Required inputs	Graph construction and split
European Credit Card Fraud Detection	creditcard.csv with Time, V1–`V28`, Amount, and Class. Kaggle dataset	GraphSAGE finds nearest neighbors in standardized feature space. AG-FTGNN finds neighbors in embeddings from a trained FT-Transformer. Both search a training-only neighbor index. The code drops exact duplicate rows and supports stratified and chronological splits.
DGraph-Fin	dgraphfin.npz with x, y, edge_index, train_mask, valid_mask, and test_mask. DGraph dataset portal	The models use the supplied network edges and the split masks in the archive by default. This is a transductive setting. Background and holdout nodes can contribute features during message passing. Training and evaluation use the binary labels in their respective partitions.
IEEE-CIS Fraud Detection	train_transaction.csv and train_identity.csv from the labeled training release. Kaggle competition data	The code joins the files by TransactionID and uses a chronological split by default. Each transaction links to strictly earlier training transactions with the same card and address key.


Install and run
Run these commands from the directory that contains run_experiment.py. Use Python 3.11 or later. The examples use Bash.
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
Training runs on CPU or CUDA. The default --device auto selects CUDA when available. A GPU is useful for full-dataset neural training.
Train and evaluate
Each command runs all four models with seed 42 and writes its results to a new output directory.
python run_experiment.py european \
  --data data/creditcard.csv --split chronological \
  --seed 42 --out results/european/example/seed_42

python run_experiment.py dgraph \
  --data data/dgraphfin.npz \
  --seed 42 --out results/dgraph/example/seed_42

python run_experiment.py ieee \
  --data data/train_transaction.csv --identity data/train_identity.csv \
  --seed 42 --out results/ieee/example/seed_42
Use --models agftgnn to evaluate only the proposed model. Use python run_experiment.py --help for all options.
Run in Google Colab
1. Place the AG_FTGNN_Colab project folder in MyDrive/AF-FTGNN and keep the data under MyDrive/AF-FTGNN.
2. Open [AG_FTGNN_Colab.ipynb](AG_FTGNN_Colab.ipynb), select a GPU runtime, and run the setup cell.
3. Set DATASET to european, dgraph, or ieee. Select the models and seeds, then run the experiment cell.
4. Run the reporting cell to view the paper tables and figures.
How the experiments work
1. Prepare the split. The loaders build or replay the training, validation, and holdout partitions. Numeric preprocessing is fitted on training data. Use --split-file with a saved splits.npz to replay the partition on the same data.
2. Train the models. The FT-Transformer learns feature interactions, and GraphSAGE aggregates neighbor features. AG-FTGNN projects both outputs and computes a feature-wise gate g. The classifier receives the mixed representation g * h_tabular + (1 - g) * h_graph.
3. Select settings on validation data. Validation average precision (AP) selects the checkpoint and, when several candidate values are supplied, the neighborhood size. The decision threshold maximizes validation F1-score.
4. Evaluate on the holdout. The code saves precision, recall, F1-score, Matthews correlation coefficient (MCC), ROC-AUC, AP, accuracy, and the confusion matrix counts.
Run an ablation
Study	Command options
Full features versus PCA	Run the full configuration, then add --pca-components N in a second run on European or IEEE-CIS. PCA is fitted on numeric training features.
Original training data versus SMOTE	Add --condition smote for the European experiment. Use --smote-ratio to set the target minority-to-majority ratio. Resampling applies only to the training partition.
Neighborhood size	Pass --k 3 5 10 15 to compare candidate sizes. Add --validation-only to run the comparison on validation data.


Use the same split, model list, and seeds when comparing configurations. Give each configuration its own --out path.
Repeat and report
This example runs DGraph-Fin across seeds 42–51 and recreates a paper table and figures from the saved predictions.
for seed in {42..51}; do
  python run_experiment.py dgraph \
    --data data/dgraphfin.npz --seed "$seed" --no-plots \
    --out "results/dgraph/ten_seeds/seed_${seed}" || exit 1
done

python report_results.py results/dgraph/ten_seeds/seed_* \
  --out reports/dgraph --figure-seed 42
The report table gives the mean and sample standard deviation across seeds. The ROC curves, precision–recall curves, and confusion matrices use the selected figure seed. For an exact rerun of a manuscript experiment, use the archived run’s inputs, run.json, and split file. Record the package versions, device, and seed list alongside the results.
Output	What it contains
run.json and splits.npz	Run settings, data split, environment, and selected graph settings
training_history.csv and sensitivity.csv	Validation history and graph-neighborhood results
validation_metrics.csv and holdout_metrics.csv	Metrics, decision thresholds, and classification counts
validation_*.npz and holdout_*.npz	Record IDs, labels, and prediction scores for reporting
reports/dgraph/figures_and_tables/	performance_summary.csv, LaTeX and HTML tables, and plots in PNG and PDF


Manuscript results
These are the mean AG-FTGNN holdout results across ten seeds (42–51).
Dataset	Precision	Recall	F1-score	MCC	ROC-AUC	AP
European Credit Card	0.9026	0.6635	0.7628	0.7726	0.9755	0.7655
DGraph-Fin	0.0576	0.1859	0.0877	0.0828	0.7800	0.0439
IEEE-CIS	0.4761	0.4152	0.4430	0.4257	0.8446	0.4286


AG-FTGNN achieved the highest mean F1-score and AP on DGraph-Fin, with small gains over Graph-only. On IEEE-CIS, it led the neural models in F1-score and AP, and XGBoost led the full comparison. On the European dataset, XGBoost achieved the highest mean AP.
Project layout
Path	Purpose
[AG_FTGNN_Colab.ipynb](AG_FTGNN_Colab.ipynb)	Colab entry point for training and reporting
[run_experiment.py](run_experiment.py)	Command-line entry point for one dataset and seed
[report_results.py](report_results.py)	Table and figure export from saved runs
[summarize_runs.py](summarize_runs.py)	CSV summary across completed seeds
[prepare_dgraph.py](prepare_dgraph.py)	Optional converter for compatible DGraph-Fin CSV exports
[](agftgnn/data/)	Dataset loading, splits, preprocessing, PCA, and SMOTE
[](agftgnn/graph/)	Nearest-neighbor, observed-edge, and temporal graphs
[](agftgnn/models/)	FT-Transformer, GraphSAGE, and the adaptive gate
[](agftgnn/training/)	Training, model selection, and prediction
[](agftgnn/output/)	Metrics, result files, plots, and paper tables
[requirements.txt](requirements.txt)	Python dependencies
