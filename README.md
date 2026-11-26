G-FTGNN combines a Feature Tokenizer Transformer (FT-Transformer) and GraphSAGE to detect fraud in transaction records and financial networks. The FT-Transformer learns interactions among tabular features, and GraphSAGE aggregates features from neighboring transactions or nodes. A trainable gate combines the two representations for each record and feature before classification.

This repository supports experiments on the European Credit Card Fraud Detection, DGraph-Fin, and IEEE-CIS datasets. It includes AG-FTGNN and three baselines: XGBoost, FT-Transformer, and GraphSAGE. The IEEE-CIS experiments refer to the GraphSAGE baseline as Temporal GNN because it uses edges to earlier training transactions. The training scripts save the run settings, data splits, and predictions needed to rebuild the paper tables and figures.
Project Structure
AG_FTGNN_Colab/
├── agftgnn/
│   ├── data/                  # Dataset loading, splitting, PCA, and SMOTE
│   ├── graph/                 # Similarity, observed-edge, and temporal graphs
│   ├── models/                # FT-Transformer, GraphSAGE, and adaptive gating
│   ├── training/              # Model fitting, checkpoint selection, and prediction
│   ├── output/                # Metrics, plots, and paper tables
│   ├── arguments.py           # Command-line settings and validation
│   └── run.py                 # Experiment workflow
├── AG_FTGNN_Colab.ipynb       # Google Colab workflow
├── prepare_dgraph.py          # Optional DGraph-Fin CSV-to-NPZ conversion
├── run_experiment.py          # Training and evaluation for one seed
├── summarize_runs.py          # Summary of completed runs across seeds
├── report_results.py          # Tables and figures from saved predictions
├── requirements.txt         # Python dependencies
└── README.md                 # Project documentation
The examples place dataset files in a local data/ directory and write run outputs to results/. You can set both locations in the commands.
Environment Setup
Run these Bash commands from the directory that contains run_experiment.py.
conda create --name ag-ftgnn python=3.11 -y
conda activate ag-ftgnn
python -m pip install -r requirements.txt
The default --device auto uses CUDA when available and selects CPU otherwise. Use --device cpu to run on CPU or --device cuda to require a CUDA runtime. For Google Colab, open [AG_FTGNN_Colab.ipynb](AG_FTGNN_Colab.ipynb) and follow its setup and experiment cells.
Execution & Usage
The training script accepts european, dgraph, or ieee as the dataset name. Choose a new --out directory for each run.
1. Data Preparation
Download the required inputs and place them in data/.
Dataset	Input files	Source
European Credit Card Fraud Detection	creditcard.csv	Kaggle dataset
DGraph-Fin	dgraphfin.npz	DGraph dataset portal
IEEE-CIS Fraud Detection	train_transaction.csv and train_identity.csv	Kaggle competition data


If you have the compatible DGraph-Fin node and edge CSV exports, place dgraph_fin_nodes.csv and dgraph_fin_edges.csv in data/ and run the optional converter. It writes data/dgraphfin.npz using the split assignments in the CSV files.
python prepare_dgraph.py data
The European loader supports chronological and stratified splits after exact duplicate removal. IEEE-CIS uses a chronological split by default and links transactions to strictly earlier training records that share a card and address key. DGraph-Fin uses the observed edges and the masks in the NPZ archive by default. Its graph is transductive, so background and holdout nodes can contribute features during message passing, with supervision restricted to labeled training nodes.
2. Quick Validation
Run AG-FTGNN for one epoch with a single neighborhood size. The validation-only run saves validation metrics, predictions, and training history. It skips holdout scoring.
python run_experiment.py european \
  --data data/creditcard.csv --split chronological \
  --models agftgnn --epochs 1 --k 3 --seed 42 \
  --validation-only --no-plots --out results/european/validation_demo
3. Multi-Seed Benchmark
The following example trains all four models on DGraph-Fin for seeds 42–51 and builds a report from the saved predictions.
for seed in {42..51}; do
  python run_experiment.py dgraph \
    --data data/dgraphfin.npz --models agftgnn ft sage xgb \
    --seed "$seed" --no-plots \
    --out "results/dgraph/benchmark/seed_${seed}" || exit 1
done

python report_results.py results/dgraph/benchmark/seed_* \
  --figure-seed 42 --out reports/dgraph/benchmark
Use the same input files, split, model list, and settings across seeds. To reproduce a specific paper run, use the archived settings in run.json and pass its splits.npz with --split-file. The report summarizes matched runs using the mean and sample standard deviation. The plots use the selected figure seed.
4. Model Training
Run one holdout experiment with the proposed model on European or IEEE-CIS data. Specify more model names with --models to include baselines.
python run_experiment.py european \
  --data data/creditcard.csv --split chronological \
  --models agftgnn --seed 42 --device auto \
  --out results/european/agftgnn/seed_42

python run_experiment.py ieee \
  --data data/train_transaction.csv --identity data/train_identity.csv \
  --models agftgnn --seed 42 --device auto \
  --out results/ieee/agftgnn/seed_42
For ablations, use --pca-components N on the European and IEEE-CIS datasets, --condition smote for European training data, or --k 3 5 10 15 to compare neighborhood sizes. Preprocessing and resampling are fitted on the training partition. Validation AP is used for checkpoint and neighborhood selection, and validation F1-score sets the classification threshold.
Evaluation Outputs
File or directory	Contents
run.json, splits.npz	Run settings, environment, and partition indices
training_history.csv, sensitivity.csv	Training history and neighborhood validation results
validation_metrics.csv, holdout_metrics.csv	Precision, recall, F1-score, MCC, ROC-AUC, AP, accuracy, and classification counts
validation_*.npz, holdout_*.npz	Record IDs, labels, and scores used to prepare reports
*.pt, *.ubj	Saved PyTorch model weights and XGBoost models
reports/dgraph/benchmark/figures_and_tables/	performance_summary.csv, LaTeX and HTML tables, ROC and precision–recall curves, and confusion matrices


AG-FTGNN achieved the highest mean F1-score and AP on DGraph-Fin. On IEEE-CIS, it led the neural models in both measures, and XGBoost led the full comparison. XGBoost achieved the highest mean AP on the European dataset.
Acknowledgements & Citation
The implementation uses PyTorch for the neural models, scikit-learn for preprocessing and evaluation, and XGBoost for the boosted-tree baseline. If you use this code in research, cite the associated AG-FTGNN manuscript and the datasets used in your experiments.
License
The software license is unspecified in the available code package. Dataset access and use follow the terms of the respective providers.
