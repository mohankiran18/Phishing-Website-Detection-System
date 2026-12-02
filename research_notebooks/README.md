# Research notebooks

This folder has two annotated copies of the original notebooks and six artifact-backed Phase 2-5 notebooks. Root originals remain unchanged. Outputs in legacy copies are cleared; those notebooks contain cells that can display raw URL examples, so review before executing. New notebooks do not print URL strings.

## Order and contents

1. `00_reference_implementation/` - copies of the original Flask-era notebook and word2vec exploration; archival, not controlled results.
2. `01_dataset_preparation/dataset_and_split_audit.ipynb` - verifies source, cleaning policy, manifest, URL disjointness, and classes; does not regenerate split files.
3. `02_traditional_ml/traditional_ml_baselines.ipynb` - actual Phase 3 metrics and confusion matrices; optional retraining uses temporary output storage.
4. `03_url_feature_engineering/structural_url_features.ipynb` - the exact 16 features and actual Phase 4 comparison; optional training is CPU intensive.
5. `04_transformer/urlbert_frozen_encoder.ipynb` - actual URLBERT metrics; optional single-row saved-head inference, no embedding-cache rebuild.
6. `05_hybrid_model/hybrid_feature_fusion_evaluation.ipynb` - actual hybrid metrics; optional integrity-checked one-row inference through the backend model service.
7. `06_model_comparison/final_comparison_and_error_analysis.ipynb` - seven-model table and sanitized error/subgroup summaries.

## Environment and artifacts

Run Jupyter from the repository root. Install `requirements-research-notebooks.txt` for notebook execution and display dependencies. To launch JupyterLab, also install it with `python -m pip install "jupyterlab>=4,<5"`, or use your IDE's notebook support. Transformer/hybrid loading also needs `requirements-transformer.txt` and the local pinned URLBERT checkpoint. Source is `Dataset/phishing_site_urls.csv`; fixed splits are under `data/splits/`. The fusion artifact is `results/hybrid_artifact.joblib`, transformer head is `results/transformer_head.npz`, checkpoint is `models/transformer/urlbert_tiny_v6/`, and embedding cache stays in `results/transformer_cache/`. No model weights or caches are embedded in notebooks.

Dataset, traditional, and structural notebooks run on CPU. Structural retraining may require about 2 GiB working memory and several minutes. URLBERT/hybrid checks load the local encoder; GPU is optional, CPU is slower. Full transformer training/extraction is expensive and is not launched by default. The checked-in scripts remain the reproducible experiment implementation.

The original `word2vec.ipynb` trains Word2Vec before the split, has a commented XGBoost fit, and includes an unseeded 1% RoBERTa split. The original main notebook fits CountVectorizer before an unseeded split and has a reversed classification-report argument. These historical values are not the Phase 3-5 results.

`docs/final_research.md` cites the same scripts, saved metrics, metadata, confusion matrices, and sanitized error files. Notebook charts are views of those artifacts, not additional experiments. Positive class is `bad`; confusion order is actual rows, predicted columns; classes are `good`, `bad`.

