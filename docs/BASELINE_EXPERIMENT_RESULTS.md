# Traditional baseline experiment results

This report is populated from the Phase 3 experiment outputs; historical reference-notebook values are excluded.

## Protocol
The experiment consumes the Phase 2 seed-42, 80/20 URL-disjoint split. Before training, the runner checks the source SHA-256, each manifest source-row URL hash and label, per-partition counts/classes, train/test URL-key disjointness, and exact URL/label rows in train.csv and test.csv. Mismatch aborts training.

The positive class is bad (phishing); good is the negative class. Metrics come from held-out test predictions. ROC-AUC uses decision scores for Logistic Regression and Linear SVM; Multinomial Naive Bayes uses its uncalibrated positive-class score. No threshold tuning or probability calibration is performed.

## Representation and models
A shared character-level TF-IDF transform is fitted only on training URLs and reused for the three models to avoid repeating the large sparse transformation. Character n-grams of length 3–5 preserve punctuation, digits, and host/path fragments. Vocabulary is capped at 50,000; matrix values use sparse float32. Models: Logistic Regression with SAGA, Multinomial Naive Bayes, and Linear SVM.

## Results
See the executed results table below; values must match results/baseline_results.csv and results/experiment_metadata.json.

| Model | Accuracy | Precision (bad) | Recall (bad) | F1 (bad) | ROC-AUC | Model fit sec | Fit incl. vectorizer sec | Batch mean latency ms/URL |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.969717 | 0.969522 | 0.892958 | 0.929666 | 0.993536 | 8.115 | 65.627 | 0.07644 |
| Multinomial Naive Bayes | 0.948502 | 0.917216 | 0.846642 | 0.880517 | 0.984737 | 0.207 | 57.720 | 0.07684 |
| Linear SVM | 0.977490 | 0.967652 | 0.930680 | 0.948806 | 0.994997 | 6.936 | 64.449 | 0.07679 |

Confusion matrices (actual rows and predicted columns ordered good, bad): Logistic Regression [[77917, 637], [2429, 20263]]; Multinomial Naive Bayes [[76820, 1734], [3480, 19212]]; Linear SVM [[77848, 706], [1573, 21119]]. Machine-readable matrices are in results/confusion_matrices/. The vectorizer fit took 57.513 seconds and test transform took 7.723 seconds. The train and test matrices remained sparse float32 CSR with 50,000 features and occupied 312,406,500 and 78,219,172 bytes respectively. The run recorded a peak working set of 2,145,488,896 bytes (about 2.00 GiB). The reported batch mean latency includes test-set vectorization plus model prediction divided by 101,246 URLs; it is not a single-URL interactive latency measurement. No convergence warnings were recorded. Software versions, split identifiers, parameters, full precision metrics, timings and matrix details are in results/experiment_metadata.json.

## Reproduction
Run from repository root:
- python -m unittest discover -s tests -v
- python scripts/run_baseline_experiments.py --source Dataset/phishing_site_urls.csv --splits data/splits --results results --seed 42

No model superiority claim is made without interpreting the executed results and this fixed URL-disjoint test protocol.

