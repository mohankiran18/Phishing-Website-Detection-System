# URL structural feature experiment

## Method
The same Phase 2 split was used for all three Linear SVM pipelines. The runner verified source and manifest hashes, every selected source-row URL hash and label, disjoint train/test URL keys, and equality of train.csv/test.csv to the selected source rows. The Phase 3 Linear SVM was retrained with the recorded character TF-IDF and LinearSVC settings. Its metrics matched the saved Phase 3 values exactly.

Positive class is bad (phishing); good is legitimate. All vectorizer vocabulary and scaler statistics were fitted on training data only. Hyperparameters and thresholds were not selected using test results. This URL-disjoint test set does not establish domain-level independence.

Structural feature definitions and limitations are documented in docs/URL_FEATURES.md. Feature extraction is offline. Error-analysis output stores URL SHA-256 values and numeric features, not raw URLs.

## Held-out results

| Model | Accuracy | Precision (bad) | Recall (bad) | F1 (bad) | ROC-AUC | Fit seconds | Single URL mean ms | Single URL p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Phase 3 character TF-IDF + Linear SVM, reproduced | 0.977490 | 0.967652 | 0.930680 | 0.948806 | 0.994997 | 116.020 | 1.655 | 2.816 |
| Structural features + Linear SVM | 0.849495 | 0.954069 | 0.345100 | 0.506861 | 0.788805 | 323.774 | 0.853 | 1.192 |
| Character TF-IDF + structural features + Linear SVM | 0.978705 | 0.970017 | 0.933853 | 0.951592 | 0.995561 | 414.444 | 4.243 | 6.204 |

The combined model's measured changes from the reproduced baseline on this split were +0.001215 accuracy, +0.002366 phishing precision, +0.003173 phishing recall, +0.002786 phishing F1, and +0.000563 ROC-AUC. These are results on this fixed split and do not establish generalization to unseen domains.

Confusion matrices use actual rows and predicted columns ordered good, bad:

- Reproduced baseline: [[77848, 706], [1573, 21119]]
- Structural model: [[78177, 377], [14861, 7831]]
- Combined model: [[77899, 655], [1501, 21191]]

The structural-only model has low phishing recall despite high precision. Structural counts alone missed many phishing examples in this evaluation.

## Error analysis

The offline comparison includes every test item misclassified by either the reproduced baseline or combined model. Of 2,537 such items, 1,343 were false negatives for both, 555 were false positives for both, 381 baseline errors were corrected by the combined model, and 258 baseline-correct items became errors in the combined model.

Among corrected baseline errors, 230 were phishing false negatives and 151 were legitimate false positives. Among introduced combined errors, 158 were phishing false negatives and 100 were legitimate false positives. Net errors changed from 2,279 (1,573 FN + 706 FP) to 2,156 (1,501 FN + 655 FP).

In these disagreement groups, corrected phishing false negatives had a higher mean suspicious-pattern count than phishing false negatives shared by both models (0.052 versus 0.009). This is descriptive of disagreement cases, not evidence that the feature caused a correction. The combined model also introduced phishing false negatives whose mean suspicious-pattern count was 0.000, illustrating that lexical indicators do not cover all malicious-looking URLs. Some corrected legitimate false positives had zero suspicious-pattern count on average, so their changed classification is not explained by that count alone. See results/url_feature_error_analysis.csv for hashed examples and selected structural measurements; no raw URL values are stored.

## Latency and resources

Single-URL latency is end-to-end pipeline prediction for one URL, after warming up on up to 10 test examples. The script sampled 100 held-out URLs deterministically and repeated each five times (500 calls per model). Mean/median/p95 milliseconds were: baseline 1.655/1.522/2.816; structural 0.853/0.798/1.192; combined 4.243/4.442/6.204. These measurements include URL feature extraction or TF-IDF transformation and one prediction. They are separate from batch timing.

Batch mean latency per URL was 0.204 ms for baseline, 0.544 ms for structural, and 0.838 ms for combined, measured by transforming and predicting the full 101,246-row test set. These are batch averages, not interactive single-URL latency. Peak process working set during this run was 1,988,521,984 bytes (about 1.85 GiB). The combined pipeline took about 6.9 minutes to fit, largely because character TF-IDF and structural parsing were fitted over the complete training set. No convergence warnings were recorded.

## Reproducibility and files

Machine-readable metrics, confusion matrices, split identifiers, source/baseline hashes, exact estimator settings, dependency versions, latency measurements, feature dimensions/storage, and peak memory are in results/url_feature_results.csv and results/url_feature_experiment_metadata.json. Confusion matrices are under results/url_feature_confusion_matrices/. URL error analysis is results/url_feature_error_analysis.csv.

Reproduce from repository root:
- python -m unittest discover -s tests -v
- python scripts/run_url_feature_experiments.py --source Dataset/phishing_site_urls.csv --splits data/splits --baseline-results results/baseline_results.csv --results results
