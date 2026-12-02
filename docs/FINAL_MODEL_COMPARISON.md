# Final model comparison (Phase 5)

All seven rows use the 101,246 row Phase 2 held-out cohort; `scripts/run_final_model_comparison.py` verifies source and manifest hashes across Phase 3-5 metadata before writing the table. Positive class is `bad` (phishing), negative class is `good` (legitimate). Historical Phase 3/4 rows are copied from their result CSVs, not rerun.

| Model | Accuracy | Precision (bad) | Recall (bad) | F1 (bad) | ROC-AUC | Inference latency (ms/URL) | Latency method | Model size |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| Logistic Regression | 96.9717% | 96.9522% | 89.2958% | 92.9666% | 0.993536 | 0.0764 | Historical batch mean including shared TF-IDF transform | Not recorded |
| Multinomial Naive Bayes | 94.8502% | 91.7215% | 84.6642% | 88.0517% | 0.984737 | 0.0768 | Historical batch mean including shared TF-IDF transform | Not recorded |
| Linear SVM (char TF-IDF) | 97.7490% | 96.7652% | 93.0680% | 94.8806% | 0.994997 | 0.0768 | Historical batch mean including shared TF-IDF transform | Not recorded |
| Structural Features + SVM | 84.9495% | 95.4069% | 34.5100% | 50.6861% | 0.788805 | 0.7976 | Historical single URL median | Not recorded |
| TF-IDF + Structural Features + SVM | 97.8705% | 97.0017% | 93.3853% | 95.1592% | 0.995561 | 4.4424 | Historical single URL median | Not recorded |
| Frozen URLBERT + linear head | 97.6621% | 95.2612% | 94.2579% | 94.7569% | 0.992345 | 9.3550 | Single URL median | 8,676,340 bytes |
| TF-IDF + structural + projected URLBERT + SVM | **98.3693%** | **97.5675%** | **95.0952%** | **96.3155%** | **0.996885** | 13.2597 | Single URL median | 9,546,342 bytes total (875,761 fusion artifact + 8,670,581 checkpoint directory) |

On this split, the hybrid has the highest listed accuracy, phishing F1, and ROC-AUC. Relative to Phase 4's combined model, its accuracy is higher by 0.499 percentage points, F1 by 1.156 points, and ROC-AUC by 0.001324. The hybrid's measured end-to-end latency is higher. Traditional model sizes were not saved in the historical experiment, so they are marked unavailable rather than inferred. The two newly reported single-URL latency samples use 50 fixed test URLs; legacy measurements used their documented historical methods and are not directly interchangeable.

The frozen encoder's upstream malicious-URL distillation creates possible training-data overlap that cannot be audited here. The split is random by URL, not domain or time. It therefore does not support a claim of zero-day detection, domain-held-out generalization, or real-world superiority. The transformer train-embedding extraction total duration is unavailable because the first partial run ended before its elapsed time was recorded; see transformer metadata.

## Error and subgroup analysis

The sanitized error reports are in `results/error_analysis/`. They contain test indices, normalized URL hashes, label/prediction/error type, and heuristic flags; they omit raw URLs. Transformer errors were 1,303 false negatives and 1,064 false positives; hybrid errors were 1,113 false negatives and 538 false positives. Predictions differed on 2,052 test rows.

| Heuristic test subgroup | Rows | Transformer accuracy | Hybrid accuracy |
|---|---:|---:|---:|
| Long URL (train 95th percentile, >=111 chars) | 5,174 | 99.4588% | 99.7101% |
| Deep path (>=5 segments) | 7,316 | 99.3712% | 99.6583% |
| Approx. >=3 subdomains | 1,978 | 97.6239% | 98.8878% |
| Encoded percent character | 2,927 | 99.1459% | 99.5559% |
| Misleading brand string heuristic | 1,624 | 99.1379% | 99.1995% |
| IP literal hostname | 767 | 98.6962% | 98.9570% |

These subgroup flags are simple URL heuristics; they do not represent independently sampled stress tests. Domain-held-out evaluation was not performed, so domain-level leakage/generalization remains unresolved.
