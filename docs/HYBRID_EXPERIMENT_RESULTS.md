# Hybrid experiment (Phase 5)

The hybrid fuses (1) Phase 3 character TF-IDF (`char`, n-grams 3-5, `min_df=2`, maximum 50,000 features, float32), (2) the 16 Phase 4 structural URL features, and (3) frozen `CrabInHoney/urlbert-tiny-v6` embeddings. A seeded Gaussian random projection reduces the 256 dimensional transformer representation to 16 dimensions; the projection is fixed and label independent. Structural and projected transformer features are standardized on training rows only and appended to sparse TF-IDF. A LinearSVC (`C=1`, `dual=auto`, `max_iter=2000`, `tol=1e-3`, seed 42) fits the fused features. No stacking is used.

## Held-out results

| Accuracy | Phishing precision | Phishing recall | Phishing F1 | ROC-AUC |
|---:|---:|---:|---:|---:|
| 98.3693% | 97.5675% | 95.0952% | 96.3155% | 0.996885 |

Confusion matrix (actual rows, predicted columns; good then bad): `[[78016, 538], [1113, 21579]]`. False positive rate was 0.6849%; false negative rate was 4.9048%. Metrics come from the verified 101,246 row test cohort; decision function scores are used for ROC-AUC and are not calibrated probabilities.

The direct LinearSVC fit took 109.89 s. Train feature fit and transform took 793.22 s; test feature transform took 80.92 s. Including the cached transformer test embedding extraction (324.10 s), full batch inference averaged 4.00 ms per test URL. End-to-end single URL latency over the fixed first 50 test URLs had 13.26 ms median and 22.04 ms p95. The saved sklearn fusion artifact is 875,761 bytes; the required local encoder/tokenizer checkpoint directory is 8,670,581 bytes. The combined on-disk size is 9,546,342 bytes. Peak process working set was 2,341,675,008 bytes.

On this fixed split, the hybrid exceeds the Phase 4 combined char TF-IDF + structural SVM's accuracy by 0.499 percentage points, F1 by 1.156 points, and ROC-AUC by 0.001324. This is an observed test-set comparison, not evidence of domain-independent or zero-day performance. The hybrid adds a URL-specific encoder distilled from malicious-URL teachers, whose exact upstream training corpus cannot be fully audited.

Reproduce using `python scripts/run_hybrid_experiments.py` after the verified transformer cache and metadata exist. The script checks source, split-manifest and row-ID hashes plus embedding array shapes before fitting. See `results/hybrid_metadata.json` for exact settings and environment.
