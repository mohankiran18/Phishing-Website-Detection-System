# Experiment protocol

## Scope and source checks
Read Dataset/phishing_site_urls.csv as immutable input. Require exactly URL and Label columns and labels good/bad. Report missing/blank/invalid URLs, duplicate groups and rows, conflicting labels, and class distributions. A valid URL is a nonempty string without whitespace/control characters whose parsed hostname is nonempty; bare host/path values are accepted.

For duplicate detection only, trim surrounding whitespace; lowercase scheme and IDNA hostname; remove terminal DNS dot and default port; make empty path /; discard fragment. Preserve path/query case, query order, nondefault ports, and explicit-scheme versus scheme-less distinction. Keep original URL text unchanged for model input. This conservative key is not a claim of resource equivalence.

Group on normalized URL. Exclude all rows from groups whose labels conflict. For same-label duplicates retain the first source row as modeling representative and report duplicate counts. This avoids ambiguous targets and exact normalized URL overlap across partitions.

## Split and leakage controls
Use deterministic stratified 80/20 URL-group split, seed 42. Shuffle each label's deduplicated groups with Python random.Random(42); allocate round(20%) to test per class, remainder to train. Write train.csv, test.csv, split_manifest.csv (source row, normalized URL SHA-256, label, split), and metadata.json (source hash, protocol parameters, counts and class distributions) under data/splits/.

Split is URL-disjoint, not domain-disjoint. Domain-held-out evaluation is a useful generalization stress test but is a different task; reliable registrable-domain extraction requires a maintained Public Suffix List. Naive last-two-label grouping is wrong for many suffixes. A future separately reported analysis should pin its suffix-list source, define IP/invalid-host treatment, and use group-aware stratification; do not claim domain independence in this protocol.

Fit every learned transform (vocabulary, scaling, feature selection, dataset-trained embeddings) using training data only. Never select features, tune hyperparameters/thresholds, or choose models using test data. Use training-only validation for these choices, freeze the protocol/model, then evaluate once on test. Record Python version, source revision, seed and source SHA-256.

For later experiments report per-class precision/recall/F1/support, accuracy, confusion matrix, and ROC-AUC only where continuous scores are available. State hardware/software for timing. Do not call outputs calibrated probabilities without validation-based calibration. Historical notebook outputs must remain distinct from new runs. No model results are claimed in this protocol.
