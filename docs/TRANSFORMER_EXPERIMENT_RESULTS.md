# Transformer experiment (Phase 5)

## Design

This experiment uses `CrabInHoney/urlbert-tiny-v6` at pinned revision `020744435b3be870dabb2bba0b41237bea69b84b`. The checkpoint is Apache-2.0 according to its model card. It is a URL-specific ModernBERT encoder (128 hidden dimensions, six layers, four heads, 8,193-token vocabulary). Its model card describes upstream malicious-URL teacher distillation, so this checkpoint is not an independent from-scratch model and possible source-data overlap cannot be ruled out. Only encoder weights and tokenizer are used; supplied classification heads are excluded. The encoder is frozen.

The specialized tokenizer receives the original URL string, retaining punctuation and URL components. Phase 2 verification found three training rows with surrounding whitespace; these rows remain untouched and are tokenized as stored. Inference rejects empty, control-character, surrounding-whitespace, and overlong input. Tokenization truncates at 256 tokens. A 256-dimensional representation concatenates the first-token state and the attention-masked mean. A train-only `StandardScaler` and seeded, averaged `SGDClassifier(loss=log_loss)` head train for five shuffled epochs. No test labels participate in fitting or tuning. The reported score is a decision score; probability calibration is not performed.

The MX330 has 2 GiB VRAM and the CUDA forward smoke test succeeded. Full fine-tuning was not attempted. The checkpoint emits BOS/EOS out-of-vocabulary warnings for generation tokens; this encoder classification path does not use those IDs.

## Results

Held-out metrics from the 101,246 row test split, recalculated from `results/transformer_predictions.csv`:

| Accuracy | Phishing precision | Phishing recall | Phishing F1 | ROC-AUC | FPR | FNR |
|---:|---:|---:|---:|---:|---:|---:|
| 97.6621% | 95.2612% | 94.2579% | 94.7569% | 0.992345 | 1.3545% | 5.7421% |

Confusion matrix (actual rows, predicted columns; good then bad): `[[77490, 1064], [1303, 21389]]`. Training head used all 404,982 train embeddings; train-only head fit took 23.33 s in the final recorded run. Test embedding extraction took 324.10 s and classifier scoring 0.245 s. End-to-end single URL latency over 50 fixed test URLs had 9.36 ms median and 26.00 ms p95. On disk the encoder, tokenizer, and head total 8,676,340 bytes. Peak process working set recorded was 1,707,982,848 bytes; peak CUDA allocation was 46,214,144 bytes.

Training embedding timing is incomplete: 393,888 train rows were reused from a partial first pass that stopped on whitespace validation before recording its elapsed time. The resumed invocation encoded the remaining 11,094 rows in 15.30 s. The exact total training embedding wall time is unavailable; do not interpret 15.30 s as the full training extraction duration. The three raw training strings were preserved and tokenized unchanged. Positive class is `bad` (phishing), negative class is `good` (legitimate). Confusion-matrix order is good, bad.

Reproduce with `python scripts/run_transformer_experiments.py` followed by `python scripts/finalize_transformer_results.py`. The second command recomputes the train-only head and verifies metrics and timing from the saved embedding cache. The script verifies `data/splits` against the source CSV before embedding. Embeddings are local caches under `results/transformer_cache/`; they are reproducible from the pinned checkpoint and split.

## Limits

The split is the existing random URL-level split, not a domain-held-out or chronological split. Duplicate normalized URLs are excluded across partitions by Phase 2. This does not establish domain-independent or zero-day performance. The checkpoint's teacher training provenance and exact training corpus are not fully auditable.
