# A Real-Time AI/ML-Based Phishing Detection and Prevention System Using Hybrid Machine Learning and Transformer-Based Semantic Analysis

**Project classification:** Undergraduate CSE Capstone Research  
**Research domain:** Cybersecurity, Machine Learning, Artificial Intelligence  
**Author/team:** Not identified in the inspected repository  
**Institution:** Not identified in the inspected repository  
**Report status:** Updated final report based on repository implementation and saved experiments  
**Repository reference:** https://github.com/codejay411/Phishing-Website-Detection-System

---
## Abstract

Phishing detection from URL strings is a constrained classification problem: a model can learn patterns associated with labels in a dataset, but it cannot establish what a live website serves or guarantee safety. This report documents the research progression from an inherited Flask/notebook baseline to a reproducible URL-level experiment and local analysis prototype. The local source file, Dataset/phishing_site_urls.csv, contains 549,346 rows. After excluding malformed URL records, removing normalized duplicates, and excluding every row in the one conflicting-label URL group, the saved modeling cohort contains 506,228 rows. A fixed, stratified, seed-42, 80/20 URL-level split contains 404,982 training rows and 101,246 test rows. It prevents normalized exact URL keys from crossing partitions, but does not hold out domains or time periods.

Seven model configurations were evaluated on the same saved test cohort. With bad (phishing) as the positive class, the hybrid combining character TF-IDF, structural features, and projected frozen URLBERT embeddings yields 98.3693% accuracy, 97.5675% precision, 95.0952% recall, 96.3155% F1, and 0.996885 ROC-AUC. Its saved confusion matrix contains 78,016 true negatives, 538 false positives, 1,113 false negatives, and 21,579 true positives. These results describe one URL-disjoint cohort; they do not establish domain-held-out, temporal, external, or zero-day performance.

The repository also implements a FastAPI backend, React interface, SQLite history, Chromium Manifest V3 warning prototype, optional Gemini explanation service, and downloadable PDF analysis reports. The hybrid model remains authoritative; Gemini is a secondary interpretation service and is not a classifier. Submitted URLs are analyzed as strings and are not fetched. The prototype does not guarantee that browser navigation is blocked before a destination begins loading. This report separates verified experiment results from historical notebook output, implemented application functionality, and future research.

**Keywords:** phishing URL detection; malicious URL classification; character TF-IDF; lexical features; transformer representation; URLBERT; hybrid machine learning; reproducible evaluation.

# Chapter 1: Introduction

Phishing URLs are one way an attacker directs a person to a deceptive site. A URL classifier can identify patterns in its string, but its score is only a decision about the submitted string under a particular dataset and model. It does not inspect the destination page, establish who controls a domain, or prove that a site is safe. This work studies URL-string classification and a local warning prototype, not a complete phishing defense.

The project began from a public GitHub implementation that contains Flask-era code, exploratory notebooks, and saved model files [11]. Its notebook workflow is retained as a reference baseline. The historical implementation has leakage and evaluation issues described in the baseline audit; its reported notebook output is not used as a new controlled result. Later phases introduced a fixed split, traditional baselines, URL features, a frozen URLBERT encoder, feature fusion, and a local API and interface.

This paper contributes: (1) a documented cleaning and fixed-split protocol; (2) a comparison of seven model configurations using the same test cohort and positive-class convention; (3) confusion-matrix, subgroup, error, and compute analyses from saved artifacts; and (4) an account of a locally integrated warning prototype and its operational limits. The central question is whether the tested representations produce useful discrimination on this cohort and what the added components cost. No causal attribution or universal generalization claim is made from this single split.

# Chapter 2: Literature Review

Phishing research includes blacklist, heuristic, content, and machine-learning defenses, with open challenges around changing attacks and evaluation quality [1]. Ma et al. demonstrated learning from suspicious URL and host features as a complement to blacklists [2]. URLNet learns character- and word-level URL representations for malicious URL detection [3]. Character n-grams and TF-IDF are a practical sparse text representation: term weighting originated in information retrieval [4], while linear support-vector methods offer a margin-based classifier for high-dimensional features [5].

Transformer encoders use attention-based sequence modeling [6]. BERT established bidirectional pretraining as a broadly useful language representation [7]. ModernBERT reports a more efficient encoder design [8]. These references motivate contextual representations, but do not establish that a transformer improves this project’s task. The URLBERT checkpoint used here is a community-published model card, not a peer-reviewed result; its stated architecture and training description are attributed to that card [10]. The dataset is distributed through a Kaggle listing titled “Phishing Site URLs” [9]. That listing alone does not establish the local collection methodology, sampling frame, label adjudication, or absence of benchmark overlap.

## 1.8 Research problem statement and questions

Given a URL string (u), estimate a binary label (yin\{good,bad\}). In all new metric tables, `bad` is the positive phishing class and `good` is the negative legitimate class. This is a static, offline evaluation on the saved seed-42 split. The project does not claim the test set simulates future campaigns or unseen domains.

**RQ1.** How do traditional text baselines perform on the fixed test set? Logistic regression, multinomial Naive Bayes, and character TF-IDF linear SVM obtain phishing F1 scores of 0.9297, 0.8805, and 0.9488, respectively (Section 8).

**RQ2.** Do structural URL features add useful signal? The structural-only SVM has 0.3451 phishing recall. Combining structural features with character TF-IDF raises the Phase 3 SVM’s accuracy from 97.7490% to 97.8705% and F1 from 0.94881 to 0.95159 on the same split. This comparison supports incremental predictive signal in this configuration, not a general causal claim about individual features.

**RQ3.** How does the frozen URLBERT representation perform? Its linear-head model reaches 0.97662 accuracy, 0.94258 phishing recall, and 0.94757 phishing F1. It does not exceed the combined character/structural SVM on F1 or ROC-AUC in this run.

**RQ4.** What is observed for the hybrid? It has the highest recorded values among the seven tested configurations on this fixed split: 0.98369 accuracy, 0.95095 phishing recall, 0.96315 phishing F1, and 0.99689 ROC-AUC. Without repeated group-held-out evaluation and uncertainty estimates, this is a within-split ranking, not evidence of statistically significant or future-domain superiority.

**RQ5.** What is the measured runtime cost? The hybrid experiment reports 2,341,675,008 bytes peak working set and 13.25975 ms median single-URL latency under its documented environment. URLBERT inference includes substantial encoder embedding time; the timing sections distinguish that from classifier scoring.

# Chapter 3: Dataset and Research Methodology

The input is `Dataset/phishing_site_urls.csv` with `URL` and `Label` columns. The source file has 549,346 rows; its SHA-256 is `b1a7c26b354632c80817e10af154c4e5007f9480fb43a8ac2730491500fa2780`. The source labels are `good` and `bad`: raw counts are 392,924 and 156,422, respectively. No URL values are rewritten for model input.

The audit found zero missing URL values, zero empty URL strings, and 1,204 invalid URL strings. It identified 34,559 normalized duplicate groups with 41,913 excess duplicate rows. Normalization is used only as a duplicate key. For a normalized URL key with one consistent label, one source row is retained according to the preparation implementation; the raw URL string of that retained row is the model input. If a normalized key has conflicting labels, all rows in that key group are excluded. One conflicting key involved three rows. The resulting modeling cohort has 506,228 rows. Invalid and empty strings are excluded under the preparation policy; exact decisions and implementation reside in `src/data_preparation.py` and the experiment protocol.

The saved split is stratified, seed 42, 80/20, and URL-key-disjoint: 404,982 training rows and 101,246 test rows. Training class counts are 314,215 `good` and 90,767 `bad`; test counts are 78,554 `good` and 22,692 `bad`. The split-manifest SHA-256 is `934f5af18af2334a1ad9c21167cdd98b6dcf01bbc53090bccaa08819d68c8108`. Scripts join manifests to the source using the documented normalized key and verify counts and hashes; experiments do not regenerate the split. Domain grouping was investigated, but the accepted protocol is URL-level stratification. Thus sibling URLs and domains may appear across partitions. A domain-held-out test would address a different, stricter generalization question and may change class balance and sample size; it remains future work.

The dataset is listed on Kaggle [9], but the listing does not provide enough evidence to reconstruct collection and labeling. We therefore report local file facts and avoid claims about temporal coverage or representativeness.

### Dataset processing pipeline

~~~mermaid
flowchart TD
    A[Original CSV] --> B[Validate URL and Label schema]
    B --> C[Count missing, empty, invalid, duplicate, conflicting rows]
    C --> D[Create normalized key for duplicate matching only]
    D --> E{Label conflict within normalized key?}
    E -- Yes --> X[Exclude all rows in conflicting group]
    E -- No --> F[Keep first same-label source row]
    F --> G[Stratified seed-42 split]
    G --> H[Train manifest]
    G --> I[Test manifest]
    H --> J[Preserve raw URL strings for model input]
    I --> J
~~~

# Chapter 4: Proposed Hybrid Phishing Detection Framework

### 4.1 Research feature and evaluation flow

```mermaid
flowchart LR
    CSV[Source CSV] --> AUD[Schema and URL audit]
    AUD --> CLEAN[Conflict exclusion and normalized-key deduplication]
    CLEAN --> SPLIT[Fixed stratified URL-disjoint manifests]
    SPLIT --> TR[Training partition]
    SPLIT --> TE[Held-out test partition]
    TR --> FIT[Fit vectorizers, scalers, encoder head, classifier]
    FIT --> ART[Saved model and experiment metadata]
    TE --> PRED[Held-out predictions]
    ART --> PRED
    PRED --> MET[Metrics, confusion matrices, error summaries]
```

### 4.2 Local application flow

```mermaid
flowchart LR
    USER[User or extension] --> UI[React scanner or MV3 warning prototype]
    UI --> API[FastAPI validation and inference]
    API --> MODEL[Integrity-checked hybrid model service]
    MODEL --> RESULT[Label and raw decision score]
    API --> DB[(SQLite scan history)]
    RESULT --> UI
    UI -. user navigation .-> WEB[Destination site]
```

The application submits strings to local inference and does not fetch destination content. The extension watches top-level HTTP(S) navigation and requests a prediction; its navigation event cannot wait for model inference, so a destination may start loading before the warning redirect. API failure is fail-open. The diagrams describe the implemented prototype, not a guaranteed blocking control.

### Hybrid model architecture

~~~mermaid
flowchart LR
    U[Original URL] --> C[Character TF-IDF 3-5 grams]
    U --> S[16 structural features]
    U --> E[Frozen URLBERT encoder]
    E --> P[Seeded 16-D random projection]
    C --> F[Sparse feature fusion]
    S --> SS[Train-fitted scaler]
    P --> ES[Train-fitted scaler]
    SS --> F
    ES --> F
    F --> M[LinearSVC]
    M --> D[Signed decision margin]
    D --> Y[bad if margin >= 0, otherwise good]
~~~

# Chapter 5: Experimental Implementation and Methodology

### 5.1 Shared protocol

All models use the saved training and test manifests and the original URL strings. Learned preprocessing is fit from training data only. Model selection, feature design, and parameters are documented in experiment code and metadata; the held-out test set is used for final reporting, not test-driven tuning. Labels map `good` to 0 and `bad` to 1. Confusion matrices list actual classes as rows and predicted classes as columns, ordered `good`, `bad`.

### 5.2 Traditional text baselines

The text representation is character-level TF-IDF with character n-grams 3–5, `max_features=50000`, `min_df=2`, sublinear term frequency, and float32 values. URL strings are well suited to character fragments because hostname/path syntax, punctuation, and obfuscated spellings can matter even when token boundaries are unreliable. The vectorizer is fit on training URLs only and retains sparse matrices. Logistic regression, multinomial Naive Bayes, and linear SVM use the fixed parameters recorded in `results/experiment_metadata.json`. The SVM ROC-AUC uses its decision function, not calibrated probabilities.

### 5.3 Structural feature model

`src/url_features.py` computes 16 URL-string features: `url_length`, `hostname_length`, `path_length`, `query_length`, `dot_count`, `hyphen_count`, `digit_count`, `special_character_count`, `subdomain_count_approx`, `is_https`, `host_is_ip_literal`, `has_at_symbol`, `query_parameter_count`, `is_known_shortener`, `suspicious_pattern_count`, and `character_entropy`. Host and path parsing is lexical and heuristic. Approximate subdomain counting does not use a Public Suffix List; HTTPS is only a string signal; suspicious patterns are not proof of maliciousness. The structural-only and character-plus-structural SVM configurations fit scaling on training data and use the experiment’s fixed linear-SVM settings.

### 5.4 Frozen URLBERT model

The encoder is `CrabInHoney/urlbert-tiny-v6`, pinned to revision `020744435b3be870dabb2bba0b41237bea69b84b` [10]. The model card describes a ModernBERT-derived encoder with 128 hidden dimensions, six layers, four attention heads, and a 256-token window. The project freezes the encoder and combines its CLS and masked-mean representations into a 256-dimensional vector. A training-only `StandardScaler` and averaged `SGDClassifier` logistic-loss head are fit for five epochs. The model card describes distillation from multiple task-specific teachers; possible overlap with this dataset is unknown. Encoder output is a representation, not evidence of independent or novel knowledge.

### 5.5 Hybrid feature fusion

The hybrid concatenates sparse 50,000-dimensional character TF-IDF with 16 structural features and 16 projected transformer features. The 256-dimensional frozen URLBERT representation is mapped to 16 dimensions using a seeded, label-independent Gaussian projection. Training-only scaling is applied to dense features; the resulting combined input is sparse CSR. A linear SVM uses `C=1`, `dual=auto`, `max_iter=2000`, `tol=1e-3`, and seed 42. This is one tested fusion design. Its gains cannot be attributed independently to the transformer, structural block, projection, or training variance without controlled ablations and repeated splits.

### 5.6 Metrics and inference timing

Accuracy, phishing precision, phishing recall, phishing F1, ROC-AUC, and confusion matrices are computed from held-out predictions. ROC-AUC uses probabilities when the model provides them, otherwise a continuous decision score. Training duration is the recorded fitting duration from the experiment metadata; inference reports both batch and single-item measurements where available. These timings are machine- and implementation-specific, and are not service-level guarantees.

### 5.7 Implementation and reproducibility

Experiment logic lives in `src/` and `scripts/`; saved CSV/JSON results and confusion matrices are under `results/`. The paper, notebook views, and application consume these artifacts. Seed 42 is recorded for split and stochastic projection/model settings where applicable. Complete library versions and per-model parameters are recorded in metadata. Commands are listed in Appendix B. Transformers and deep-learning dependencies are not needed for the traditional baseline, but the URLBERT and hybrid phases require the pinned checkpoint and transformer dependencies.

## 5.8 Experimental environment and setup

The saved environment metadata records Python 3.13.15 on Windows 11, eight CPUs, NumPy 2.5.2, SciPy 1.18.1, scikit-learn 1.9.1, PyTorch 2.13.0+cu126, and Transformers 5.14.1. The experiment notes report an NVIDIA MX330 with 2 GB VRAM and a CUDA smoke test. The result metadata does not capture GPU model or installed system RAM consistently, so those details cannot be independently tied to every timing. Peak process working set is recorded for the transformer and hybrid runs. The split identifier is the manifest SHA-256 in Section 4. There is one fixed split, no repeated-seed confidence interval, no threshold tuning on test, and no domain-held-out evaluation.

### Model training and evaluation pipeline

~~~mermaid
flowchart LR
    A[Verified saved split] --> T[Training partition]
    A --> V[Held-out test partition]
    T --> F[Fit TF-IDF, scalers, projection, and model]
    F --> P[Persist configuration and artifacts]
    P --> Q[Score test rows once]
    V --> Q
    Q --> R[Metrics and confusion matrices]
    Q --> S[Sanitized error analysis]
    V -. no model selection or threshold tuning .-> Q
~~~

### Experimental phase comparison

| Phase | Main objective | Implemented method | Recorded output | Important limit |
|---|---|---|---|---|
| Reference baseline | Preserve original implementation for comparison | Legacy Flask and original notebooks/artifacts | Historical notebook outputs | Leakage-prone and not reproduced as a controlled result |
| Data preparation | Audit and create reproducible cohort | Normalized-key duplicate handling and stratified saved split | Source/split manifests and metadata | URL-level, not domain/time separated |
| Traditional ML | Establish controlled text baselines | Character TF-IDF with LR, MNB, LinearSVC | Baseline CSV, metadata, confusion matrices | One fixed held-out cohort |
| URL features | Test structural signals | Structural-only and char-plus-structural LinearSVC | Feature result and error files | Heuristic lexical features |
| Transformer | Evaluate frozen URLBERT representation | Frozen encoder plus trained linear head | Test predictions and metadata | Training embeddings partly reused from cache |
| Hybrid | Fuse three feature sources | Character + structural + projected URLBERT with LinearSVC | Hybrid predictions, metrics, resource data | No complete causal ablation or grouped holdout |
| Application | Demonstrate local use | FastAPI, React, SQLite, MV3 extension | API/UI/report functionality and tests | Not a production or guaranteed blocking control |

# Chapter 6: Results and Performance Evaluation

Table 1 reports actual saved test predictions. `P`, `R`, and `F1` refer to the positive phishing class `bad`. Values are shown to six decimals; source CSV stores the full recorded precision. The source result files and `results/final_model_comparison.csv` are the experiment records.

| Model | Accuracy | Precision (bad) | Recall (bad) | F1 (bad) | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression, char TF-IDF | 0.969717 | 0.969522 | 0.892958 | 0.929666 | 0.993536 |
| Multinomial Naive Bayes, char TF-IDF | 0.948502 | 0.917216 | 0.846642 | 0.880517 | 0.984737 |
| Linear SVM, char TF-IDF | 0.977490 | 0.967652 | 0.930680 | 0.948806 | 0.994997 |
| Linear SVM, structural only | 0.849495 | 0.954069 | 0.345100 | 0.506861 | 0.788805 |
| Linear SVM, char plus structural | 0.978705 | 0.970017 | 0.933853 | 0.951592 | 0.995561 |
| Frozen URLBERT plus linear head | 0.976621 | 0.952612 | 0.942579 | 0.947569 | 0.992345 |
| Hybrid: char, structural, projected URLBERT | 0.983693 | 0.975675 | 0.950952 | 0.963155 | 0.996885 |

The hybrid’s accuracy is 0.499 percentage points above the character/structural SVM; its phishing F1 is 1.156 percentage points higher. This is an observed comparison on a shared test set. No confidence interval or significance test is available, and the hybrid changes more than one representation component relative to the simple baseline.

## 6.8 Confusion matrices and error analysis

Every matrix below has actual rows and predicted columns in the order `good`, `bad`. False-positive rate (FPR) is false positives divided by actual `good`; false-negative rate (FNR) is missed `bad` divided by actual `bad`.

| Model | Confusion matrix `[[TN, FP], [FN, TP]]` | FPR | FNR |
|---|---|---:|---:|
| Logistic Regression | `[[77917, 637], [2429, 20263]]` | 0.811% | 10.705% |
| Multinomial Naive Bayes | `[[76820, 1734], [3480, 19212]]` | 2.207% | 15.336% |
| Char TF-IDF Linear SVM | `[[77848, 706], [1573, 21119]]` | 0.899% | 6.931% |
| Structural Linear SVM | `[[78177, 377], [14861, 7831]]` | 0.480% | 65.490% |
| Char plus structural SVM | `[[77899, 655], [1501, 21191]]` | 0.834% | 6.615% |
| Frozen URLBERT plus head | `[[77490, 1064], [1303, 21389]]` | 1.355% | 5.743% |
| Hybrid | `[[78016, 538], [1113, 21579]]` | 0.685% | 4.905% |

The structural-only model favors high precision at the cost of missing many phishing examples. This illustrates why accuracy or precision alone is insufficient. Relative to URLBERT, the hybrid records fewer false positives and false negatives on this cohort. The Phase 4 paired error file compares char TF-IDF and char-plus-structural predictions over 2,537 changed-error rows: the combined model corrected 381 baseline errors and introduced 258, with net total errors falling from 2,279 to 2,156. Both models shared 1,343 false negatives and 555 false positives. These are paired observations, not independent samples.

The Phase 5 saved subgroup report gives hybrid accuracy of 0.997101 for long URLs (n=5,174), 0.996583 for deep paths (n=7,316), 0.988878 for approximate three-or-more subdomains (n=1,978), 0.995559 for percent-encoded URLs (n=2,927), 0.991995 for a misleading-brand heuristic group (n=1,624), and 0.989570 for IP-literal URLs (n=767). Corresponding URLBERT accuracies are 0.994588, 0.993712, 0.976239, 0.991459, 0.991379, and 0.986962. Groups overlap; heuristics define them, and sample counts are modest. They are descriptive slices of the same test set, not independent stress tests. Error summaries use sanitized identifiers; raw phishing URLs are not reproduced here.

## 6.9 Compute and latency

The URLBERT run recorded 23.3269 seconds to fit its linear head, 324.0986 seconds to embed the held-out set, and 0.2454 seconds to score those embeddings. Its single-URL latency was 9.355 ms median and 25.998 ms p95; peak working set was 1,707,982,848 bytes. The model/checkpoint bundle recorded 8,676,340 bytes. Training embeddings for 393,888 training rows were reused from a partial cache, so a complete end-to-end training embedding duration is unavailable and must not be inferred from the head-fitting time.

The hybrid run recorded 793.22 seconds feature preparation, 109.89 seconds SVM fitting, 80.92 seconds test feature transformation, and 0.092 seconds classifier scoring. Its measured batch end-to-end rate was 4.001 ms per URL including held-out transformer embedding time. Median single-URL latency was 13.25975 ms and p95 22.0421 ms. Peak working set was 2,341,675,008 bytes. The fusion artifact was 875,761 bytes; the checkpoint directory 8,670,581 bytes; and the combined bundle 9,546,342 bytes. Batch and single-item timings use different measurement paths and should not be compared as if identical workloads. GPU memory peak recorded for the transformer was 46,214,144 bytes. These observations reflect this implementation and machine, not a production sizing study.

# Chapter 7: Real-Time Application Development

The local application comprises a FastAPI backend, React/Vite single-page interface, SQLite scan history, and a Chromium Manifest V3 warning extension. Backend routes include health and model information, single and batch predictions, and local history, search, export, and analytics. It validates model/checkpoint hashes before loading the hybrid service. URL analysis is lexical: the API does not request the submitted destination. History omits URL path, query, fragment, and user identity. Research test metrics are kept distinct from live local scan statistics.

The API returns a class and a raw SVM decision margin. That margin is not a calibrated probability. Heuristic risk points are not likelihoods; HTTPS is not a safety guarantee. The extension covers top-level HTTP(S) navigation and does not inspect page content, cookies, credentials, or forms. It cannot pause the navigation event while remote-to-local API inference runs; a page may begin loading before a warning redirect. API outage is fail-open. Accordingly, this is a prevention prototype and user warning, not guaranteed real-time blocking or production security assurance.

### Prediction workflow

~~~mermaid
flowchart TD
    U[User submits URL string] --> V[API validates type, size, and URL]
    V --> M[Integrity-checked hybrid model]
    M --> R[Prediction, margin, risk signals]
    R --> H[Save scan and analysis ID]
    H --> A[Optional Gemini explanation]
    A --> O[Structured API response]
    O --> P[Report generated from saved analysis ID]
    P --> D[PDF preview or download]
    M -. no HTTP fetch of target .-> N[No destination request]
~~~

# Chapter 8: Gemini AI Interpretation and PDF Reporting

## 8.1 Motivation and responsibility boundary

The model produces a class, an uncalibrated signed SVM margin, heuristic risk points, and URL characteristics. The optional Gemini service presents supplied model evidence in accessible language. The hybrid classifier remains authoritative; Gemini must not change its label. Explanation quality and user comprehension have not been scientifically evaluated.

## 8.2 Backend-only Gemini integration

The backend uses the official Google Gen AI Python SDK, google-genai, with model gemini-3.5-flash-lite. It reads GEMINI_API_KEY from the backend environment; the root .env.example contains only a placeholder. No key is passed to frontend JavaScript or the extension. Requests have an 18-second timeout and at most three total attempts for transient HTTP 429/503 errors. Other failures are handled as unavailable.

The prompt treats submitted URL and model fields as untrusted evidence, directs the model not to follow embedded instructions or visit URLs, prohibits unsupported DNS, WHOIS, TLS, reputation, page-content, or threat-intelligence claims, and keeps the model prediction fixed. Output is validated against a structured Pydantic schema. URL user information, query values, and fragment are removed before external analysis; path data may remain, so sensitive path values should not be submitted unless acceptable for external processing.

## 8.3 AI-generated analysis summary

POST /api/analyze returns the saved model result, scan ID, timestamp, model version, raw margin, URL characteristics, Gemini model identifier and status, and a structured explanation when available. Explanation fields cover summary, prediction interpretation, indicators, URL characteristics, margin interpretation, risk assessment, precautions, technical analysis, limitations, and conclusion. The margin is explicitly not a probability.

When the key is absent, Gemini fails, returns invalid content, or times out, the status is unavailable. The actual prediction remains available and the application clearly marks the absence of Gemini text. Model-derived explanatory facts are not presented as AI-generated content.

## 8.4 Saved-analysis and PDF workflow

The Scanner sends the URL to the existing hybrid inference API. On completion, the server saves the scan and explanation context, and returns the analysis ID. PDF generation uses that saved ID and stored prediction/explanation. If a URL is also supplied, the backend checks its SHA-256 against the saved request. Client-supplied prediction labels and scores are rejected. A legacy URL-only report request remains supported and runs a new server-side analysis; the Scanner uses the saved-analysis workflow.

ReportLab creates a multi-page PDF with project and report title, report ID, UTC generation timestamp, redacted URL, prediction, risk classification, model identity, a prominent warning for phishing results, actual model details, supplied characteristics, explanation status, recommendations, limitations, and disclaimer. The SVM margin is labeled as uncalibrated. The PDF URL is non-clickable text with credentials, query values, and fragment omitted.

## 8.5 Report storage, preview, and download

PDFs are stored under an ignored local report directory. SQLite stores report metadata and scan linkage. The API returns report IDs and preview/download URLs; report paths are derived server-side and IDs are format-validated. The frontend supports inline preview, download, regeneration, and report history. Clearing history removes report metadata and generated files. The application currently has no user authentication and should remain localhost-only.

## 8.6 AI and report API endpoints

| Method and path | Purpose |
|---|---|
| POST /api/analyze | Run the existing model, save analysis, and request optional Gemini interpretation |
| POST /api/reports/generate | Create PDF from saved scan_id; optional URL is hash-verified |
| GET /api/reports | List local report metadata |
| GET /api/reports/{report_id} | Read report metadata |
| GET /api/reports/{report_id}/preview | Serve inline PDF preview |
| GET /api/reports/{report_id}/download | Serve PDF attachment |

Existing prediction, batch, health, model-info, history, export, and analytics endpoints remain documented in docs/API.md.

## 8.7 Gemini and PDF implementation verification

The report integration tests use mocked Gemini responses and cover structured output, query redaction, missing key, transient retry limits, API failure, prediction preservation, saved scan ID, URL hash mismatch, PDF creation, preview and download headers, invalid report IDs, and history cleanup. The recorded focused report test run passed 9 tests; the full Python suite passed 39 tests, and the frontend suite passed 4 tests. The production frontend build succeeded with a large-chunk advisory. No live Gemini request or explanation-quality experiment was part of these test results.

~~~mermaid
sequenceDiagram
    actor User
    participant UI as React Scanner
    participant API as FastAPI
    participant ML as Hybrid model
    participant AI as Optional Gemini
    participant DB as SQLite
    participant PDF as ReportLab

    User->>UI: Submit URL string
    UI->>API: POST /api/analyze
    API->>ML: Validate and classify without fetching URL
    ML-->>API: Prediction, margin, characteristics
    API->>DB: Save scan
    API->>AI: Request structured explanation if configured
    AI-->>API: Explanation or unavailable status
    API->>DB: Store sanitized context and URL hash
    API-->>UI: Structured analysis
    User->>UI: Request PDF
    UI->>API: POST /api/reports/generate with scan_id
    API->>DB: Load saved model and explanation output
    API->>PDF: Render saved analysis
    PDF-->>API: Private local report
    API-->>UI: Preview and download links
~~~

## 8.8 Validation and reproducibility checks

The six new research notebooks were validated as JSON and nbformat and executed end to end. The two archival copies were checked to have cleared code outputs; they were not run because legacy cells can display raw URL examples and perform uncontrolled experiments. The notebook execution tests data and result loading without launching full transformer training. Optional notebook training/inference cells are guarded and the scripts remain the experiment source of truth.

The current project validation record includes 39 Python tests passing, four frontend tests passing, and a successful frontend production build. These software tests validate code behavior, not model generalization. The build emitted a large JavaScript chunk advisory. These checks validate application and module behavior, not future security. The dataset and split are identified by hashes above; experiment scripts verify joins and row counts before modeling. Results tables and confusion matrices derive from held-out predictions and saved experiment metadata. Original notebooks, source CSV, legacy app, and original model files are preserved. The root README links to the paper and organized notebooks.

# Chapter 9: Discussion

Character n-grams provide a strong traditional baseline for URL strings and remain useful without an encoder dependency. The structural-only result shows that the chosen 16 lexical features are not sufficient for phishing recall in this setup. Combining them with character TF-IDF gives a modest improvement in this run, while the frozen encoder alone has competitive recall but lower precision than the other high-performing text configurations. The hybrid has the strongest aggregate values in the recorded cohort, but it also has greater feature preparation cost and operational complexity.

The errors matter as much as aggregate scores. The hybrid misses 1,113 of 22,692 phishing examples and incorrectly flags 538 of 78,554 legitimate examples at the configured classifier decision rule. Whether that trade-off is acceptable depends on deployment costs, which have not been measured with user studies or calibrated threshold selection. Threshold tuning on this test set is intentionally excluded. A development set and explicit cost model would be needed before selecting an operational threshold.

The results are not a claim of zero-day detection. The split is URL-level and can place related domains or URL templates in both partitions. Unknown dataset provenance, model pretraining overlap, class imbalance, and possible collection artifacts limit external validity. No uncertainty estimates, temporal test, external benchmark, or independent annotation study is reported. A single fixed split cannot prove that a small observed metric difference is robust.

## 9.9 Limitations and threats to validity

1. Dataset provenance and labeling procedures are not sufficiently described by the hosting listing to establish representativeness or label quality.
2. The test partition is URL-disjoint, not domain-, campaign-, or time-disjoint; near-duplicate templates can remain related across partitions.
3. The URLBERT model card does not establish that pretraining data are independent of this dataset; overlap is unknown.
4. Only one fixed random split is reported. There are no confidence intervals, repeated-seed runs, or significance tests.
5. The subgroup definitions are heuristic and overlapping; they do not establish performance under a prospective adversarial test.
6. Structural features are lexical approximations. They do not validate domain registration, DNS, TLS, page content, redirects, or reputation.
7. The hybrid comparison does not isolate each component with a full factorial ablation. The Gaussian projection and model head are implementation choices.
8. Latency and memory are specific to the recorded machine and software. RAM/GPU details are incomplete in metadata, and no load, concurrency, or availability study was run.
9. The extension has a navigation race and fails open on API outage. The local prototype is not a guaranteed blocker.
10. Scores and heuristic points are not calibrated probabilities; operational threshold costs have not been studied.

### Limitations and future-work mapping

| Topic | Current implementation or evidence | Unresolved limitation | Recommended next evaluation |
|---|---|---|---|
| Dataset | Local labeled URL CSV and audited preparation | Acquisition period, representativeness, and label adjudication unknown | Document provenance and validate on a newer external corpus |
| Generalization | Fixed stratified URL-level split | Domains and templates may cross partitions | Domain-held-out and temporal grouped evaluation |
| Transformer | Frozen pinned URLBERT checkpoint | Upstream data overlap unknown | Audit model data provenance where possible |
| Hybrid contribution | Highest recorded metrics in this split | Components not isolated by complete ablation | Controlled component ablations and repeated grouped runs |
| Scores | Decision margins and heuristic points | Neither is a calibrated probability | Calibrate using a separate development set |
| Application | Local API, UI, database, and extension prototype | No auth; extension can fail open and navigation may start | Security review, user study, and navigation-timing redesign |
| Gemini/PDF | Optional structured explanation and saved-analysis PDF | Explanation faithfulness is not validated | Expert-rated faithfulness and user comprehension study |

# Chapter 10: Conclusion and Future Work

The next research stage should create a domain- and time-grouped external evaluation, document label provenance, check model-data overlap where possible, and report repeated grouped splits with uncertainty intervals. It should perform ablations that isolate structural, transformer, and fusion contributions; evaluate calibration and operating points on a development set; and test adversarially modified URLs. A prospective study should measure alert burden, false-positive costs, latency under concurrency, and fail-safe behavior. Any prevention redesign should explicitly address navigation timing and outage policy before claiming blocking. Further model training is outside the scope of this paper.

## 10.5 Conclusion

This study establishes a traceable comparison of seven URL classifiers on one fixed, stratified, URL-disjoint test split. The hybrid records the highest aggregate metrics among the evaluated configurations, with 0.98369 accuracy, 0.95095 phishing recall, 0.96315 phishing F1, and 0.99689 ROC-AUC. The result is limited to this cohort and does not establish statistical or domain-independent superiority. The paper records actual errors, compute costs, data decisions, model settings, and application constraints so that later work can test the findings under stronger temporal and domain separation. The deployed prototype provides local analysis and warnings, but does not fetch URLs or guarantee that a destination is blocked before loading.

## References

[1] A. K. Jain and B. B. Gupta, “A survey of phishing attack techniques, defence mechanisms and open research challenges,” *Enterprise Information Systems*, vol. 16, no. 4, pp. 527–565, 2022, doi: [10.1080/17517575.2021.1896786](https://doi.org/10.1080/17517575.2021.1896786).

[2] J. Ma, L. K. Saul, S. Savage, and G. M. Voelker, “Beyond blacklists: Learning to detect malicious web sites from suspicious URLs,” in *Proc. 15th ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining*, 2009, pp. 1245–1254, doi: [10.1145/1557019.1557153](https://doi.org/10.1145/1557019.1557153).

[3] H. Le, Q. Pham, D. Sahoo, and S. C. H. Hoi, “URLNet: Learning a URL representation with deep learning for malicious URL detection,” arXiv:1802.03162, 2018. [Online]. Available: https://arxiv.org/abs/1802.03162.

[4] G. Salton and C. Buckley, “Term-weighting approaches in automatic text retrieval,” *Information Processing & Management*, vol. 24, no. 5, pp. 513–523, 1988, doi: [10.1016/0306-4573(88)90021-0](https://doi.org/10.1016/0306-4573(88)90021-0).

[5] C. Cortes and V. Vapnik, “Support-vector networks,” *Machine Learning*, vol. 20, pp. 273–297, 1995, doi: [10.1007/BF00994018](https://doi.org/10.1007/BF00994018).

[6] A. Vaswani et al., “Attention is all you need,” in *Advances in Neural Information Processing Systems 30*, 2017. [Online]. Available: https://proceedings.neurips.cc/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html.

[7] J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, “BERT: Pre-training of deep bidirectional transformers for language understanding,” in *Proc. NAACL-HLT*, 2019, pp. 4171–4186, doi: [10.18653/v1/N19-1423](https://doi.org/10.18653/v1/N19-1423).

[8] J. Warner et al., “Smarter, better, faster, longer: A modern bidirectional encoder for fast, memory efficient, and long context finetuning,” in *Proc. 63rd Annual Meeting of the Association for Computational Linguistics*, 2025, pp. 2526–2547, doi: [10.18653/v1/2025.acl-long.127](https://doi.org/10.18653/v1/2025.acl-long.127).

[9] T. Tiwari, “Phishing Site URLs,” Kaggle dataset listing. [Online]. Available: https://www.kaggle.com/datasets/taruntiwarihp/phishing-site-urls. The listing is cited as a hosting record; it is not treated as evidence of the local file’s complete acquisition or labeling protocol.

[10] CrabInHoney, “urlbert-tiny-v6,” Hugging Face model card, revision `020744435b3be870dabb2bba0b41237bea69b84b`. [Online]. Available: https://huggingface.co/CrabInHoney/urlbert-tiny-v6. Model-card statements are attributed to the publisher and are not peer-reviewed claims.

[11] codejay411, “Phishing-Website-Detection-System,” GitHub repository. [Online]. Available: https://github.com/codejay411/Phishing-Website-Detection-System. Cited as the project’s reference implementation, not as an academic source.

## Appendix A. Experiment settings

| Setting | Recorded value |
|---|---|
| Seed | 42 |
| Split | Stratified 80/20 URL-level; fixed saved manifests |
| Training / test rows | 404,982 / 101,246 |
| Positive class | `bad` (phishing); negative `good` (legitimate) |
| Text vectorizer | Character TF-IDF, n-grams 3–5, 50,000 max features, min_df 2, sublinear TF, float32 |
| Structural block | 16 lexical URL features, definitions in `docs/URL_FEATURES.md` |
| URLBERT | `CrabInHoney/urlbert-tiny-v6`, pinned revision in Section 6.4, frozen encoder |
| Hybrid classifier | LinearSVC, C=1, dual=auto, max_iter=2000, tol=1e-3, seed=42 |
| Confusion order | Actual rows / predicted columns; `good`, then `bad` |

Per-model settings, library versions, split hashes, and result-file paths are also recorded in `results/experiment_metadata.json` and phase-specific metadata.

## Appendix B. Reproduction commands and notebook map

Run from the repository root after installing the phase-specific requirements and ensuring the source data and pinned checkpoint are present:

```powershell
python scripts/analyze_dataset.py
python -m pytest -q
python scripts/run_baseline_experiments.py
python scripts/run_url_feature_experiments.py
python scripts/run_transformer_experiments.py
python scripts/finalize_transformer_results.py
python scripts/run_hybrid_experiments.py
python scripts/run_final_model_comparison.py
python scripts/validate_research_notebooks.py
```

These commands reproduce or verify phases and may take substantial time; do not regenerate manifests when reproducing the reported final split. The organized notebooks are listed in `research_notebooks/README.md`. Two archival notebook copies are retained with code outputs cleared. Six new notebooks read verified data/result artifacts; training and expensive model actions are guarded. Standard scripts and saved metadata remain primary.

## Appendix C. Metric definitions

For `bad` as positive, TP is phishing correctly predicted `bad`; FN is phishing predicted `good`; FP is legitimate predicted `bad`; TN is legitimate predicted `good`. Precision = TP/(TP+FP); recall = TP/(TP+FN); F1 = 2·precision·recall/(precision+recall); accuracy = (TP+TN)/N; FPR = FP/(FP+TN); FNR = FN/(FN+TP). ROC-AUC measures ranking from model probabilities or continuous decision scores and does not imply calibrated probabilities.

## Appendix D. Research artifact inventory

- `docs/BASELINE_ANALYSIS.md`, `docs/EXPERIMENT_PROTOCOL.md`: reference baseline and data protocol.
- `docs/BASELINE_EXPERIMENT_RESULTS.md`, `docs/URL_FEATURE_EXPERIMENT_RESULTS.md`: traditional and structural results.
- `docs/TRANSFORMER_EXPERIMENT_RESULTS.md`, `docs/HYBRID_EXPERIMENT_RESULTS.md`: encoder and hybrid results.
- `docs/FINAL_MODEL_COMPARISON.md`: final comparison and error summaries.
- `src/data_preparation.py`, `src/baseline_models.py`, `src/url_features.py`, `src/transformer_model.py`, `src/hybrid_model.py`: preparation and model implementations.
- `results/`: split metadata, per-phase metrics, confusion matrices, sanitized errors, and experiment metadata. Large generated datasets and model caches are not embedded in notebooks.



