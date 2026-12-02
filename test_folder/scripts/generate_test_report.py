from __future__ import annotations
import csv,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]; OUT=ROOT/"test_folder"; R=OUT/"results"
def pct(v): return "N/A" if v is None else f"{v*100:.3f}%"
def fmt(v,n=4): return "N/A" if v is None else f"{v:.{n}f}"
def main():
 m=json.loads((R/"metrics.json").read_text()); d=json.loads((R/"dataset_manifest.json").read_text()); met=m["metrics"]
 lines=["# Automated model-only phishing URL evaluation","",
  f"**Generated:** {m['evaluation_started_utc']}  ",f"**Model:** {m['model_name']} ({m['model_version']})  ",
  f"**Checkpoint revision:** {m['checkpoint_revision']}","","## 1. Testing objective","",
  "Evaluate the existing application-integrated hybrid model on 3,000 URLs sampled from the saved held-out test partition. This is a benchmark within the source corpus, not independent external validation.","",
  "## 2. Existing model architecture","",
  "The manifest-verified Phase 5 model fuses character 3–5 gram TF-IDF, 16 lexical URL features, and a 16-dimensional seeded projection of frozen URLBERT embeddings, then applies LinearSVC. Positive signed margins map to phishing. Margins are not calibrated probabilities. Inference and preprocessing use the application's ModelService and local batch endpoint.","",
  "## 3. Dataset description and generation","",
  f"The source has {d['source_rows']:,} rows; the prepared cohort has {d['modeling_rows']:,}. The saved test partition has {d['test_rows']:,} rows ({d['test_class_distribution']['good']:,} good, {d['test_class_distribution']['bad']:,} bad). Samples were selected without replacement using seed {d['seed']}; URL strings were preserved.","",
  "| Dataset | Rows | good | bad |","|---|---:|---:|---:|",
  "| good_urls.csv | 1,000 | 1,000 | 0 |","| bad_urls.csv | 1,000 | 0 | 1,000 |","| mixed_urls.csv | 1,000 | 500 | 500 |","",
  "## 4. Data leakage assessment","",
  f"Source and saved manifests were reverified. Normalized URL-key overlap with training: {d['training_normalized_url_overlap']}; overlap between generated files: {d['overlap_between_evaluation_files']}. This is an internal held-out sample, not external validation. Domains and time are not separated.","",
  f"Source SHA-256: {d['source_sha256']}  ",f"Split manifest SHA-256: {d['split_manifest_sha256']}","","## 5. Testing environment and methodology","",
  f"Python {m['runtime']['python'].split()[0]}; NumPy {m['runtime']['numpy']}; SciPy {m['runtime']['scipy']}; scikit-learn {m['runtime']['scikit_learn']}; PyTorch {m['runtime']['torch']}; Transformers {m['runtime']['transformers']}; device {m['runtime']['device']}.",
  "", "The actual app batch route was called in chunks of 100 using an in-memory SQLite database. Model loading verified its manifest hashes. The Gemini key was pinned empty before imports and a forbidden-service stub was injected; only /api/predict/batch was used. Source, split, and model hashes were checked after testing. Submitted URLs were never fetched.",
  "", "Positive class is bad (phishing); negative is good (legitimate). ROC-AUC uses continuous decision margins. Confidence is left blank because no calibrated probability is available. Timing per URL is the batch's amortized processing time.",
  "", "## 6. Dataset results","",
  "| Dataset | Scored | Accuracy | Precision | Recall | F1 | Specificity | FPR | FNR | TPR | ROC-AUC | Avg ms/URL | Total s | URLs/s | TP | TN | FP | FN |",
  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
 for name in ("good_test_results.csv","bad_test_results.csv","mixed_test_results.csv","combined_test_results.csv"):
  x=met[name]; c=x.get("confusion_matrix",{})
  vals=[name,str(x.get("successfully_evaluated",0)),pct(x.get("accuracy")),pct(x.get("precision_phishing")),pct(x.get("recall_phishing")),pct(x.get("f1_phishing")),pct(x.get("specificity")),pct(x.get("false_positive_rate")),pct(x.get("false_negative_rate")),pct(x.get("true_positive_rate")),fmt(x.get("roc_auc"),6),fmt(x.get("average_model_processing_ms_per_url")),fmt(x.get("total_dataset_execution_seconds"),3),fmt(x.get("predictions_per_second"),2),str(c.get("true_positive",0)),str(c.get("true_negative",0)),str(c.get("false_positive",0)),str(c.get("false_negative",0))]
  lines.append("| "+" | ".join(vals)+" |")
 lines += ["","ROC-AUC is undefined for single-class good-only and bad-only datasets because no positive-negative pairs exist. Other metrics with an absent class or prediction denominator are N/A. Mixed and combined AUC use continuous scores, not hard labels.","","## 7. Batch analysis verification","","| Input file | Inputs | Requests | Predicted | Rejected/failed | Missing | Duplicate outputs | URL multiset match |","|---|---:|---:|---:|---:|---:|---:|---|"]
 for name,x in m["batch_checks"].items():
  lines.append(f"| {name} | {x['input_rows']} | {x['api_requests']} | {x['successfully_predicted']} | {x['rejected_or_failed']} | {x['missing_output_rows']} | {x['duplicate_output_rows']} | {x['input_output_url_multiset_matches']} |")
 lines += ["","The endpoint accepts at most 100 URLs per request, so each CSV used ten chunks. Failures are retained in result rows. The separate mixed edge-case batch observes whether invalid rows interrupt valid results.","","## 8. False-positive and false-negative analysis","",
  f"failed_predictions.csv contains {m['failed_prediction_rows']} incorrect, invalid, or unprocessable rows. False positives are good URLs predicted bad; false negatives are bad URLs predicted good. Per-row CSVs retain URL, actual/predicted labels, raw score, timing, error, and extracted characteristics. No weights or thresholds were changed.",
  "", "Possible explanations are descriptive hypotheses: benign syntax can resemble learned phishing patterns, and phishing strings can resemble legitimate patterns. URL-only analysis supplies no content, DNS, WHOIS, TLS, redirect, or reputation evidence.","",
  "## 9. Edge-case testing","","| Case | Accepted | Result or validation response |","|---|---|---|"]
 with (R/"edge_case_results.csv").open(encoding="utf-8",newline="") as f:
  for x in csv.DictReader(f):
   detail=x["Predicted_Label"] or x["Error_Message"] or f"HTTP {x['HTTP_Status']}"
   lines.append(f"| {x['Test_Case']} | {x['Accepted']} | {detail.replace('|','/')} |")
 lines += ["","Synthetic edge cases are not part of the 3,000 dataset metrics. They cover empty and whitespace inputs, bare host, HTTP, HTTPS, documentation IP, long URL (within 4,096 characters), query, multiple subdomains, Unicode path, malformed URL, duplicate URL, unsupported JSON type, empty batch, and missing batch field. Edge inputs have no ground-truth label.",
  "","## 10. Execution time and throughput","",f"One-time verified model load: {m['model_load_seconds']:.3f} seconds. Dataset throughput excludes model load and includes local API/serialization overhead. Per-URL processing time is amortized from a batch, not an individually timed request.",
  "","## 11. Limitations","","- Same source corpus as model development; this is not external validation.",
  "- Random URL split does not establish domain, campaign, template, or temporal separation.",
  "- Dataset freshness, representativeness, and label adjudication are uncertain.",
  "- Upstream URLBERT data overlap cannot be ruled out.",
  "- SVM margins are not probabilities; threshold tuning was not performed.",
  "- URL-only prediction does not inspect page content or network-level signals.",
  "- Synthetic edge cases have no truth labels and are excluded from metrics.",
  "- Gemini and other generative APIs were not called; no URL was visited.",
  "","## 12. Conclusion","","This run evaluates the manifest-verified application model on the saved test-partition samples. Results are limited to this corpus and cannot be generalized as external, domain-independent, or future phishing accuracy. CSVs, metrics, confusion matrices, edge observations, and logs preserve the observed run.",
  "","## Reproduction commands","","~~~powershell",
  "python test_folder/scripts/generate_test_datasets.py","python test_folder/scripts/run_model_tests.py","python test_folder/scripts/generate_test_report.py",
  "~~~","","See test_folder/README.md for the protocol and output inventory.",""]
 (OUT/"test_report.md").write_text("\n".join(lines),encoding="utf-8")
if __name__=="__main__": main()
