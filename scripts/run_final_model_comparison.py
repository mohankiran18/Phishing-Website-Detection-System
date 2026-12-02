"""Build the seven-model table and sanitized Phase 5 robustness/error analysis."""
import csv,json,sys,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from urllib.parse import urlsplit
from src.baseline_models import verify_prepared_split
from src.data_preparation import normalize_url_for_dedup

def rows(path):
 with open(path,encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def scalar(row,*keys):
 for k in keys:
  if k in row and row[k] not in ("",None):
   try:return float(row[k])
   except ValueError:pass
 return None
def main():
 v=verify_prepared_split("Dataset/phishing_site_urls.csv","data/splits")
 for meta_path in ("results/experiment_metadata.json","results/url_feature_experiment_metadata.json","results/transformer_metadata.json","results/hybrid_metadata.json"):
  meta=json.loads(Path(meta_path).read_text(encoding="utf-8"))
  if meta.get("split_manifest_sha256")!=v["manifest_sha256"] or meta.get("source_sha256")!=v["source_sha256"]: raise ValueError(f"Incomparable split or source in {meta_path}")
 base=rows("results/baseline_results.csv"); feat=rows("results/url_feature_results.csv"); tr=rows("results/transformer_results.csv"); hy=rows("results/hybrid_results.csv")
 wanted=[("logistic_regression",base,"logistic_regression"),("multinomial_naive_bayes",base,"multinomial_naive_bayes"),("linear_svm",base,"linear_svm"),("structural_features_linear_svm",feat,"structural_features_linear_svm"),("combined_char_tfidf_structural_linear_svm",feat,"combined_char_tfidf_structural_linear_svm"),("frozen_urlbert_tiny_v6",tr,"frozen_urlbert_tiny_v6"),("char_tfidf_structural_urlbert_embedding_linear_svm",hy,"char_tfidf_structural_urlbert_embedding_linear_svm")]
 output=[]
 for name,source,key in wanted:
  found=next((r for r in source if r.get("model")==key),None)
  if found is None:continue
  output.append({"model":name,"accuracy":scalar(found,"accuracy"),"precision_bad":scalar(found,"precision_bad"),"recall_bad":scalar(found,"recall_bad"),"f1_bad":scalar(found,"f1_bad"),"roc_auc":scalar(found,"roc_auc"),"inference_latency_ms_per_url":scalar(found,"single_url_median_ms","single_url_latency_median_ms","inference_batch_mean_ms_per_url","batch_mean_ms_per_url","batch_inference_ms_per_url"),"inference_latency_method":("single URL median" if ("single_url_median_ms" in found or "single_url_latency_median_ms" in found) else "historical batch mean, includes shared preprocessing"),"model_size_bytes":scalar(found,"model_size_bytes")})
 if len(output)!=7: raise RuntimeError(f"Expected all seven model rows, found {len(output)}; check completed experiment files")
 with open("results/final_model_comparison.csv","w",encoding="utf-8",newline="") as f:
  w=csv.DictWriter(f,fieldnames=list(output[0]) if output else ["model"]);w.writeheader();w.writerows(output)
 # Sanitized robustness/error reports: no plaintext URL leaves memory.
 train=v["train_urls"]; test=v["test_urls"]; threshold=float(np.percentile([len(x) for x in train],95)); brands=("paypal","microsoft","google","apple","amazon","facebook","bank")
 def flags(url):
  try:p=urlsplit(url if "://" in url else "//"+url);host=(p.hostname or "").lower(); path=p.path
  except Exception:host="";path=""
  labels=host.split(".") if host else []; brand=any(b in host for b in brands) and not any(host.endswith(b+suffix) for b in brands for suffix in (".com",".net",".org",".co.uk"))
  try:import ipaddress; is_ip=bool(host and ipaddress.ip_address(host))
  except ValueError:is_ip=False
  return {"long_train_p95":len(url)>=threshold,"ip_literal":is_ip,"suspicious_subdomains_approx":max(0,len(labels)-2)>=3,"deep_path":sum(bool(x) for x in path.split("/"))>=5,"percent_encoded":("%" in url),"misleading_brand_string_heuristic":brand}
 summary={"long_url_threshold_train_95th_percentile_chars":threshold,"groups":{},"limitations":"Heuristic URL groups; random URL split; no domain-held-out claim."}; outdir=Path("results/error_analysis");outdir.mkdir(parents=True,exist_ok=True)
 for model,predfile in (("transformer","results/transformer_predictions.csv"),("hybrid","results/hybrid_predictions.csv")):
  predictions=rows(predfile); errs=[]; groups={}
  for r in predictions:
   i=int(r["test_index"]); actual=int(r["actual"]); pred=int(r["predicted"]); u=test[i]; fs=flags(u); score=float(r["decision_score"]); key=hashlib.sha256((normalize_url_for_dedup(u) or u.strip().lower()).encode("utf-8")).hexdigest()
   if actual!=pred:errs.append({"test_index":i,"normalized_url_sha256":key,"actual_bad":actual,"predicted_bad":pred,"error":"false_negative" if actual==1 else "false_positive",**fs})
   for group,active in fs.items():
    if active:groups.setdefault(group,[0,0,0,0]); g=groups[group];g[0]+=1;g[1]+=int(actual==pred);g[2]+=int(actual==1 and pred==0);g[3]+=int(actual==0 and pred==1)
  if predictions:
   with (outdir/(model+"_errors.csv")).open("w",encoding="utf-8",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(errs[0]) if errs else ["test_index","normalized_url_sha256","actual_bad","predicted_bad","error"]);w.writeheader();w.writerows(errs)
   summary["groups"][model]={k:{"rows":v[0],"accuracy":v[1]/v[0],"false_negatives":v[2],"false_positives":v[3]} for k,v in groups.items()}
   summary[model+"_error_counts"]={"false_negatives":sum(x["error"]=="false_negative" for x in errs),"false_positives":sum(x["error"]=="false_positive" for x in errs)}
 summary["transformer_hybrid_disagreement_count"]=sum(int(a["predicted"]!=b["predicted"]) for a,b in zip(rows("results/transformer_predictions.csv"),rows("results/hybrid_predictions.csv")))
 (outdir/"robustness_summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
 print(json.dumps({"comparison_rows":len(output),"error_analysis":str(outdir)},indent=2))
if __name__=="__main__":main()
