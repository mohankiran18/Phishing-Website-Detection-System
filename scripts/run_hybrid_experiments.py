"""Train and evaluate direct sparse/dense URL feature fusion on the fixed split."""
import csv,json,sys,time,platform,sklearn,scipy,torch,transformers,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy import sparse
from sklearn.preprocessing import StandardScaler
from sklearn.random_projection import GaussianRandomProjection
from sklearn.svm import LinearSVC
from src.baseline_models import verify_prepared_split,evaluate_predictions,_peak_working_set,default_vectorizer
from src.url_features import extract_feature_array
from src.transformer_model import URLBERTEncoder

def main():
 v=verify_prepared_split("Dataset/phishing_site_urls.csv","data/splits"); cache=Path("results/transformer_cache"); tm=json.loads(Path("results/transformer_metadata.json").read_text(encoding="utf-8"));
 if tm.get("source_sha256")!=v["source_sha256"] or tm.get("split_manifest_sha256")!=v["manifest_sha256"] or tm.get("train_row_ids_sha256")!=v["train_row_ids_sha256"] or tm.get("test_row_ids_sha256")!=v["test_row_ids_sha256"]: raise ValueError("Transformer cache metadata does not match verified split")
 Xtr=np.load(cache/"train_embeddings.npy",mmap_mode="r"); Xte=np.load(cache/"test_embeddings.npy",mmap_mode="r");
 if Xtr.shape!=(len(v["y_train"]),256) or Xte.shape!=(len(v["y_test"]),256): raise ValueError("Transformer embedding cache shape mismatch")
 urls=v["train_urls"]; test=v["test_urls"]; out=Path("results"); seed=42
 tprep=time.perf_counter(); vec=default_vectorizer(); A=vec.fit_transform(urls); ssc=StandardScaler().fit(extract_feature_array(urls)); proj=GaussianRandomProjection(n_components=16,random_state=seed); proj.fit(np.zeros((2,Xtr.shape[1]),dtype=np.float32)); esc=StandardScaler().fit(proj.transform(Xtr)); S=ssc.transform(extract_feature_array(urls)).astype(np.float32); E=esc.transform(proj.transform(Xtr)).astype(np.float32); X=sparse.hstack((A,sparse.csr_matrix(np.hstack((S,E)))),format="csr",dtype=np.float32); del A,S,E; train_transform_s=time.perf_counter()-tprep
 model=LinearSVC(C=1.0,dual="auto",max_iter=2000,tol=1e-3,random_state=seed); t=time.perf_counter(); model.fit(X,v["y_train"]); fit_s=time.perf_counter()-t; del X
 # Measure independent held-out feature preparation, including the cached frozen transformer representation.
 tprep=time.perf_counter(); B=vec.transform(test); T=ssc.transform(extract_feature_array(test)).astype(np.float32); F=esc.transform(proj.transform(Xte)).astype(np.float32); Xt=sparse.hstack((B,sparse.csr_matrix(np.hstack((T,F)))),format="csr",dtype=np.float32); del B,T,F; test_transform_s=time.perf_counter()-tprep
 ti=time.perf_counter(); scores=model.decision_function(Xt); score_s=time.perf_counter()-ti; pred=(scores>=0).astype(np.uint8); metrics=evaluate_predictions(v["y_test"],pred,scores); cm=metrics["confusion_matrix"]; metrics["false_positive_rate"]=cm[0][1]/sum(cm[0]); metrics["false_negative_rate"]=cm[1][0]/sum(cm[1]); del Xt
 (out/"confusion_matrices").mkdir(exist_ok=True); np.savetxt(out/"confusion_matrices/phase5_hybrid.csv",metrics["confusion_matrix"],delimiter=",",fmt="%d",header="good,bad",comments="")
 with (out/"hybrid_predictions.csv").open("w",newline="",encoding="utf-8") as f:
  w=csv.writer(f);w.writerow(["test_index","actual","predicted","decision_score"]);w.writerows((i,int(y),int(p),float(s)) for i,(y,p,s) in enumerate(zip(v["y_test"],pred,scores)))
 artifact=out/"hybrid_artifact.joblib"
 import joblib; joblib.dump({"vectorizer":vec,"structural_scaler":ssc,"embedding_scaler":esc,"projection":proj,"classifier":model},artifact,compress=3); artifact_bytes=artifact.stat().st_size; checkpoint_bytes=sum(f.stat().st_size for f in Path("models/transformer/urlbert_tiny_v6").rglob("*") if f.is_file()); size=artifact_bytes+checkpoint_bytes
 # End-to-end single URL latency, with warmup and a fixed first-50 test sample.
 enc=URLBERTEncoder(); enc.encode(test[:2],16); lat=[]
 for u in test[:50]:
  lt=time.perf_counter(); one=enc.encode([u],1); tf=vec.transform([u]); sf=ssc.transform(extract_feature_array([u])); ef=esc.transform(proj.transform(one)); xf=sparse.hstack((tf,sparse.csr_matrix(np.hstack((sf,ef)))),format="csr",dtype=np.float32); model.decision_function(xf); lat.append((time.perf_counter()-lt)*1000)
 inference_total_s=float(json.loads((out/"transformer_metadata.json").read_text(encoding="utf-8"))["embedding_seconds"]["test"])+test_transform_s+score_s
 row={"model":"char_tfidf_structural_urlbert_embedding_linear_svm","accuracy":metrics["accuracy"],"precision_bad":metrics["precision_bad"],"recall_bad":metrics["recall_bad"],"f1_bad":metrics["f1_bad"],"roc_auc":metrics["roc_auc"],"false_positive_rate":metrics["false_positive_rate"],"false_negative_rate":metrics["false_negative_rate"],"training_feature_fit_transform_seconds":train_transform_s,"training_seconds":fit_s,"test_feature_transform_seconds":test_transform_s,"classifier_score_seconds":score_s,"batch_inference_ms_per_url":1000*inference_total_s/len(pred),"single_url_latency_median_ms":float(np.median(lat)),"single_url_latency_p95_ms":float(np.percentile(lat,95)),"model_size_bytes":size,"fusion_artifact_bytes":artifact_bytes,"encoder_checkpoint_directory_bytes":checkpoint_bytes,"score_method":"LinearSVC decision_function"}
 with (out/"hybrid_results.csv").open("w",newline="",encoding="utf-8") as f:w=csv.DictWriter(f,fieldnames=row);w.writeheader();w.writerow(row)
 meta={"seed":seed,"encoder_checkpoint":"CrabInHoney/urlbert-tiny-v6","checkpoint_revision":"020744435b3be870dabb2bba0b41237bea69b84b","encoder_frozen":True,"positive_class":"bad (phishing), integer 1","negative_class":"good (legitimate), integer 0","threshold_tuning_on_test":False,"runtime":{"python":sys.version,"platform":platform.platform(),"numpy":np.__version__,"scipy":scipy.__version__,"scikit_learn":sklearn.__version__,"torch":torch.__version__,"transformers":transformers.__version__},"features":{"character_tfidf_fit":"train only","structural_scaler_fit":"train only","embedding_scaler_fit":"train only","embedding":"frozen URLBERT CLS + masked mean, 256 dimensions","projection":"seeded GaussianRandomProjection, 16 dimensions, label-independent"},"fusion":"sparse CSR direct concatenation; 16 structural and 16 projected embedding dimensions","vectorizer":vec.get_params(),"classifier":model.get_params(deep=False),"metrics_from_test_predictions":metrics,"model_size_bytes":size,"fusion_artifact_bytes":artifact_bytes,"encoder_checkpoint_directory_bytes":checkpoint_bytes,"single_url_latency_ms":{"median":row["single_url_latency_median_ms"],"p95":row["single_url_latency_p95_ms"]},"batch_inference_seconds":{"cached_transformer_test_embedding":inference_total_s-test_transform_s-score_s,"test_feature_transform":test_transform_s,"classifier_score":score_s,"total":inference_total_s},"source_sha256":v["source_sha256"],"split_manifest_sha256":v["manifest_sha256"],"train_row_ids_sha256":v["train_row_ids_sha256"],"test_row_ids_sha256":v["test_row_ids_sha256"],"peak_working_set_bytes":_peak_working_set(),"prediction_sha256":hashlib.sha256((out/"hybrid_predictions.csv").read_bytes()).hexdigest()}
 (out/"hybrid_metadata.json").write_text(json.dumps(meta,indent=2,default=str)+"\n",encoding="utf-8");print(json.dumps(row,indent=2))
if __name__=="__main__":main()
