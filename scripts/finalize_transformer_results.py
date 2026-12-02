"""Recompute Phase 5 transformer head metrics/timings from the completed cache."""
import csv,json,sys,time,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np, sklearn, scipy, torch, transformers
from scipy.special import expit
from src.baseline_models import verify_prepared_split,evaluate_predictions,_peak_working_set
from src.transformer_model import TransformerURLDetector
from types import SimpleNamespace

def main():
 v=verify_prepared_split("Dataset/phishing_site_urls.csv","data/splits"); cache=Path("results/transformer_cache"); Xtr=np.load(cache/"train_embeddings.npy",mmap_mode="r"); Xte=np.load(cache/"test_embeddings.npy",mmap_mode="r");
 if Xtr.shape!=(len(v["y_train"]),256) or Xte.shape!=(len(v["y_test"]),256): raise ValueError("Transformer cache shape mismatch")
 detector=TransformerURLDetector(seed=42,encoder=SimpleNamespace(max_length=256))
 t=time.perf_counter(); detector.fit_embeddings(Xtr,v["y_train"],epochs=5,batch_size=4096); head_s=time.perf_counter()-t
 t=time.perf_counter(); scores=detector.decision_from_embeddings(Xte); score_s=time.perf_counter()-t; pred=(scores>=0).astype(np.uint8); metrics=evaluate_predictions(v["y_test"],pred,scores); cm=metrics["confusion_matrix"]; metrics["false_positive_rate"]=cm[0][1]/sum(cm[0]); metrics["false_negative_rate"]=cm[1][0]/sum(cm[1])
 out=Path("results"); np.savez_compressed(out/"transformer_head.npz",coef=detector.head.coef_,intercept=detector.head.intercept_,mean=detector.scaler.mean_,scale=detector.scaler.scale_)
 with (out/"transformer_predictions.csv").open("w",newline="",encoding="utf-8") as f:
  w=csv.writer(f);w.writerow(["test_index","actual","predicted","decision_score","uncalibrated_sigmoid_score"]);w.writerows((i,int(y),int(p),float(s),float(q)) for i,(y,p,s,q) in enumerate(zip(v["y_test"],pred,scores,expit(scores))))
 np.savetxt(out/"confusion_matrices/phase5_transformer.csv",metrics["confusion_matrix"],delimiter=",",fmt="%d",header="good,bad",comments="")
 with (out/"transformer_results.csv").open(encoding="utf-8",newline="") as f:row=next(csv.DictReader(f))
 meta_path=out/"transformer_metadata.json"; meta=json.loads(meta_path.read_text(encoding="utf-8")); reused=int(meta.get("reused_cache_prefix_rows",{}).get("train_embeddings.npy",0))
 train_current=row.get("train_embedding_seconds_this_invocation",row.get("embedding_train_seconds","")); row.pop("embedding_train_seconds",None)
 row.update({"accuracy":metrics["accuracy"],"precision_bad":metrics["precision_bad"],"recall_bad":metrics["recall_bad"],"f1_bad":metrics["f1_bad"],"roc_auc":metrics["roc_auc"],"head_train_seconds":head_s,"batch_inference_ms_per_url":1000*(float(row["embedding_test_seconds"])+score_s)/len(pred),"train_embedding_seconds_this_invocation":train_current,"reused_train_embedding_rows":reused,"train_embedding_seconds_total_exact":""})
 with (out/"transformer_results.csv").open("w",encoding="utf-8",newline="") as f:w=csv.DictWriter(f,fieldnames=row);w.writeheader();w.writerow(row)
 path=meta_path; meta=json.loads(path.read_text(encoding="utf-8"));meta["head_parameters"]=detector.head.get_params(deep=False);meta["scaler_parameters"]=detector.scaler.get_params(deep=False);meta["positive_class"]="bad (phishing), integer 1";meta["negative_class"]="good (legitimate), integer 0";meta["threshold_tuning_on_test"]=False;meta["prediction_sha256"]=hashlib.sha256((out/"transformer_predictions.csv").read_bytes()).hexdigest();meta["metrics_from_test_predictions"]=metrics;meta["training_seconds"]={"train_embedding_extraction_this_invocation":float(row["train_embedding_seconds_this_invocation"]),"reused_train_embedding_rows":reused,"total_train_embedding_extraction_seconds":None,"classification_head":head_s,"note":"The initial partial extraction attempt stopped on surrounding-whitespace input before recording elapsed time; exact total train-embedding wall time is unavailable."};meta["batch_inference"]={"test_embedding_extraction_seconds":float(row["embedding_test_seconds"]),"head_scoring_seconds":score_s,"total_seconds":float(row["embedding_test_seconds"])+score_s,"mean_ms_per_url":float(row["batch_inference_ms_per_url"])};meta["embedding_cache"]={"train_shape":list(Xtr.shape),"test_shape":list(Xte.shape),"dtype":str(Xtr.dtype),"fit_split":"train embeddings head only"};meta["runtime"].update({"scikit_learn":sklearn.__version__,"scipy":scipy.__version__,"torch":torch.__version__,"transformers":transformers.__version__});meta["peak_working_set_bytes"]=max(meta.get("peak_working_set_bytes") or 0,_peak_working_set() or 0);path.write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8");print(json.dumps({"metrics":metrics,"head_seconds":head_s,"score_seconds":score_s},indent=2))
if __name__=="__main__":main()
