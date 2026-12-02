"""Train/evaluate frozen URLBERT with train-only embeddings and a linear head."""
import csv,json,sys,time,hashlib,platform,os,statistics
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from sklearn.metrics import confusion_matrix,roc_auc_score
from scipy.special import expit
from src.data_preparation import normalize_url_for_dedup
from src.baseline_models import verify_prepared_split,evaluate_predictions,_peak_working_set
from src.transformer_model import URLBERTEncoder,TransformerURLDetector

def main():
 v=verify_prepared_split("Dataset/phishing_site_urls.csv","data/splits"); seed=42; out=Path("results"); cache=out/"transformer_cache"; cache.mkdir(parents=True,exist_ok=True)
 enc=URLBERTEncoder(); detector=TransformerURLDetector(seed=seed,encoder=enc)
 reuse={}
 def extract(urls,path):
  path=Path(path); t=time.perf_counter()
  if path.exists():
   mm=np.load(path,mmap_mode="r+")
   if mm.shape!=(len(urls),enc.dimension): raise ValueError("Existing embedding cache shape does not match the verified split")
   done=0
   for i in range(0,len(urls),16):
    if not np.all(np.any(mm[i:min(i+16,len(urls))]!=0,axis=1)): break
    done=min(i+16,len(urls))
  else:
   mm=np.lib.format.open_memmap(path,mode="w+",dtype=np.float32,shape=(len(urls),enc.dimension)); done=0
  reuse[path.name]=done
  for i in range(done,len(urls),16): mm[i:i+16]=enc.encode(urls[i:i+16],16,allow_source_strings=True)
  mm.flush(); return time.perf_counter()-t
 t=time.perf_counter(); train_s=extract(v["train_urls"],cache/"train_embeddings.npy"); test_s=extract(v["test_urls"],cache/"test_embeddings.npy")
 Xtr=np.load(cache/"train_embeddings.npy",mmap_mode="r"); Xte=np.load(cache/"test_embeddings.npy",mmap_mode="r"); detector.fit_embeddings(Xtr,v["y_train"],epochs=5,batch_size=4096)
 scores=detector.decision_from_embeddings(Xte); pred=(scores>=0).astype(np.uint8); pseudo_prob=expit(scores); metrics=evaluate_predictions(v["y_test"],pred,scores)
 (out/"confusion_matrices").mkdir(exist_ok=True); np.savetxt(out/"confusion_matrices"/"phase5_transformer.csv",metrics["confusion_matrix"],delimiter=",",fmt="%d",header="good,bad",comments="")
 np.savez_compressed(out/"transformer_head.npz",coef=detector.head.coef_,intercept=detector.head.intercept_,mean=detector.scaler.mean_,scale=detector.scaler.scale_)
 with (out/"transformer_predictions.csv").open("w",newline="",encoding="utf-8") as f:
  w=csv.writer(f);w.writerow(["test_index","actual","predicted","decision_score","uncalibrated_sigmoid_score"]);w.writerows((i,int(y),int(p),float(s),float(q)) for i,(y,p,s,q) in enumerate(zip(v["y_test"],pred,scores,pseudo_prob)))
 row={"model":"frozen_urlbert_tiny_v6","accuracy":metrics["accuracy"],"precision_bad":metrics["precision_bad"],"recall_bad":metrics["recall_bad"],"f1_bad":metrics["f1_bad"],"roc_auc":metrics["roc_auc"],"false_positive_rate":metrics["confusion_matrix"][0][1]/sum(metrics["confusion_matrix"][0]),"false_negative_rate":metrics["confusion_matrix"][1][0]/sum(metrics["confusion_matrix"][1]),"embedding_train_seconds":train_s,"embedding_test_seconds":test_s,"head_train_seconds":time.perf_counter()-t-train_s-test_s,"batch_inference_ms_per_url":1000*(test_s+time.perf_counter()-t-train_s-test_s)/len(pred),"score_method":"linear head decision score"}
 # End-to-end latency on 50 fixed test URLs after warmup.
 sample=v["test_urls"][:50]; enc.encode(sample[:2],16); lat=[]
 for u in sample:
  tlat=time.perf_counter(); z=enc.encode([u],1); detector.decision_from_embeddings(z); lat.append((time.perf_counter()-tlat)*1000)
 row["single_url_latency_median_ms"]=float(np.median(lat)); row["single_url_latency_p95_ms"]=float(np.percentile(lat,95))
 model_bytes=sum(q.stat().st_size for q in Path("models/transformer/urlbert_tiny_v6").rglob("*") if q.is_file())+(out/"transformer_head.npz").stat().st_size
 row["model_size_bytes"]=model_bytes
 with (out/"transformer_results.csv").open("w",newline="",encoding="utf-8") as f:w=csv.DictWriter(f,fieldnames=row);w.writeheader();w.writerow(row)
 meta={"model":"CrabInHoney/urlbert-tiny-v6","checkpoint_revision":"020744435b3be870dabb2bba0b41237bea69b84b","seed":seed,"max_length":256,"pooling":"CLS + masked mean, concatenated","encoder_frozen":True,"head":"StandardScaler + SGDClassifier(log_loss, alpha=1e-4, average=True), five shuffled epochs; trained on train embeddings only","metrics_from_test_predictions":metrics,"train_rows":len(v["y_train"]),"test_rows":len(v["y_test"]),"split_manifest_sha256":v["manifest_sha256"],"source_sha256":v["source_sha256"],"train_row_ids_sha256":v["train_row_ids_sha256"],"test_row_ids_sha256":v["test_row_ids_sha256"],"embedding_seconds":{"train":train_s,"test":test_s},"reused_cache_prefix_rows":reuse,"peak_working_set_bytes":_peak_working_set(),"model_size_bytes":model_bytes,"single_url_latency_ms":{"median":row["single_url_latency_median_ms"],"p95":row["single_url_latency_p95_ms"]},"cuda_peak_allocated_bytes":__import__("torch").cuda.max_memory_allocated() if __import__("torch").cuda.is_available() else None,"runtime":{"python":sys.version,"numpy":np.__version__},"prediction_file":"results/transformer_predictions.csv"}
 (out/"transformer_metadata.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8");print(json.dumps(row,indent=2))
if __name__=="__main__":main()

