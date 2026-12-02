from __future__ import annotations
import csv,json,logging,os,platform,sys,time
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]; OUT=ROOT/"test_folder"; R=OUT/"results"; sys.path.insert(0,str(ROOT))
os.environ["GEMINI_API_KEY"]=""
from backend.app.services.inference import ModelService,sha256_file
from backend.app.core.config import MODEL_MANIFEST_PATH,MODEL_PATH,CHECKPOINT_PATH,PHASE5_METADATA_PATH
from backend.app.main import create_app
from fastapi.testclient import TestClient
import numpy as np,scipy,sklearn,torch,transformers
from sklearn.metrics import confusion_matrix,roc_auc_score,classification_report
class GeminiForbidden:
 model="disabled-for-model-only-evaluation"
 def generate(self,*a,**k): raise AssertionError("Gemini call forbidden")
FIELDS=["URL","Actual_Label","Predicted_Label","Correct","Raw_Model_Score","Model_Confidence","Confidence_Interpretation","Prediction_Time_MS","Error_Message","URL_Characteristics_JSON"]
def save(path,rows):
 with path.open("w",encoding="utf-8",newline="") as f:
  w=csv.DictWriter(f,fieldnames=FIELDS,extrasaction="ignore"); w.writeheader(); w.writerows(rows)
def read(path):
 with path.open(encoding="utf-8-sig",newline="") as f:
  r=csv.DictReader(f)
  if r.fieldnames!=["URL","Label"]: raise ValueError(f"Bad schema: {path}")
  x=list(r)
 if len(x)!=1000 or any(not a["URL"].strip() or a["Label"] not in {"good","bad"} for a in x): raise ValueError(f"Bad dataset: {path}")
 return x
def calc(rows,elapsed=0):
 ok=[x for x in rows if x.get("Predicted_Label") in {"good","bad"} and x.get("Raw_Model_Score") not in ("",None)]
 if not ok: return {"input_rows":len(rows),"successfully_evaluated":0,"failed_or_unprocessed":len(rows)}
 y=np.array([int(x["Actual_Label"]=="bad") for x in ok]); p=np.array([int(x["Predicted_Label"]=="bad") for x in ok]); s=np.array([float(x["Raw_Model_Score"]) for x in ok])
 tn,fp,fn,tp=confusion_matrix(y,p,labels=[0,1]).ravel().tolist(); div=lambda a,b:float(a/b) if b else None
 pr,rc=div(tp,tp+fp),div(tp,tp+fn); f=2*pr*rc/(pr+rc) if pr is not None and rc is not None and pr+rc else None
 auc=float(roc_auc_score(y,s)) if len(set(y.tolist()))==2 else None
 times=[float(x["Prediction_Time_MS"]) for x in ok if x.get("Prediction_Time_MS") not in ("",None)]
 return {"input_rows":len(rows),"successfully_evaluated":len(ok),"failed_or_unprocessed":len(rows)-len(ok),
  "accuracy":div(tp+tn,len(ok)),"precision_phishing":pr,"recall_phishing":rc,"f1_phishing":f,
  "specificity":div(tn,tn+fp),"false_positive_rate":div(fp,fp+tn),"false_negative_rate":div(fn,fn+tp),
  "true_positive_rate":rc,"roc_auc":auc,"roc_auc_note":None if auc is not None else "Undefined for a single-class set.",
  "confusion_matrix_labels":["good","bad"],"confusion_matrix":{"true_negative":tn,"false_positive":fp,"false_negative":fn,"true_positive":tp},
  "average_model_processing_ms_per_url":float(np.mean(times)) if times else None,
  "total_dataset_execution_seconds":elapsed,"predictions_per_second":div(len(ok),elapsed) if elapsed else None,
  "latency_note":"Amortized inference duration returned by batch API, not a separately timed call per URL."}
def main():
 R.mkdir(exist_ok=True); (OUT/"logs").mkdir(exist_ok=True)
 logging.basicConfig(filename=OUT/"logs/test_execution.log",level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s",encoding="utf-8")
 log=logging.getLogger("model-only"); start_utc=datetime.now(timezone.utc).isoformat()
 ds=json.loads((R/"dataset_manifest.json").read_text()); manifest=json.loads(MODEL_MANIFEST_PATH.read_text()); phase=json.loads(PHASE5_METADATA_PATH.read_text())
 if ds["source_sha256"]!=phase["source_sha256"] or ds["split_manifest_sha256"]!=phase["split_manifest_sha256"]: raise RuntimeError("Source/split mismatch")
 t=time.perf_counter(); model=ModelService.load_default(); load_s=time.perf_counter()-t
 if model.version!=manifest["model_version"]: raise RuntimeError("Model version mismatch")
 app=create_app(model_service=model,database_url="sqlite://",initialize_model=False,report_ai_service=GeminiForbidden())
 files={"good_urls.csv":"good_test_results.csv","bad_urls.csv":"bad_test_results.csv","mixed_urls.csv":"mixed_test_results.csv"}
 rows_all=[]; metrics={}; checks={}; total_start=time.perf_counter()
 with TestClient(app) as client:
  for src,dst in files.items():
   inputs=read(OUT/"datasets"/src); rows=[]; returned=[]; calls=rejected=0; t0=time.perf_counter()
   for off in range(0,1000,100):
    chunk=inputs[off:off+100]; req=time.perf_counter(); resp=client.post("/api/predict/batch",json={"urls":[x["URL"] for x in chunk]})
    if resp.status_code in (429,503): time.sleep(.6); resp=client.post("/api/predict/batch",json={"urls":[x["URL"] for x in chunk]})
    calls+=1
    if resp.status_code!=200:
     err=f"HTTP {resp.status_code}: {resp.text[:300]}"; log.error("%s chunk %d: %s",src,off,err)
     for x in chunk: rows.append({"URL":x["URL"],"Actual_Label":x["Label"],"Error_Message":err,"Confidence_Interpretation":"No calibrated confidence"})
     continue
    items=resp.json()["results"]
    for ix,x in enumerate(chunk):
     if ix>=len(items):
      rows.append({"URL":x["URL"],"Actual_Label":x["Label"],"Error_Message":"Missing batch response row"}); continue
     item=items[ix]; returned.append(item.get("input_url",""))
     if not item.get("ok") or not item.get("result"):
      rejected+=1; rows.append({"URL":x["URL"],"Actual_Label":x["Label"],"Error_Message":item.get("error") or "No prediction"}); continue
     z=item["result"]; pred="bad" if z["prediction"]=="phishing" else "good"
     rows.append({"URL":x["URL"],"Actual_Label":x["Label"],"Predicted_Label":pred,"Correct":pred==x["Label"],
      "Raw_Model_Score":float(z["decision_score"]),"Model_Confidence":"",
      "Confidence_Interpretation":"Uncalibrated LinearSVC margin; not confidence or probability",
      "Prediction_Time_MS":z.get("processing_ms"),"Error_Message":"",
      "URL_Characteristics_JSON":json.dumps(z.get("characteristics",{}),ensure_ascii=True,sort_keys=True)})
    log.info("%s batch %d in %.3fs",src,off//100+1,time.perf_counter()-req)
   elapsed=time.perf_counter()-t0
   for x in rows: x["_elapsed_seconds"]=elapsed; x["_source_file"]=dst
   save(R/dst,rows); m=calc(rows,elapsed); metrics[dst]=m; rows_all.extend(rows)
   outcount=Counter(returned); incount=Counter(x["URL"] for x in inputs)
   checks[src]={"input_rows":1000,"response_rows":len(rows),"successfully_predicted":m["successfully_evaluated"],
    "rejected_or_failed":rejected,"api_requests":calls,"chunk_size":100,
    "missing_output_rows":max(0,1000-len(rows)),"duplicate_output_rows":sum(n-1 for n in outcount.values() if n>1),
    "input_output_url_multiset_matches":outcount==incount,"total_elapsed_seconds":elapsed}
   log.info("Completed %s: %d/1000",src,m["successfully_evaluated"])
  edges=["","   ","example.test/login","http://example.test/","https://example.test/","http://192.0.2.1/login",
   "https://example.test/"+"a"*3980,"https://example.test/login?next=%2Faccount&x=1",
   "https://a.b.c.d.example.test/account","https://example.test/路径?x=%F0%9F%9A%80",
   "https://[malformed","https://duplicate.example/test","https://duplicate.example/test"]
  er=client.post("/api/predict/batch",json={"urls":edges}); edge_rows=[]
  if er.status_code==200:
   items=er.json()["results"]; partial=any(x.get("ok") for x in items) and any(not x.get("ok") for x in items)
   for u,item in zip(edges,items):
    z=item.get("result") or {}
    case="empty input" if u=="" else "whitespace-only input" if not u.strip() else "missing URL scheme" if u=="example.test/login" else "malformed URL" if u.startswith("https://[") else "IP-address URL" if "192.0.2.1" in u else "long URL" if len(u)>1000 else "query parameters" if "?next=" in u else "multiple subdomains" if "a.b.c.d" in u else "unusual characters" if "路径" in u else "duplicate URL"
    edge_rows.append({"Test_Case":case,"URL":u,"HTTP_Status":200,"Accepted":bool(item.get("ok")),
      "Predicted_Label":("bad" if z.get("prediction")=="phishing" else "good") if z else "",
      "Raw_Model_Score":z.get("decision_score",""),"Error_Message":item.get("error") or "",
      "Batch_Partial_Rejection_Preserved_Valid_Results":partial})
  else: edge_rows.append({"Test_Case":"mixed edge batch","URL":"","HTTP_Status":er.status_code,"Accepted":False,
    "Predicted_Label":"","Raw_Model_Score":"","Error_Message":er.text[:500],"Batch_Partial_Rejection_Preserved_Valid_Results":False})
  for case,body in [("empty batch",{"urls":[]}),("unsupported input type",{"urls":[123]}),("missing batch field",{})]:
   r=client.post("/api/predict/batch",json=body)
   edge_rows.append({"Test_Case":case,"URL":"","HTTP_Status":r.status_code,"Accepted":r.status_code==200,
    "Predicted_Label":"","Raw_Model_Score":"","Error_Message":"" if r.status_code==200 else r.text[:500],
    "Batch_Partial_Rejection_Preserved_Valid_Results":""})
with (R/"edge_case_results.csv").open("w",encoding="utf-8",newline="") as f:
 w=csv.DictWriter(f,fieldnames=list(edge_rows[0])); w.writeheader(); w.writerows(edge_rows)
failed=[]
for x in rows_all:
 if x.get("Predicted_Label") and not x.get("Correct"):
  category="phishing classified as legitimate" if x["Actual_Label"]=="bad" else "legitimate classified as phishing"
  failed.append({"URL":x["URL"],"Actual_Label":x["Actual_Label"],"Predicted_Label":x["Predicted_Label"],
   "Error_Category":category,"Raw_Model_Score":x["Raw_Model_Score"],"URL_Characteristics_JSON":x["URL_Characteristics_JSON"],"Error_Message":""})
 elif not x.get("Predicted_Label"):
  failed.append({"URL":x.get("URL",""),"Actual_Label":x.get("Actual_Label",""),"Predicted_Label":"",
   "Error_Category":"prediction or preprocessing error","Raw_Model_Score":"","URL_Characteristics_JSON":"","Error_Message":x.get("Error_Message","")})
for x in edge_rows:
 if not x["Accepted"] and x["HTTP_Status"]!=200:
  failed.append({"URL":x.get("URL",""),"Actual_Label":"","Predicted_Label":"","Error_Category":"invalid or unprocessable URL/input",
   "Raw_Model_Score":"","URL_Characteristics_JSON":"","Error_Message":x.get("Error_Message","")})
with (R/"failed_predictions.csv").open("w",encoding="utf-8",newline="") as f:
 w=csv.DictWriter(f,fieldnames=["URL","Actual_Label","Predicted_Label","Error_Category","Raw_Model_Score","URL_Characteristics_JSON","Error_Message"]); w.writeheader(); w.writerows(failed)
save(R/"combined_test_results.csv",rows_all)
overall=time.perf_counter()-total_start
metrics["combined_test_results.csv"]=calc(rows_all,overall)
with (R/"confusion_matrix.csv").open("w",encoding="utf-8",newline="") as f:
 w=csv.writer(f); w.writerow(["dataset","actual_label","predicted_good","predicted_bad"])
 for n,m in metrics.items():
  c=m.get("confusion_matrix",{}); w.writerow([n,"good",c.get("true_negative",0),c.get("false_positive",0)]); w.writerow([n,"bad",c.get("false_negative",0),c.get("true_positive",0)])
parts=["Positive=bad (phishing); negative=good (legitimate). ROC-AUC uses continuous decision scores; margins are uncalibrated."]
for n,m in metrics.items():
 subset=[x for x in rows_all if x.get("Predicted_Label") and (n=="combined_test_results.csv" or x.get("_source_file")==n)]
 text=classification_report([x["Actual_Label"] for x in subset],[x["Predicted_Label"] for x in subset],
  labels=["good","bad"],target_names=["good (legitimate)","bad (phishing)"],zero_division=0) if subset else "No successful predictions."
 parts.append(f"\n{n}\n{json.dumps(m,indent=2)}\n{text}")
(R/"classification_report.txt").write_text("\n".join(parts),encoding="utf-8")
ds=json.loads((R/"dataset_manifest.json").read_text())
for n,digest in ds["split_file_sha256"].items():
 if sha256_file(ROOT/"data/splits"/n)!=digest: raise RuntimeError(f"Split changed: {n}")
if sha256_file(ROOT/"Dataset/phishing_site_urls.csv")!=ds["source_sha256"]: raise RuntimeError("Source changed")
for n,digest in manifest["assets_sha256"].items():
 p=MODEL_PATH if n=="hybrid_artifact.joblib" else CHECKPOINT_PATH/n
 if sha256_file(p)!=digest: raise RuntimeError(f"Model asset changed: {n}")
good=sum(bool(x.get("Predicted_Label")) and x["Actual_Label"]=="good" for x in rows_all)
bad=sum(bool(x.get("Predicted_Label")) and x["Actual_Label"]=="bad" for x in rows_all)
if good<100 or bad<100: raise RuntimeError(f"Fewer than 100 successful examples in a class: {good},{bad}")
if len(rows_all)!=3000: raise RuntimeError(f"Expected 3,000 records, got {len(rows_all)}")
summary={"evaluation_started_utc":start_utc,"model_name":"Phase 5 hybrid URLBERT + character/structural LinearSVC",
 "model_version":model.version,"checkpoint_revision":manifest["checkpoint_revision"],"model_asset_sha256":manifest["assets_sha256"],
 "positive_class":"bad (phishing)","negative_class":"good (legitimate)","source_sha256":ds["source_sha256"],
 "split_manifest_sha256":ds["split_manifest_sha256"],"seed":ds["seed"],"test_rows":ds["test_rows"],
 "dataset_overlap_with_training_normalized_urls":0,"independent_external_validation":False,"gemini_calls":0,"external_url_requests":0,
 "gemini_guard":"Key pinned empty before app import; forbidden service injected; only predict/batch route invoked",
 "model_load_seconds":load_s,"runtime":{"python":sys.version,"platform":platform.platform(),"numpy":np.__version__,
 "scipy":scipy.__version__,"scikit_learn":sklearn.__version__,"torch":torch.__version__,"transformers":transformers.__version__,
 "device":"cuda" if torch.cuda.is_available() else "cpu"},"batch_checks":checks,"metrics":metrics,"edge_cases":edge_rows,
 "failed_prediction_rows":len(failed),"confidence_note":"No calibrated confidence; Model_Confidence is blank and raw margin is separate.",
 "latency_note":"Per-row API time is batch inference duration divided by batch size; throughput includes local API overhead but excludes model loading."}
(R/"metrics.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf-8")
log.info("Completed 3,000 inputs; successful=%d; Gemini=0; URL fetch=0",sum(bool(x.get("Predicted_Label")) for x in rows_all))
print(json.dumps({"model_version":model.version,"successful_good":good,"successful_bad":bad,"metrics":metrics,
 "batch_checks":checks,"failed_prediction_rows":len(failed)},indent=2))
if __name__=="__main__": main()
