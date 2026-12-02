"""Reproducible traditional URL classification experiments."""
import csv, hashlib, json, os, platform, sys, time, warnings
from collections import Counter
from pathlib import Path
import numpy as np, scipy, sklearn
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits
from src.data_preparation import normalize_url_for_dedup, _hash_file

def _sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()

def _peak_working_set():
    """Return OS-reported peak working set on Windows when available."""
    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes
        class C(ctypes.Structure):
            _fields_=[("cb",wintypes.DWORD),("faults",wintypes.DWORD),("peak",ctypes.c_size_t),
                      ("working",ctypes.c_size_t),("qpeak",ctypes.c_size_t),("q",ctypes.c_size_t),
                      ("npeak",ctypes.c_size_t),("n",ctypes.c_size_t),("page",ctypes.c_size_t),
                      ("pagepeak",ctypes.c_size_t)]
        kernel=ctypes.WinDLL("kernel32",use_last_error=True)
        psapi=ctypes.WinDLL("psapi",use_last_error=True)
        kernel.GetCurrentProcess.restype=wintypes.HANDLE
        fn=psapi.GetProcessMemoryInfo
        fn.argtypes=[wintypes.HANDLE,ctypes.POINTER(C),wintypes.DWORD]
        fn.restype=wintypes.BOOL
        c=C(); c.cb=ctypes.sizeof(c)
        return int(c.peak) if fn(kernel.GetCurrentProcess(),ctypes.byref(c),c.cb) else None
    except Exception:
        return None
def verify_prepared_split(source_path, split_dir):
    """Abort unless source, manifest, row hashes, labels, and prepared CSVs agree."""
    source, root=Path(source_path),Path(split_dir)
    meta=json.loads((root/"metadata.json").read_text(encoding="utf-8-sig"))
    if meta.get("protocol_version")!="url-dedup-v1": raise ValueError("Unsupported split protocol")
    source_hash=_hash_file(source)
    if source_hash!=meta.get("source_sha256"): raise ValueError("Source CSV hash differs from split metadata")
    if meta.get("seed")!=42 or abs(meta.get("test_fraction",-1)-.2)>1e-12: raise ValueError("Unexpected split parameters")
    expected={}; keysets={"train":set(),"test":set()}
    manifest_path=root/"split_manifest.csv"
    with manifest_path.open(encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f)
        if set(reader.fieldnames or [])!={"source_row","normalized_url_sha256","label","split"}: raise ValueError("Bad manifest schema")
        for r in reader:
            i,split=int(r["source_row"]),r["split"]
            if split not in keysets or i in expected or r["label"] not in {"good","bad"}: raise ValueError("Invalid/duplicate manifest row")
            expected[i]=(r["normalized_url_sha256"],r["label"],split); keysets[split].add(r["normalized_url_sha256"])
    if keysets["train"]&keysets["test"]: raise ValueError("Normalized URL hash overlap across partitions")
    counts=Counter(x[2] for x in expected.values())
    dists={s:dict(Counter(x[1] for x in expected.values() if x[2]==s)) for s in ("train","test")}
    if counts!=Counter({"train":meta["counts"]["train_rows"],"test":meta["counts"]["test_rows"]}): raise ValueError("Manifest counts mismatch")
    if dists!=meta["counts"]["partition_class_distributions"]: raise ValueError("Manifest class distributions mismatch")
    data={"train":([],[]),"test":([],[])}; seen=set()
    with source.open(encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f)
        if set(reader.fieldnames or [])!={"URL","Label"}: raise ValueError("Unexpected source schema")
        for i,r in enumerate(reader,2):
            entry=expected.get(i)
            if entry is None: continue
            key=normalize_url_for_dedup(r.get("URL") or "")
            if key is None or _sha(key)!=entry[0] or (r.get("Label") or "").strip()!=entry[1]:
                raise ValueError(f"Source row {i} differs from its manifest key/label")
            data[entry[2]][0].append(r["URL"]); data[entry[2]][1].append(entry[1]); seen.add(i)
    if seen!=set(expected): raise ValueError("Manifest has missing source row references")
    for split in ("train","test"):
        expected_rows=Counter(zip(data[split][0],data[split][1]))
        actual=Counter()
        with (root/f"{split}.csv").open(encoding="utf-8-sig",newline="") as f:
            reader=csv.DictReader(f)
            if reader.fieldnames!=["URL","Label"]: raise ValueError(f"Unexpected {split} schema")
            for r in reader: actual[(r["URL"],r["Label"])]+=1
        if actual!=expected_rows: raise ValueError(f"{split}.csv differs from source/manifest")
        if len(data[split][0])!=meta["counts"][f"{split}_rows"]: raise ValueError(f"{split} row count mismatch")
    train_ids=sorted(i for i,v in expected.items() if v[2]=="train")
    test_ids=sorted(i for i,v in expected.items() if v[2]=="test")
    return {"train_urls":data["train"][0],"y_train":np.asarray([y=="bad" for y in data["train"][1]],dtype=np.uint8),
    "test_urls":data["test"][0],"y_test":np.asarray([y=="bad" for y in data["test"][1]],dtype=np.uint8),
    "split_metadata":meta,"source_sha256":source_hash,"manifest_sha256":_hash_file(manifest_path),
    "train_csv_sha256":_hash_file(root/"train.csv"),"test_csv_sha256":_hash_file(root/"test.csv"),
    "train_row_ids_sha256":_sha(",".join(map(str,train_ids))),"test_row_ids_sha256":_sha(",".join(map(str,test_ids)))}

def default_vectorizer():
    return TfidfVectorizer(analyzer="char",ngram_range=(3,5),min_df=2,max_features=50000,
        dtype=np.float32,sublinear_tf=True,lowercase=True,norm="l2")

def default_models(seed=42):
    return {
    "logistic_regression":LogisticRegression(C=1.0,solver="saga",max_iter=100,tol=1e-3,random_state=seed),
    "multinomial_naive_bayes":MultinomialNB(alpha=.1,fit_prior=True),
    "linear_svm":LinearSVC(C=1.0,dual="auto",max_iter=2000,tol=1e-3,random_state=seed)}

def evaluate_predictions(y_true,pred,score):
    return {"accuracy":float(accuracy_score(y_true,pred)),
    "precision_bad":float(precision_score(y_true,pred,pos_label=1,zero_division=0)),
    "recall_bad":float(recall_score(y_true,pred,pos_label=1,zero_division=0)),
    "f1_bad":float(f1_score(y_true,pred,pos_label=1,zero_division=0)),
    "roc_auc":float(roc_auc_score(y_true,score)),
    "confusion_matrix_labels":["good","bad"],
    "confusion_matrix":confusion_matrix(y_true,pred,labels=[0,1]).tolist()}

def run_experiments(source_path,split_dir="data/splits",results_dir="results",seed=42):
    t=time.perf_counter(); v=verify_prepared_split(source_path,split_dir); integrity_s=time.perf_counter()-t
    ytr,yte=v["y_train"],v["y_test"]; vec=default_vectorizer()
    t=time.perf_counter(); Xtr=vec.fit_transform(v["train_urls"]); vec_fit_s=time.perf_counter()-t
    del v["train_urls"]
    t=time.perf_counter(); Xte=vec.transform(v["test_urls"]); test_transform_s=time.perf_counter()-t
    del v["test_urls"]
    if not sparse.issparse(Xtr) or not sparse.issparse(Xte): raise RuntimeError("Features must remain sparse")
    fmat={"train_shape":list(Xtr.shape),"test_shape":list(Xte.shape),"vocabulary_size":len(vec.vocabulary_),
    "dtype":str(Xtr.dtype),"train_nnz":int(Xtr.nnz),"test_nnz":int(Xte.nnz),
    "train_csr_bytes":int(Xtr.data.nbytes+Xtr.indices.nbytes+Xtr.indptr.nbytes),
    "test_csr_bytes":int(Xte.data.nbytes+Xte.indices.nbytes+Xte.indptr.nbytes),
    "vectorizer_fit_seconds":vec_fit_s,"test_transform_seconds":test_transform_s}
    models=default_models(seed); out=Path(results_dir); (out/"confusion_matrices").mkdir(parents=True,exist_ok=True)
    results=[]; modelmeta={}
    for name,model in models.items():
        t=time.perf_counter()
        with warnings.catch_warnings(record=True) as caught,threadpool_limits(limits=1):
            warnings.simplefilter("always"); model.fit(Xtr,ytr)
        fit_s=time.perf_counter()-t
        t=time.perf_counter()
        with threadpool_limits(limits=1): pred=model.predict(Xte)
        pred_s=time.perf_counter()-t
        if hasattr(model,"decision_function"): score=model.decision_function(Xte); score_method="decision_function"
        else: score=model.predict_proba(Xte)[:,1]; score_method="predict_proba (uncalibrated)"
        metrics=evaluate_predictions(yte,pred,score); warn=" | ".join(str(w.message) for w in caught)
        row={"model":name,**{k:metrics[k] for k in ("accuracy","precision_bad","recall_bad","f1_bad","roc_auc")},
        "training_seconds":fit_s,"training_seconds_including_shared_vectorizer":fit_s+vec_fit_s,
        "inference_model_seconds":pred_s,"inference_preprocessing_seconds_shared":test_transform_s,
        "inference_total_seconds":pred_s+test_transform_s,
        "inference_batch_mean_ms_per_url":1000*(pred_s+test_transform_s)/len(yte),
        "score_method":score_method,"n_features":Xtr.shape[1],"convergence_warnings":warn}
        results.append(row)
        modelmeta[name]={"parameters":model.get_params(deep=False),"metrics_from_test_predictions":metrics,
        "training_seconds_model_only":fit_s,"training_seconds_including_shared_vectorizer":fit_s+vec_fit_s,
        "inference_seconds_model_only":pred_s,"inference_seconds_shared_vectorizer_transform":test_transform_s,
        "score_method":score_method,"convergence_warnings":warn}
        with (out/"confusion_matrices"/f"{name}.csv").open("w",encoding="utf-8",newline="") as f:
            w=csv.writer(f); w.writerow(["actual/predicted","good","bad"])
            w.writerow(["good",*metrics["confusion_matrix"][0]]); w.writerow(["bad",*metrics["confusion_matrix"][1]])
        print(f"{name}: acc={metrics['accuracy']:.6f} precision_bad={metrics['precision_bad']:.6f} recall_bad={metrics['recall_bad']:.6f} f1_bad={metrics['f1_bad']:.6f} auc={metrics['roc_auc']:.6f} train_s={fit_s:.2f}",flush=True)
        del model,pred,score
    result_path=out/"baseline_results.csv"
    with result_path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(results[0])); w.writeheader(); w.writerows(results)
    import scipy
    ident={"manifest":v["manifest_sha256"],"vectorizer":vec.get_params(),"models":{n:m.get_params() for n,m in default_models(seed).items()}}
    metadata={"experiment_id":_sha(json.dumps(ident,sort_keys=True,default=str)),
    "created_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),"source_path":str(source_path),
    "source_sha256":v["source_sha256"],"split_protocol_version":v["split_metadata"]["protocol_version"],
    "split_seed":v["split_metadata"]["seed"],"test_fraction":v["split_metadata"]["test_fraction"],
    "split_manifest_sha256":v["manifest_sha256"],"train_csv_sha256":v["train_csv_sha256"],"test_csv_sha256":v["test_csv_sha256"],
    "train_row_ids_sha256":v["train_row_ids_sha256"],"test_row_ids_sha256":v["test_row_ids_sha256"],
    "train_rows":len(ytr),"test_rows":len(yte),"positive_class":"bad (phishing)","negative_class":"good (legitimate)",
    "roc_auc_score_source":"decision_function for Logistic Regression/Linear SVM; uncalibrated predict_proba for MultinomialNB",
    "probability_calibration":"not performed","vectorizer":vec.get_params(),"vectorizer_fit_split":"train only",
    "feature_matrix":fmat,"models":modelmeta,"evaluation":{"metrics_from_held_out_predictions":True,
    "threshold_tuning":False,"confusion_matrix_order":["good","bad"],"threadpool_limit":1},
    "runtime":{"python":sys.version,"platform":platform.platform(),"processor":platform.processor(),"cpu_count":os.cpu_count(),
    "numpy":np.__version__,"scipy":scipy.__version__,"scikit_learn":sklearn.__version__,
    "integrity_verification_seconds":integrity_s,"peak_working_set_bytes":_peak_working_set()},
    "outputs":{"metrics_csv":str(result_path),"confusion_matrices":str(out/"confusion_matrices"),"metadata":str(out/"experiment_metadata.json")}}
    (out/"experiment_metadata.json").write_text(json.dumps(metadata,indent=2,default=str)+"\n",encoding="utf-8")
    return metadata

