"""Controlled evaluation of structural URL features beside the Phase 3 char TF-IDF baseline."""
import csv,hashlib,json,platform,random,sys,time,warnings
from collections import Counter
from pathlib import Path
import numpy as np, scipy, sklearn
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion,Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,confusion_matrix
from threadpoolctl import threadpool_limits
from src.baseline_models import verify_prepared_split,_hash_file,_peak_working_set
from src.url_features import URL_FEATURE_NAMES,URLFeatureTransformer

SEED=42
def char_vectorizer():
    return TfidfVectorizer(analyzer="char",ngram_range=(3,5),min_df=2,max_features=50000,
        dtype=np.float32,sublinear_tf=True,lowercase=True,norm="l2")
def linear_svm():
    return LinearSVC(C=1.0,dual="auto",max_iter=2000,tol=1e-3,random_state=SEED)
def make_pipelines():
    baseline=Pipeline([("features",char_vectorizer()),("classifier",linear_svm())])
    structural=Pipeline([("features",Pipeline([("extract",URLFeatureTransformer()),("scale",StandardScaler())])),
                         ("classifier",linear_svm())])
    union=FeatureUnion([("char_tfidf",char_vectorizer()),
        ("url_structure",Pipeline([("extract",URLFeatureTransformer()),("scale",StandardScaler())]))],n_jobs=1)
    combined=Pipeline([("features",union),("classifier",linear_svm())])
    return {"char_tfidf_linear_svm":baseline,"structural_features_linear_svm":structural,
            "combined_char_tfidf_structural_linear_svm":combined}

def _metrics(y,pred,score):
    return {"accuracy":float(accuracy_score(y,pred)),
        "precision_bad":float(precision_score(y,pred,pos_label=1,zero_division=0)),
        "recall_bad":float(recall_score(y,pred,pos_label=1,zero_division=0)),
        "f1_bad":float(f1_score(y,pred,pos_label=1,zero_division=0)),
        "roc_auc":float(roc_auc_score(y,score)),
        "confusion_matrix_labels":["good","bad"],
        "confusion_matrix":confusion_matrix(y,pred,labels=[0,1]).tolist()}

def _matrix_stats(x):
    if sparse.issparse(x):
        return {"shape":list(x.shape),"type":"sparse_csr","dtype":str(x.dtype),"nnz":int(x.nnz),
                "bytes":int(x.data.nbytes+x.indices.nbytes+x.indptr.nbytes)}
    return {"shape":list(x.shape),"type":"dense","dtype":str(x.dtype),"bytes":int(x.nbytes)}

def _single_url_latency(pipeline,urls,y):
    rng=random.Random(SEED)
    idx=rng.sample(range(len(urls)),min(100,len(urls)))
    sample=[urls[i] for i in idx]
    for u in sample[:min(10,len(sample))]: pipeline.predict([u])
    ms=[]
    for u in sample:
        for _ in range(5):
            t=time.perf_counter(); pipeline.predict([u]); ms.append((time.perf_counter()-t)*1000)
    vals=np.asarray(ms)
    return {"measurement":"end-to-end pipeline.predict([one_url]); warmup up to 10; 100 deterministic held-out URLs x 5 repetitions",
        "n_unique_urls":len(sample),"repetitions_per_url":5,"calls":len(ms),
        "mean_ms":float(vals.mean()),"median_ms":float(np.median(vals)),
        "p95_ms":float(np.percentile(vals,95))}

def _load_existing_baseline(path):
    with Path(path).open(encoding="utf-8-sig",newline="") as f:
        rows={r["model"]:r for r in csv.DictReader(f)}
    if "linear_svm" not in rows: raise ValueError("Existing Phase 3 Linear SVM result missing")
    return rows["linear_svm"],_hash_file(Path(path))

def run_url_feature_experiments(source="Dataset/phishing_site_urls.csv",split_dir="data/splits",
                                baseline_results="results/baseline_results.csv",results_dir="results",
                                latency_seed=SEED):
    verified=verify_prepared_split(source,split_dir)
    existing,existing_hash=_load_existing_baseline(baseline_results)
    train_urls,ytr=verified["train_urls"],verified["y_train"]
    test_urls,yte=verified["test_urls"],verified["y_test"]
    out=Path(results_dir); cm_dir=out/"url_feature_confusion_matrices"; cm_dir.mkdir(parents=True,exist_ok=True)
    pipelines=make_pipelines(); rows=[]; metadata_models={}; predictions={}
    train_feature_stats={}; test_feature_stats={}
    for name,pipe in pipelines.items():
        t=time.perf_counter()
        with warnings.catch_warnings(record=True) as caught,threadpool_limits(limits=1):
            warnings.simplefilter("always"); pipe.fit(train_urls,ytr)
        fit_s=time.perf_counter()-t
        feat=pipe.named_steps["features"]
        t=time.perf_counter(); Xt=feat.transform(test_urls); transform_s=time.perf_counter()-t
        train_feature_stats[name]={"model_input_features":int(pipe.named_steps["classifier"].n_features_in_)}
        test_feature_stats[name]=_matrix_stats(Xt)
        clf=pipe.named_steps["classifier"]
        t=time.perf_counter()
        with threadpool_limits(limits=1):
            pred=clf.predict(Xt); predict_s=time.perf_counter()-t
            score=clf.decision_function(Xt)
        met=_metrics(yte,pred,score)
        latency=_single_url_latency(pipe,test_urls,yte)
        warning_text=" | ".join(str(w.message) for w in caught)
        row={"model":name,**{k:met[k] for k in ("accuracy","precision_bad","recall_bad","f1_bad","roc_auc")},
            "training_seconds":fit_s,"batch_preprocessing_seconds":transform_s,
            "batch_model_prediction_seconds":predict_s,"batch_total_seconds":transform_s+predict_s,
            "batch_mean_ms_per_url":1000*(transform_s+predict_s)/len(yte),
            "single_url_mean_ms":latency["mean_ms"],"single_url_median_ms":latency["median_ms"],
            "single_url_p95_ms":latency["p95_ms"],"single_url_calls":latency["calls"],
            "convergence_warnings":warning_text}
        rows.append(row); predictions[name]=np.asarray(pred,dtype=np.uint8)
        metadata_models[name]={"parameters":pipe.get_params(deep=True),"metrics_from_test_predictions":met,
            "training_seconds":fit_s,"batch_preprocessing_seconds":transform_s,
            "batch_prediction_seconds":predict_s,"batch_mean_ms_per_url":row["batch_mean_ms_per_url"],
            "single_url_latency":latency,"convergence_warnings":warning_text,
            "test_feature_matrix":test_feature_stats[name]}
        with (cm_dir/f"{name}.csv").open("w",encoding="utf-8",newline="") as f:
            w=csv.writer(f); w.writerow(["actual/predicted","good","bad"])
            w.writerow(["good",*met["confusion_matrix"][0]]); w.writerow(["bad",*met["confusion_matrix"][1]])
        print(f"{name}: acc={met['accuracy']:.6f} f1_bad={met['f1_bad']:.6f} auc={met['roc_auc']:.6f} single_mean_ms={latency['mean_ms']:.4f}",flush=True)
        del Xt,score,pred,pipe

    baseline_pred=predictions["char_tfidf_linear_svm"]
    combined_pred=predictions["combined_char_tfidf_structural_linear_svm"]
    error_path=out/"url_feature_error_analysis.csv"
    counts=Counter(); errors=0
    from src.url_features import extract_url_features
    with error_path.open("w",encoding="utf-8",newline="") as f:
        fields=["url_sha256","true_label","baseline_prediction","combined_prediction","case",
                "hostname_length","path_length","query_parameter_count","subdomain_count_approx",
                "host_is_ip_literal","has_at_symbol","is_known_shortener","suspicious_pattern_count","character_entropy"]
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        for url,y,b,c in zip(test_urls,yte,baseline_pred,combined_pred):
            be,ce=(int(b)!=int(y)),(int(c)!=int(y))
            if not be and not ce: continue
            if be and ce: case="both_false_positive" if y==0 else "both_false_negative"
            elif be: case="baseline_error_combined_corrected"
            else: case="combined_error_baseline_correct"
            counts[case]+=1; errors+=1
            ft=extract_url_features(url)
            w.writerow({"url_sha256":hashlib.sha256(url.encode("utf-8")).hexdigest(),
                "true_label":"bad" if y else "good","baseline_prediction":"bad" if b else "good",
                "combined_prediction":"bad" if c else "good","case":case,
                **{k:ft[k] for k in fields[5:]}})
    baseline_row=next(r for r in rows if r["model"]=="char_tfidf_linear_svm")
    for col,basekey in (("accuracy","accuracy"),("precision_bad","precision_bad"),("recall_bad","recall_bad"),("f1_bad","f1_bad"),("roc_auc","roc_auc")):
        if abs(float(baseline_row[col])-float(existing[basekey]))>1e-12:
            raise ValueError(f"Reproduced baseline {col} differs from Phase 3 result")
    results_path=out/"url_feature_results.csv"
    with results_path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    meta={"protocol_version":"url-feature-comparison-v1","seed":SEED,
        "source_sha256":verified["source_sha256"],"split_protocol_version":verified["split_metadata"]["protocol_version"],
        "split_seed":verified["split_metadata"]["seed"],"test_fraction":verified["split_metadata"]["test_fraction"],
        "split_manifest_sha256":verified["manifest_sha256"],"train_csv_sha256":verified["train_csv_sha256"],
        "test_csv_sha256":verified["test_csv_sha256"],"train_row_ids_sha256":verified["train_row_ids_sha256"],
        "test_row_ids_sha256":verified["test_row_ids_sha256"],"train_rows":len(ytr),"test_rows":len(yte),
        "positive_class":"bad (phishing)","negative_class":"good (legitimate)",
        "feature_names":list(URL_FEATURE_NAMES),"feature_calculation":"src.url_features.extract_url_features",
        "feature_union_scaler_fit":"training URLs only","char_vectorizer_fit":"training URLs only",
        "char_vectorizer_parameters":char_vectorizer().get_params(),
        "linear_svm_parameters":linear_svm().get_params(),
        "models":metadata_models,"test_metrics_only":True,"threshold_tuning":False,
        "existing_phase3_baseline":{"path":str(baseline_results),"sha256":existing_hash,
            "metrics":{k:float(existing[k]) for k in ("accuracy","precision_bad","recall_bad","f1_bad","roc_auc")},
            "reproduction_matches_existing_metrics":True},
        "error_analysis":{"path":str(error_path),"rows_with_error_in_either_model":errors,"case_counts":dict(counts),
            "raw_urls_stored":False,"identification":"SHA-256 of raw URL; no URLs were visited"},
        "runtime":{"python":sys.version,"platform":platform.platform(),"processor":platform.processor(),
            "cpu_count":__import__("os").cpu_count(),"numpy":np.__version__,"scipy":scipy.__version__,
            "scikit_learn":sklearn.__version__,"peak_working_set_bytes":_peak_working_set()},
        "outputs":{"results_csv":str(results_path),"confusion_matrices":str(cm_dir),
            "error_analysis":str(error_path),"metadata":"results/url_feature_experiment_metadata.json"}}
    (out/"url_feature_experiment_metadata.json").write_text(json.dumps(meta,indent=2,default=str)+"\n",encoding="utf-8")
    return meta
