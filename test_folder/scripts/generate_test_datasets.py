from __future__ import annotations
import csv,hashlib,json,random,sys
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]; OUT=ROOT/"test_folder"
sys.path.insert(0,str(ROOT))
from src.baseline_models import verify_prepared_split
from src.data_preparation import normalize_url_for_dedup
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(1<<20),b""): h.update(b)
 return h.hexdigest()
def main():
 source=ROOT/"Dataset/phishing_site_urls.csv"; split=ROOT/"data/splits"
 v=verify_prepared_split(source,split); phase=json.loads((ROOT/"results/hybrid_metadata.json").read_text())
 if v["source_sha256"]!=phase["source_sha256"] or v["manifest_sha256"]!=phase["split_manifest_sha256"]: raise RuntimeError("Saved source/split mismatch")
 pools={"good":[],"bad":[]}; labels=["bad" if int(y) else "good" for y in v["y_test"]]
 for u,y in zip(v["test_urls"],labels,strict=True): pools[y].append((u,y))
 rng=random.Random(20261117)
 for p in pools.values(): rng.shuffle(p)
 if min(len(pools["good"]),len(pools["bad"]))<1500: raise RuntimeError("Insufficient held-out rows; will not fabricate data")
 groups={"good_urls.csv":pools["good"][:1000],"bad_urls.csv":pools["bad"][:1000]}
 mixed=pools["good"][1000:1500]+pools["bad"][1000:1500]; rng.shuffle(mixed); groups["mixed_urls.csv"]=mixed
 train={normalize_url_for_dedup(u) for u in v["train_urls"]}; used=[]; info={}
 for name,rows in groups.items():
  keys=[normalize_url_for_dedup(u) for u,_ in rows]
  expected={"good":1000} if name.startswith("good") else {"bad":1000} if name.startswith("bad") else {"good":500,"bad":500}
  if len(rows)!=1000 or len(set(keys))!=1000 or None in keys or set(keys)&train or dict(Counter(y for _,y in rows))!=expected: raise RuntimeError(f"Invalid sample {name}")
  used.extend(keys); path=OUT/"datasets"/name
  with path.open("w",encoding="utf-8",newline="") as f:
   w=csv.writer(f); w.writerow(["URL","Label"]); w.writerows(rows)
  info[name]={"rows":1000,"class_distribution":dict(Counter(y for _,y in rows)),"file_sha256":sha(path)}
 if len(set(used))!=3000: raise RuntimeError("Generated CSVs overlap")
 counts=v["split_metadata"]["counts"]; split_hashes={n:sha(split/n) for n in ("train.csv","test.csv","split_manifest.csv","metadata.json")}
 data={"seed":20261117,"selection":"random without replacement from saved held-out test partition only","source_dataset":"Dataset/phishing_site_urls.csv","source_sha256":v["source_sha256"],"split_manifest_sha256":v["manifest_sha256"],"source_rows":counts["raw_rows"],"modeling_rows":counts["modeling_rows"],"train_rows":len(v["train_urls"]),"test_rows":len(v["test_urls"]),"train_class_distribution":counts["partition_class_distributions"]["train"],"test_class_distribution":counts["partition_class_distributions"]["test"],"training_normalized_url_overlap":0,"overlap_between_evaluation_files":0,"datasets":info,"split_file_sha256":split_hashes,"generated_utc":datetime.now(timezone.utc).isoformat(),"independence_note":"Internal saved holdout only; not external validation."}
 (OUT/"results/dataset_manifest.json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8"); print(json.dumps(data,indent=2))
if __name__=="__main__": main()
