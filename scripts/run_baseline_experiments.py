"""Train and evaluate traditional ML baselines on the verified Phase 2 split."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from src.baseline_models import run_experiments
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",default="Dataset/phishing_site_urls.csv")
    p.add_argument("--splits",default="data/splits"); p.add_argument("--results",default="results")
    p.add_argument("--seed",type=int,default=42); a=p.parse_args()
    m=run_experiments(a.source,a.splits,a.results,a.seed)
    print(json.dumps({"experiment_id":m["experiment_id"],"train_rows":m["train_rows"],"test_rows":m["test_rows"],"models":m["models"]},indent=2,default=str))
if __name__=="__main__": main()
