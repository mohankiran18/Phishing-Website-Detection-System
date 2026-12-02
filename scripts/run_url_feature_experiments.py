"""Run controlled structural URL feature comparisons."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from src.url_feature_experiments import run_url_feature_experiments
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",default="Dataset/phishing_site_urls.csv")
    p.add_argument("--splits",default="data/splits")
    p.add_argument("--baseline-results",default="results/baseline_results.csv")
    p.add_argument("--results",default="results")
    a=p.parse_args()
    m=run_url_feature_experiments(a.source,a.splits,a.baseline_results,a.results)
    print(json.dumps({"models":m["models"],"error_analysis":m["error_analysis"]},indent=2,default=str))
if __name__=="__main__": main()
