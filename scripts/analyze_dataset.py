"""Audit the source CSV and create deterministic train/test artifacts."""
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data_preparation import prepare_dataset

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", default="Dataset/phishing_site_urls.csv")
    p.add_argument("--output-dir", default="data/splits")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--test-fraction", type=float, default=.20)
    a=p.parse_args()
    print(json.dumps(prepare_dataset(a.input,a.output_dir,a.seed,a.test_fraction), indent=2))
if __name__ == "__main__": main()
