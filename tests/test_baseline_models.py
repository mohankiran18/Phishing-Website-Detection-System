import csv,tempfile,unittest
from pathlib import Path
import numpy as np
from src.data_preparation import prepare_dataset
from src.baseline_models import verify_prepared_split,default_vectorizer,evaluate_predictions

class BaselineTests(unittest.TestCase):
    def make_split(self,root):
        source=root/"source.csv"
        rows=[(f"https://good{i}.example/account","good") for i in range(12)]
        rows += [(f"https://bad{i}.example/verify/login","bad") for i in range(12)]
        with source.open("w",newline="",encoding="utf-8") as f:
            w=csv.writer(f); w.writerow(["URL","Label"]); w.writerows(rows)
        prepare_dataset(source,root/"splits"); return source,root/"splits"
    def test_manifest_reconstruction_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); source,splits=self.make_split(root)
            data=verify_prepared_split(source,splits)
            self.assertEqual((len(data["train_urls"]),len(data["test_urls"])),(20,4))
            self.assertTrue(set(data["y_train"])<={0,1})
            with (splits/"test.csv").open("a",encoding="utf-8") as f: f.write("extra.example,good\\n")
            with self.assertRaises(ValueError): verify_prepared_split(source,splits)
    def test_train_only_sparse_char_vectorizer(self):
        vec=default_vectorizer(); X=vec.fit_transform(["safe.example/home","bad.example/login"])
        Xt=vec.transform(["testonlytoken.example/login"])
        self.assertTrue(hasattr(X,"tocsr")); self.assertEqual(X.dtype,np.float32)
        self.assertEqual(Xt.shape[1],X.shape[1]); self.assertNotIn("testonlytoken",vec.vocabulary_)
    def test_bad_positive_metrics_and_confusion_order(self):
        m=evaluate_predictions(np.array([0,1,1,0]),np.array([0,1,0,0]),np.array([.1,.9,.8,.2]))
        self.assertEqual(m["precision_bad"],1.0); self.assertEqual(m["recall_bad"],.5)
        self.assertEqual(m["confusion_matrix"],[[2,0],[1,1]])
if __name__=="__main__": unittest.main()

