import csv, json, tempfile, unittest
from pathlib import Path
from src.data_preparation import normalize_url_for_dedup, prepare_dataset

class PreparationTests(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(normalize_url_for_dedup(" HTTP://Example.COM:80 "), "http://example.com/")
        self.assertEqual(normalize_url_for_dedup("example.com/a#frag"), "//example.com/a")
        self.assertNotEqual(normalize_url_for_dedup("https://x.example/a"), normalize_url_for_dedup("https://x.example/A"))
        self.assertIsNone(normalize_url_for_dedup(""))
        self.assertIsNone(normalize_url_for_dedup("https:///path"))

    def test_schema(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"bad.csv"; p.write_text("URL,Class\\na.example,good\\n", encoding="utf-8")
            with self.assertRaises(ValueError): prepare_dataset(p,Path(d)/"out")

    def test_conflicts_and_reproducible_disjoint_split(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); src=root/"source.csv"
            rows=[(f"https://good{i}.example/x","good") for i in range(10)]
            rows += [(f"https://bad{i}.example/login","bad") for i in range(10)]
            rows += [("Example.org/x","good"),(" example.org/x#frag ","good"),
                     ("http://conflict.example/x","good"),("http://CONFLICT.example:80/x","bad"),("","good"),("https:///bad","bad")]
            with src.open("w",newline="",encoding="utf-8") as f:
                w=csv.writer(f); w.writerow(["URL","Label"]); w.writerows(rows)
            a=prepare_dataset(src,root/"a"); b=prepare_dataset(src,root/"b")
            self.assertEqual(a["counts"],b["counts"])
            self.assertEqual((root/"a"/"split_manifest.csv").read_bytes(),(root/"b"/"split_manifest.csv").read_bytes())
            c=a["counts"]
            self.assertEqual((c["duplicate_url_groups"],c["conflicting_url_groups"],c["rows_in_conflicting_groups"]),(2,1,2))
            self.assertEqual((c["empty_url"],c["invalid_url"]),(1,2))
            keys={}
            for s in ("train","test"):
                with (root/"a"/f"{s}.csv").open(encoding="utf-8",newline="") as f: keys[s]={normalize_url_for_dedup(r["URL"]) for r in csv.DictReader(f)}
            self.assertFalse(keys["train"] & keys["test"])
            self.assertIn("//example.org/x",keys["train"] | keys["test"])
            json.loads((root/"a"/"metadata.json").read_text(encoding="utf-8"))

if __name__ == "__main__": unittest.main()


