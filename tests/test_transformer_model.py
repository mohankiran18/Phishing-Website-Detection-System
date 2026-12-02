import numpy as np,pytest
from src.transformer_model import validate_url,pool_hidden,URLBERTEncoder
def test_url_validation():
 assert validate_url("http://example.com")=="http://example.com"
 with pytest.raises(ValueError):validate_url("")
 with pytest.raises(ValueError):validate_url(" x ")
 with pytest.raises(ValueError):validate_url("x\n")
 with pytest.raises(ValueError):validate_url("x"*4097)
def test_missing_checkpoint():
 with pytest.raises(FileNotFoundError):URLBERTEncoder("missing_checkpoint_xyz")
def test_pool_shape():
 import torch
 h=torch.arange(24,dtype=torch.float32).reshape(1,3,8); mask=torch.tensor([[1,1,0]])
 assert tuple(pool_hidden(h,mask).shape)==(1,16)
def test_local_tokenization_and_inference():
 from pathlib import Path
 p=Path("models/transformer/urlbert_tiny_v6")
 if not p.exists():pytest.skip("local checkpoint unavailable")
 e=URLBERTEncoder(p,device="cpu"); x=e.tokenizer("https://pay.example.co/path?q=1",truncation=True,max_length=256)
 tokens=e.tokenizer.convert_ids_to_tokens(x["input_ids"]); assert "://" in tokens and "/" in tokens and "?" in tokens and "1" in tokens; assert e.encode(["https://example.com"]).shape==(1,256)
 assert e.encode([" https://example.com "],allow_source_strings=True).shape==(1,256)


def test_train_only_head_reproducibility():
 from src.transformer_model import TransformerURLDetector
 class Dummy: pass
 rng=np.random.default_rng(5); X=rng.normal(size=(40,8)).astype(np.float32); y=np.asarray([0,1]*20,dtype=np.uint8)
 a=TransformerURLDetector(seed=42,encoder=Dummy()); b=TransformerURLDetector(seed=42,encoder=Dummy())
 a.fit_embeddings(X,y,epochs=2,batch_size=10); b.fit_embeddings(X,y,epochs=2,batch_size=10)
 assert np.allclose(a.decision_from_embeddings(X),b.decision_from_embeddings(X))

def test_saved_head_artifact_if_present():
 from pathlib import Path
 from src.transformer_model import TransformerURLDetector
 path=Path("results/transformer_head.npz")
 if not path.exists(): pytest.skip("experiment artifact is produced by the full training run")
 model=TransformerURLDetector.load_head(path,device="cpu")
 assert model.predict_batch(["https://example.com"]).shape==(1,)
 assert model.predict_url("https://example.com") in (0,1)
