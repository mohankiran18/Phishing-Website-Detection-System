"""Frozen URLBERT encoder and train-only linear phishing classifier."""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler

LABEL_TO_INT={"good":0,"bad":1}

def validate_url(url, max_chars=4096, allow_source_string=False):
    if not isinstance(url,str): raise ValueError("URL input must be a string")
    if len(url)>max_chars: raise ValueError(f"URL exceeds {max_chars} characters")
    if not allow_source_string and (not url.strip() or url.strip()!=url or any(ord(c)<32 for c in url) or not any(ch.isalnum() for ch in url)):
        raise ValueError("URL must be a nonempty URL string without control characters or surrounding whitespace")
    return url

def pool_hidden(hidden, attention_mask):
    import torch
    mask=attention_mask.unsqueeze(-1).to(hidden.dtype)
    mean=(hidden*mask).sum(1)/mask.sum(1).clamp(min=1)
    return torch.cat((hidden[:,0,:],mean),dim=1)

class URLBERTEncoder:
    def __init__(self, checkpoint="models/transformer/urlbert_tiny_v6", device=None, max_length=256):
        import torch
        from transformers import AutoModel,AutoTokenizer
        self.path=Path(checkpoint)
        if not self.path.is_dir(): raise FileNotFoundError(f"Transformer checkpoint not found: {self.path}")
        self.device=device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer=AutoTokenizer.from_pretrained(self.path,local_files_only=True,trust_remote_code=False)
        self.model=AutoModel.from_pretrained(self.path,local_files_only=True,trust_remote_code=False).to(self.device).eval()
        self.max_length=int(max_length)
        self.dimension=int(self.model.config.hidden_size)*2
    def encode(self, urls, batch_size=16, allow_source_strings=False):
        import torch
        if not urls: return np.empty((0,self.dimension),dtype=np.float32)
        arr=np.empty((len(urls),self.dimension),dtype=np.float32)
        with torch.inference_mode():
            for start in range(0,len(urls),batch_size):
                chunk=[validate_url(x,allow_source_string=allow_source_strings) for x in urls[start:start+batch_size]]
                tok=self.tokenizer(chunk,padding=True,truncation=True,max_length=self.max_length,return_tensors="pt")
                tok={k:v.to(self.device) for k,v in tok.items()}
                out=self.model(**tok).last_hidden_state
                arr[start:start+len(chunk)]=pool_hidden(out,tok["attention_mask"]).float().cpu().numpy()
        return arr

class TransformerURLDetector:
    """Frozen encoder plus SGD logistic head; fit receives training rows only."""
    def __init__(self, checkpoint="models/transformer/urlbert_tiny_v6", seed=42, device=None, max_length=256, encoder=None):
        self.encoder=encoder or URLBERTEncoder(checkpoint,device,max_length); self.seed=seed
        self.scaler=StandardScaler(); self.head=SGDClassifier(loss="log_loss",alpha=1e-4,random_state=seed,average=True)
    def fit_embeddings(self, X, y, epochs=5, batch_size=4096):
        y=np.asarray(y,dtype=np.uint8)
        for start in range(0,len(y),batch_size): self.scaler.partial_fit(X[start:start+batch_size])
        rng=np.random.default_rng(self.seed)
        for epoch in range(epochs):
            order=rng.permutation(len(y))
            for start in range(0,len(y),batch_size):
                ix=order[start:start+batch_size]
                Z=self.scaler.transform(X[ix]).astype(np.float32,copy=False)
                self.head.partial_fit(Z,y[ix],classes=np.array([0,1],dtype=np.uint8))
        self.fitted_=True; return self
    def decision_from_embeddings(self,X):
        out=np.empty(len(X),dtype=np.float32)
        for start in range(0,len(X),4096): out[start:start+4096]=self.head.decision_function(self.scaler.transform(X[start:start+4096]).astype(np.float32,copy=False))
        return out
    def predict_from_embeddings(self,X):
        score=self.decision_from_embeddings(X); return (score>=0).astype(np.uint8)
    def predict_url(self,url): return int(self.predict_batch([url])[0])
    def predict_batch(self,urls,batch_size=16):
        X=self.encoder.encode([validate_url(x) for x in urls],batch_size); return self.predict_from_embeddings(X)
    def save_head(self,path):
        np.savez_compressed(path,coef=self.head.coef_,intercept=self.head.intercept_,mean=self.scaler.mean_,scale=self.scaler.scale_)
        Path(str(path)+".json").write_text(json.dumps({"seed":self.seed,"max_length":self.encoder.max_length,"pooling":"concatenated CLS and attention-masked mean","classes":["good","bad"]},indent=2)+"\n",encoding="utf-8")
    @classmethod
    def load_head(cls,path,checkpoint="models/transformer/urlbert_tiny_v6",device=None):
        obj=cls(checkpoint=checkpoint,device=device)
        with np.load(path,allow_pickle=False) as z:
            obj.scaler.mean_=z["mean"]; obj.scaler.scale_=z["scale"]; obj.scaler.var_=obj.scaler.scale_**2; obj.scaler.n_features_in_=len(obj.scaler.mean_); obj.scaler.n_samples_seen_=1
            obj.head.coef_=z["coef"]; obj.head.intercept_=z["intercept"]; obj.head.classes_=np.array([0,1]); obj.head.n_features_in_=obj.head.coef_.shape[1]
        obj.fitted_=True
        return obj
