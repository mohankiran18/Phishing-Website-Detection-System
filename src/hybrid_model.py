"""Sparse character TF-IDF + structural + frozen URLBERT feature fusion."""
from __future__ import annotations
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.random_projection import GaussianRandomProjection
from sklearn.svm import LinearSVC
from src.url_features import extract_feature_array
from src.baseline_models import default_vectorizer

def fuse_features(tfidf, structural, embeddings, structural_scaler=None, embedding_scaler=None, fit=False, projection=None):
    if tfidf.shape[0]!=len(structural) or tfidf.shape[0]!=len(embeddings): raise ValueError("Feature row counts must agree")
    if projection is None:
        projection=GaussianRandomProjection(n_components=min(16, embeddings.shape[1]), random_state=42).fit(np.zeros((2,embeddings.shape[1]),dtype=np.float32))
    projected=projection.transform(embeddings).astype(np.float32,copy=False)
    if fit:
        structural_scaler=StandardScaler().fit(structural)
        embedding_scaler=StandardScaler().fit(projected)
    if structural_scaler is None or embedding_scaler is None: raise ValueError("Fitted scalers are required")
    dense=np.hstack((structural_scaler.transform(structural),embedding_scaler.transform(projected))).astype(np.float32,copy=False)
    return sparse.hstack((tfidf,sparse.csr_matrix(dense)),format="csr",dtype=np.float32),structural_scaler,embedding_scaler,projection

class HybridURLDetector:
    def __init__(self,seed=42,checkpoint="models/transformer/urlbert_tiny_v6",encoder=None):
        self.seed=seed; self.checkpoint=checkpoint; self.encoder=encoder
        self.vectorizer=default_vectorizer(); self.structural_scaler=StandardScaler(); self.embedding_scaler=StandardScaler(); self.projection=GaussianRandomProjection(n_components=16,random_state=42); self.classifier=LinearSVC(C=1.0,dual="auto",max_iter=2000,tol=1e-3,random_state=seed)
    def fit_features(self,urls,embeddings,y):
        Xtf=self.vectorizer.fit_transform(urls); S=extract_feature_array(urls); X,self.structural_scaler,self.embedding_scaler,self.projection=fuse_features(Xtf,S,embeddings,fit=True,projection=self.projection); self.classifier.fit(X,y); self.fitted_=True; return self
    def decision_features(self,urls,embeddings,structural_urls=None):
        Xtf=self.vectorizer.transform(urls); S=extract_feature_array(structural_urls if structural_urls is not None else urls); X,_,_,_=fuse_features(Xtf,S,embeddings,self.structural_scaler,self.embedding_scaler,projection=self.projection); return self.classifier.decision_function(X)
    def predict_batch(self,urls,batch_size=16):
        if self.encoder is None:
            from src.transformer_model import URLBERTEncoder
            self.encoder=URLBERTEncoder(self.checkpoint)
        emb=self.encoder.encode(urls,batch_size); scores=self.decision_features(urls,emb); return (scores>=0).astype(np.uint8)
    def predict_url(self,url): return int(self.predict_batch([url])[0])
    def save(self,path):
        import joblib
        joblib.dump({"vectorizer":self.vectorizer,"structural_scaler":self.structural_scaler,"embedding_scaler":self.embedding_scaler,"projection":self.projection,"classifier":self.classifier},path,compress=3)
    @classmethod
    def load(cls,path,seed=42,checkpoint="models/transformer/urlbert_tiny_v6"):
        import joblib
        values=joblib.load(path)
        obj=cls(seed,checkpoint=checkpoint); obj.vectorizer=values["vectorizer"]; obj.structural_scaler=values["structural_scaler"]; obj.embedding_scaler=values["embedding_scaler"]; obj.projection=values["projection"]; obj.classifier=values["classifier"]; obj.fitted_=True
        return obj
