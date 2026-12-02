import numpy as np,pytest
from scipy import sparse
from sklearn.svm import LinearSVC
from src.hybrid_model import fuse_features
def test_fusion_shape_and_row_guard():
 X=sparse.eye(3,format="csr",dtype=np.float32); S=np.arange(6,dtype=np.float32).reshape(3,2); E=np.arange(12,dtype=np.float32).reshape(3,4)
 Z,ss,es,proj=fuse_features(X,S,E,fit=True); assert Z.shape==(3,9); assert sparse.issparse(Z)
 with pytest.raises(ValueError):fuse_features(X,S,E[:2],fit=True)
def test_label_mapping_and_order():
 from src.transformer_model import LABEL_TO_INT
 assert LABEL_TO_INT=={"good":0,"bad":1}


def test_hybrid_artifact_round_trip(tmp_path):
 from src.hybrid_model import HybridURLDetector
 from src.baseline_models import default_vectorizer
 from src.url_features import extract_feature_array
 from sklearn.preprocessing import StandardScaler
 from sklearn.random_projection import GaussianRandomProjection
 from sklearn.svm import LinearSVC
 import joblib
 urls=["http://good.example/a","https://good.example/b","http://bad.login.invalid/a","https://verify.invalid/b"]
 y=np.array([0,0,1,1],dtype=np.uint8); emb=np.arange(4*256,dtype=np.float32).reshape(4,256)
 obj=HybridURLDetector(); obj.vectorizer=default_vectorizer(); obj.vectorizer.min_df=1; obj.vectorizer.max_features=200
 obj.projection=GaussianRandomProjection(n_components=16,random_state=42); obj.projection.fit(np.zeros((2,256),dtype=np.float32))
 obj.structural_scaler=StandardScaler().fit(extract_feature_array(urls)); obj.embedding_scaler=StandardScaler().fit(obj.projection.transform(emb))
 X,_,_,_=fuse_features(obj.vectorizer.fit_transform(urls),extract_feature_array(urls),emb,obj.structural_scaler,obj.embedding_scaler,projection=obj.projection)
 obj.classifier=LinearSVC().fit(X,y); path=tmp_path/"hybrid.joblib"; obj.save(path); restored=HybridURLDetector.load(path)
 assert np.allclose(obj.decision_features(urls,emb),restored.classifier.decision_function(X))
