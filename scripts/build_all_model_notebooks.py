import json, platform
from pathlib import Path
root=Path(__file__).resolve().parents[1]
base=root/'research_notebooks'/'all_models'
models=[
('01_logistic_regression_char_tfidf','logistic_regression_char_tfidf','Logistic Regression + Character TF-IDF','logistic_regression'),
('02_multinomial_nb_char_tfidf','multinomial_nb_char_tfidf','Multinomial Naive Bayes + Character TF-IDF','multinomial_naive_bayes'),
('03_linear_svm_char_tfidf','linear_svm_char_tfidf','Linear SVM + Character TF-IDF','linear_svm'),
('04_linear_svm_structural_features','linear_svm_structural_features','Linear SVM + Structural Features','structural_features_linear_svm'),
('05_linear_svm_char_structural','linear_svm_char_structural','Linear SVM + Character + Structural','combined_char_tfidf_structural_linear_svm'),
('06_frozen_urlbert_linear_head','frozen_urlbert_linear_head','Frozen URLBERT + Linear Head','transformer'),
('07_hybrid_char_structural_urlbert_linearsvc','hybrid_char_structural_urlbert_linearsvc','Hybrid: Character + Structural + URLBERT + LinearSVC','hybrid'),]
setup='''from pathlib import Path
import sys, json, csv
ROOT=Path.cwd().resolve()
while not (ROOT/'src').is_dir() and ROOT!=ROOT.parent: ROOT=ROOT.parent
if not (ROOT/'src').is_dir(): raise RuntimeError('Start Jupyter in this repository or a child folder')
sys.path.insert(0,str(ROOT))
from src.baseline_models import verify_prepared_split, evaluate_predictions
from sklearn.metrics import classification_report, confusion_matrix
v=verify_prepared_split(ROOT/'Dataset/phishing_site_urls.csv',ROOT/'data/splits')
y_train,y_test=v['y_train'],v['y_test']
print('Verified fixed seed-42 split:',len(y_train),'train /',len(y_test),'test; positive class bad')
'''
train_cells={
'logistic_regression':'''from src.baseline_models import default_vectorizer, default_models
from threadpoolctl import threadpool_limits
vec=default_vectorizer(); X_train=vec.fit_transform(v['train_urls']); X_test=vec.transform(v['test_urls'])
model=default_models()["logistic_regression"]
with threadpool_limits(limits=1): model.fit(X_train,y_train); prediction=model.predict(X_test); score=model.predict_proba(X_test)[:,1]
''',
'multinomial_naive_bayes':'''from src.baseline_models import default_vectorizer, default_models
from threadpoolctl import threadpool_limits
vec=default_vectorizer(); X_train=vec.fit_transform(v['train_urls']); X_test=vec.transform(v['test_urls'])
model=default_models()["multinomial_naive_bayes"]
with threadpool_limits(limits=1): model.fit(X_train,y_train); prediction=model.predict(X_test); score=model.predict_log_proba(X_test)[:,1]
''',
'linear_svm':'''from src.baseline_models import default_vectorizer, default_models
from threadpoolctl import threadpool_limits
vec=default_vectorizer(); X_train=vec.fit_transform(v['train_urls']); X_test=vec.transform(v['test_urls'])
model=default_models()["linear_svm"]
with threadpool_limits(limits=1): model.fit(X_train,y_train); prediction=model.predict(X_test); score=model.decision_function(X_test)
''',
'structural_features_linear_svm':'''from src.url_feature_experiments import make_pipelines
from threadpoolctl import threadpool_limits
model=make_pipelines()["structural_features_linear_svm"]
with threadpool_limits(limits=1): model.fit(v['train_urls'],y_train); prediction=model.predict(v['test_urls']); score=model.decision_function(v['test_urls'])
''',
'combined_char_tfidf_structural_linear_svm':'''from src.url_feature_experiments import make_pipelines
from threadpoolctl import threadpool_limits
model=make_pipelines()["combined_char_tfidf_structural_linear_svm"]
with threadpool_limits(limits=1): model.fit(v['train_urls'],y_train); prediction=model.predict(v['test_urls']); score=model.decision_function(v['test_urls'])
'''}
for folder,name,title,key in models:
 d=base/folder; d.mkdir(parents=True,exist_ok=True)
 cells=[]
 cells.append({'cell_type':'markdown','metadata':{},'source':[f'# {title}\n','\n','Standalone reproducible model evaluation on the repository’s verified seed-42, URL-disjoint split. Positive class is phishing (`bad`). Feature fitting uses training rows only. No network requests are made for submitted URLs.\n']})
 cells.append({'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],'source':setup.splitlines(True)})
 if key in train_cells:
  cells.append({'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],'source':train_cells[key].splitlines(True)})
  evaluation='''metrics=evaluate_predictions(y_test,prediction,score)
print(f"Accuracy: {metrics['accuracy']:.4%}")
print(f"Precision: {metrics['precision_bad']:.4%}")
print(f"Recall: {metrics['recall_bad']:.4%}")
print(f"F1: {metrics['f1_bad']:.4%}")
print(f"ROC-AUC: {metrics['roc_auc']:.4%}")
print('Classification report (good=legitimate, bad=phishing):')
print(classification_report(y_test,prediction,target_names=['good','bad'],digits=4,zero_division=0))
print('Confusion matrix (actual rows, predicted columns; good,bad):')
print(confusion_matrix(y_test,prediction,labels=[0,1]))
'''
  cells.append({'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],'source':evaluation.splitlines(True)})
 else:
  script='run_transformer_experiments.py' if key=='transformer' else 'run_hybrid_experiments.py'
  model_name='frozen_urlbert_tiny_v6' if key=='transformer' else 'char_tfidf_structural_urlbert_embedding_linear_svm'
  code=f'''import runpy, os
os.chdir(ROOT)
runpy.run_path(str(ROOT/'scripts'/'{script}'),run_name='__main__')
with (ROOT/'results'/'{ 'transformer_predictions.csv' if key=='transformer' else 'hybrid_predictions.csv' }').open(encoding='utf-8-sig',newline='') as f: saved=list(csv.DictReader(f))
prediction=[int(r['predicted']) for r in saved]
score=[float(r['decision_score']) for r in saved]
assert len(prediction)==len(y_test)
metrics=evaluate_predictions(y_test,prediction,score)
print(f"Accuracy: {{metrics['accuracy']:.4%}}")
print(f"Precision: {{metrics['precision_bad']:.4%}}")
print(f"Recall: {{metrics['recall_bad']:.4%}}")
print(f"F1: {{metrics['f1_bad']:.4%}}")
print(f"ROC-AUC: {{metrics['roc_auc']:.4%}}")
print('Classification report (good=legitimate, bad=phishing):')
print(classification_report(y_test,prediction,target_names=['good','bad'],digits=4,zero_division=0))
print('Confusion matrix (actual rows, predicted columns; good,bad):')
print(confusion_matrix(y_test,prediction,labels=[0,1]))
'''
  cells.append({'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],'source':code.splitlines(True)})
 nb={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3 (ipykernel)','language':'python','name':'python3'},'language_info':{'name':'python','version':platform.python_version()}},'nbformat':4,'nbformat_minor':5}
 (d/f'{name}.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
print('Created 7 standalone notebooks, UTF-8 without BOM.')



