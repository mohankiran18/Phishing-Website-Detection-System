# Reference baseline analysis

## Attribution
The inspected code is the cloned reference repository at https://github.com/codejay411/Phishing-Website-Detection-System. Its app, notebooks, CSV, and model artifacts remain the identifiable reference baseline. No baseline file is changed by the data preparation work.

## Dataset
Dataset/phishing_site_urls.csv contains 549,346 rows and URL, Label columns. Direct source inspection found 392,924 good (71.526%) and 156,422 bad (28.474%) labels, no missing fields, URL length 1–2,307 (mean 50.74), 42,151 repeated rows beyond each URL's first occurrence, 34,923 repeating URL values, and one normalized URL group with conflicting labels across three rows. These are raw dataset facts, not cleaned modeling-cohort statistics.

## Architecture and preprocessing
app.py loads vectorizer.pkl and phishing.pkl at import, takes a form URL, strips an initial HTTP(S) prefix and optional www with a regex, runs CountVectorizer transform and model prediction, then renders templates/index.html. phishing_mnb.pkl is not used by the app.

The main notebook tokenizes with NLTK RegexpTokenizer(r'[A-Za-z]+'), applies English Snowball stemming, joins tokens, and uses scikit-learn CountVectorizer. It fits the vectorizer on the full dataset before an unseeded, unstratified 80/20 split, exposing test vocabulary to preprocessing. This also discards digits and punctuation. It trains Logistic Regression and Multinomial Naive Bayes.

word2vec.ipynb sketches mean Word2Vec token embeddings, XGBoost, and a RoBERTa sequence classifier. Word2Vec is trained on all data before splitting; XGBoost fitting is commented out. RoBERTa uses a random 1% split without a fixed seed and is not a controlled comparison or integrated service.

## Historical notebook outputs
Saved outputs in the main notebook show Logistic Regression accuracy 0.9654 on its historical test split, training accuracy 0.9798, and Multinomial Naive Bayes accuracy 0.9580. The printed classification report gives 0.97 accuracy, but its call reverses the intended y_true/y_pred arguments. These are historical, unreproduced notebook outputs and are not valid controlled comparison results.

## Dependencies, artifacts, limitations, security
requirements.txt is empty. Notebook imports/reference code include Flask, pandas, NumPy, Matplotlib, NLTK, scikit-learn, WordCloud, Gensim, XGBoost, Transformers, Datasets, and PyTorch, with no pinned versions. vectorizer.pkl, phishing.pkl, and phishing_mnb.pkl exist; pickle loading can execute code, and this audit did not deserialize them.

Key limits: preprocessing leakage; unseeded/unstratified split; URL duplicates may cross partitions; duplicate/conflicting labels; no punctuation/digit features; weak comparability of historical metrics; no validation, explanations, calibrated risk, or navigation prevention. The app does not fetch the supplied URL, so the flow itself does not make URL-based server requests, but it runs with Flask debug=True when invoked directly. Pickles require trusted provenance. The template depends on external CDNs and has unrelated placeholder content.

Reuse boundary: retain original files as attributed baseline. New experiments use the separate protocol and never overwrite those files.
