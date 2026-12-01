"""Shared configuration helpers for the final stance experiments.
Uses the project's existing common.py and SoftmaxScratch implementation.
"""
import json
from pathlib import Path

from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from common import ROOT, text_features
from softmax import SoftmaxScratch

MODELS = ('M0 Majority', 'M1 Softmax', 'M2 Naive Bayes', 'M3 Linear SVM')


def output_dirs():
    results, figures = ROOT / 'results', ROOT / 'figures'
    results.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    return results, figures


def vectorizer_for(feature='bow_unigrams'):
    settings = {
        'bow_unigrams': (CountVectorizer, (1, 1)),
        'bow_bigrams': (CountVectorizer, (1, 2)),
        'tfidf_unigrams': (TfidfVectorizer, (1, 1)),
        'tfidf_bigrams': (TfidfVectorizer, (1, 2)),
    }
    if feature not in settings:
        raise ValueError(f'Unknown feature type: {feature}')
    cls, ngram_range = settings[feature]
    return cls(ngram_range=ngram_range, min_df=2)


def transform_frames(train, val, feature='bow_unigrams'):
    vec = vectorizer_for(feature)
    X_train = vec.fit_transform(text_features(train))
    X_val = vec.transform(text_features(val))
    return X_train, X_val, vec


def build_model(name, param=None):
    if name == 'M0 Majority':
        return DummyClassifier(strategy='most_frequent')
    if name == 'M1 Softmax':
        return SoftmaxScratch(learning_rate=0.5,
                              regularization=0.01 if param is None else float(param),
                              epochs=500)
    if name == 'M2 Naive Bayes':
        return MultinomialNB(alpha=1.0 if param is None else float(param))
    if name == 'M3 Linear SVM':
        return LinearSVC(C=1.0 if param is None else float(param),
                         max_iter=10000, random_state=42)
    raise ValueError(f'Unknown model: {name}')


def default_config():
    return {'model': 'M1 Softmax', 'feature': 'bow_unigrams', 'parameter': 0.01}


def read_selection(path=None):
    path = Path(path) if path else ROOT / 'results' / 'selected_model.json'
    if not path.exists():
        raise FileNotFoundError(f'Missing selected model config: {path}. Run tune_models.py first.')
    with path.open(encoding='utf-8') as fh:
        return json.load(fh)
