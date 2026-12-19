"""
Task 2 - Multi-class NLP Sentiment Classifier
Progree AI Internship | Author: Minahil Fatima

Classes (3): positive | negative | neutral
Pipeline : raw text -> cleaning -> stop-word removal -> POS-aware lemmatization
           -> TF-IDF (unigrams + bigrams) -> classifier -> F1-score evaluation

Data (all from NLTK, free, downloaded automatically):
  * positive / negative : Pang & Lee sentence-polarity corpus (5,331 + 5,331 movie-review snippets)
  * neutral             : objective sentences of the Pang & Lee subjectivity corpus (5,000 factual plot sentences)

Usage:
  python sentiment_classifier.py                      # train + evaluate + save results/
  python sentiment_classifier.py --predict "I loved this film"   # classify new text
"""
import argparse, json, re, time, sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import nltk
from nltk.corpus import stopwords, wordnet, sentence_polarity, subjectivity
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (classification_report, confusion_matrix, f1_score,
                             accuracy_score, ConfusionMatrixDisplay)

SEED = 42
OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)
LABELS = ["negative", "neutral", "positive"]


def setup_nltk():
    for pkg in ["stopwords", "wordnet", "omw-1.4", "sentence_polarity", "subjectivity",
                "punkt", "punkt_tab", "averaged_perceptron_tagger_eng"]:
        nltk.download(pkg, quiet=True)


# ----------------------------------------------------------------- preprocessing
# Negations carry sentiment ("not good"), so they are KEPT even though NLTK lists them as stop-words.
KEEP = {"not", "no", "nor", "never", "n't", "against", "but"}
_lemm = None
_stop = None


def _wn_pos(tag):
    return {"J": wordnet.ADJ, "V": wordnet.VERB, "N": wordnet.NOUN, "R": wordnet.ADV}.get(tag[0], wordnet.NOUN)


def preprocess(text: str) -> str:
    """lowercase -> strip punctuation/digits -> remove stop-words -> lemmatize (POS-aware)."""
    global _lemm, _stop
    if _lemm is None:
        _lemm = WordNetLemmatizer()
        _stop = set(stopwords.words("english")) - KEEP
    text = text.lower().replace("n't", " not")
    tokens = re.findall(r"[a-z]+", text)
    tokens = [t for t in tokens if t not in _stop and len(t) > 1]
    tagged = nltk.pos_tag(tokens)
    return " ".join(_lemm.lemmatize(w, _wn_pos(t)) for w, t in tagged)


# ----------------------------------------------------------------- data
def load_data():
    texts, labels = [], []
    for cat, name in [("neg", "negative"), ("pos", "positive")]:
        for s in sentence_polarity.sents(categories=cat):
            texts.append(" ".join(s)); labels.append(name)
    for s in subjectivity.sents(categories="obj"):
        texts.append(" ".join(s)); labels.append("neutral")
    return texts, np.array(labels)


def build_models():
    tfidf = lambda: TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    return {
        "Logistic Regression": Pipeline([("tfidf", tfidf()), ("clf", LogisticRegression(max_iter=2000, C=4.0))]),
        "Linear SVM":          Pipeline([("tfidf", tfidf()), ("clf", LinearSVC(C=0.6))]),
        "Multinomial NB":      Pipeline([("tfidf", tfidf()), ("clf", MultinomialNB(alpha=0.3))]),
    }


def train():
    setup_nltk()
    t0 = time.time()
    raw, y = load_data()
    print(f"[data] {len(raw)} sentences | " + ", ".join(f"{l}: {(y == l).sum()}" for l in LABELS))
    X = [preprocess(t) for t in raw]
    print(f"[preprocess] done in {time.time() - t0:.1f}s")
    print(f"  example raw  : {raw[0]}\n  example clean: {X[0]}")

    Xtr, Xte, ytr, yte, raw_tr, raw_te = train_test_split(
        X, y, raw, test_size=0.2, stratify=y, random_state=SEED)

    models = build_models()
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    summary = {}
    for name, pipe in models.items():
        cv_f1 = cross_val_score(pipe, Xtr, ytr, cv=cv, scoring="f1_macro", n_jobs=-1)
        pipe.fit(Xtr, ytr)
        pred = pipe.predict(Xte)
        summary[name] = {
            "cv_f1_macro_mean": float(cv_f1.mean()), "cv_f1_macro_std": float(cv_f1.std()),
            "test_accuracy": float(accuracy_score(yte, pred)),
            "test_f1_macro": float(f1_score(yte, pred, average="macro")),
            "test_f1_weighted": float(f1_score(yte, pred, average="weighted")),
        }
        print(f"[{name:20s}] CV macro-F1 {cv_f1.mean():.4f} +/- {cv_f1.std():.4f} | "
              f"test acc {summary[name]['test_accuracy']:.4f} | test macro-F1 {summary[name]['test_f1_macro']:.4f}")

    best = max(summary, key=lambda k: summary[k]["cv_f1_macro_mean"])   # selected on CV, not on test set
    pipe = models[best]
    pred = pipe.predict(Xte)
    report = classification_report(yte, pred, labels=LABELS, digits=4)
    print(f"\nBest model (by CV macro-F1): {best}\n{report}")

    # ---- save artifacts
    (OUT / "classification_report.txt").write_text(f"Best model: {best}\n\n{report}")
    json.dump({"best_model": best, "models": summary,
               "n_train": len(Xtr), "n_test": len(Xte), "seed": SEED},
              open(OUT / "metrics.json", "w"), indent=2)

    cm = confusion_matrix(yte, pred, labels=LABELS)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ConfusionMatrixDisplay(cm, display_labels=LABELS).plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(f"Confusion matrix - {best}")
    plt.tight_layout(); plt.savefig(OUT / "confusion_matrix.png", dpi=150); plt.close()

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    names = list(summary); xs = np.arange(len(names)); w = 0.38
    ax.bar(xs - w / 2, [summary[n]["cv_f1_macro_mean"] for n in names], w, label="5-fold CV macro-F1")
    ax.bar(xs + w / 2, [summary[n]["test_f1_macro"] for n in names], w, label="Test macro-F1")
    ax.set_xticks(xs); ax.set_xticklabels(names); ax.set_ylim(0.6, 0.95); ax.legend(); ax.set_ylabel("F1 (macro)")
    ax.set_title("Model comparison")
    plt.tight_layout(); plt.savefig(OUT / "model_comparison.png", dpi=150); plt.close()

    # top features per class (works for linear models)
    clf = pipe.named_steps["clf"]
    weights = clf.coef_ if hasattr(clf, "coef_") else (
        clf.feature_log_prob_ - clf.feature_log_prob_.mean(axis=0, keepdims=True)
        if hasattr(clf, "feature_log_prob_") else None)
    if weights is not None:
        vocab = np.array(pipe.named_steps["tfidf"].get_feature_names_out())
        lines = []
        for i, cls in enumerate(clf.classes_):
            top = vocab[np.argsort(weights[i])[-15:][::-1]]
            lines.append(f"{cls:9s}: " + ", ".join(top))
        (OUT / "top_features.txt").write_text("\n".join(lines))
        print("\nTop features per class:\n" + "\n".join(lines))

    # misclassified examples
    wrong = [(raw_te[i], yte[i], pred[i]) for i in range(len(yte)) if yte[i] != pred[i]][:15]
    (OUT / "misclassified_examples.txt").write_text(
        "\n".join(f"TRUE={t:8s} PRED={p:8s} | {s}" for s, t, p in wrong))

    joblib.dump({"model": pipe, "name": best}, OUT / "sentiment_model.joblib")
    print(f"\nSaved results to {OUT}  (total {time.time() - t0:.1f}s)")


def predict(text):
    setup_nltk()
    bundle = joblib.load(OUT / "sentiment_model.joblib")
    pipe = bundle["model"]
    label = pipe.predict([preprocess(text)])[0]
    print(f"'{text}' -> {label}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--predict", type=str, help="classify one sentence using the saved model")
    a = ap.parse_args()
    predict(a.predict) if a.predict else train()
