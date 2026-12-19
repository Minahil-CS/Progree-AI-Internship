# Task 2 - Multi-Class NLP Sentiment Classifier

**Classes:** negative / neutral / positive. **Run:** `python sentiment_classifier.py` (add `--predict "text"` to classify a sentence).

**Data (NLTK, downloaded automatically):** 5,331 positive + 5,331 negative movie-review snippets (Pang & Lee sentence polarity) and 5,000 objective plot sentences used as the *neutral* class (Pang & Lee subjectivity corpus) = 15,662 sentences. Note: neutral comes from a different text source, so its high F1 is partly stylistic.

**Pipeline:** lowercase -> remove punctuation/digits -> stop-word removal (negations such as *not/no/never* are kept because they flip sentiment) -> POS-aware WordNet lemmatization -> TF-IDF (unigrams+bigrams, `min_df=2`, sublinear tf) -> classifier.

**Evaluation:** stratified 80/20 split, 5-fold CV on the training part, model chosen by CV macro-F1 (not by the test set).

| Model | CV macro-F1 | Test accuracy | Test macro-F1 |
|---|---|---|---|
| Logistic Regression | 0.760 | 0.774 | 0.776 |
| Linear SVM | 0.760 | 0.776 | 0.777 |
| **Multinomial NB (selected)** | **0.772** | **0.783** | **0.785** |

Per-class F1 of the selected model: negative 0.735, neutral 0.881, positive 0.740.

`results/`: `metrics.json`, `classification_report.txt`, `confusion_matrix.png`, `model_comparison.png`, `top_features.txt`, `misclassified_examples.txt`, `sentiment_model.joblib`.
