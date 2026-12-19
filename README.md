# Progree AI Internship - Tasks 2, 3 & 4

**Author:** Minahil Fatima | **Program:** Progree Artificial Intelligence Internship

All code is tested and every result in this repository was produced by the scripts here (fixed random seeds).

| Task | Folder | What it is | Headline result |
|---|---|---|---|
| 1 (optional) | `task1_linkedin/` | LinkedIn caption (tag Progree + required hashtags) | - |
| 2 | `task2_sentiment_classifier/` | 3-class NLP sentiment classifier (TF-IDF, stop-words, lemmatization, F1) | Macro-F1 **0.785** (Multinomial NB), 15,662 sentences |
| 3 | `task3_pathfinding_agent/` | A* and Dijkstra written from scratch, benchmarked on grids and mazes | A* expands **79.6% fewer nodes**, **76% faster**, same optimal paths |
| 4 | `task4_cv_pipeline/` | OpenCV real-time shape detector + tracker + count overlay + 5-page whitepaper | F1 **0.910**, **712 FPS** on CPU |

## Setup
```bash
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Run
```bash
python task2_sentiment_classifier/sentiment_classifier.py        # ~25 s, downloads NLTK data on first run
python task2_sentiment_classifier/sentiment_classifier.py --predict "A wonderful, moving film"
python task3_pathfinding_agent/pathfinding_agent.py              # ~5 s
python task4_cv_pipeline/cv_pipeline.py                          # ~20 s, writes video + figures + metrics
python task4_cv_pipeline/cv_pipeline.py --source 0               # live webcam demo (press q to quit)
```

## Push to GitHub
```bash
git init && git add . && git commit -m "Progree AI internship: tasks 2, 3, 4"
git branch -M main
git remote add origin https://github.com/<your-username>/Progree-AI-Internship.git
git push -u origin main
```
