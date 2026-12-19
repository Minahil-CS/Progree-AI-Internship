# Progree AI Internship — Tasks 2, 3 & 4

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/NLP-Scikit--Learn%20%7C%20NLTK-F7931E?style=for-the-badge" alt="NLP" />
  <img src="https://img.shields.io/badge/Algorithms-A*%20%7C%20Dijkstra-2E7D32?style=for-the-badge" alt="Pathfinding" />
  <img src="https://img.shields.io/badge/Computer%20Vision-OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV" />
  <img src="https://img.shields.io/badge/Reproducible-Fixed%20Seeds-blue?style=for-the-badge" alt="Reproducible" />
</p>

**Author:** Minahil Fatima  
**Program:** Progree Artificial Intelligence Internship  
**Repository:** [Minahil-CS/Progree-AI-Internship](https://github.com/Minahil-CS/Progree-AI-Internship)

End-to-end, reproducible implementations across **Natural Language Processing**, **Classical Search & Pathfinding**, and **Real-Time Computer Vision**. Every script is tested, uses fixed random seeds, and ships with generated metrics, plots, animations, and documentation.

---

## 📋 Overview & Results

| Task | Folder | Focus | Key Result |
| :--- | :--- | :--- | :--- |
| **Task 2** | [`task2_sentiment_classifier/`](./task2_sentiment_classifier) | 3-class NLP sentiment classifier (TF-IDF, stop-words, lemmatization, Multinomial Naive Bayes) | **Macro-F1 0.786** on 15,662 sentences |
| **Task 3** | [`task3_pathfinding_agent/`](./task3_pathfinding_agent) | A\* and Dijkstra implemented from scratch, benchmarked on grids and mazes | **79.6% fewer nodes expanded**, **76% faster**, identical optimal paths |
| **Task 4** | [`task4_cv_pipeline/`](./task4_cv_pipeline) | OpenCV real-time shape detector, tracker, count overlay, and 5-page whitepaper | **F1 0.910**, **712 FPS on CPU** |

---

## 🗂 Repository Structure

```text
Progree-AI-Internship/
├── task2_sentiment_classifier/
│   ├── sentiment_classifier.py
│   ├── README.md
│   └── results/
│       ├── classification_report.txt
│       ├── confusion_matrix.png
│       ├── metrics.json
│       ├── misclassified_examples.txt
│       ├── model_comparison.png
│       ├── sentiment_model.joblib
│       └── top_features.txt
├── task3_pathfinding_agent/
│   ├── pathfinding_agent.py
│   ├── README.md
│   └── results/
│       ├── astar_vs_dijkstra.gif
│       ├── benchmark_charts.png
│       ├── benchmark_runs.csv
│       ├── benchmark_summary.csv
│       ├── overall_summary.json
│       ├── path_optimization_log.txt
│       └── path_visualizations.png
├── task4_cv_pipeline/
│   ├── cv_pipeline.py
│   ├── build_whitepaper.js
│   ├── Task4_Performance_Whitepaper.pdf
│   ├── Task4_Performance_Whitepaper.docx
│   ├── README.md
│   └── results/
│       ├── ablation_and_stage_cost.png
│       ├── annotated_output.mp4
│       ├── annotated_preview.gif
│       ├── confusion_matrix.png
│       ├── counts_over_time.png
│       ├── latency_per_frame.png
│       ├── metrics.json
│       ├── per_frame_metrics.csv
│       ├── pipeline_stages.png
│       ├── sample_frames.png
│       └── summary.txt
├── requirements.txt
└── README.md
```
# ⚙️ Setup
Bash
# 1. Clone the repository
git clone [https://github.com/Minahil-CS/Progree-AI-Internship.git](https://github.com/Minahil-CS/Progree-AI-Internship.git)
cd Progree-AI-Internship

# 2. Create and activate a virtual environment
python -m venv venv

# Windows (PowerShell)
venv\Scripts\activate
# Linux / macOS
# source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
🚀 Usage
Task 2 — Sentiment Classifier
Bash
# Train & evaluate (downloads NLTK data on first run)
python task2_sentiment_classifier/sentiment_classifier.py

# Predict sentiment for custom text
python task2_sentiment_classifier/sentiment_classifier.py --predict "A wonderful, moving film"
Task 3 — Pathfinding Agent
Bash
# Run A* vs Dijkstra benchmarks and generate visualizations
python task3_pathfinding_agent/pathfinding_agent.py
Task 4 — Real-Time CV Pipeline
Bash
# Run pipeline and generate video, figures, and metrics
python task4_cv_pipeline/cv_pipeline.py

# Live webcam demo (press 'q' to quit)
python task4_cv_pipeline/cv_pipeline.py --source 0
📊 Key Visuals & Artifacts
Task 2: Confusion matrix, model comparison chart, top predictive features, and misclassified examples inside task2_sentiment_classifier/results/.

Task 3: Animated astar_vs_dijkstra.gif, benchmark CSVs, and path visualizations inside task3_pathfinding_agent/results/.

Task 4: annotated_preview.gif, annotated_output.mp4, latency/ablation plots, and the full performance whitepaper (Task4_Performance_Whitepaper.pdf) inside task4_cv_pipeline/.

📬 Connect
GitHub: Minahil-CS
