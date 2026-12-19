# Task 4 - Computer Vision Object Detector & Segmenter Pipeline

**Run:** `python cv_pipeline.py` (synthetic benchmark + metrics) | `python cv_pipeline.py --source 0` (webcam) | `--source video.mp4`

Pipeline: grayscale -> Gaussian filter (5x5) -> adaptive threshold (101 px block, C=15) -> morphology -> contours (pixel bounds)
-> polygon approximation -> class (triangle/square/pentagon/circle) -> centroid tracker -> overlay with live count vector.

Benchmark: 300 frames, 640x480, six moving shapes, uneven lighting, noise, overlaps; ground truth known.

| Metric | Adaptive (ours) | Global Otsu baseline |
|---|---|---|
| Precision / Recall / F1 | 0.991 / 0.842 / **0.910** | 0.993 / 0.533 / 0.693 |
| Mean IoU | 0.930 | 0.938 |
| Latency (mean / p95) | 1.41 / 1.70 ms (**712 FPS**) | - |
| ID switches | 10 | - |

Main failure mode: touching objects merge into one contour (97% of misses). Full analysis in `Task4_Performance_Whitepaper.pdf` (5 pages; `.docx` also included).

`results/`: `annotated_output.mp4`, `annotated_preview.gif`, `pipeline_stages.png`, `sample_frames.png`, `confusion_matrix.png`, `counts_over_time.png`, `latency_per_frame.png`, `ablation_and_stage_cost.png`, `per_frame_metrics.csv`, `metrics.json`, `summary.txt`.
`build_whitepaper.js` regenerates the whitepaper from `metrics.json` (needs Node + `docx`).
