"""
Task 4 - Computer Vision Object Detector & Frame-by-Frame Segmenter Pipeline
Progree AI Internship | Author: Minahil Fatima

Real-time OpenCV pipeline (no deep-learning weights needed):
  BGR frame -> grayscale -> Gaussian filter -> adaptive threshold -> morphology (open/close)
  -> contour extraction (pixel bounds) -> polygon approximation -> shape class (triangle / square /
  pentagon / circle) -> centroid tracker (persistent IDs) -> overlay with dynamic per-class COUNT vector.

Sources:
  --source synthetic   (default) reproducible 640x480 video with moving shapes, uneven lighting, noise and
                       overlaps. Ground truth is known, so detection / tracking metrics can be computed.
  --source 0           live webcam      |   --source path/to/video.mp4   your own video file
  (Webcam / video mode shows a live window - press q to quit. Metrics need ground truth, so they are only
   computed in synthetic mode; FPS and latency are always reported.)

Usage:  python cv_pipeline.py                 # full evaluation, writes results/
        python cv_pipeline.py --source 0      # live demo
"""
import argparse, json, time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)
W, H, FPS, N_FRAMES = 640, 480, 30, 300
CLASSES = ["triangle", "square", "pentagon", "circle"]
COLORS = {"triangle": (0, 165, 255), "square": (0, 200, 0), "pentagon": (255, 0, 200), "circle": (255, 160, 0), "unknown": (0, 0, 255)}
MIN_AREA, MAX_AREA = 500, 15000


# ======================================================================= synthetic data
class SyntheticVideo:
    """Moving shapes on a noisy background whose brightness varies left->right and over time."""

    def __init__(self, seed=1, n_shapes=6):
        self.rng = np.random.default_rng(seed)
        self.t = 0
        self.shapes = []
        for i in range(n_shapes):
            cls = CLASSES[i % 4]
            r = self.rng.uniform(20, 34) if cls == "circle" else self.rng.uniform(24, 40)
            g = int(self.rng.integers(20, 55))
            tint = self.rng.integers(-12, 13, size=3)
            self.shapes.append(dict(id=i, cls=cls, r=r,
                                    pos=self.rng.uniform([60, 60], [W - 60, H - 60]),
                                    vel=self.rng.uniform(-3.2, 3.2, 2) + np.array([0.8, 0.8]),
                                    ang=self.rng.uniform(0, 6.28), dang=self.rng.uniform(-0.05, 0.05),
                                    color=tuple(int(np.clip(g + d, 0, 255)) for d in tint)))
        ramp = np.linspace(100, 230, W, dtype=np.float32)
        self.ramp = np.tile(ramp, (H, 1))

    def _poly(self, s):
        n = {"triangle": 3, "square": 4, "pentagon": 5}[s["cls"]]
        a = s["ang"] + np.arange(n) * 2 * np.pi / n
        return np.stack([s["pos"][0] + s["r"] * np.cos(a), s["pos"][1] + s["r"] * np.sin(a)], 1).astype(np.int32)

    def _draw(self, canvas, s, color):
        if s["cls"] == "circle":
            cv2.circle(canvas, tuple(int(v) for v in s["pos"]), int(s["r"]), color, -1, cv2.LINE_AA)
        else:
            cv2.fillPoly(canvas, [self._poly(s)], color, cv2.LINE_AA)

    def next(self):
        self.t += 1
        offset = 22 * np.sin(2 * np.pi * self.t / 150)            # slowly drifting illumination
        bg = np.clip(self.ramp + offset, 0, 255)
        frame = np.stack([bg * 0.97, bg, bg * 1.02], -1)
        frame += self.rng.normal(0, 5, frame.shape)                # sensor noise
        frame = np.clip(frame, 0, 255).astype(np.uint8)
        for s in self.shapes:                                      # physics + wall bounce
            s["pos"] = s["pos"] + s["vel"]; s["ang"] += s["dang"]
            for k, lim in enumerate((W, H)):
                if s["pos"][k] < s["r"] + 4 or s["pos"][k] > lim - s["r"] - 4:
                    s["vel"][k] *= -1; s["pos"][k] = np.clip(s["pos"][k], s["r"] + 4, lim - s["r"] - 4)
        label = np.full((H, W), -1, np.int32)
        gt = []
        for s in self.shapes:                                      # draw back-to-front, track visibility
            self._draw(frame, s, s["color"])
            solo = np.zeros((H, W), np.uint8); self._draw(solo, s, 255)
            label[solo > 0] = s["id"]
            gt.append((s, solo))
        gts = []
        for s, solo in gt:
            full = int((solo > 0).sum()); vis = int((label == s["id"]).sum())
            x, y, w, h = cv2.boundingRect(solo)
            gts.append(dict(id=s["id"], cls=s["cls"], bbox=(x, y, w, h), ignore=(vis / max(full, 1)) < 0.6))
        return frame, gts


# ======================================================================= pipeline
def classify(contour):
    peri = cv2.arcLength(contour, True); area = cv2.contourArea(contour)
    approx = cv2.approxPolyDP(contour, 0.035 * peri, True)
    v = len(approx)
    circ = 4 * np.pi * area / (peri * peri + 1e-9)
    if v == 3: return "triangle"
    if v == 4: return "square"
    if v == 5: return "pentagon"
    if v >= 6 and circ > 0.80: return "circle"
    return "unknown"


def process(frame, method="adaptive"):
    """Returns detections + per-stage timings (ms). A detection = dict(cls, bbox, centroid, contour)."""
    t = [time.perf_counter()]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY);                       t.append(time.perf_counter())
    blur = cv2.GaussianBlur(gray, (5, 5), 0);                             t.append(time.perf_counter())
    if method == "adaptive":    # local mean threshold: robust to uneven illumination
        mask = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 101, 15)
    else:                       # baseline: one global Otsu threshold for the whole image
        _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    t.append(time.perf_counter())
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)); t.append(time.perf_counter())
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); t.append(time.perf_counter())
    dets = []
    for c in cnts:
        a = cv2.contourArea(c)
        if MIN_AREA <= a <= MAX_AREA:
            x, y, w, h = cv2.boundingRect(c)
            M = cv2.moments(c)
            dets.append(dict(cls=classify(c), bbox=(x, y, w, h), area=a,
                             centroid=(M["m10"] / M["m00"], M["m01"] / M["m00"]), contour=c))
    t.append(time.perf_counter())
    names = ["grayscale", "gaussian_blur", "threshold", "morphology", "contours", "classify"]
    return dets, mask, {n: (t[i + 1] - t[i]) * 1000 for i, n in enumerate(names)}


class CentroidTracker:
    def __init__(self, max_dist=70, max_missing=5):
        self.tracks, self.next_id, self.max_dist, self.max_missing = {}, 0, max_dist, max_missing

    def update(self, dets):
        unused = set(self.tracks)
        for d in dets:
            best, bd = None, self.max_dist
            for tid in unused:
                dist = np.hypot(d["centroid"][0] - self.tracks[tid]["c"][0], d["centroid"][1] - self.tracks[tid]["c"][1])
                if dist < bd: best, bd = tid, dist
            if best is None:
                best = self.next_id; self.next_id += 1
            else:
                unused.discard(best)
            self.tracks[best] = dict(c=d["centroid"], missing=0)
            d["track_id"] = best
        for tid in unused:
            self.tracks[tid]["missing"] += 1
        self.tracks = {k: v for k, v in self.tracks.items() if v["missing"] <= self.max_missing}
        return dets


def annotate(frame, dets, latency_ms, seen_ids):
    out = frame.copy()
    for d in dets:
        col = COLORS[d["cls"]]
        cv2.drawContours(out, [d["contour"]], -1, col, 2)
        x, y, w, h = d["bbox"]
        cv2.putText(out, f"{d['cls']} #{d['track_id']}", (x, max(y - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    counts = Counter(d["cls"] for d in dets)
    cv2.rectangle(out, (0, 0), (W, 30), (20, 20, 20), -1)
    hud = "  ".join(f"{c[:3].upper()}:{counts.get(c, 0)}" for c in CLASSES) + f"  | TOTAL:{len(dets)}  UNIQUE IDs:{len(seen_ids)}"
    cv2.putText(out, hud, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(out, f"{latency_ms:.1f} ms ({1000 / max(latency_ms, 1e-6):.0f} FPS)", (W - 190, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (120, 255, 120), 1, cv2.LINE_AA)
    return out


# ======================================================================= evaluation
def iou(a, b):
    ax, ay, aw, ah = a; bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx)); iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter / (aw * ah + bw * bh - inter + 1e-9)


def match_frame(dets, gts, thr=0.5):
    """Greedy IoU matching. Returns list of (det_idx, gt_idx, iou), unmatched dets, unmatched gts."""
    pairs = sorted(((iou(d["bbox"], g["bbox"]), i, j) for i, d in enumerate(dets) for j, g in enumerate(gts)), reverse=True)
    used_d, used_g, m = set(), set(), []
    for s, i, j in pairs:
        if s < thr: break
        if i in used_d or j in used_g: continue
        used_d.add(i); used_g.add(j); m.append((i, j, s))
    return m, [i for i in range(len(dets)) if i not in used_d], [j for j in range(len(gts)) if j not in used_g]


def run(method="adaptive", write_video=False, seed=1):
    vid = SyntheticVideo(seed=seed)
    tracker, seen = CentroidTracker(), set()
    writer = None
    if write_video:
        writer = cv2.VideoWriter(str(OUT / "annotated_output.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    stats = {c: dict(tp=0, fp=0, fn=0) for c in CLASSES}
    conf = np.zeros((len(CLASSES) + 1, len(CLASSES) + 2), int)    # rows: GT class (+none) | cols: pred class (+unknown, +missed)
    ious, frame_rows, stage_acc, last_track, id_switches = [], [], Counter(), {}, 0
    keep_frames = {}
    for f in range(N_FRAMES):
        frame, gts = vid.next()
        t0 = time.perf_counter()
        dets, mask, stages = process(frame, method)
        dets = tracker.update(dets)
        latency = (time.perf_counter() - t0) * 1000
        seen.update(d["track_id"] for d in dets)
        for k, v in stages.items(): stage_acc[k] += v

        m, ud, ug = match_frame(dets, gts)
        exact = True
        for i, j, s in m:
            g, d = gts[j], dets[i]
            if g["ignore"]: continue
            ious.append(s)
            if d["cls"] == g["cls"]: stats[g["cls"]]["tp"] += 1
            else:
                stats[g["cls"]]["fn"] += 1
                if d["cls"] in stats: stats[d["cls"]]["fp"] += 1
                exact = False
            conf[CLASSES.index(g["cls"]), CLASSES.index(d["cls"]) if d["cls"] in CLASSES else len(CLASSES)] += 1
            if d["cls"] == g["cls"]: pass
            if g["id"] in last_track and last_track[g["id"]] != d["track_id"]: id_switches += 1
            last_track[g["id"]] = d["track_id"]
        for j in ug:
            if not gts[j]["ignore"]:
                stats[gts[j]["cls"]]["fn"] += 1; exact = False
                conf[CLASSES.index(gts[j]["cls"]), len(CLASSES) + 1] += 1
        for i in ud:
            if dets[i]["cls"] in stats: stats[dets[i]["cls"]]["fp"] += 1
            conf[len(CLASSES), CLASSES.index(dets[i]["cls"]) if dets[i]["cls"] in CLASSES else len(CLASSES)] += 1
            exact = False
        n_gt = sum(not g["ignore"] for g in gts)
        frame_rows.append(dict(frame=f, latency_ms=round(latency, 3), detections=len(dets), gt_visible=n_gt,
                               exact_count_match=int(exact), **{f"det_{c}": sum(d["cls"] == c for d in dets) for c in CLASSES}))
        if write_video or f in (20, 100, 180, 260):
            ann = annotate(frame, dets, latency, seen)
            if write_video: writer.write(ann)
            if f in (20, 100, 180, 260): keep_frames[f] = (frame, mask, ann)
    if writer: writer.release()

    tp = sum(s["tp"] for s in stats.values()); fp = sum(s["fp"] for s in stats.values()); fn = sum(s["fn"] for s in stats.values())
    P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    per_class = {c: dict(precision=s["tp"] / max(s["tp"] + s["fp"], 1), recall=s["tp"] / max(s["tp"] + s["fn"], 1),
                         f1=2 * s["tp"] / max(2 * s["tp"] + s["fp"] + s["fn"], 1), **s) for c, s in stats.items()}
    lat = np.array([r["latency_ms"] for r in frame_rows])
    res = dict(method=method, frames=N_FRAMES, precision=P, recall=R, f1=2 * P * R / max(P + R, 1e-9),
               mean_iou=float(np.mean(ious)) if ious else 0.0, per_class=per_class,
               exact_count_frames_pct=100 * np.mean([r["exact_count_match"] for r in frame_rows]),
               id_switches=id_switches, unique_track_ids=len(seen), gt_objects=len(vid.shapes),
               latency_mean_ms=float(lat.mean()), latency_median_ms=float(np.median(lat)), latency_p95_ms=float(np.percentile(lat, 95)),
               latency_max_ms=float(lat.max()), fps_mean=float(1000 / lat.mean()),
               stage_ms={k: v / N_FRAMES for k, v in stage_acc.items()})
    return res, frame_rows, conf, keep_frames


# ======================================================================= plots / reports
def make_plots(ad, rows, conf, frames, ot):
    import pandas as pd
    df = pd.DataFrame(rows); df.to_csv(OUT / "per_frame_metrics.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.plot(df.frame, df.latency_ms, lw=0.9, color="#457b9d"); ax.axhline(ad["latency_mean_ms"], color="#e63946", ls="--", label=f"mean {ad['latency_mean_ms']:.2f} ms")
    ax.axhline(1000 / FPS, color="gray", ls=":", label="30-FPS budget (33.3 ms)")
    ax.set_xlabel("frame"); ax.set_ylabel("latency (ms)"); ax.set_title("Per-frame inference latency"); ax.legend(); ax.set_ylim(0, max(df.latency_ms.max() * 1.2, 5))
    plt.tight_layout(); plt.savefig(OUT / "latency_per_frame.png", dpi=150); plt.close()

    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.plot(df.frame, df.gt_visible, label="ground truth (visible objects)", color="black"); ax.plot(df.frame, df.detections, label="detected", color="#e63946", lw=0.9)
    ax.set_xlabel("frame"); ax.set_ylabel("object count"); ax.set_title("Object count: detected vs ground truth"); ax.legend(loc="lower left"); ax.set_ylim(0, 9)
    plt.tight_layout(); plt.savefig(OUT / "counts_over_time.png", dpi=150); plt.close()

    cols = CLASSES + ["unknown", "missed"]; rowsl = CLASSES + ["background"]
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    ax.imshow(conf, cmap="Blues")
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=30); ax.set_yticks(range(len(rowsl))); ax.set_yticklabels(rowsl)
    for i in range(conf.shape[0]):
        for j in range(conf.shape[1]): ax.text(j, i, conf[i, j], ha="center", va="center", color="white" if conf[i, j] > conf.max() / 2 else "black", fontsize=8)
    ax.set_xlabel("predicted"); ax.set_ylabel("ground truth"); ax.set_title("Shape classification confusion matrix (adaptive)")
    plt.tight_layout(); plt.savefig(OUT / "confusion_matrix.png", dpi=150); plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    x = np.arange(3); w = 0.38
    axes[0].bar(x - w / 2, [ad[k] for k in ("precision", "recall", "f1")], w, label="Adaptive threshold", color="#2a9d8f")
    axes[0].bar(x + w / 2, [ot[k] for k in ("precision", "recall", "f1")], w, label="Global Otsu", color="#e76f51")
    axes[0].set_xticks(x); axes[0].set_xticklabels(["precision", "recall", "F1"]); axes[0].set_ylim(0, 1.28); axes[0].legend(fontsize=8); axes[0].set_title("Thresholding ablation")
    st = ad["stage_ms"]; axes[1].barh(list(st)[::-1], [st[k] for k in list(st)[::-1]], color="#457b9d")
    axes[1].set_xlabel("ms / frame"); axes[1].set_title("Stage cost (adaptive pipeline)")
    plt.tight_layout(); plt.savefig(OUT / "ablation_and_stage_cost.png", dpi=150); plt.close()

    ks = sorted(frames)
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.4))
    for ax, k in zip(axes, ks):
        ax.imshow(cv2.cvtColor(frames[k][2], cv2.COLOR_BGR2RGB)); ax.set_title(f"frame {k}", fontsize=9); ax.axis("off")
    plt.tight_layout(); plt.savefig(OUT / "sample_frames.png", dpi=130); plt.close()

    k = ks[1]
    fr, mask, ann = frames[k]
    gray = cv2.GaussianBlur(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.3))
    for ax, im, t, cm in zip(axes, [cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), gray, otsu, mask, cv2.cvtColor(ann, cv2.COLOR_BGR2RGB)],
                             ["1. input frame", "2. grayscale + Gaussian", "3a. global Otsu (baseline)", "3b. adaptive + morphology", "4. contours, classes, counts"],
                             [None, "gray", "gray", "gray", None]):
        ax.imshow(im, cmap=cm); ax.set_title(t, fontsize=9); ax.axis("off")
    plt.tight_layout(); plt.savefig(OUT / "pipeline_stages.png", dpi=130); plt.close()


def write_gif_preview(n=100):
    cap = cv2.VideoCapture(str(OUT / "annotated_output.mp4")); frames = []; i = 0
    while len(frames) < n // 2:
        ok, f = cap.read()
        if not ok: break
        if i % 2 == 0:   # every 2nd frame, small + 64 colours -> light GIF for LinkedIn / README
            frames.append(Image.fromarray(cv2.cvtColor(cv2.resize(f, (320, 240)), cv2.COLOR_BGR2RGB)).quantize(64))
        i += 1
    cap.release()
    if frames: frames[0].save(OUT / "annotated_preview.gif", save_all=True, append_images=frames[1:], duration=66, loop=0)


def to_h264():
    """Re-encode the OpenCV mp4v video to H.264 so it plays in browsers / WhatsApp / LinkedIn (needs ffmpeg)."""
    import shutil, subprocess
    if shutil.which("ffmpeg"):
        src, tmp = OUT / "annotated_output.mp4", OUT / "tmp.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "26", str(tmp)], check=True)
        tmp.replace(src)


def evaluate():
    t0 = time.time()
    ad, rows, conf, frames = run("adaptive", write_video=True)
    ot, _, _, _ = run("otsu")
    make_plots(ad, rows, conf, frames, ot)
    write_gif_preview()
    to_h264()
    json.dump(dict(adaptive=ad, global_otsu=ot, resolution=f"{W}x{H}", frames=N_FRAMES), open(OUT / "metrics.json", "w"), indent=2, default=float)
    lines = [f"Adaptive: P={ad['precision']:.3f} R={ad['recall']:.3f} F1={ad['f1']:.3f} mIoU={ad['mean_iou']:.3f} | exact-count frames {ad['exact_count_frames_pct']:.1f}% | ID switches {ad['id_switches']}",
             f"Otsu    : P={ot['precision']:.3f} R={ot['recall']:.3f} F1={ot['f1']:.3f} mIoU={ot['mean_iou']:.3f} | exact-count frames {ot['exact_count_frames_pct']:.1f}%",
             f"Latency : mean {ad['latency_mean_ms']:.2f} ms | median {ad['latency_median_ms']:.2f} | p95 {ad['latency_p95_ms']:.2f} | max {ad['latency_max_ms']:.2f} | {ad['fps_mean']:.0f} FPS"]
    lines += [f"  {c:9s} P={v['precision']:.3f} R={v['recall']:.3f} F1={v['f1']:.3f} (tp {v['tp']}, fp {v['fp']}, fn {v['fn']})" for c, v in ad["per_class"].items()]
    lines += ["Stage ms/frame: " + ", ".join(f"{k} {v:.2f}" for k, v in ad["stage_ms"].items())]
    (OUT / "summary.txt").write_text("\n".join(lines)); print("\n".join(lines)); print(f"done in {time.time() - t0:.1f}s")


def live(source):
    cap = cv2.VideoCapture(int(source) if str(source).isdigit() else source)
    tracker, seen = CentroidTracker(), set()
    while True:
        ok, frame = cap.read()
        if not ok: break
        frame = cv2.resize(frame, (W, H))
        t0 = time.perf_counter(); dets, _, _ = process(frame); dets = tracker.update(dets)
        lat = (time.perf_counter() - t0) * 1000; seen.update(d["track_id"] for d in dets)
        cv2.imshow("Progree CV pipeline (q to quit)", annotate(frame, dets, lat, seen))
        if cv2.waitKey(1) & 0xFF == ord("q"): break
    cap.release(); cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--source", default="synthetic"); a = ap.parse_args()
    evaluate() if a.source == "synthetic" else live(a.source)
