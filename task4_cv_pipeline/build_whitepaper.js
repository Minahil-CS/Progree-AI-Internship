const fs = require('fs'); const path = require('path');
const { Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, WidthType, BorderStyle, AlignmentType, HeadingLevel, ShadingType, LevelFormat, ImageRun, Footer, PageNumber } = require('docx');
const R = path.join(__dirname, 'results');
const M = JSON.parse(fs.readFileSync(path.join(R, 'metrics.json')));
const A = M.adaptive, O = M.global_otsu;
const f3 = x => x.toFixed(3), f2 = x => x.toFixed(2), pct = x => (100 * x).toFixed(1) + '%';
const F = 'Arial', CW = 9746;

const png = n => { const b = fs.readFileSync(path.join(R, n)); return { data: b, w: b.readUInt32BE(16), h: b.readUInt32BE(20) }; };
const fig = (n, wpx, cap) => { const i = png(n); const hpx = Math.round(i.h * wpx / i.w); return [
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 80, after: 40 }, keepNext: true, children: [new ImageRun({ type: 'png', data: i.data, transformation: { width: wpx, height: hpx }, altText: { title: cap, description: cap, name: n } })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 140 }, children: [new TextRun({ text: cap, font: F, size: 18, italics: true, color: '444444' })] })]; };
const p = (t, o = {}) => new Paragraph({ spacing: { after: 110, line: 264 }, alignment: AlignmentType.JUSTIFIED, ...o, children: (Array.isArray(t) ? t : [t]).map(x => typeof x === 'string' ? new TextRun({ text: x, font: F, size: 21 }) : x) });
const b = t => new TextRun({ text: t, font: F, size: 21, bold: true });
const h1 = t => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const h2 = t => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const bullet = t => new Paragraph({ numbering: { reference: 'b', level: 0 }, spacing: { after: 60, line: 264 }, children: (Array.isArray(t) ? t : [t]).map(x => typeof x === 'string' ? new TextRun({ text: x, font: F, size: 21 }) : x) });

const bd = { style: BorderStyle.SINGLE, size: 4, color: 'BBBBBB' }; const borders = { top: bd, bottom: bd, left: bd, right: bd };
const table = (cols, header, rows, caption) => {
  const cell = (t, w, hd) => new TableCell({ width: { size: w, type: WidthType.DXA }, borders, margins: { top: 50, bottom: 50, left: 90, right: 90 },
    shading: hd ? { fill: 'DCE6F2', type: ShadingType.CLEAR, color: 'auto' } : undefined,
    children: [new Paragraph({ children: [new TextRun({ text: String(t), font: F, size: 19, bold: hd })] })] });
  return [new Paragraph({ spacing: { before: 100, after: 60 }, keepNext: true, children: [new TextRun({ text: caption, font: F, size: 19, bold: true })] }),
    new Table({ width: { size: CW, type: WidthType.DXA }, columnWidths: cols,
      rows: [new TableRow({ tableHeader: true, children: header.map((h, i) => cell(h, cols[i], true)) }),
        ...rows.map(r => new TableRow({ cantSplit: true, children: r.map((c, i) => cell(c, cols[i], false)) }))] }),
    new Paragraph({ spacing: { after: 100 }, children: [] })];
};

const pc = A.per_class; const stage = A.stage_ms; const stageSum = Object.values(stage).reduce((a, b) => a + b, 0);
const kids = [
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 80 }, children: [new TextRun({ text: 'Real-Time Shape Detection, Segmentation and Tracking with OpenCV', font: F, size: 34, bold: true, color: '1F3864' })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 60 }, children: [new TextRun({ text: 'A Model Performance Whitepaper', font: F, size: 26, color: '2E5597' })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 }, children: [new TextRun({ text: 'Progree AI Internship | Task 4 (Mini Project) | Author: Minahil Fatima | December 2026', font: F, size: 19, color: '555555' })] }),

  h1('Abstract'),
  p(`This whitepaper documents a real-time computer-vision pipeline built with OpenCV that extracts, classifies, counts and tracks geometric shapes in a video stream. The pipeline applies a Gaussian filter and an adaptive threshold, extracts target contours from pixel bounds, classifies each contour by polygon approximation, and overlays a dynamic per-class count vector on every frame. It was evaluated frame by frame on a ${M.frames}-frame synthetic video (${M.resolution}) with known ground truth, uneven lighting and sensor noise. The adaptive pipeline reached precision ${f3(A.precision)}, recall ${f3(A.recall)} and F1 ${f3(A.f1)} at a mean latency of ${f2(A.latency_mean_ms)} ms per frame (about ${Math.round(A.fps_mean)} FPS on CPU), while a global-Otsu baseline reached only F1 ${f3(O.f1)}. The main failure mode is merged contours when objects touch or overlap.`),

  h1('1. Introduction and Objectives'),
  p('The task asks for a real-time computer-vision pipeline that (i) applies adaptive threshold matrices and Gaussian filters to video streams, (ii) extracts shapes based on pixel bounds, (iii) overlays dynamic text count vectors onto target classes, and (iv) evaluates frame-by-frame inference metrics. This work implements all four requirements with classical OpenCV operators, so it runs on a CPU with no model weights. The contributions are:'),
  bullet('a complete detect-classify-track-count pipeline (cv_pipeline.py) that also runs on a webcam or a video file;'),
  bullet('a reproducible synthetic benchmark with ground truth, so precision, recall, IoU, count accuracy and ID switches can be measured rather than estimated by eye;'),
  bullet('an ablation showing why adaptive thresholding is needed under uneven illumination, and a per-stage latency breakdown.'),

  h1('2. System Design'),
  p('Figure 1 shows the processing stages on one frame. Table 1 lists the operations and their parameters.'),
  ...fig('pipeline_stages.png', 650, 'Figure 1. Pipeline stages: input, Gaussian-filtered grayscale, global Otsu baseline, adaptive threshold with morphology, final annotated frame.'),
  ...table([1500, 3000, 2900, 2346], ['Stage', 'OpenCV operation', 'Parameters', 'Purpose'], [
    ['1 Grayscale', 'cvtColor BGR to GRAY', '-', 'Single-channel intensity'],
    ['2 Gaussian filter', 'GaussianBlur', '5x5 kernel', 'Suppress sensor noise'],
    ['3 Adaptive threshold', 'adaptiveThreshold (MEAN_C, BINARY_INV)', 'block 101 px, C = 15', 'Local foreground mask'],
    ['4 Morphology', 'morphologyEx open, then close', '3x3 then 5x5', 'Remove specks, close gaps'],
    ['5 Contours', 'findContours (RETR_EXTERNAL)', 'area 500 to 15,000 px', 'Pixel bounds of each object'],
    ['6 Classification', 'approxPolyDP + circularity', 'epsilon = 0.035 x perimeter', 'Shape class'],
  ], 'Table 1. Pipeline stages and parameters.'),
  h2('2.1 Adaptive thresholding'),
  p(['A global threshold assumes the same background brightness everywhere. Here the background ramps from about 100 to 230 grey levels across the width and drifts by plus or minus 22 levels over time, so a single threshold either floods the dark side or loses objects on the bright side. The adaptive rule compares each pixel with the mean of its own 101x101 neighbourhood: a pixel is foreground if ', b('I(x,y) <= mean(x,y) - C'), '. The block size must be larger than the biggest object (here about 80 px); otherwise the interior of a large object has the same value as its local mean and is lost.']),
  h2('2.2 Shape classification and tracking'),
  p('Each contour is simplified with the Douglas-Peucker algorithm (epsilon = 3.5% of the perimeter). Three vertices give a triangle, four a square, five a pentagon, and six or more with circularity 4*pi*A/P^2 above 0.80 a circle; anything else is labelled unknown. A greedy nearest-centroid tracker (maximum jump 70 px, five missed frames allowed) gives each object a persistent ID.'),
  h2('2.3 Dynamic count vector overlay'),
  p('For every frame t the head-up display shows the count vector c(t) = [n_triangle, n_square, n_pentagon, n_circle], the total, the number of unique track IDs seen so far, and the measured latency. Contours are drawn in a class-specific colour with a label such as "square #3".'),

  h1('3. Experimental Setup'),
  p(`Hardware and data. Experiments ran on a CPU-only environment (no GPU). The benchmark video is generated by code with a fixed random seed: ${M.frames} frames of ${M.resolution} at 30 FPS containing six moving, rotating objects (two triangles, two squares, one pentagon, one circle) with dark colours, Gaussian sensor noise (sigma = 5), a left-to-right brightness ramp and a time-varying illumination offset. Objects bounce off the frame edges and sometimes touch or overlap.`),
  p(['Ground truth and metrics. The renderer records each object\'s class and bounding box in every frame. Objects that are less than 60% visible because of occlusion are ignored in scoring. A detection is a ', b('true positive'), ' if its bounding-box IoU with a ground-truth object is at least 0.5 and the class matches (greedy matching). Unmatched ground truth counts as a false negative; a wrong class counts as a false negative for the true class and a false positive for the predicted class. Reported measures are precision, recall, F1, mean IoU of matched boxes, the percentage of frames whose full count vector is exactly right, ID switches, and per-frame latency measured with a high-resolution timer around the whole processing call (filtering, thresholding, contours, classification and tracking).']),
  p('Scope note. This is a controlled synthetic benchmark chosen so that every metric is measurable. It shows how the pipeline behaves under illumination change, noise and overlap, but it is not a substitute for testing on real footage. No pre-trained deep-learning model (for example YOLO) was used.'),

  h1('4. Results'),
  h2('4.1 Detection and classification'),
  ...table([1800, 1500, 1300, 1300, 1300, 2546], ['Class', 'Precision', 'Recall', 'F1', 'TP / FP / FN', 'Comment'], [
    ...['triangle', 'square', 'pentagon', 'circle'].map(c => [c, f3(pc[c].precision), f3(pc[c].recall), f3(pc[c].f1), `${pc[c].tp} / ${pc[c].fp} / ${pc[c].fn}`,
      { triangle: 'No false positives', square: 'Some merged blobs', pentagon: '13 FPs from merged shapes', circle: 'Few confusions' }[c]]),
    ['All classes', f3(A.precision), f3(A.recall), f3(A.f1), `${Object.values(pc).reduce((a, v) => a + v.tp, 0)} / ${Object.values(pc).reduce((a, v) => a + v.fp, 0)} / ${Object.values(pc).reduce((a, v) => a + v.fn, 0)}`, `Mean IoU ${f3(A.mean_iou)}`],
  ], 'Table 2. Per-class results, adaptive pipeline (1,766 visible object instances over 300 frames).'),
  p(`Precision is very high (${f3(A.precision)}): when the pipeline names a class it is almost always right. Recall is lower (${f3(A.recall)}) because objects that touch are merged into one contour. The mean IoU of ${f3(A.mean_iou)} shows that contours follow the true object boundaries tightly. Figure 2 compares the detected count with the ground truth over time; the dips coincide with overlapping objects.`),
  ...fig('counts_over_time.png', 470, 'Figure 2. Detected object count versus ground-truth visible count per frame.'),
  ...fig('confusion_matrix.png', 400, 'Figure 3. Confusion matrix. "unknown" is a contour that matched no shape rule; "missed" means no detection.'),

  h2('4.2 Ablation: adaptive versus global thresholding'),
  ...table([3000, 1500, 1500, 1500, 2246], ['Method', 'Precision', 'Recall', 'F1', 'Exact-count frames'], [
    ['Adaptive (block 101, C 15)', f3(A.precision), f3(A.recall), f3(A.f1), A.exact_count_frames_pct.toFixed(1) + '%'],
    ['Global Otsu threshold', f3(O.precision), f3(O.recall), f3(O.f1), O.exact_count_frames_pct.toFixed(1) + '%'],
  ], 'Table 3. Thresholding ablation on the same video.'),
  p(`Both methods are precise, but the global Otsu threshold misses many objects: recall falls from ${f3(A.recall)} to ${f3(O.recall)} and F1 from ${f3(A.f1)} to ${f3(O.f1)}. In the third panel of Figure 1 the dark left edge of the frame is also turned into foreground, which fuses it with nearby objects. No frame had a fully correct count vector with Otsu, against ${A.exact_count_frames_pct.toFixed(1)}% of frames with the adaptive method. Local thresholding is therefore the key design choice under uneven lighting.`),

  h2('4.3 Frame-by-frame inference metrics'),
  ...table([3400, 2200, 4146], ['Metric', 'Value', 'Note'], [
    ['Mean latency per frame', `${f2(A.latency_mean_ms)} ms`, 'Whole pipeline incl. tracker'],
    ['Median / 95th percentile', `${f2(A.latency_median_ms)} / ${f2(A.latency_p95_ms)} ms`, 'Very stable between frames'],
    ['Worst frame', `${f2(A.latency_max_ms)} ms`, '30-FPS budget is 33.3 ms'],
    ['Throughput', `${Math.round(A.fps_mean)} FPS`, 'About 24x faster than real time'],
    ...Object.entries(stage).map(([k, v]) => [`  stage: ${k.replace('_', ' ')}`, `${f2(v)} ms`, `${(100 * v / stageSum).toFixed(0)}% of timed stages`]),
  ], 'Table 4. Latency and per-stage cost (CPU, 640x480).'),
  p('The pipeline is far inside the real-time budget. Adaptive thresholding is the most expensive stage, followed by morphology and the colour conversion. Latency stays flat over the whole video (Figure 4) because the cost depends mostly on image size, not on the number of objects.'),
  ...fig('latency_per_frame.png', 470, 'Figure 4. Per-frame latency; the first-frame spike is one-time warm-up.'),
  ...fig('ablation_and_stage_cost.png', 560, 'Figure 5. Left: thresholding ablation. Right: time per pipeline stage.'),

  h2('4.4 Tracking and counting'),
  p(`The video contains ${A.gt_objects} physical objects, but the tracker created ${A.unique_track_ids} unique IDs and made ${A.id_switches} ID switches. Each switch happens when two objects merge into one contour and then separate, so the centroid tracker assigns a new ID. The per-frame count vector was exactly correct on ${A.exact_count_frames_pct.toFixed(1)}% of frames, and the dips in Figure 2 show that the count is usually off by only one object at a time.`),
  ...fig('sample_frames.png', 650, 'Figure 6. Annotated output at frames 20, 100, 180 and 260 with class labels, track IDs and the count vector.'),

  h1('5. Error Analysis and Limitations'),
  bullet([b('Merged contours (main error). '), 'Of the 279 missed object instances, 272 (97%) occurred when the object\'s bounding box intersected another object\'s. External-contour extraction cannot separate touching objects, which also produced 53 "unknown" blobs.']),
  bullet([b('Parameter coupling. '), 'The adaptive block size must exceed the largest object, and C must be smaller than the local contrast. Both were tuned for this scene.']),
  bullet([b('Rule-based classes. '), 'Only four geometric classes exist; real objects need a learned detector.']),
  bullet([b('Simple tracker. '), 'Greedy nearest-centroid matching has no motion model, so it drops identity after merges.']),
  bullet([b('Synthetic data. '), 'Real video adds motion blur, shadows, texture and colour clutter that are not modelled here.']),

  h1('6. Conclusion and Future Work'),
  p(`A classical OpenCV pipeline detects, classifies, counts and tracks shapes in real time, running about ${Math.round(A.fps_mean)} FPS on a CPU with F1 ${f3(A.f1)} on a noisy, unevenly lit benchmark. Adaptive thresholding gave a clear improvement over a global threshold (F1 ${f3(A.f1)} against ${f3(O.f1)}). Next steps are: splitting merged blobs with a distance transform and watershed, replacing the tracker with a Kalman filter plus Hungarian assignment, and comparing against a pre-trained YOLO detector on real footage.`),

  h1('7. Reproducibility'),
  p('Everything is in the task4_cv_pipeline folder. Run "python cv_pipeline.py" to regenerate the video, all figures, metrics.json and summary.txt (fixed seed, about 20 seconds). Run "python cv_pipeline.py --source 0" for a live webcam demo or pass a video path. Latency figures vary slightly between machines; the detection metrics are deterministic.'),
];

const doc = new Document({
  styles: { default: { document: { run: { font: F, size: 21 } } },
    paragraphStyles: [
      { id: 'Heading1', name: 'Heading 1', basedOn: 'Normal', next: 'Normal', quickFormat: true, run: { font: F, size: 27, bold: true, color: '1F3864' }, paragraph: { spacing: { before: 220, after: 100 }, keepNext: true, outlineLevel: 0 } },
      { id: 'Heading2', name: 'Heading 2', basedOn: 'Normal', next: 'Normal', quickFormat: true, run: { font: F, size: 23, bold: true, color: '2E5597' }, paragraph: { spacing: { before: 150, after: 80 }, keepNext: true, outlineLevel: 1 } } ] },
  numbering: { config: [{ reference: 'b', levels: [{ level: 0, format: LevelFormat.BULLET, text: '\u2022', alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] }] },
  sections: [{ properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1080, bottom: 1080, left: 1080, right: 1080 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: 'Progree AI Internship - Task 4 Whitepaper - Page ', font: F, size: 16, color: '777777' }), new TextRun({ children: [PageNumber.CURRENT], font: F, size: 16, color: '777777' })] })] }) },
    children: kids }]
});
Packer.toBuffer(doc).then(buf => { fs.writeFileSync(path.join(__dirname, 'Task4_Performance_Whitepaper.docx'), buf); console.log('ok'); });
