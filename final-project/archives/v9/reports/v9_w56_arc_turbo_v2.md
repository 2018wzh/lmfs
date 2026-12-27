# Worker 56 — V9 ARC DSL Turbo V2
Both V9_DEFAULT=1 and V9_ARC_DSL_TURBO=1 are required. The shared cooperative deadline is min(requested budget, 135 ms).
New programs use fixed parameters and must reproduce every training grid pixel exactly before prediction. Conflicting labels reject immediately.
## Added families
- Motion includes global translation, per-color translation and rigid slides to borders, objects or a target color.
- Lines include obstacle-stopped rays, edge extension, designated-wall rays, marker crosses and same-color endpoint links with learned paint.
- Rectangles include frame fill (border or learned paint), interior extraction, foreground boxes and component boxes.
- Symmetry includes horizontal and vertical mirror concatenation, half-turn concatenation and four-quadrant reflection.
- Periodicity includes minimal exact tile extraction and strict majority repair by phase.
- Local rules include 4/8-neighbor thresholds, gap closure, dilation and erosion.
- Aggregation includes ordered component stacks, palette bars, object-color bars, grouped count bars and area bars.
- Filters select border contact, holes, reflection symmetry, unique/repeated shapes or a learned shape template.
- Equal panels support odd-one-out, most occupied, least occupied and marker selection.
- Two-step search combines gravity, hole filling, foreground crop or isolated-pixel removal with D4, color mapping, upscaling or outline.
## Verification
Full runtime pytest passed 492/492 in 4.12 s, including 410 Worker-56 cases. Ruff checks and formatting passed.
Synthetic wall time per size covered 8 translations, 8 tiles, 8 crosses, 8 rays, 4 dense patterns and 5 random no-matches, each with two training pairs.
- 7×7 median 0.1052 ms, max 24.7555 ms.
- 30×30 median 1.1012 ms, max 135.6291 ms.
These are observed timings. Cooperative checks allow scheduling overshoot. Exact training agreement does not guarantee unseen accuracy.
