# Five poster concepts and an A1 LaTeX starter

**Recommendation: concept 1.** It is the only one whose main image explains the method without text, and it still leaves room for our own results. Files and number sources: [`poster/README.md`](../poster/README.md).

| # | Title | Angle | Main visual | Numbers up front | Weak point |
|---|---|---|---|---|---|
| **1** | **Show it one good part. It finds the bad ones.** | Localization showcase | Hazelnut: good photo, new part, heatmap, outline | 96.6 % (same as paper), 93.4 to 95.6 %, 39.3 to 47.9 %, 2.9 to 23.9 % | Best cases in the hero, stated on the poster |
| 2 | What does the network look at? | Attention and benchmark | Same defect seen by OpenCLIP, DINOv2, WinCLIP+ and AnomalyDINO | PRO 46.4, 66.7, 84.2, 92.7 | Shows few of our own improvements |
| 3 | Four failures, four causes | Failure detective | Whole-screw mask before and after | 37.3 to 41.3 %, 18.5 to 7.0 % | Leads with failures; the method comes second |
| 4 | Most changes did little. Two helped. | Ablation story | One bar per change | +6.9 and +2.1 points | Least visual; bars have different baselines |
| 5 | From one photo to a factory line | Pipeline infographic | Five steps on a line | 96.6 %, 272 photos/s | Speed was measured on an A100 slice, not on a real line |

| 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|
| ![1](../poster/preview/1_one_good_part.jpg) | ![2](../poster/preview/2_attention_vs_comparison.jpg) | ![3](../poster/preview/3_case_files.jpg) | ![4](../poster/preview/4_what_helps.jpg) | ![5](../poster/preview/5_factory_line.jpg) |

**Checks:** all five compile with pdfLaTeX (TeX Live 2026) to one A1 page. Concept 1 has all fonts embedded, images at 196 dpi or more, and a QR code that decodes to the repo. Not tested on Overleaf itself.

**To confirm before 2026-12-28:** the concept, the co-author's name (the brief says Timofey, `AGENTS.md` says Timothée) and surname, and whether the printer needs bleed.

**Found while checking:** the EXP-009 report gives 1.6 % IoU for the old whole-screw mask (`scratch_head/020`), but the EXP-008 sheet shows 2.5 %. The poster uses neither.
