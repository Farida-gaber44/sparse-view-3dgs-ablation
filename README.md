# What Makes AI-Based Sparse-View 3D Gaussian Splatting Work?

**Separating the roles of predicted camera poses, predicted 3D points and pose refinement**

| Team | Supervisor |
|---|---|
| Farida Gaber, Mona Yasser | Dr. Wedad Sallam |

**Status (24 Dec 2026):** all 96 runs finished (0 failed) · seed repeats done (run-to-run noise 0.10 dB SD) · journal paper drafted (IEEE two-column style) and handed to the supervisor for review.

**Quick links:** [Live tracker](https://docs.google.com/spreadsheets/d/1JH4ZOhLBre2fi6JLzDMeKQmHHIarsd1svu3o1-JARoo/edit) · [Shared Drive folder](https://drive.google.com/drive/folders/1VXgL1JKVs8lrfZSx1xRJKzLIpw3f48NM?usp=drive_link) · [Project log](LOG.md) · [Paper source](paper/)

## Overview
3D Gaussian Splatting (3DGS) builds a 3D scene from photos, but it needs the camera pose of every photo. With only a few photos, the classic tool (COLMAP) often fails. **InstantSplat** solves this with three parts: camera poses predicted by MASt3R, 3D points predicted by MASt3R, and pose refinement during training.

**Research question:** how much of the quality comes from each part, at 3, 6 and 9 photos? Do the dense-view findings of VGGT-X still hold with so few photos?

This is an analysis (ablation) study of an existing method, not a new algorithm.

## Method
One part changes at a time; everything else stays fixed.

| Config | Camera poses | 3D points | Refinement | Answers |
|---|---|---|---|---|
| C1 | Reference (COLMAP, mapped into the MASt3R frame) | MASt3R | Off | RQ1 poses: C1 − C2 |
| C2 | MASt3R | MASt3R | Off | |
| C3 | MASt3R | MASt3R | On | Full InstantSplat; RQ3 refinement: C3 − C2 |
| C4 | MASt3R | Random (same count, uniform in the box, seed 0) | On | RQ2 points: C3 − C4 |

- **Data:** Mip-NeRF 360, 8 scenes (flowers excluded), `images_8`; 3 / 6 / 9 training photos; test = every 8th photo.
- **Settings:** InstantSplat commit `b951567`, 1000 training iterations, 500 test-pose steps, same test-pose start for every config.
- **Metrics:** PSNR, SSIM, LPIPS, camera-pose error (our `pose_error.py`), time, GPU memory.
- **Scale:** 4 configs × 3 photo counts × 8 scenes = **96 runs**, all on free-Colab T4 GPUs.
- **Statistics:** paired differences over the 8 scenes, 95% t-interval, Wilcoxon signed-rank test.

## Main results (8-scene means)
| PSNR (dB) | 3 views | 6 views | 9 views |
|---|---|---|---|
| C1 reference poses | 14.67 | 16.09 | 17.02 |
| C2 no refinement | 14.84 | 16.32 | 17.21 |
| C3 full InstantSplat | 14.78 | 16.27 | 17.19 |
| C4 random points | 14.29 | 14.84 | 15.29 |
| *Free360's InstantSplat numbers* | *14.10* | *15.83* | *17.16* |

- **Points matter most (RQ2):** MASt3R points beat random points by +0.49 / +1.43 / +1.90 dB, and LPIPS is better in 8 of 8 scenes at every photo count.
- **Reference poses do not help (RQ1):** −0.20 dB on average (C1 worse in 7 of 8 scenes).
- **Refinement does almost nothing (RQ3):** −0.04 dB; it lowers the camera rotation error by only 0.1° or less.
- This reverses VGGT-X's dense-view result (refinement essential, random points competitive).

Full tables, statistics and figures: [`results/paper/tables.md`](results/paper/tables.md).

## Repository structure
| Folder | Contents |
|---|---|
| [`1-proposal`](1-proposal) | Project idea and detailed research proposal |
| [`2-related-work`](2-related-work) | Literature review, novelty check, Elicit and Consensus search results |
| [`3-tracker`](3-tracker) | Link to the live task tracker |
| [`4-reports`](4-reports) | Progress report, presentation, Block 2 handover, switch test report |
| [`notebooks`](notebooks) | `00_master_pipeline` (all 96 runs), `06_seed_repeats` (seed repeats); old notebooks in `archive/` |
| [`scripts`](scripts) | Pipeline, switches, pose error, statistics ([list](scripts/README.md)) |
| [`results`](results) | All 96 runs as one CSV, plus paper tables and figures ([details](results/README.md)) |
| [`paper`](paper) | Journal paper *An Ablation Study of 3D Point Initialization, Camera Poses, and Pose Refinement in Sparse-View Gaussian Splatting* (IEEE two-column style, [how to build](paper/README.md)) |
| [`assets`](assets) | Figures used in documents |

## Reproduce
1. **Runs (GPU, Colab):** open [`notebooks/00_master_pipeline.ipynb`](notebooks/00_master_pipeline.ipynb) in Colab, choose a **T4 GPU**, then **Runtime → Run all**. Results go to `3dgs-project/results_final/` on Drive after every run; a restart skips finished runs. (About 22 GPU hours in total; several accounts can each run different scenes.)
2. **Seed repeats (GPU, ~2.5 h):** [`notebooks/06_seed_repeats.ipynb`](notebooks/06_seed_repeats.ipynb), same steps. Writes only to `results_seeds/`.
3. **Statistics, tables, figures (CPU):** `python scripts/paper_stats.py` reads `results/all_runs.csv` and writes `results/paper/` and `paper/generated/`.
4. **Paper:** upload `paper/` to Overleaf (pdfLaTeX), or build locally with Tectonic.

## Built on
[InstantSplat](https://github.com/NVlabs/InstantSplat) (NVIDIA) · [MASt3R](https://github.com/naver/mast3r) (Naver) · [Mip-NeRF 360 dataset](https://jonbarron.info/mipnerf360/)
