# Project log

## 2026-11-09 - Block 1 (Farida): Colab setup + baseline - milestone M1 PASSED

**Setup (free Colab, Tesla T4 15 GB)**
- InstantSplat commit `b951567`, MASt3R `ViTLarge_BaseDecoder_512_catmlpdpt_metric`; Python 3.13, PyTorch 2.14 + CUDA 13.0.
- Fixes needed on current Colab: `torch.load(..., weights_only=False)` for the MASt3R file; `#include <cstdint>` in the rasterizer; `open3d` must be installed; `np.linalg.linalg.*` -> `np.linalg.*` (NumPy 2).
- Notebook: `notebooks/01_block1_setup_baseline.ipynb` (Run all; finished runs are skipped). Now in `notebooks/archive/`.

**Protocol (frozen)**
- Data: Mip-NeRF 360, 8 scenes (flowers excluded), image size `images_8`, 1000 training iterations.
- Split (Free360-style): test = every 8th photo (idx % 8 == 0); train = 3/6/9 photos spaced evenly among the rest. Exact lists: `views_manifest.json` on Drive.
- Test-pose start: InstantSplat's default interpolated start was 78-90 deg (max ~177 deg) and 134-150% of the scene radius away from the reference on garden, while training poses were within ~1 deg. We patched `init_geo.py`: each test pose starts from its reference pose mapped into the estimated frame with one Sim(3) (Umeyama) fitted on the training camera centres. Then 500 test-pose optimization steps (InstantSplat default). **Same rule for every configuration.**
- Image metrics: InstantSplat's `metrics.py` (PSNR / SSIM / LPIPS) on the test photos.

**Baseline C3 (full InstantSplat), garden + bonsai**

| Scene | Views | PSNR | SSIM | LPIPS | Time (min) | Peak GPU (MB) |
|---|---|---|---|---|---|---|
| garden | 3 | 14.65 | 0.273 | 0.555 | 8.9 | 3241 |
| garden | 6 | 17.58 | 0.345 | 0.396 | 12.4 | 3653 |
| garden | 9 | 18.04 | 0.344 | 0.377 | 16.8 | 4827 |
| bonsai | 3 | 14.75 | 0.358 | 0.581 | 9.9 | 3261 |
| bonsai | 6 | 15.20 | 0.390 | 0.503 | 15.4 | 3695 |
| bonsai | 9 | 16.34 | 0.434 | 0.449 | 21.1 | 4913 |

| Views | Our PSNR (2 scenes) | Free360 PSNR (8 scenes) | Diff | Our SSIM / LPIPS | Free360 SSIM / LPIPS |
|---|---|---|---|---|---|
| 3 | 14.70 | 14.10 | +0.60 | 0.315 / 0.568 | 0.296 / 0.529 |
| 6 | 16.39 | 15.83 | +0.56 | 0.367 / 0.450 | 0.351 / 0.480 |
| 9 | 17.19 | 17.16 | +0.03 | 0.389 / 0.413 | 0.402 / 0.443 |

- **M1 decision: PASSED** - every view count within 0.6 dB of Free360 (threshold 1.5 dB), and quality rises with the number of views. Caveat: Free360 numbers are 8-scene averages; ours are 2 scenes.
- Time: mean 14.1 min per run on the T4; ~65% of it is test-pose optimization (render step). 96 runs = ~22.5 GPU-hours (~11 h per account). This is above the tracker's 10-min fallback threshold -> decision on compute (paid Colab units / workstation / 4 scenes) pending with Farida.
- Earlier runs with InstantSplat's default test-pose start (garden 14.23 / 14.52 / 14.76) are kept on Drive as `results/C3_baseline_OLD_interp_init` (not used).

**Pose error - InstantSplat's numbers are NOT used**
- InstantSplat's `metrics.py` builds the reference pose from a camera-to-world rotation plus a world-to-camera translation, and compares it with its own world-to-camera poses. Its RPE_r came out at 78-145 deg, which is not plausible.
- New `scripts/pose_error.py` (tracker task F2.3): camera centres + orientations on both sides, one Sim(3) alignment on the training centres, then ATE (divided by scene size), mean rotation error (deg), and RPE over all camera pairs. Self-test passes (identity, Sim(3) invariance, w2c round trip, known 10-deg error) and a synthetic COLMAP `images.bin` test passes; a wrong camera order gives large errors, as it should.
- Notebook v2 runs it for every run, before and after pose refinement, and saves the poses to Drive. The 6 baseline runs will run once more with v2 to get valid pose errors (Colab GPU limit reached on 9 Nov, so this is pending).

**Still open (Block 1)**
- Share the Drive folder `3dgs-project` with Mona (Editor); Mona runs the notebook once on her account (M1.1).
- Overleaf + Zotero; DPR-Splat PDF.

## 2026-11-12 - Block 1 main work finished (Farida): baseline re-run with valid pose error; batch tools ready (F4.1)

**Baseline C3 re-run with notebook v2** (same settings; Colab T4; 86.9 min for 6 runs)

| Scene | Photos | PSNR | SSIM | LPIPS | ATE before -> after refinement | Rotation error before -> after (deg) | Time (min) |
|---|---|---|---|---|---|---|---|
| garden | 3 | 14.67 | 0.274 | 0.555 | 0.019 -> 0.018 | 1.09 -> 1.11 | 9.3 |
| garden | 6 | 17.85 | 0.364 | 0.392 | 0.026 -> 0.026 | 1.33 -> 1.32 | 12.4 |
| garden | 9 | 18.13 | 0.351 | 0.379 | 0.020 -> 0.019 | 0.75 -> 0.75 | 16.3 |
| bonsai | 3 | 14.77 | 0.362 | 0.577 | 0.107 -> 0.106 | 6.84 -> 6.83 | 9.8 |
| bonsai | 6 | 15.37 | 0.397 | 0.504 | 0.078 -> 0.078 | 4.51 -> 4.55 | 15.3 |
| bonsai | 9 | 16.55 | 0.444 | 0.446 | 0.138 -> 0.138 | 2.23 -> 2.24 | 20.7 |

- Mean PSNR 14.72 / 16.61 / 17.34 at 3 / 6 / 9 photos vs Free360 14.10 / 15.83 / 17.16 -> **M1 still passed** (within 0.8 dB).
- Run-to-run variation vs the 9 Nov runs: +0.02 to +0.27 dB PSNR (training is random) -> seed repeats are worth keeping.
- ATE = camera-position error divided by the scene size (0.02 = 2 %). `pose_error.py` validated on real data: garden training cameras within ~1 deg, as found on 9 Nov.
- **First observation for RQ3:** pose refinement barely changes the training poses (all changes < 0.05 deg). bonsai (indoor) starts with larger errors (up to 6.8 deg at 3 photos) and refinement does not reduce them.
- Mean time per run 14.0 min -> 96 runs ~22.4 GPU-hours on the T4.

**Saved on Drive so nothing is repeated**
- `data/mipnerf360_8scenes_images_8.tar` (779 MB): dataset copy -> no 12 GB download in later sessions (F2.2 done).
- `init_cache/<scene>/<n>_views/`: MASt3R output (init_geo) for garden + bonsai x 3/6/9 (29-90 MB each). The MASt3R step is identical for C1-C4, so it runs once per scene x photo count and is reused (saves ~1-2 min per run, ~1.5 GPU-h over the batch, and every config starts from exactly the same AI output).
- Results, logs, test renders and camera poses of every run.

**Batch tools (F4.1)**
- `scripts/run_all.py`: config x scene x photos loop, result after every run, skips finished runs, reuses `C3_baseline` as C3, MASt3R cache. C2 = training without `--optim_pose` (InstantSplat then keeps the poses fixed; checked in train.py). C1 / C4 hooks are left for Block 2.
- `scripts/aggregate.py`: all_runs.csv, means_by_config.csv, effects.csv (RQ1 = C1-C2, RQ2 = C3-C4, RQ3 = C3-C2, matched scenes only); self-test passes.
- `scripts/colab_prepare.py` + `notebooks/02_experiments.ipynb`: experiments notebook that restores everything from Drive. Notebook 01 stays as the one-time setup + baseline.

**End-to-end test of notebook 02 (12 Nov, fresh Colab session)**
- Everything restored from Drive: cached GPU programs, dataset copy, photo lists identical to notebook 01, MASt3R output from `init_cache` (0 s instead of 70 s). No download, no rebuild.
- C2 (refinement off) on garden, 3 photos: PSNR 14.56 (C3: 14.67), camera poses unchanged during training (max change 0.00) -> switch S2 works. Run time 8.2 min (C3 run: 9.3 min).
- Peak GPU memory in runs that reuse the MASt3R output is ~1.2 GB; the MASt3R step itself needs 3.2-4.9 GB (baseline runs). `aggregate.py` reports time including the MASt3R step (`total_seconds_incl_init`) so costs stay comparable, and counts `C3_baseline` runs as C3.

## 2026-11-12 - Independent audit of all work + fixes (Farida)

Read-only review (own checks + a second reviewer + the Free360 paper), then fixes. No GPU used.

**Verified correct**
- Pose-error maths and camera order; split patch (same rule in init_geo.py and metrics.py; test = every 8th photo = 3DGS split, which Free360 says it follows); aligned test-camera start (maths, and it is the method Free360 describes in Appendix B.1: rigid registration at the training viewpoints + 500 test-time pose steps).
- No test photo reaches training; C2 really freezes the poses; the MASt3R cache is safe and C2/C3 of garden/bonsai start from identical MASt3R output.
- All reported averages and differences recompute exactly; Free360 Table 1 InstantSplat numbers confirmed verbatim.

**Problems found -> fixed**
- InstantSplat version was not pinned (Colab cloned the latest code) -> pinned to b951567 in setup and checked before every batch.
- Camera-position error (ATE) is not comparable across photo counts (same true error gives ATE 0.036 with 3 cameras vs 0.073 with 9) -> compare ATE only within the same photo count (tables are per photo count); rotation error and relative error reported too.
- With 3 cameras close to a line, centre-only alignment invents rotation error (7.6 deg median with perfect rotations) -> pose_error v2 adds short camera-axis points to the alignment (0.5 deg; single-camera errors still measured correctly). All finished runs are recomputed from their saved poses (no retraining).
- The package list was overwritten every session -> one dated file per session (`Drive/env/`), and its name is stored in every result.
- Small code issues fixed: unwritten switches are skipped before any GPU work; the MASt3R cache checks the InstantSplat version and that its photos match the manifest; tables take the configuration from the folder name; effects show spread and in how many scenes they agree.

**Camera check (real reference positions)**
- Several captures go around the object many times (bicycle ~5 laps, garden ~6, stump ~7, treehill ~6). InstantSplat's rule (photos evenly spaced by photo NUMBER) can then give one-sided sets: 3 photos cover only 17 deg of bicycle, 45 deg of room, 84 deg of garden; other scenes are well spread. Decision: keep the rule (standard, same photos for every configuration, so the ablation stays fair); record the coverage of every scene (`Drive/views_coverage.json`) and report it as a limitation / use it in the analysis.
- The suspected first/last-photo duplicates do not exist (captures are not closed loops), so no protocol change and no re-run were needed. bonsai's 6.8 deg rotation error at 3 photos is a real MASt3R error (cameras well spread).

**Decisions and caveats for the paper**
- Resolution: we use images_8 for all scenes; Free360 used "double the official 3DGS factor" (= images_8 outdoor, images_4 indoor). Kept for time; reported as a deviation. Internal comparisons are unaffected.
- M1 is "consistent with" Free360, not a strict reproduction: 2 vs 8 scenes, indoor resolution differs, Free360's InstantSplat probably started from DUSt3R (we use MASt3R), and Free360 states 10x smaller test-pose learning rates than InstantSplat's code.
- The same 6 baseline runs scored higher on 12 Nov than on 9 Nov in 6/6 cases (+0.02 to +0.26 dB, mean +0.13): run-to-run noise and/or Colab software changes. Rules from now on: run all configurations of a scene in the same session; treat differences < ~0.3 dB as noise unless repeated (3 repeats of key runs).
- C1 gets an exact test-camera start (reference poses) - report as a limitation. Refinement is nearly inactive at InstantSplat's default pose learning rate - conclusions about RQ3 hold for the default settings.
- Design notes for the C1 and C4 switches are in notebook 02 (frame/scale, files to rewrite, focal length, per-point confidence).

## Nov-Dec 2026 - Full batch: 96 runs finished (milestone M2)

**Pipeline**
- `notebooks/00_master_pipeline.ipynb` replaced notebooks 02-05: one Run all = preflight (T4, Drive files, space) -> setup -> smoke test (C1-C4 on garden, 3 views; stops if a switch misbehaves) -> resumable batch with one retry per run and per-run checks -> tables and figures.
- Code moved from notebooks into `scripts/` (`switches.py`, `pipeline.py`, `report.py`); the notebook embeds the exact files.
- The batch ran on several free-Colab accounts, each on different scenes, all on Tesla T4, same InstantSplat commit `b951567`, same shared MASt3R cache on Drive.

**Outcome**
- 96/96 runs finished, 0 failed (`results_final/status.json`). Run time about 9 / 14 / 18 min at 3 / 6 / 9 views; peak GPU memory under 5 GB.
- 8 C1 runs have an alignment residual above 0.05 of the scene size (bonsai 3/6/9, stump 3/6/9, bicycle 6/9): flagged, reported, and the RQ1 result is shown with and without them.
- C3 vs Free360's InstantSplat PSNR: 14.78 / 16.27 / 17.19 vs 14.10 / 15.83 / 17.16.
- RQ2 points (C3 - C4): +0.49 / +1.43 / +1.90 dB; LPIPS better for MASt3R points in 8/8 scenes at every view count.
- RQ1 poses (C1 - C2): -0.20 dB over all views (95% CI -0.34 to -0.05); reference poses do not help.
- RQ3 refinement (C3 - C2): -0.04 dB (CI -0.14 to +0.05); rotation error falls by 0.1 deg or less.

## 2026-12-22 - Paper draft, seed repeats prepared, repository cleaned

**Paper**
- `scripts/paper_stats.py`: paired statistics (t-interval, Wilcoxon), LaTeX tables and figures straight from `results/all_runs.csv`.
- References checked against arXiv and the venues (28, all cited); DPR-Splat removed (could not be confirmed).
- Paper moved to the official IEEE Access template (`paper/`), compiles on Overleaf with pdfLaTeX. Placeholders left: authors, funding, biographies, AI-use disclosure, data link.
- Then switched to the plain IEEE journal class (IEEEtran, no journal branding) and retitled *An Ablation Study of 3D Point Initialization, Camera Poses, and Pose Refinement in Sparse-View Gaussian Splatting* (neutral title, no finding in it; covers all three research questions). IEEE Access style rules kept (abbreviations defined at first use, italic et al.). Builds locally with Tectonic: 8 pages, no overfull lines. Biographies removed (added only if a journal asks after acceptance).
- Review fixes: results reordered to RQ1-RQ3 (pose table moved to RQ1); PSNR/SSIM/LPIPS defined at first use; RMS spelled out; per-scene table cited; American spelling; 5 references updated to their published versions after checking the venue pages (FSGS ECCV 2024, CF-3DGS CVPR 2024, NoPoSplat ICLR 2025, MS-GS NeurIPS 2025, SPARS3R CVPR 2025).
- The 9 remaining arXiv-only references were checked again (22 Dec): none has a confirmed published version yet; recheck VGGT-X and 3R-GS before submission. Added the peer-reviewed survey Liu, Liu & Wang, *Artificial Intelligence Review* 58:215 (2025), to Related Work (29 references).

**Seed repeats (proposal 5.3) - done**
- Problem found: InstantSplat's `safe_state` hard-codes seed 0, so changing our seed setting would not change C3 at all.
- `scripts/seeds.py` patches it to read `SPLAT_SEED` (default 0 = old behaviour) and checks the patch before any run.
- `notebooks/06_seed_repeats.ipynb`: C3, garden + bonsai, 3/6/9 views, seeds 1 and 2 = 12 runs (~2.5 T4 hours). Writes only to `results_seeds/`; seed 0 comes from the 96 runs.
- Result (12/12 runs, 0 failed; `results/seeds/`): pooled PSNR SD 0.10 dB (SSIM 0.006, LPIPS 0.004, rotation 0.008 deg); SD of the difference of two single runs 0.15 dB; largest range 0.34 dB (bonsai, 3 views). The earlier ~0.3 dB estimate also included Colab software changes.
- Paper updated: noise paragraph in Statistical Analysis, figure band +-0.15 dB (`paper_stats.py` reads it from `results/seeds/`), RQ1 now 'about four times the noise of an 8-scene mean', limitation reworded. Overleaf updated.

**Repository**
- Notebooks 01-04 and the old run output moved to `notebooks/archive/` (with a README); "(1)" removed from two file names.
- README rewritten; READMEs added to `scripts/`, `results/`, `paper/`; build outputs (`*.zip`, LaTeX files) ignored.

**Handoff to supervisor (24 Dec 2026)**
- Everything pushed to GitHub (paper, seed repeats, full READMEs and log); Drive and Overleaf match the repo.
- Open decisions for the supervisor: target journal, author list (and Mona's role), affiliation and funding, making the repo public (the paper says the code is released), optional C5 run (reference poses + refinement on).
- Still to fill in `paper/main.tex` (red text): authors, affiliation, funding, corresponding author, data availability, acknowledgment, AI-use disclosure.
