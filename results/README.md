# Results

Copied from Drive (`3dgs-project/results_final/`). The full per-run folders (renders, logs, poses, models) stay on Drive.

| File | Contents |
|---|---|
| `all_runs.csv` | The 96 final runs, one row each |
| `c1_residuals.json` | C1 alignment residual per scene / photo count (above 0.05 = flagged; 8 runs) |
| `paper/` | Output of `scripts/paper_stats.py`: `tables.md`, effect statistics CSVs, figures (PNG + PDF), LaTeX tables in `tex/` |

**`all_runs.csv` columns**
- `config`, `scene`, `n_views`: which run (C1-C4, 8 scenes, 3/6/9 photos).
- `psnr`, `ssim`, `lpips`: image quality on the test photos.
- `ate`, `rot_deg`, `rpe_deg`: training-camera error after training (ATE divided by scene size; compare only within one photo count).
- `ate_init`, `rot_deg_init`: the same before training (MASt3R output, or the reference for C1).
- `total_seconds`, `total_seconds_incl_init`: run time without / with the MASt3R step; `peak_vram_mb`: peak GPU memory; `date`.

`seeds/`: seed-repeat summary (C3, garden + bonsai, 3/6/9 views, seeds 0-2): per-cell SD and range, pooled SD.
