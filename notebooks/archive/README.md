# Archive - development notebooks

Development history. Do not use these for new runs.
The final results come from `../00_master_pipeline.ipynb` (96 runs) and `../06_seed_repeats.ipynb` (seed repeats).

| Notebook | What it was for |
|---|---|
| 01_block1_setup_baseline_Final | First Colab setup and baseline check against Free360. It also created the files the master notebook needs on Drive (setup_colab.sh, dataset copy, MASt3R checkpoint): rerun it only if those are lost. |
| 02_experiments_Final | First experiment runner (C2/C3 tests). |
| 03_ablation_switches_S2_S3 | Built and tested the refinement-off (C2) and random-points (C4) switches. |
| 04_switch_S1_reference_poses | Built the reference-pose switch (C1). This copy has no outputs; the C1 check is in the master notebook's smoke test. |
| run_outputs/01_block1_run_2026-11-09_v1 | Saved run of notebook 01 (first baseline, 9 Nov). |

All their code now lives in `../../scripts/` (for example `switches.py`).
