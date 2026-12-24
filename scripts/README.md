# Scripts

The notebooks embed these files, so the code that ran on Colab is exactly the code here.

| Script | Runs on | What it does |
|---|---|---|
| `colab_prepare.py` | Colab | Install InstantSplat (pinned `b951567`), restore the dataset, patch the train/test split and the test-pose start, build the photo lists |
| `switches.py` | Colab | The C1 switch (reference poses mapped into the MASt3R frame) and the C4 switch (random points), each with its own validation |
| `run_all.py` | Colab | One run = MASt3R (cached on Drive) → train → render → metrics → `result.json` on Drive |
| `pipeline.py` | Colab | Preflight checks, smoke test, the resumable 96-run batch with retry and per-run checks |
| `seeds.py` | Colab | Seed repeats: makes InstantSplat's seed configurable, runs C3 with seeds 1-2, computes the noise level |
| `pose_error.py` | both | Camera-pose error (Sim(3) alignment, ATE, rotation error, RPE); InstantSplat's own ATE/RPE are wrong |
| `recompute_pose_error.py` | CPU | Recompute pose error of finished runs from their saved poses (no retraining) |
| `aggregate.py` | CPU | Collect every `result.json` into CSV and mean tables |
| `report.py` | CPU | Tables and figures on Drive at the end of the batch |
| `paper_stats.py` | CPU | Paper statistics (paired t-interval, Wilcoxon), LaTeX tables and figures from `results/all_runs.csv` |

Self-tests (no GPU): `python pose_error.py --selftest`, `python aggregate.py --selftest`, `python seeds.py`, `python paper_stats.py --selftest`.
`paper_stats.py` needs numpy 2, scipy and matplotlib.
