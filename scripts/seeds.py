"""Seed repeats: how much does C3 change when only the random seed changes? (proposal section 5.3)

The 96 paper runs all used seed 0 (InstantSplat's utils/general_utils.py `safe_state` hard-codes
random / numpy / torch seed 0). Here the same C3 runs are repeated with seeds 1 and 2 on two scenes
(garden = outdoor, bonsai = indoor) x 3/6/9 views = 12 runs. Everything else is identical, including
the cached MASt3R output, so the spread measures training randomness (seed + GPU non-determinism).

Seed 0 is NOT rerun: its values are read from results_final/C3, so the 96 runs are never touched.
New runs go to <drive>/results_seeds/seed<k>/C3/<scene>/<n>_views.

Usage (Colab, after the setup cells):
    seeds.patch_seed(REPO)
    seeds.check_seed_patch(REPO)
    seeds.run(ctx, ["garden", "bonsai"], [3, 6, 9], [1, 2])
    seeds.summarize(DRIVE, ["garden", "bonsai"], [3, 6, 9], [0, 1, 2])
"""
import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

import pipeline
import run_all

ENV = "SPLAT_SEED"                      # read by the patched safe_state; unset -> 0 (original behaviour)
SEEDS_DIR = "results_seeds"
SEED0_DIR = "results_final"             # the 96 paper runs (seed 0)
METRICS = ["psnr", "ssim", "lpips", "rot_deg"]


# ----------------------------------------------------------------- 1. make the seed configurable
def patch_seed(repo):
    """Replace the three hard-coded `seed(0)` calls in safe_state by the SPLAT_SEED environment variable.
    Default 0, so runs without the variable behave exactly as before. Safe to call twice."""
    f = Path(repo) / "utils" / "general_utils.py"
    text = f.read_text()
    if ENV in text:
        print("seed patch already applied")
        return
    for old in ("random.seed(0)", "np.random.seed(0)", "torch.manual_seed(0)"):
        # count with a leading space/indent so "random.seed(0)" does not also match "np.random.seed(0)"
        n = sum(1 for line in text.splitlines() if line.strip() == old)
        assert n == 1, f"{f}: expected one line '{old}', found {n} - InstantSplat changed, check the patch"
    lines = []
    for line in text.splitlines():
        s = line.strip()
        if s in ("random.seed(0)", "np.random.seed(0)", "torch.manual_seed(0)"):
            line = line.replace("(0)", f"(int(__import__('os').environ.get('{ENV}', '0')))")
        lines.append(line)
    f.write_text("\n".join(lines) + "\n")
    for script in ("train.py", "render.py"):          # the seed only matters if these call safe_state
        assert "safe_state(" in (Path(repo) / script).read_text(), f"{script} does not call safe_state"
    print("seed patch applied to", f)


def check_seed_patch(repo):
    """Run safe_state in a fresh process with SPLAT_SEED=7 and check torch really got seed 7."""
    code = ("import sys; sys.path.insert(0, '.'); import torch; from utils.general_utils import safe_state; "
            "safe_state(True); sys.stdout = sys.__stdout__; print(torch.initial_seed())")
    out = subprocess.run([sys.executable, "-c", code], cwd=repo, capture_output=True, text=True,
                         env={**os.environ, ENV: "7"})
    got = out.stdout.strip().splitlines()[-1] if out.stdout.strip() else out.stderr[-500:]
    assert got == "7", f"seed patch does not work (torch seed = {got})"
    print("seed patch OK (torch seed follows SPLAT_SEED)")


# ----------------------------------------------------------------- 2. the runs
def seed_ctx(ctx, seed):
    c = copy.copy(ctx)
    c.seed = seed                                  # written into result.json
    c.results_name = f"{SEEDS_DIR}/seed{seed}"
    c.reuse = {}                                   # never copy a finished seed-0 run
    c.save_model_scenes = ()
    return c


def run(ctx, scenes, views, seeds, max_hours=None):
    """C3 only. Resumable: finished runs are skipped, like the main batch."""
    assert 0 not in seeds, "seed 0 already exists in results_final - do not rerun it"
    left = []
    for s in seeds:
        os.environ[ENV] = str(s)                   # inherited by train.py / render.py subprocesses
        print(f"\n================ seed {s} ================")
        remaining, failed, flagged = pipeline.batch(seed_ctx(ctx, s), scenes, views, configs=["C3"], max_hours=max_hours)
        left += remaining
        if failed or flagged:
            print(f"seed {s}: {len(failed)} failed, {len(flagged)} flagged - see status.json")
    os.environ.pop(ENV, None)
    return left


# ----------------------------------------------------------------- 3. the noise estimate
def load(drive, scene, v, seed):
    base = f"{drive}/{SEED0_DIR}" if seed == 0 else f"{drive}/{SEEDS_DIR}/seed{seed}"
    p = Path(base) / "C3" / scene / f"{v}_views" / "result.json"
    if not p.exists():
        return None
    r = json.loads(p.read_text())
    if seed != 0:
        assert r.get("seed") == seed, f"{p}: seed {r.get('seed')} in result.json, expected {seed}"
    return r


def summarize(drive, scenes, views, seeds, out_dir=None):
    """Per scene x views: mean, SD and range over the seeds. Writes seeds_summary.json/.md."""
    rows, missing = [], []
    for sc in scenes:
        for v in views:
            vals = {}
            for s in seeds:
                r = load(drive, sc, v, s)
                if r is None:
                    missing.append((sc, v, s))
                else:
                    vals[s] = {m: float(r[m]) for m in METRICS}
            if len(vals) < 2:
                continue
            row = {"scene": sc, "views": v, "n_seeds": len(vals), "per_seed": vals}
            for m in METRICS:
                x = np.array([vals[s][m] for s in vals])
                row[m] = {"mean": float(x.mean()), "sd": float(x.std(ddof=1)), "range": float(x.max() - x.min())}
            rows.append(row)
    # pooled SD (same weight per cell) and the SD of a difference between two single runs (sqrt 2 * SD)
    pooled = {m: float(np.sqrt(np.mean([r[m]["sd"] ** 2 for r in rows]))) if rows else None for m in METRICS}
    out = {"seeds": seeds, "scenes": scenes, "views": views, "cells": rows, "pooled_sd": pooled,
           "sd_of_a_difference": {m: (np.sqrt(2) * pooled[m] if pooled[m] is not None else None) for m in METRICS},
           "max_range_psnr": max((r["psnr"]["range"] for r in rows), default=None), "missing": missing}
    out_dir = Path(out_dir or f"{drive}/{SEEDS_DIR}")
    out_dir.mkdir(parents=True, exist_ok=True)
    pipeline.write_json(out_dir / "seeds_summary.json", out)

    md = ["# Seed repeats (C3, full InstantSplat)", "",
          f"Seeds {seeds} (seed 0 = the paper runs). Same MASt3R output, settings and GPU type.", "",
          "| Scene | Views | PSNR per seed | PSNR SD | PSNR range | SSIM SD | LPIPS SD |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        per = " / ".join(f"{r['per_seed'][s]['psnr']:.2f}" for s in r["per_seed"])
        md.append(f"| {r['scene']} | {r['views']} | {per} | {r['psnr']['sd']:.3f} | {r['psnr']['range']:.3f} | "
                  f"{r['ssim']['sd']:.4f} | {r['lpips']['sd']:.4f} |")
    if rows:
        md += ["", f"Pooled SD: PSNR {pooled['psnr']:.3f} dB, SSIM {pooled['ssim']:.4f}, LPIPS {pooled['lpips']:.4f}, "
                   f"rotation {pooled['rot_deg']:.3f} deg.",
               f"SD of the difference between two single runs (x sqrt 2): PSNR {np.sqrt(2) * pooled['psnr']:.3f} dB.",
               "Compare with the paper's effects: poses (C1-C2) -0.20 dB, refinement (C3-C2) -0.04 dB, points (C3-C4) +1.27 dB."]
    if missing:
        md += ["", f"Missing runs: {missing}"]
    (out_dir / "seeds_summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return out


def selftest():
    """Patch + summary on fake files (no GPU)."""
    import tempfile
    tmp = Path(tempfile.mkdtemp())
    (tmp / "utils").mkdir()
    (tmp / "utils" / "general_utils.py").write_text(
        "import random\nimport numpy as np\nimport torch\ndef safe_state(silent):\n"
        "    random.seed(0)\n    np.random.seed(0)\n    torch.manual_seed(0)\n")
    for s in ("train.py", "render.py"):
        (tmp / s).write_text("safe_state(args.quiet)\n")
    patch_seed(tmp)
    patch_seed(tmp)                                           # second call must be a no-op
    t = (tmp / "utils" / "general_utils.py").read_text()
    assert t.count(ENV) == 3 and "seed(0)" not in t, t
    drive = tmp / "drive"
    for s, psnr in [(0, 14.0), (1, 14.2), (2, 13.9)]:
        d = drive / (SEED0_DIR if s == 0 else f"{SEEDS_DIR}/seed{s}") / "C3" / "garden" / "3_views"
        d.mkdir(parents=True)
        (d / "result.json").write_text(json.dumps({"psnr": psnr, "ssim": .3, "lpips": .5, "rot_deg": 3.0, "seed": s}))
    out = summarize(str(drive), ["garden"], [3], [0, 1, 2])
    assert abs(out["cells"][0]["psnr"]["sd"] - np.std([14.0, 14.2, 13.9], ddof=1)) < 1e-9
    assert abs(out["max_range_psnr"] - 0.3) < 1e-9 and out["missing"] == []
    print("seeds selftest OK")


if __name__ == "__main__":
    selftest()
