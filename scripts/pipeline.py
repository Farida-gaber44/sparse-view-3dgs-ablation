"""The whole experiment workflow, in order:

    1. preflight    GPU, Drive files, free space                       (stops before any GPU work if something is missing)
    2. smoke test   C1-C4 on one scene / 3 views + checks              (stops if a switch does not do its job)
    3. batch        every config x view count, scene by scene          (resumes: finished runs are skipped)
    4. report       tables and figures                                 (report.py, no GPU needed)

State lives on Drive under <drive>/<results_name>/: one folder per run, status.json, plan.json, figures/.
A run counts as finished only when its result.json exists, so a dropped session loses at most one run.
"""
import datetime
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np

import run_all

CONFIGS = ["C1", "C2", "C3", "C4"]
VIEWS = [3, 6, 9]
SCENES = ["garden", "bonsai", "bicycle", "stump", "treehill", "counter", "kitchen", "room"]   # pilot scenes first
MAX_FAILURES_IN_A_ROW = 3     # stop instead of burning compute units on a broken setup


def root(ctx):
    return Path(ctx.drive) / ctx.results_name


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    os.replace(tmp, path)


# ----------------------------------------------------------------- 1. preflight
def preflight(drive, scenes, res_dir="images_8", need_t4=True, gpu=""):
    problems = []
    if need_t4 and "T4" not in gpu:
        problems.append(f"GPU is '{gpu}', not a T4 (all final runs must use the same GPU type)")
    for rel, why in [("setup_colab.sh", "install script (made by notebook 01)"),
                     (f"data/mipnerf360_8scenes_{res_dir}.tar", "dataset copy (made by notebook 01)"),
                     ("checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth", "MASt3R model")]:
        if not os.path.exists(f"{drive}/{rel}"):
            problems.append(f"missing on Drive: {rel} - {why}")
    free_gb = shutil.disk_usage(drive).free / 1e9
    print(f"preflight: Drive free space {free_gb:.1f} GB")
    if free_gb < 3:
        problems.append(f"only {free_gb:.1f} GB free on Drive (renders + caches need a few GB)")
    if problems:
        raise SystemExit("PREFLIGHT FAILED:\n - " + "\n - ".join(problems))
    print("preflight OK")


# ----------------------------------------------------------------- checks on a finished run
def check_run(ctx, config, scene, v):
    """Return (errors, warnings). Errors mean the run does not do what its configuration says."""
    d = Path(run_all.result_dir(ctx, config, scene, v))
    errors, warnings = [], []
    if not (d / "result.json").exists():
        return ["no result.json"], warnings
    r = json.loads((d / "result.json").read_text())
    for k in ("psnr", "ssim", "lpips"):
        if not np.isfinite(r.get(k, np.nan)):
            errors.append(f"{k} is not a number")
    if r.get("n_test_images") != len(ctx.manifest[scene]["test_images"]):
        errors.append(f"{r.get('n_test_images')} test images rendered, expected {len(ctx.manifest[scene]['test_images'])}")
    p0, p1 = d / "poses/pose_org.npy", d / "poses/pose_optimized.npy"
    moved = float(np.abs(np.load(p1) - np.load(p0)).max())
    if not run_all.CONFIGS[config]["optim_pose"] and moved > 1e-6:
        errors.append(f"refinement is OFF but the poses moved ({moved:.2e})")
    if run_all.CONFIGS[config]["optim_pose"] and moved <= 1e-6:
        errors.append("refinement is ON but the poses did not move")
    info = r.get("switch_info") or {}
    if config in ("C1", "C4") and info.get("validation") != "PASSED":
        errors.append("the switch did not report validation PASSED")
    if config == "C1":
        if r.get("rot_deg_init", 1.0) > 0.01 or r.get("ate_init", 1.0) > 1e-3:
            errors.append(f"C1 cameras are not the reference cameras (rot {r.get('rot_deg_init')}, ate {r.get('ate_init')})")
        if info.get("fit_residual_over_scene_size", 0) > 0.05:
            warnings.append(f"C1 alignment residual {info['fit_residual_over_scene_size']:.3f} of scene size "
                            "(the MASt3R cameras it is fitted to are far from the reference)")
    return errors, warnings


# ----------------------------------------------------------------- 2. smoke test
def smoke_test(ctx, scene="garden", v=3):
    """One run of every configuration on real data, then stop unless each behaves as designed."""
    print(f"\n######## smoke test: {scene}, {v} views, {', '.join(CONFIGS)} ########")
    _, failed = run_all.run_batch(ctx, CONFIGS, [scene], [v])
    if failed:
        raise SystemExit(f"SMOKE TEST FAILED: runs did not finish: {failed}")
    psnr, bad = {}, {}
    for c in CONFIGS:
        errors, warnings = check_run(ctx, c, scene, v)
        psnr[c] = json.loads((Path(run_all.result_dir(ctx, c, scene, v)) / "result.json").read_text())["psnr"]
        for w in warnings:
            print(f"   warning {c}: {w}")
        if errors:
            bad[c] = errors
    # C1 has the true cameras: if it is clearly WORSE than the MASt3R cameras (C2), the alignment is wrong
    if psnr["C1"] < psnr["C2"] - 1.0:
        bad.setdefault("C1", []).append(f"PSNR {psnr['C1']:.2f} is more than 1 dB below C2 {psnr['C2']:.2f} - check the alignment")
    print("   PSNR: " + "  ".join(f"{c} {p:.2f}" for c, p in psnr.items()))
    write_json(root(ctx) / "smoke_test.json", {"scene": scene, "views": v, "psnr": psnr, "errors": bad})
    if bad:
        raise SystemExit(f"SMOKE TEST FAILED: {json.dumps(bad, indent=1)}")
    print("smoke test PASSED")


# ----------------------------------------------------------------- 3. batch
def plan(ctx, scenes, views=VIEWS, configs=CONFIGS):
    todo, done = [], []
    for s in scenes:
        for c in configs:
            for v in views:
                (done if run_all.is_done(run_all.result_dir(ctx, c, s, v)) else todo).append((c, s, v))
    return todo, done


def batch(ctx, scenes=SCENES, views=VIEWS, configs=CONFIGS, max_hours=None):
    """Run everything still missing, scene by scene. A failed run is retried once."""
    todo, done = plan(ctx, scenes, views, configs)
    total = len(todo) + len(done)
    print(f"\n######## batch: {len(done)}/{total} runs finished, {len(todo)} to do ########")
    write_json(root(ctx) / "plan.json", {"scenes": scenes, "views": views, "configs": configs, "commit": ctx.commit,
                                         "gpu": ctx.gpu, "seed": ctx.seed, "iterations": ctx.iters, "resolution": ctx.res_dir})
    t0, failed, flagged, in_a_row, times = time.time(), [], [], 0, []
    for i, (c, s, v) in enumerate(todo, 1):
        if max_hours and (time.time() - t0) / 3600 > max_hours:
            print(f"time budget of {max_hours} h reached - run all again to continue")
            break
        print(f"\n[{i}/{len(todo)}]", end=" ")
        ok, err = False, ""
        for attempt in (1, 2):
            try:
                r = run_all.run_one(ctx, c, s, v)
                ok = True
                times.append(r.get("total_seconds", 0))
                break
            except Exception as e:
                err = str(e)[-600:]
                print(f"   FAILED (attempt {attempt}): {err}")
        if ok:
            in_a_row = 0
            errors, warnings = check_run(ctx, c, s, v)
            for w in warnings:
                print(f"   warning: {w}")
            if errors:
                flagged.append([c, s, v, errors])
                print(f"   CHECK FAILED: {errors}")
        else:
            in_a_row += 1
            failed.append([c, s, v, err])
        left = (len(todo) - i) * (np.mean(times) if times else 840) / 3600
        write_json(root(ctx) / "status.json", {"updated": datetime.datetime.now().isoformat(timespec="seconds"),
                                               "finished": len(done) + i - len(failed), "total": total,
                                               "hours_left_estimate": round(float(left), 1), "failed": failed,
                                               "check_failed": flagged})
        print(f"   progress {len(done) + i - len(failed)}/{total}, about {left:.1f} h left")
        if in_a_row >= MAX_FAILURES_IN_A_ROW:
            raise SystemExit(f"{in_a_row} failures in a row - stopped to protect compute units. Last error:\n{err}")
    remaining, _ = plan(ctx, scenes, views, configs)
    print(f"\nbatch end: {total - len(remaining)}/{total} finished, {len(failed)} failed, {len(flagged)} flagged")
    return remaining, failed, flagged
