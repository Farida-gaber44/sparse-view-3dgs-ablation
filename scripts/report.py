"""Tables and figures for the paper, from the finished runs (no GPU).

    report.build(results_root, data=DATA, manifest=manifest)

Writes into <results_root>/: all_runs.csv, means_by_config.csv, effects.csv (aggregate.py),
tables.md, tables.tex, figures/*.png. The main table only uses scenes that have ALL configurations and
view counts, so every cell averages the same scenes.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import aggregate

LABEL = {"C1": "C1 reference poses", "C2": "C2 AI poses, no refinement", "C3": "C3 full InstantSplat",
         "C4": "C4 random points"}
COLOR = {"C1": "#2a9d8f", "C2": "#e9a23b", "C3": "#264653", "C4": "#d1495b"}


def mean_sd(xs):
    xs = np.asarray(xs, float)
    return float(xs.mean()), float(xs.std(ddof=1)) if len(xs) > 1 else 0.0


def build(results_root, data=None, manifest=None):
    results_root = Path(results_root)
    fig_dir = results_root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    rows, _, effects = aggregate.main(str(results_root))
    if not rows:
        print("no finished runs yet")
        return
    cell = {(r["config"], r["scene"], r["n_views"]): r for r in rows}
    configs = sorted({r["config"] for r in rows})
    views = sorted({r["n_views"] for r in rows})
    scenes = sorted({r["scene"] for r in rows})
    full = [s for s in scenes if all((c, s, v) in cell for c in configs for v in views)]
    print(f"complete scenes used in tables and figures: {len(full)} ({', '.join(full)})")
    if not full:
        return

    def val(c, v, m):
        return mean_sd([cell[(c, s, v)][m] for s in full])

    # ---- tables
    metrics = [("psnr", "PSNR", 2), ("ssim", "SSIM", 3), ("lpips", "LPIPS", 3), ("rot_deg", "Rot. err (deg)", 2)]
    md = [f"Mean over {len(full)} scenes: {', '.join(full)}", ""]
    tex = []
    for m, name, n in metrics:
        md += [f"### {name}", "| Config | " + " | ".join(f"{v} views" for v in views) + " |",
               "|---" * (len(views) + 1) + "|"]
        tex += [f"% {name}", "\\begin{tabular}{l" + "c" * len(views) + "}",
                "Config & " + " & ".join(f"{v} views" for v in views) + " \\\\ \\hline"]
        for c in configs:
            vals = [val(c, v, m) for v in views]
            md.append(f"| {LABEL[c]} | " + " | ".join(f"{a:.{n}f} ± {b:.{n}f}" for a, b in vals) + " |")
            tex.append(f"{LABEL[c]} & " + " & ".join(f"{a:.{n}f}" for a, _ in vals) + " \\\\")
        md.append("")
        tex += ["\\end{tabular}", ""]
    md += ["### Effects (difference in PSNR, dB; same scenes on both sides)",
           "| Effect | Views | Scenes | ΔPSNR | sd | Scenes with positive Δ |", "|---" * 6 + "|"]
    for e in effects:
        sd = f"{e['sd_psnr']:.2f}" if e.get("sd_psnr") is not None else "-"
        md.append(f"| {e['effect']} | {e['n_views']} | {e['n_scenes']} | {e['d_psnr']:+.2f} | {sd} | {e['scenes_positive_psnr']} |")
    md += ["", "Differences below about 0.3 dB are within run-to-run noise."]
    (results_root / "tables.md").write_text("\n".join(md), encoding="utf-8")
    (results_root / "tables.tex").write_text("\n".join(tex), encoding="utf-8")

    # ---- figure 1: quality against number of views
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    for a, (m, name, _) in zip(ax, metrics[:3]):
        for c in configs:
            a.errorbar(views, [val(c, v, m)[0] for v in views], marker="o", color=COLOR[c], label=LABEL[c])
        a.set_title(name)
        a.set_xlabel("training views")
        a.set_xticks(views)
        a.grid(alpha=0.3)
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "quality_vs_views.png", dpi=200)
    plt.close(fig)

    # ---- figure 2: the three research questions
    names = sorted({e["effect"] for e in effects})
    if names:
        fig, ax = plt.subplots(figsize=(8, 3.8))
        w = 0.8 / len(views)
        for i, v in enumerate(views):
            es = {e["effect"]: e for e in effects if e["n_views"] == v}
            ax.bar([x + i * w for x in range(len(names))], [es.get(n, {}).get("d_psnr", 0) for n in names], w,
                   yerr=[es.get(n, {}).get("sd_psnr") or 0 for n in names], capsize=3, label=f"{v} views")
        ax.set_xticks([x + w * (len(views) - 1) / 2 for x in range(len(names))], names, fontsize=8)
        ax.set_ylabel("ΔPSNR (dB)")
        ax.axhline(0, color="black", lw=0.8)
        ax.legend()
        fig.tight_layout()
        fig.savefig(fig_dir / "effects.png", dpi=200)
        plt.close(fig)

    # ---- figure 3: pose error against quality, figure 4: time
    fig, ax = plt.subplots(figsize=(6, 4))
    for c in configs:
        rs = [r for r in rows if r["config"] == c and r["scene"] in full]
        ax.scatter([r["rot_deg"] for r in rs], [r["psnr"] for r in rs], s=18, color=COLOR[c], label=LABEL[c])
    ax.set_xlabel("camera rotation error (deg)")
    ax.set_ylabel("PSNR (dB)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "pose_error_vs_psnr.png", dpi=200)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    w = 0.8 / len(configs)
    for i, c in enumerate(configs):
        ax.bar([x + i * w for x in range(len(views))],
               [val(c, v, "total_seconds_incl_init")[0] / 60 for v in views], w, color=COLOR[c], label=c)
    ax.set_xticks([x + w * (len(configs) - 1) / 2 for x in range(len(views))], [f"{v} views" for v in views])
    ax.set_ylabel("minutes per run (T4)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "time.png", dpi=200)
    plt.close(fig)

    # ---- figure 5: the same test photo rendered by every configuration
    if data and manifest:
        for s in [x for x in ("garden", "bonsai") if x in full]:
            test = manifest[s]["test_images"]
            k = len(test) // 2                       # a fixed, not hand-picked, test view
            panels = [("Real photo", Path(data) / s / "images" / test[k])]
            for c in configs:
                renders = sorted((results_root / c / s / f"{views[0]}_views" / "test_renders").glob("*"))
                if len(renders) == len(test):
                    panels.append((LABEL[c], renders[k]))
            if len(panels) < 2 or not panels[0][1].exists():
                continue
            fig, ax = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 2.6))
            for a, (title, p) in zip(ax, panels):
                a.imshow(plt.imread(p))
                a.set_title(title, fontsize=8)
                a.axis("off")
            fig.tight_layout()
            fig.savefig(fig_dir / f"renders_{s}_{views[0]}views.png", dpi=200)
            plt.close(fig)
    print("report written:", results_root / "tables.md", "and", fig_dir)
