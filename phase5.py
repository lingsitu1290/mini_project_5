#!/usr/bin/env python3
"""Phase 5 — Visualizations and final report.

    python phase5.py

Reads results/arrays.npz, comparison.json and phase3_run1.json (all written by
earlier phases) and produces the six required PNGs plus a seventh covering the
subtle_mismatch finding, into results/figures/.

Chart conventions per spec: colorblind-safe Set2/tab10, grid lines, >=10pt
fonts, titles that say what the chart shows rather than naming the metric.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()
ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
FIG = RESULTS / "figures"

COMPAT = "#66c2a5"      # Set2 green
INCOMPAT = "#fc8d62"    # Set2 orange
BASE_C = "#8da0cb"      # Set2 blue
TUNED_C = "#e78ac3"     # Set2 pink


def setup() -> None:
    sns.set_theme(style="whitegrid", palette="Set2")
    plt.rcParams.update({
        "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
        "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
        "figure.dpi": 140, "savefig.bbox": "tight",
    })


def fig1_distributions(arr, cmp_, out: Path) -> Path:
    """Cosine similarity distributions, baseline vs fine-tuned."""
    y = arr["labels"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    bins = np.linspace(-1, 1, 61)
    for ax, tag, label in ((axes[0], "baseline", "Baseline (pre-trained)"),
                           (axes[1], "finetuned", "Fine-tuned (run1)")):
        s = arr[f"sims_{tag}"]
        m = cmp_[tag]["metrics"]
        ax.hist(s[y == 1], bins=bins, alpha=0.7, color=COMPAT,
                label=f"compatible (μ={s[y==1].mean():.3f})")
        ax.hist(s[y == 0], bins=bins, alpha=0.7, color=INCOMPAT,
                label=f"incompatible (μ={s[y==0].mean():.3f})")
        ax.axvline(0.5, color="black", ls="--", lw=1.2,
                   label="decision threshold 0.5")
        ax.set_title(f"{label}\nmargin {m['margin']:+.3f}, "
                     f"Cohen's d {m['effect_size']:+.3f}")
        ax.set_xlabel("cosine similarity")
        ax.legend(loc="upper left", framealpha=0.9)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("pairs")
    fig.suptitle("Fine-tuning separates the two distributions that the "
                 "pre-trained model had overlapping — and inverted",
                 fontsize=13, y=1.02)
    p = out / "fig1_similarity_distributions.png"
    fig.savefig(p); plt.close(fig)
    return p


def fig2_umap(arr, cmp_, out: Path) -> Path | None:
    """UMAP projections of pair vectors, coloured by label."""
    if "umap_baseline" not in arr or "umap_finetuned" not in arr:
        return None
    y = arr["labels"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, tag, label in ((axes[0], "baseline", "Baseline (pre-trained)"),
                           (axes[1], "finetuned", "Fine-tuned (run1)")):
        xy = arr[f"umap_{tag}"]
        purity = cmp_[tag]["metrics"].get("cluster_purity")
        ax.scatter(xy[y == 1, 0], xy[y == 1, 1], s=7, alpha=0.6, c=COMPAT,
                   label="compatible", edgecolors="none")
        ax.scatter(xy[y == 0, 0], xy[y == 0, 1], s=7, alpha=0.6, c=INCOMPAT,
                   label="incompatible", edgecolors="none")
        ax.set_title(f"{label}\ncluster purity "
                     f"{'n/a' if purity is None else f'{purity:.3f}'}")
        ax.set_xlabel("UMAP 1"); ax.set_ylabel("UMAP 2")
        ax.legend(markerscale=2.5, framealpha=0.9)
        ax.grid(True, alpha=0.3)
    fig.suptitle("Pair embeddings [ |e1-e2| , e1*e2 ] projected to 2D: compatible "
                 "and incompatible form distinct regions only after tuning",
                 fontsize=13, y=1.02)
    p = out / "fig2_umap_projections.png"
    fig.savefig(p); plt.close(fig)
    return p


def fig3_category(cmp_, out: Path) -> Path:
    """Cohen's d per category, baseline vs fine-tuned."""
    bc_b = cmp_["baseline"]["by_category"]
    bc_f = cmp_["finetuned"]["by_category"]
    # Only categories with both classes (d defined) and enough support.
    # n >= 100, not 30. In small categories the fine-tuned model drives both
    # groups to near-constant cosine values, so the pooled SD collapses and d
    # explodes (values_and_interests: d = 17.9 at n = 31). Those are variance
    # artifacts, not effects, and plotting them flattens every real bar.
    MIN_N = 100
    cats = [c for c in bc_f
            if bc_f[c]["effect_size"] is not None
            and bc_b[c]["effect_size"] is not None
            and bc_f[c]["n"] >= MIN_N]
    dropped = [(c, bc_f[c]["n"], bc_f[c]["effect_size"]) for c in bc_f
               if bc_f[c]["effect_size"] is not None and bc_f[c]["n"] < MIN_N]
    cats.sort(key=lambda c: -bc_f[c]["n"])
    db = [bc_b[c]["effect_size"] for c in cats]
    df = [bc_f[c]["effect_size"] for c in cats]
    x = np.arange(len(cats)); w = 0.38

    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.bar(x - w/2, db, w, label="baseline", color=BASE_C)
    ax.bar(x + w/2, df, w, label="fine-tuned", color=TUNED_C)
    ax.axhline(0.5, color="crimson", ls="--", lw=1.2, label="target d = 0.50")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\n(n={bc_f[c]['n']})" for c in cats],
                       rotation=25, ha="right")
    ax.set_ylabel("Cohen's d")
    note = ""
    if dropped:
        worst = max(dropped, key=lambda t: abs(t[2]))
        note = (f"\nomitted: n<{MIN_N} categories, where pooled SD collapses "
                f"and d is unstable (e.g. {worst[0]}: d={worst[2]:.1f} at "
                f"n={worst[1]})")
    ax.set_title("Effect size by preference category: all five clear the 0.50 "
                 "target, 'values' by the least" + note)
    ax.legend(); ax.grid(True, axis="y", alpha=0.3)
    p = out / "fig3_category_effect_size.png"
    fig.savefig(p); plt.close(fig)
    return p


def fig4_roc(arr, cmp_, out: Path) -> Path:
    """ROC curves overlaid with AUC in the legend."""
    from sklearn.metrics import roc_curve

    y = arr["labels"]
    fig, ax = plt.subplots(figsize=(7, 6.5))
    for tag, label, colour in (("baseline", "Baseline", BASE_C),
                               ("finetuned", "Fine-tuned (run1)", TUNED_C)):
        s = arr[f"sims_{tag}"]
        fpr, tpr, _ = roc_curve(y, s)
        auc = cmp_[tag]["metrics"]["auc_roc"]
        ax.plot(fpr, tpr, lw=2.2, color=colour, label=f"{label} — AUC {auc:.3f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="chance — AUC 0.500")
    ax.set_xlabel("false positive rate"); ax.set_ylabel("true positive rate")
    ax.set_title("ROC: the baseline curve falls BELOW chance (AUC 0.401),\n"
                 "meaning the pre-trained model ranked incompatible pairs "
                 "as more similar")
    ax.legend(loc="lower right"); ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    p = out / "fig4_roc_curves.png"
    fig.savefig(p); plt.close(fig)
    return p


def fig5_loss(run_json: dict, out: Path) -> Path:
    """Training loss per logging step, with epoch boundaries."""
    hist = run_json["train_result"]["loss_history"]
    ev = run_json["train_result"].get("eval_history", [])
    epochs = [h["epoch"] for h in hist]
    losses = [h["loss"] for h in hist]

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    ax.plot(epochs, losses, "o-", lw=2, color=TUNED_C, label="training loss")
    if ev:
        ee = [e["epoch"] for e in ev if "eval_loss" in e]
        el = [e["eval_loss"] for e in ev if "eval_loss" in e]
        if ee:
            ax.plot(ee, el, "s--", lw=2, color=BASE_C,
                    label="validation loss")
    for b in range(1, int(max(epochs)) + 1):
        ax.axvline(b, color="grey", lw=0.7, alpha=0.5)
    ax.set_xlabel("epoch"); ax.set_ylabel("MSE loss (CosineSimilarityLoss)")
    ax.set_title(f"Training converged by epoch 2: loss fell "
                 f"{losses[0]:.3f} → {losses[-1]:.3f} and then flattened,\n"
                 f"which is why doubling epochs (run3) gained almost nothing")
    ax.legend(); ax.grid(True, alpha=0.3)
    p = out / "fig5_training_loss.png"
    fig.savefig(p); plt.close(fig)
    return p


def fig6_deltas(cmp_, out: Path) -> Path:
    """Per-metric improvement, with a zero line and target markers."""
    order = ["margin", "effect_size", "cluster_purity", "auc_roc", "accuracy",
             "precision", "recall", "f1", "false_positive_rate"]
    targets = {"margin": 0.10, "effect_size": 0.50, "cluster_purity": 0.70,
               "auc_roc": 0.90, "accuracy": 0.90, "precision": 0.90,
               "recall": 0.90, "f1": 0.90, "false_positive_rate": 0.10}
    lower_better = {"false_positive_rate"}

    names, deltas, passed = [], [], []
    for k in order:
        b = cmp_["baseline"]["metrics"].get(k)
        f = cmp_["finetuned"]["metrics"].get(k)
        if b is None or f is None:
            continue
        names.append(k)
        deltas.append(f - b)
        passed.append(f <= targets[k] if k in lower_better else f >= targets[k])

    colours = ["#66c2a5" if p else "#fc8d62" for p in passed]
    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    bars = ax.barh(names[::-1], deltas[::-1], color=colours[::-1])
    ax.axvline(0, color="black", lw=1.2)
    for bar, d in zip(bars, deltas[::-1]):
        ax.text(d + (0.02 if d >= 0 else -0.02), bar.get_y() + bar.get_height()/2,
                f"{d:+.3f}", va="center",
                ha="left" if d >= 0 else "right", fontsize=10)
    ax.set_xlabel("change from baseline (fine-tuned − baseline)")
    ax.set_title("Every metric moved in the right direction, but only 4 of 9 "
                 "reached target\n"
                 "green = target met, orange = target missed "
                 "(FPR improves by decreasing)")
    ax.grid(True, axis="x", alpha=0.3)
    ax.set_xlim(min(deltas) - 0.15, max(deltas) + 0.25)
    p = out / "fig6_improvement_deltas.png"
    fig.savefig(p); plt.close(fig)
    return p


def fig7_honest_test(cmp_, out: Path) -> Path:
    """Accuracy by pair_type against the majority-class baseline."""
    bt = cmp_["finetuned"]["by_pair_type"]
    keys = sorted(bt, key=lambda k: -bt[k]["n"])
    acc = [bt[k]["accuracy"] for k in keys]
    majority = [max(bt[k]["n_compatible"], bt[k]["n_incompatible"]) / bt[k]["n"]
                for k in keys]
    x = np.arange(len(keys)); w = 0.38

    fig, ax = plt.subplots(figsize=(12, 5.8))
    ax.bar(x - w/2, majority, w, label="majority-class baseline",
           color="#b3b3b3")
    ax.bar(x + w/2, acc, w, label="fine-tuned accuracy", color=TUNED_C)
    ax.axhline(0.90, color="crimson", ls="--", lw=1.2, label="target 0.90")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{k}\n(n={bt[k]['n']})" for k in keys],
                       rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("accuracy"); ax.set_ylim(0, 1.05)
    ax.set_title("On subtle_mismatch — the only genuinely mixed pair type — the "
                 "model exactly matches\nthe majority-class baseline (0.568), "
                 "i.e. it learned no compatibility signal there")
    ax.legend(loc="lower right"); ax.grid(True, axis="y", alpha=0.3)
    p = out / "fig7_accuracy_vs_majority.png"
    fig.savefig(p); plt.close(fig)
    return p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="run1")
    args = ap.parse_args()

    npz = RESULTS / "arrays.npz"
    cmp_path = RESULTS / "comparison.json"
    run_path = RESULTS / f"phase3_{args.run}.json"
    for p in (npz, cmp_path, run_path):
        if not p.exists():
            console.print(f"[red]{p} missing — run earlier phases first[/red]")
            raise SystemExit(1)

    arr = np.load(npz)
    cmp_ = json.loads(cmp_path.read_text())
    run_json = json.loads(run_path.read_text())

    setup()
    FIG.mkdir(parents=True, exist_ok=True)
    figures = [
        fig1_distributions(arr, cmp_, FIG),
        fig2_umap(arr, cmp_, FIG),
        fig3_category(cmp_, FIG),
        fig4_roc(arr, cmp_, FIG),
        fig5_loss(run_json, FIG),
        fig6_deltas(cmp_, FIG),
        fig7_honest_test(cmp_, FIG),
    ]
    figures = [f for f in figures if f]

    t = Table(title="Phase 5 — figures written")
    t.add_column("file"); t.add_column("shows")
    descriptions = {
        "fig1_similarity_distributions.png":
            "cosine similarity histograms, before/after, with threshold",
        "fig2_umap_projections.png":
            "UMAP of pair vectors coloured by label, before/after",
        "fig3_category_effect_size.png":
            "Cohen's d per category, grouped bars",
        "fig4_roc_curves.png": "ROC overlay with AUC in legend",
        "fig5_training_loss.png": "training + validation loss per epoch",
        "fig6_improvement_deltas.png":
            "per-metric delta with zero line and pass/fail colour",
        "fig7_accuracy_vs_majority.png":
            "accuracy vs majority-class baseline per pair_type",
    }
    for f in figures:
        t.add_row(f.name, descriptions.get(f.name, ""))
    console.print(t)

    m = cmp_["finetuned"]["metrics"]
    b = cmp_["baseline"]["metrics"]
    sm = cmp_["finetuned"]["by_pair_type"]["subtle_mismatch"]
    console.print()
    console.print(Panel(
        f"Targets met: [bold]{cmp_['targets_met']}/{cmp_['targets_total']}[/bold]\n"
        f"  PASS  margin {m['margin']:.4f} · d {m['effect_size']:.4f} · "
        f"purity {m['cluster_purity']:.4f} · AUC {m['auc_roc']:.4f}\n"
        f"  FAIL  FPR {m['false_positive_rate']:.4f} · acc {m['accuracy']:.4f} · "
        f"P {m['precision']:.4f} · R {m['recall']:.4f} · F1 {m['f1']:.4f}\n\n"
        f"Baseline was [bold]anti-correlated[/bold] (d {b['effect_size']:.4f}, "
        f"AUC {b['auc_roc']:.4f}); the ranking metrics are genuinely fixed.\n\n"
        f"But on `subtle_mismatch` (n={sm['n']}), the only genuinely mixed "
        f"type:\n"
        f"  accuracy [bold]{sm['accuracy']:.4f}[/bold] vs majority-class "
        f"[bold]{sm['n_compatible']/sm['n']:.4f}[/bold] — identical, and "
        f"FPR [bold]{sm['false_positive_rate']:.4f}[/bold].\n"
        f"The model predicts 'compatible' for every pair in that slice.",
        title="Phase 5 — final summary", border_style="yellow",
    ))
    console.print(f"\n{len(figures)} figures → [bold]{FIG}[/bold]")


if __name__ == "__main__":
    main()
