#!/usr/bin/env python3
"""Phase 4 — Post-training evaluation against the baseline.

    python phase4.py                      # run1 vs baseline on eval
    python phase4.py --run run3
    python phase4.py --no-cluster

Uses the SAME metrics module as Phase 2 (imported, not reimplemented) so the
deltas are meaningful. Writes results/finetuned_metrics.json,
results/comparison.json, and results/arrays.npz for Phase 5's plots.

This is the first and only time eval_pairs.jsonl is scored for the selected
configuration -- hyperparameters were chosen on the validation split.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "src"))

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from dating_compat.loading import RAW_DIR, load_jsonl
from dating_compat.metrics import (
    breakdown,
    check_targets,
    cluster_purity,
    compute_metrics,
    cosine_similarities,
    encode_pairs,
)

console = Console()
ROOT = Path(__file__).parent
RESULTS_DIR = ROOT / "results"
BASE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="run1", help="model under models/<run>/final")
    ap.add_argument("--no-cluster", action="store_true")
    args = ap.parse_args()

    from sentence_transformers import SentenceTransformer

    model_path = ROOT / "models" / args.run / "final"
    if not model_path.exists():
        console.print(f"[red]{model_path} not found — run phase3.py first[/red]")
        raise SystemExit(1)

    evalset, _ = load_jsonl(RAW_DIR / "eval_pairs.jsonl")
    labels = [r.label for r in evalset]
    console.print(f"eval: {len(evalset):,} pairs "
                  f"({sum(labels):,} compatible / {len(labels)-sum(labels):,} "
                  f"incompatible)\n")

    results = {}
    arrays = {"labels": np.array(labels)}

    for tag, path in (("baseline", BASE_MODEL), ("finetuned", str(model_path))):
        console.print(f"encoding with [bold]{tag}[/bold] …")
        model = SentenceTransformer(path)
        e1, e2 = encode_pairs(model, evalset)
        sims = cosine_similarities(e1, e2)
        m = compute_metrics(sims, labels)
        arrays[f"sims_{tag}"] = sims

        if not args.no_cluster:
            purity, n_clusters, noise, xy = cluster_purity(e1, e2, labels)
            m.cluster_purity, m.cluster_count, m.noise_fraction = (
                purity, n_clusters, noise
            )
            arrays[f"umap_{tag}"] = xy

        results[tag] = {
            "metrics": m.to_json(),
            "by_pair_type": breakdown(evalset, sims, "pair_type"),
            "by_category": breakdown(evalset, sims, "category"),
        }
        results[tag]["_m"] = m

    base_m, ft_m = results["baseline"]["_m"], results["finetuned"]["_m"]

    # ---- side-by-side ------------------------------------------------
    t = Table(title=f"Eval: baseline vs {args.run} — the four core metrics "
                    f"plus classification")
    t.add_column("metric"); t.add_column("baseline", justify="right")
    t.add_column("fine-tuned", justify="right"); t.add_column("Δ", justify="right")
    t.add_column("target", justify="right"); t.add_column("", justify="center")

    targets = dict((n, (v, d)) for n, v, d in
                   [(r[0], r[2], r[3]) for r in check_targets(ft_m)])
    rows = [
        ("margin", base_m.margin, ft_m.margin),
        ("effect_size", base_m.effect_size, ft_m.effect_size),
        ("false_positive_rate", base_m.false_positive_rate,
         ft_m.false_positive_rate),
        ("cluster_purity", base_m.cluster_purity, ft_m.cluster_purity),
        ("accuracy", base_m.accuracy, ft_m.accuracy),
        ("precision", base_m.precision, ft_m.precision),
        ("recall", base_m.recall, ft_m.recall),
        ("f1", base_m.f1, ft_m.f1),
        ("auc_roc", base_m.auc_roc, ft_m.auc_roc),
    ]
    n_pass = 0
    for name, a, b in rows:
        tgt, direction = targets.get(name, (float("nan"), ">="))
        ok = (b >= tgt) if direction == ">=" else (b <= tgt)
        if not np.isnan(b) and ok:
            n_pass += 1
        delta = b - a
        good = (delta < 0) if name == "false_positive_rate" else (delta > 0)
        colour = "green" if good else "red"
        t.add_row(
            name,
            "n/a" if np.isnan(a) else f"{a:.4f}",
            "n/a" if np.isnan(b) else f"{b:.4f}",
            "n/a" if (np.isnan(a) or np.isnan(b))
            else f"[{colour}]{delta:+.4f}[/{colour}]",
            f"{direction} {tgt:.2f}",
            "[green]PASS[/green]" if (not np.isnan(b) and ok) else "[red]FAIL[/red]",
        )
    console.print(t)
    console.print(f"  {n_pass}/{len(rows)} targets met\n")

    # ---- mean similarity shift ---------------------------------------
    t = Table(title="Where the separation came from")
    t.add_column("quantity"); t.add_column("baseline", justify="right")
    t.add_column("fine-tuned", justify="right"); t.add_column("Δ", justify="right")
    for name, a, b in (
        ("mean cos sim — compatible", base_m.compatible_mean_similarity,
         ft_m.compatible_mean_similarity),
        ("mean cos sim — incompatible", base_m.incompatible_mean_similarity,
         ft_m.incompatible_mean_similarity),
        ("pooled SD", base_m.pooled_sd, ft_m.pooled_sd),
    ):
        t.add_row(name, f"{a:.4f}", f"{b:.4f}", f"{b - a:+.4f}")
    console.print(t)
    console.print()

    # ---- pair_type breakdown ----------------------------------------
    t = Table(title="By pair_type — baseline → fine-tuned "
                    "(d where both classes exist, else FPR only)")
    t.add_column("pair_type", style="cyan"); t.add_column("n", justify="right")
    t.add_column("d base", justify="right"); t.add_column("d tuned", justify="right")
    t.add_column("FPR base", justify="right"); t.add_column("FPR tuned", justify="right")
    t.add_column("acc tuned", justify="right"); t.add_column("note")
    bt_b = results["baseline"]["by_pair_type"]
    bt_f = results["finetuned"]["by_pair_type"]
    for k in bt_f:
        b, f = bt_b[k], bt_f[k]
        db = "—" if b["effect_size"] is None else f"{b['effect_size']:.2f}"
        df = "—" if f["effect_size"] is None else f"{f['effect_size']:.2f}"
        note = []
        if f["single_class"]:
            note.append("single class")
        if f["underpowered"]:
            note.append("n<30")
        acc_col = "red" if f["accuracy"] < 0.80 else ""
        t.add_row(
            k, f"{f['n']:,}", db, df,
            f"{b['false_positive_rate']:.3f}", f"{f['false_positive_rate']:.3f}",
            f"[{acc_col}]{f['accuracy']:.3f}[/{acc_col}]" if acc_col
            else f"{f['accuracy']:.3f}",
            "; ".join(note),
        )
    console.print(t)
    console.print()

    # ---- category breakdown -----------------------------------------
    t = Table(title="By category — the spec's Step 5 table")
    t.add_column("category", style="cyan"); t.add_column("n", justify="right")
    t.add_column("d base", justify="right"); t.add_column("d tuned", justify="right")
    t.add_column("FPR tuned", justify="right"); t.add_column("note")
    bc_b = results["baseline"]["by_category"]
    bc_f = results["finetuned"]["by_category"]
    for k in bc_f:
        b, f = bc_b[k], bc_f[k]
        db = "—" if b["effect_size"] is None else f"{b['effect_size']:.2f}"
        df = "—" if f["effect_size"] is None else f"{f['effect_size']:.2f}"
        note = []
        if f["single_class"]:
            note.append("single class → d undefined")
        if f["underpowered"]:
            note.append("n<30, underpowered")
        fpr = f["false_positive_rate"]
        t.add_row(k, f"{f['n']:,}", db, df,
                  f"[red]{fpr:.3f}[/red]" if fpr > 0.40 else f"{fpr:.3f}",
                  "; ".join(note))
    console.print(t)
    console.print()

    # ---- the honest test --------------------------------------------
    sm_b, sm_f = bt_b.get("subtle_mismatch"), bt_f.get("subtle_mismatch")
    if sm_f:
        agg_acc = ft_m.accuracy
        mix_rate = sm_f["n_compatible"] / sm_f["n"]
        d_tuned = sm_f["effect_size"]
        d_base = sm_b["effect_size"] if sm_b else None
        d_tuned_s = "n/a" if d_tuned is None else f"{d_tuned:.4f}"
        d_base_s = "n/a" if d_base is None else f"{d_base:.4f}"
        console.print(Panel(
            f"`subtle_mismatch` is the only genuinely mixed pair type in eval "
            f"(n={sm_f['n']}, P(compatible)={mix_rate:.3f}). Every other type "
            f"carries a pair_type that fixes the label, so template phrasing "
            f"alone can score it.\n\n"
            f"aggregate accuracy        [bold]{agg_acc:.4f}[/bold]\n"
            f"subtle_mismatch accuracy  [bold]{sm_f['accuracy']:.4f}[/bold]"
            f"  ({sm_f['accuracy'] - agg_acc:+.4f} vs aggregate)\n"
            f"subtle_mismatch FPR       {sm_f['false_positive_rate']:.4f}\n"
            f"subtle_mismatch d         {d_tuned_s}  (baseline {d_base_s})",
            title="The honest test: performance where phrasing cannot help",
            border_style="yellow",
        ))
        console.print()

    # ---- save --------------------------------------------------------
    for tag in results:
        results[tag].pop("_m", None)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "finetuned_metrics.json").write_text(
        json.dumps(results["finetuned"], indent=2, default=str))
    (RESULTS_DIR / "comparison.json").write_text(json.dumps({
        "run": args.run,
        "baseline": results["baseline"],
        "finetuned": results["finetuned"],
        "deltas": {
            name: (None if (np.isnan(a) or np.isnan(b)) else b - a)
            for name, a, b in rows
        },
        "targets_met": n_pass,
        "targets_total": len(rows),
    }, indent=2, default=str))
    np.savez_compressed(RESULTS_DIR / "arrays.npz", **arrays)
    console.print(f"wrote [bold]{RESULTS_DIR / 'finetuned_metrics.json'}[/bold]")
    console.print(f"wrote [bold]{RESULTS_DIR / 'comparison.json'}[/bold]")
    console.print(f"wrote [bold]{RESULTS_DIR / 'arrays.npz'}[/bold] (for Phase 5)")


if __name__ == "__main__":
    main()
