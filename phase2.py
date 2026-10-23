#!/usr/bin/env python3
"""Phase 2 — Baseline metrics for the pre-trained model.

    python phase2.py                 # eval + val baseline, no clustering
    python phase2.py --cluster       # also UMAP + HDBSCAN cluster purity
    python phase2.py --ablation      # also the boy:/girl: prefix ablation

Writes results/baseline_metrics.json. Phase 4 compares against these exact
numbers, so this must run before any training.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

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
from dating_compat.splits import SPLIT_DIR

console = Console()
ROOT = Path(__file__).parent
RESULTS_DIR = ROOT / "results"
BASE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def metrics_table(m, title: str) -> Table:
    t = Table(title=title)
    t.add_column("metric"); t.add_column("value", justify="right")
    t.add_row("pairs", f"{m.n:,} ({m.n_compatible:,} compat / "
                       f"{m.n_incompatible:,} incompat)")
    t.add_row("mean cos sim — compatible", f"{m.compatible_mean_similarity:.4f}")
    t.add_row("mean cos sim — incompatible", f"{m.incompatible_mean_similarity:.4f}")
    t.add_row("SD — compatible / incompatible",
              f"{m.compatible_sd:.4f} / {m.incompatible_sd:.4f}")
    t.add_row("[bold]margin[/bold]", f"[bold]{m.margin:.4f}[/bold]")
    t.add_row("[bold]pooled SD[/bold]", f"[bold]{m.pooled_sd:.4f}[/bold]")
    t.add_row("[bold]effect size (Cohen's d)[/bold]",
              f"[bold]{m.effect_size:.4f}[/bold]")
    t.add_row(f"FPR @ {m.threshold}", f"{m.false_positive_rate:.4f}")
    t.add_row("accuracy", f"{m.accuracy:.4f}")
    t.add_row("precision / recall", f"{m.precision:.4f} / {m.recall:.4f}")
    t.add_row("F1", f"{m.f1:.4f}")
    t.add_row("AUC-ROC", f"{m.auc_roc:.4f}")
    if m.cluster_count:
        t.add_row("cluster purity",
                  f"{m.cluster_purity:.4f} ({m.cluster_count} clusters, "
                  f"{m.noise_fraction:.1%} noise)")
    return t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cluster", action="store_true",
                    help="compute UMAP+HDBSCAN cluster purity (slower)")
    ap.add_argument("--ablation", action="store_true",
                    help="measure the boy:/girl: prefix contribution")
    ap.add_argument("--model", default=BASE_MODEL)
    args = ap.parse_args()

    from sentence_transformers import SentenceTransformer

    evalset, _ = load_jsonl(RAW_DIR / "eval_pairs.jsonl")
    val, _ = load_jsonl(SPLIT_DIR / "val_split.jsonl")
    console.print(f"loading [bold]{args.model}[/bold] …")
    model = SentenceTransformer(args.model)
    console.print(
        f"  dim {model.get_sentence_embedding_dimension()}, "
        f"max_seq_len {model.max_seq_length}, device {model.device}\n"
    )

    out: dict = {"model": args.model, "splits": {}}

    for split_name, records in (("eval", evalset), ("val", val)):
        e1, e2 = encode_pairs(model, records)
        sims = cosine_similarities(e1, e2)
        labels = [r.label for r in records]
        m = compute_metrics(sims, labels)

        if args.cluster:
            console.print(f"  clustering {split_name} (UMAP + HDBSCAN) …")
            purity, n_clusters, noise, _ = cluster_purity(e1, e2, labels)
            m.cluster_purity, m.cluster_count, m.noise_fraction = (
                purity, n_clusters, noise
            )

        console.print(metrics_table(m, f"Baseline — {split_name} "
                                       f"({len(records):,} pairs)"))
        console.print()

        entry = {"metrics": m.to_json()}
        if split_name == "eval":
            entry["by_pair_type"] = breakdown(records, sims, "pair_type")
            entry["by_category"] = breakdown(records, sims, "category")
        out["splits"][split_name] = entry

    eval_m = compute_metrics(
        cosine_similarities(*encode_pairs(model, evalset)),
        [r.label for r in evalset],
    )

    # ---- the spec's baseline, checked --------------------------------
    implied_sd = 0.0988 / 0.0147
    console.print(Panel(
        f"The spec quotes baseline margin [bold]0.0988[/bold] with Cohen's d "
        f"[bold]0.0147[/bold].\n"
        f"d = margin / pooled_sd, so that implies pooled SD = "
        f"0.0988 / 0.0147 = [bold red]{implied_sd:.2f}[/bold red].\n"
        f"Cosine similarity is bounded in [-1, 1], where the largest "
        f"attainable SD is 1.0. That baseline is impossible.\n\n"
        f"Measured here: margin [bold]{eval_m.margin:.4f}[/bold], pooled SD "
        f"[bold]{eval_m.pooled_sd:.4f}[/bold], d = "
        f"[bold]{eval_m.effect_size:.4f}[/bold].",
        title="Resolving the spec's baseline contradiction",
        border_style="yellow",
    ))
    console.print()
    out["spec_baseline_check"] = {
        "spec_margin": 0.0988,
        "spec_effect_size": 0.0147,
        "implied_pooled_sd": implied_sd,
        "max_possible_sd_for_cosine": 1.0,
        "verdict": "spec baseline is internally inconsistent",
        "measured_margin": eval_m.margin,
        "measured_pooled_sd": eval_m.pooled_sd,
        "measured_effect_size": eval_m.effect_size,
    }

    # ---- prefix ablation ---------------------------------------------
    if args.ablation:
        e1s, e2s = encode_pairs(model, evalset, strip_prefix=True)
        sims_stripped = cosine_similarities(e1s, e2s)
        m_stripped = compute_metrics(sims_stripped, [r.label for r in evalset])
        t = Table(title="Gender-prefix ablation (eval): how much of the "
                        "signal is 'boy:'/'girl:'?")
        t.add_column("metric"); t.add_column("with prefix", justify="right")
        t.add_column("stripped", justify="right"); t.add_column("Δ", justify="right")
        for name, a, b in (
            ("mean sim (compatible)", eval_m.compatible_mean_similarity,
             m_stripped.compatible_mean_similarity),
            ("mean sim (incompatible)", eval_m.incompatible_mean_similarity,
             m_stripped.incompatible_mean_similarity),
            ("margin", eval_m.margin, m_stripped.margin),
            ("pooled SD", eval_m.pooled_sd, m_stripped.pooled_sd),
            ("effect size", eval_m.effect_size, m_stripped.effect_size),
            ("AUC-ROC", eval_m.auc_roc, m_stripped.auc_roc),
        ):
            t.add_row(name, f"{a:.4f}", f"{b:.4f}", f"{b - a:+.4f}")
        console.print(t)
        console.print()
        out["prefix_ablation"] = {
            "with_prefix": eval_m.to_json(),
            "stripped": m_stripped.to_json(),
        }

    # ---- pair_type breakdown ----------------------------------------
    bt = out["splits"]["eval"]["by_pair_type"]
    t = Table(title="Baseline by pair_type (eval) — where the model already "
                    "separates, and where it cannot")
    t.add_column("pair_type", style="cyan"); t.add_column("n", justify="right")
    t.add_column("mean sim", justify="right"); t.add_column("d", justify="right")
    t.add_column("FPR", justify="right"); t.add_column("note")
    for k, v in bt.items():
        d = "—" if v["effect_size"] is None else f"{v['effect_size']:.3f}"
        note = []
        if v["single_class"]:
            note.append("single class → d undefined")
        if v["underpowered"]:
            note.append(f"n<30")
        t.add_row(k, f"{v['n']:,}", f"{v['mean_similarity']:.4f}", d,
                  f"{v['false_positive_rate']:.3f}", "; ".join(note))
    console.print(t)
    console.print()

    # ---- targets ----------------------------------------------------
    t = Table(title="Baseline vs spec targets (expected: mostly FAIL — "
                    "that is the point of a baseline)")
    t.add_column("metric"); t.add_column("baseline", justify="right")
    t.add_column("target", justify="right"); t.add_column("", justify="center")
    for name, value, target, direction, ok in check_targets(eval_m):
        t.add_row(name, f"{value:.4f}", f"{direction} {target:.2f}",
                  "[green]PASS[/green]" if ok else "[red]FAIL[/red]")
    console.print(t)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "baseline_metrics.json"
    path.write_text(json.dumps(out, indent=2, default=str))
    console.print(f"\nwrote [bold]{path}[/bold]")


if __name__ == "__main__":
    main()
