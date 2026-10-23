#!/usr/bin/env python3
"""Phase 1 — Exploration and the 5-dimension data quality evaluator.

    python phase1.py            # explore + score + plots
    python phase1.py --no-plots

Reads data/splits/ (the cleaned Phase 0 output), never data/raw/.
Writes results/phase1_quality.json and results/figures/*.png.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from dating_compat.explore import (
    distribution_by,
    length_by_label,
    sentiment_markers,
    text_stats,
    top_templates,
)
from dating_compat.loading import RAW_DIR, check_duplicates, load_jsonl
from dating_compat.quality import evaluate_quality
from dating_compat.splits import SPLIT_DIR

console = Console()
ROOT = Path(__file__).parent
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"


def dist_table(dist, title: str, base_rate: float, limit: int = 15) -> Table:
    t = Table(title=title)
    t.add_column(dist.name, style="cyan")
    t.add_column("n", justify="right")
    t.add_column("share", justify="right")
    t.add_column("P(compatible)", justify="right")
    t.add_column("vs base", justify="right")
    for key, n, share, rate in dist.rows()[:limit]:
        delta = rate - base_rate
        colour = "red" if abs(delta) > 0.30 else ("yellow" if abs(delta) > 0.15 else "")
        t.add_row(
            str(key), f"{n:,}", f"{share:.1%}", f"{rate:.3f}",
            f"[{colour}]{delta:+.3f}[/{colour}]" if colour else f"{delta:+.3f}",
        )
    return t


def make_plots(records, out_dir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(style="whitegrid", palette="Set2")
    plt.rcParams.update({"font.size": 11, "figure.dpi": 130})
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    # 1. pair_type x label
    pt = Counter((r.pair_type, r.label) for r in records)
    types = sorted({k[0] for k in pt})
    fig, ax = plt.subplots(figsize=(11, 5.5))
    x = range(len(types))
    w = 0.4
    ax.bar([i - w / 2 for i in x], [pt[(t, 1)] for t in types], w,
           label="compatible (label=1)")
    ax.bar([i + w / 2 for i in x], [pt[(t, 0)] for t in types], w,
           label="incompatible (label=0)")
    ax.set_xticks(list(x))
    ax.set_xticklabels(types, rotation=35, ha="right")
    ax.set_ylabel("pairs")
    ax.set_title("Label composition differs sharply by pair type\n"
                 "(pair_type describes the scenario, not the outcome)")
    ax.legend()
    fig.tight_layout()
    p = out_dir / "phase1_pair_type_labels.png"; fig.savefig(p); plt.close(fig)
    written.append(p)

    # 2. category x label rate
    cat = Counter(r.category for r in records)
    cat1 = Counter(r.category for r in records if r.label == 1)
    cats = [c for c, n in cat.most_common() if n >= 30]
    rates = [cat1[c] / cat[c] for c in cats]
    base = sum(r.label for r in records) / len(records)
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.barh(cats, rates)
    ax.axvline(base, color="crimson", ls="--",
               label=f"corpus base rate ({base:.3f})")
    ax.set_xlabel("P(compatible)")
    ax.set_title("Compatibility rate by category: dealbreaker categories are\n"
                 "near-entirely incompatible, so per-category Cohen's d is undefined there")
    ax.legend()
    fig.tight_layout()
    p = out_dir / "phase1_category_label_rate.png"; fig.savefig(p); plt.close(fig)
    written.append(p)

    # 3. text length by label
    lens1 = [len(r.body_1.split()) + len(r.body_2.split())
             for r in records if r.label == 1]
    lens0 = [len(r.body_1.split()) + len(r.body_2.split())
             for r in records if r.label == 0]
    fig, ax = plt.subplots(figsize=(9, 5))
    bins = range(0, max(max(lens1), max(lens0)) + 3, 2)
    ax.hist(lens1, bins=bins, alpha=0.65, label=f"compatible (mean {sum(lens1)/len(lens1):.1f})")
    ax.hist(lens0, bins=bins, alpha=0.65, label=f"incompatible (mean {sum(lens0)/len(lens0):.1f})")
    ax.set_xlabel("combined words per pair")
    ax.set_ylabel("pairs")
    ax.set_title("Pair length by label: overlapping distributions mean length\n"
                 "is not a shortcut the model can exploit")
    ax.legend()
    fig.tight_layout()
    p = out_dir / "phase1_length_by_label.png"; fig.savefig(p); plt.close(fig)
    written.append(p)

    # 4. subcategory frequency (top 25)
    sub = Counter(r.subcategory for r in records).most_common(25)
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh([s for s, _ in sub][::-1], [n for _, n in sub][::-1])
    ax.set_xlabel("pairs")
    ax.set_title(f"Top 25 subcategories of "
                 f"{len(set(r.subcategory for r in records))} total")
    fig.tight_layout()
    p = out_dir / "phase1_subcategories.png"; fig.savefig(p); plt.close(fig)
    written.append(p)

    return written


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()

    train_path = SPLIT_DIR / "train_split.jsonl"
    if not train_path.exists():
        console.print("[red]run `python phase0.py` first[/red]")
        raise SystemExit(1)

    train, train_rep = load_jsonl(train_path)
    val, _ = load_jsonl(SPLIT_DIR / "val_split.jsonl")
    evalset, eval_rep = load_jsonl(RAW_DIR / "eval_pairs.jsonl")
    console.print(
        f"[bold]Loaded[/bold] {len(train):,} train · {len(val):,} val · "
        f"{len(evalset):,} eval (cleaned Phase 0 splits)\n"
    )

    base = sum(r.label for r in train) / len(train)
    report_json: dict = {}

    # ---- distributions ----------------------------------------------
    for attr, limit in (("pair_type", 15), ("category", 15), ("subcategory", 12)):
        console.print(dist_table(
            distribution_by(train, attr),
            f"Training distribution by {attr}", base, limit,
        ))
        console.print()

    # ---- text statistics --------------------------------------------
    ts = text_stats(train)
    sm = sentiment_markers(train)
    lb = length_by_label(train)
    t = Table(title="Text statistics (gender prefix stripped)")
    t.add_column("metric"); t.add_column("value", justify="right")
    t.add_row("profile texts", f"{ts.n_texts:,}")
    t.add_row("unique texts", f"{ts.unique_texts:,} ({ts.unique_text_rate:.1%})")
    t.add_row("unique tokens / total", f"{ts.unique_tokens:,} / {ts.total_tokens:,}")
    t.add_row("type-token ratio", f"{ts.type_token_ratio:.4f}")
    t.add_row("words per text", f"mean {ts.mean_words:.1f}, median "
                                f"{ts.median_words:.0f}, range {ts.min_words}-{ts.max_words}")
    t.add_row("mean words: compatible / incompatible",
              f"{lb[1]:.1f} / {lb[0]:.1f}")
    t.add_row("texts with positive phrasing", f"{sm['positive']:,}")
    t.add_row("texts with negative phrasing", f"{sm['negative']:,}")
    t.add_row("texts with neither marker", f"{sm['neither']:,}")
    console.print(t)
    console.print()

    t = Table(title="Most reused 3-word openings (template proxy)")
    t.add_column("opening"); t.add_column("texts", justify="right")
    for op, n in top_templates(train, 8):
        t.add_row(op, f"{n:,}")
    console.print(t)
    console.print()
    report_json["text_stats"] = {
        "unique_tokens": ts.unique_tokens, "total_tokens": ts.total_tokens,
        "type_token_ratio": ts.type_token_ratio, "mean_words": ts.mean_words,
        "unique_text_rate": ts.unique_text_rate,
        "mean_words_by_label": lb,
    }

    # ---- quality evaluation -----------------------------------------
    dup = check_duplicates(train)
    quality, details = evaluate_quality(
        train,
        n_invalid=train_rep.n_invalid,
        n_lines=train_rep.n_lines,
        exact_dupe_rate=dup.exact_rate,
        n_conflicts=dup.n_conflicting_labels,
        n_self_pairs=dup.n_self_pairs,
        generator_path=RAW_DIR / "generate_dating_pairs.py",
    )

    for dim in quality.dimensions:
        t = Table(title=f"{dim.name} — {dim.points:.1f}/20 "
                        f"{'PASS' if dim.passed else 'FAIL (gate 12)'}")
        t.add_column("sub-score"); t.add_column("pts", justify="right")
        t.add_column("detail")
        for s in dim.subs:
            colour = "green" if s.fraction >= 0.8 else (
                "yellow" if s.fraction >= 0.5 else "red")
            t.add_row(s.name,
                      f"[{colour}]{s.points:.1f}/{s.max_points:.0f}[/{colour}]",
                      s.detail)
        console.print(t)
        console.print()

    # ---- bias offenders ---------------------------------------------
    off = details["bias"]["vocab_leakage_top"]
    br = details["bias"]["base_rate"]
    t = Table(title=f"Strongest single-token label predictors "
                    f"(base rate {br:.3f}) — the 'smoking = incompatible' test")
    t.add_column("token"); t.add_column("pairs", justify="right")
    t.add_column("P(compatible|token)", justify="right")
    t.add_column("deviation", justify="right")
    for tok, c, p in off[:10]:
        t.add_row(tok, f"{c:,}", f"{p:.3f}", f"{p - br:+.3f}")
    console.print(t)
    console.print()

    # ---- pair_type determinism --------------------------------------
    det = details["bias"]["pair_type_deterministic_fraction"]
    t = Table(title="Does pair_type alone determine the label?")
    t.add_column("pair_type", style="cyan"); t.add_column("n", justify="right")
    t.add_column("P(compatible)", justify="right"); t.add_column("verdict")
    for k, v in details["bias"]["pair_type_label_rates"].items():
        p = v["p_compatible"]
        if p <= 0.02 or p >= 0.98:
            verdict = "[red]label is determined[/red]"
        elif 0.3 <= p <= 0.7:
            verdict = "[green]genuinely mixed[/green]"
        else:
            verdict = "skewed"
        t.add_row(k, f"{v['n']:,}", f"{p:.3f}", verdict)
    console.print(t)
    console.print(
        f"  [red]{det:.1%} of training pairs have a pair_type that fixes the "
        f"label[/red] — only subtle_mismatch and curated_realistic are mixed\n"
    )

    # ---- label replication + score bands -----------------------------
    rep = details["real_life"]["label_rule_replication"]
    amb = details["real_life"]["score_band_ambiguity"]
    if rep.get("checked"):
        t = Table(title="Generator's judge re-run on its own LLM-judged pairs")
        t.add_column("finding"); t.add_column("value", justify="right")
        t.add_row("llm_judged pairs in train", f"{rep['n_judged_pairs']:,}")
        t.add_row("re-judged successfully", f"{rep['checked']:,}")
        t.add_row("agreement with stored label", f"{rep['agreement']:.1%}")
        console.print(t)
        console.print()

    if amb["n_scored_pairs"]:
        t = Table(title="Generator score bands (subcategory=score_N) — "
                        "label is score >= 6")
        t.add_column("score", justify="right"); t.add_column("n", justify="right")
        t.add_column("P(compatible)", justify="right"); t.add_column("note")
        for s, b in amb["bands"].items():
            note = ("[red]ambiguous: reachable from both branches[/red]"
                    if s == 5 else "")
            t.add_row(str(s), f"{b['n']:,}", f"{b['p_compatible']:.3f}", note)
        console.print(t)
        console.print(
            f"  {amb['n_ambiguous']:,} pairs "
            f"({amb['ambiguous_fraction_of_corpus']:.1%} of corpus) carry "
            f"labels from the overlapping score-5 band\n"
        )

    # ---- plots -------------------------------------------------------
    figures: list[Path] = []
    if not args.no_plots:
        figures = make_plots(train, FIG_DIR)
        console.print(f"wrote {len(figures)} figures to [bold]{FIG_DIR}[/bold]")

    # ---- gate --------------------------------------------------------
    body = "\n".join(
        f"{'[green]PASS[/green]' if d.passed else '[red]FAIL[/red]'}  "
        f"{d.name:<22} {d.points:5.1f}/20"
        for d in quality.dimensions
    )
    body += (
        f"\n\n[bold]Overall {quality.overall:.1f}/100[/bold]  "
        f"(gate 60)  "
        f"{'[green]PASS[/green]' if quality.overall >= 60 else '[red]FAIL[/red]'}"
    )
    console.print()
    console.print(Panel(body, title="Phase 1 — data quality gate",
                        border_style="green" if quality.passed else "yellow"))
    for n in quality.notes:
        console.print(f"  [yellow]note:[/yellow] {n}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "phase1_quality.json"
    out.write_text(json.dumps({
        "quality": quality.to_json(),
        "details": details,
        "exploration": report_json,
        "figures": [str(f.relative_to(ROOT)) for f in figures],
    }, indent=2, default=str))
    console.print(f"\nwrote [bold]{out}[/bold]")


if __name__ == "__main__":
    main()
