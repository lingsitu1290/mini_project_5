#!/usr/bin/env python3
"""Phase 3 — Fine-tune with CosineSimilarityLoss.

    python phase3.py                                  # default config
    python phase3.py --epochs 6 --run-name run3
    python phase3.py --label-mode -11 --run-name run4
    python phase3.py --loss mnrl --run-name run5

Trains on data/splits/train_split.jsonl, monitors data/splits/val_split.jsonl.
Never touches eval_pairs.jsonl -- that is Phase 4's job, once per logged
iteration.

Appends an entry to ITERATION_LOG.md and writes models/<run>/.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from dating_compat.loading import load_jsonl
from dating_compat.metrics import (
    compute_metrics,
    cosine_similarities,
    encode_pairs,
)
from dating_compat.splits import SPLIT_DIR
from dating_compat.training import TrainConfig, train

console = Console()
ROOT = Path(__file__).parent
RESULTS_DIR = ROOT / "results"
LOG_PATH = ROOT / "ITERATION_LOG.md"


def val_metrics(model, records):
    e1, e2 = encode_pairs(model, records)
    sims = cosine_similarities(e1, e2)
    return compute_metrics(sims, [r.label for r in records])


def regenerate_log() -> None:
    """Rebuild ITERATION_LOG.md from results/phase3_run*.json.

    Appending a row to a markdown table in place put rows after whatever was
    written last instead of inside the table, so the log is regenerated from
    the saved per-run JSON every time. It cannot drift from the metrics.
    """
    import subprocess

    subprocess.run([sys.executable, str(ROOT / "regen_log.py")], check=False)


def describe(cfg: TrainConfig) -> str:
    bits = [
        f"{cfg.loss}", f"{cfg.epochs}ep", f"bs{cfg.batch_size}",
        f"lr{cfg.learning_rate:g}", f"labels={cfg.label_mode}",
    ]
    if cfg.strip_prefix:
        bits.append("no-prefix")
    return ", ".join(bits)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--learning-rate", type=float, default=2e-5)
    ap.add_argument("--warmup-ratio", type=float, default=0.1)
    ap.add_argument("--label-mode", choices=["01", "-11"], default="01")
    ap.add_argument("--loss", choices=["cosine", "mnrl"], default="cosine")
    ap.add_argument("--strip-prefix", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--run-name", default="run1")
    ap.add_argument("--reason", default="default starting configuration")
    args = ap.parse_args()

    cfg = TrainConfig(
        epochs=args.epochs, batch_size=args.batch_size,
        learning_rate=args.learning_rate, warmup_ratio=args.warmup_ratio,
        label_mode=args.label_mode, loss=args.loss,
        strip_prefix=args.strip_prefix, seed=args.seed,
        run_name=args.run_name,
    )

    train_records, _ = load_jsonl(SPLIT_DIR / "train_split.jsonl")
    val_records, _ = load_jsonl(SPLIT_DIR / "val_split.jsonl")
    console.print(
        f"[bold]{cfg.run_name}[/bold]: {describe(cfg)}\n"
        f"train {len(train_records):,} · val {len(val_records):,} "
        f"(eval_pairs untouched)\n"
    )

    from sentence_transformers import SentenceTransformer
    before = val_metrics(SentenceTransformer(cfg.base_model), val_records)
    console.print(
        f"pre-training validation: d={before.effect_size:.4f}, "
        f"margin={before.margin:.4f}, FPR={before.false_positive_rate:.4f}, "
        f"acc={before.accuracy:.4f}\n"
    )

    model, result = train(cfg, train_records, val_records, console=console)
    after = val_metrics(model, val_records)

    t = Table(title=f"{cfg.run_name} — validation, before vs after")
    t.add_column("metric"); t.add_column("before", justify="right")
    t.add_column("after", justify="right"); t.add_column("Δ", justify="right")
    for name, a, b in (
        ("margin", before.margin, after.margin),
        ("pooled SD", before.pooled_sd, after.pooled_sd),
        ("effect size (d)", before.effect_size, after.effect_size),
        ("FPR @0.5", before.false_positive_rate, after.false_positive_rate),
        ("accuracy", before.accuracy, after.accuracy),
        ("precision", before.precision, after.precision),
        ("recall", before.recall, after.recall),
        ("F1", before.f1, after.f1),
        ("AUC-ROC", before.auc_roc, after.auc_roc),
        ("mean sim compatible", before.compatible_mean_similarity,
         after.compatible_mean_similarity),
        ("mean sim incompatible", before.incompatible_mean_similarity,
         after.incompatible_mean_similarity),
    ):
        delta = b - a
        colour = "green" if (
            (name == "FPR @0.5" and delta < 0) or
            (name != "FPR @0.5" and delta > 0)
        ) else ("red" if abs(delta) > 1e-9 else "")
        t.add_row(name, f"{a:.4f}", f"{b:.4f}",
                  f"[{colour}]{delta:+.4f}[/{colour}]" if colour else f"{delta:+.4f}")
    console.print(t)
    console.print()

    if result.loss_history:
        t = Table(title="Training loss")
        t.add_column("epoch", justify="right"); t.add_column("step", justify="right")
        t.add_column("loss", justify="right")
        for e in result.loss_history:
            t.add_row(f"{e.get('epoch', 0):.2f}", str(e.get("step")),
                      f"{e['loss']:.5f}")
        console.print(t)
        first, last = result.loss_history[0]["loss"], result.loss_history[-1]["loss"]
        verdict = ("[green]loss decreased[/green]" if last < first
                   else "[red]loss did NOT decrease — lower lr or raise batch "
                        "size[/red]")
        console.print(f"  {first:.5f} → {last:.5f}  {verdict}\n")


    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"phase3_{cfg.run_name}.json"
    out.write_text(json.dumps({
        "config": cfg.to_json(),
        "val_before": before.to_json(),
        "val_after": after.to_json(),
        "train_result": result.to_json(),
    }, indent=2, default=str))

    regenerate_log()

    console.print(Panel(
        f"model → [bold]{cfg.output_dir / 'final'}[/bold]\n"
        f"metrics → [bold]{out}[/bold]\n"
        f"log → [bold]{LOG_PATH.name}[/bold]\n\n"
        f"validation d {before.effect_size:.4f} → "
        f"[bold]{after.effect_size:.4f}[/bold] "
        f"({after.effect_size - before.effect_size:+.4f}) in "
        f"{result.train_seconds:.0f}s over {result.steps} steps",
        title=f"{cfg.run_name} complete", border_style="green",
    ))


if __name__ == "__main__":
    main()
