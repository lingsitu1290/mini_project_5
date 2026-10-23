#!/usr/bin/env python3
"""Rebuild ITERATION_LOG.md deterministically from results/phase3_run*.json.

Appending rows to a markdown table in place is fragile -- rows land after
whatever was written last rather than inside the table. Regenerating from the
saved per-run JSON is reproducible and cannot drift from the metrics.

    python regen_log.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
LOG = ROOT / "ITERATION_LOG.md"
CONCLUSION = ROOT / "iteration_conclusion.md"

REASONS = {
    "run1": ("spec default: 4ep, bs16, lr2e-5, labels 0/1",
             "starting configuration specified by the project"),
    "run2": ("labels 0/1 → −1/1",
             "run1 met d (2.29) and margin but missed FPR 0.207 (target 0.10); "
             "labels=0/1 only asks incompatible pairs to reach cosine 0, so "
             "target −1 for a wider gap"),
    "run3": ("epochs 4 → 8",
             "run2 cut FPR to 0.075 but recall collapsed to 0.640; revert to "
             "labels 0/1 and train longer to tighten the incompatible tail "
             "crossing 0.5"),
}
KEEP = {
    "run1": "**Yes** — selected for Phase 4",
    "run2": "No, reverted (recall collapsed)",
    "run3": "No (2× compute for +0.012 d)",
}


def main() -> None:
    runs = []
    for p in sorted(RESULTS.glob("phase3_run*.json")):
        d = json.loads(p.read_text())
        runs.append((p.stem.replace("phase3_", ""), d))
    if not runs:
        raise SystemExit("no results/phase3_run*.json found — run phase3.py first")

    before = runs[0][1]["val_before"]

    lines = [
        "# Iteration Log",
        "",
        "Every training configuration change, why it was made, and the "
        "before/after delta — measured on the **validation** split carved out "
        "in Phase 0, never on `eval_pairs.jsonl`.",
        "",
        "Regenerate with `python regen_log.py` (rebuilt from "
        "`results/phase3_run*.json`, so it cannot drift from the metrics).",
        "",
        "| # | Run | Change | Reason | d | FPR | acc | F1 | AUC | Keep? |",
        "|---|---|---|---|---|---|---|---|---|---|",
        f"| 0 | baseline | none (pre-trained all-MiniLM-L6-v2) | starting point "
        f"| {before['effect_size']:.3f} | {before['false_positive_rate']:.3f} "
        f"| {before['accuracy']:.3f} | {before['f1']:.3f} "
        f"| {before['auc_roc']:.3f} | — |",
    ]

    for i, (name, d) in enumerate(runs, start=1):
        a = d["val_after"]
        change, reason = REASONS.get(name, (name, "—"))
        lines.append(
            f"| {i} | `{name}` | {change} | {reason} | "
            f"{a['effect_size']:.3f} | {a['false_positive_rate']:.3f} | "
            f"{a['accuracy']:.3f} | {a['f1']:.3f} | {a['auc_roc']:.3f} | "
            f"{KEEP.get(name, '—')} |"
        )

    lines += ["", "## Per-run detail", ""]
    for name, d in runs:
        a, c, tr = d["val_after"], d["config"], d["train_result"]
        change, reason = REASONS.get(name, (name, "—"))
        losses = [e["loss"] for e in tr.get("loss_history", [])]
        lines += [
            f"### `{name}` — {change}",
            "",
            f"| Field | Value |",
            f"| --- | --- |",
            f"| Config | {c['loss']}, {c['epochs']} epochs, batch "
            f"{c['batch_size']}, lr {c['learning_rate']:g}, labels "
            f"`{c['label_mode']}`, warmup {c['warmup_ratio']}, seed {c['seed']} |",
            f"| Reason | {reason} |",
            f"| Metric before | d {before['effect_size']:.4f}, FPR "
            f"{before['false_positive_rate']:.4f}, acc "
            f"{before['accuracy']:.4f}, F1 {before['f1']:.4f} |",
            f"| Metric after | d {a['effect_size']:.4f}, FPR "
            f"{a['false_positive_rate']:.4f}, acc {a['accuracy']:.4f}, F1 "
            f"{a['f1']:.4f} |",
            f"| Delta | d {a['effect_size'] - before['effect_size']:+.4f}, FPR "
            f"{a['false_positive_rate'] - before['false_positive_rate']:+.4f}, "
            f"acc {a['accuracy'] - before['accuracy']:+.4f} |",
            f"| Similarity means | compatible "
            f"{a['compatible_mean_similarity']:.4f}, incompatible "
            f"{a['incompatible_mean_similarity']:.4f}, pooled SD "
            f"{a['pooled_sd']:.4f} |",
            f"| Training loss | {losses[0]:.5f} → {losses[-1]:.5f} over "
            f"{tr['steps']} steps, {tr['train_seconds']:.0f}s |"
            if losses else "| Training loss | n/a |",
            f"| Keep? | {KEEP.get(name, '—')} |",
            "",
        ]

    if CONCLUSION.exists():
        lines += [CONCLUSION.read_text().rstrip(), ""]

    LOG.write_text("\n".join(lines))
    print(f"wrote {LOG} ({len(runs)} runs)")


if __name__ == "__main__":
    main()
