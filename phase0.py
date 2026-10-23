#!/usr/bin/env python3
"""Phase 0 — Acquire, validate, and split.

    python phase0.py              # verify + create the train/val split
    python phase0.py --download   # also (re)fetch from HuggingFace

Produces data/splits/{train_split,val_split}.jsonl + split_manifest.json and
results/phase0_report.json. Nothing downstream should read data/raw directly.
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

from dating_compat.loading import (
    RAW_DIR,
    check_duplicates,
    check_overlap,
    clean_training_set,
    load_all,
    reconcile_metadata,
)
from dating_compat.splits import (
    save_split,
    stratified_split,
    verify_split,
)

console = Console()
RESULTS_DIR = Path(__file__).parent / "results"
REPO_ID = "dipenbhuva/dating-compatibility-pairs"


def download() -> None:
    import shutil

    from huggingface_hub import snapshot_download

    console.print(f"fetching [bold]{REPO_ID}[/bold] …")
    src = Path(snapshot_download(REPO_ID, repo_type="dataset"))
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_file():
            shutil.copy2(f, RAW_DIR / f.name)
    console.print(f"  → {RAW_DIR}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--val-fraction", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.download or not (RAW_DIR / "dating_pairs.jsonl").exists():
        download()

    report: dict[str, object] = {"repo_id": REPO_ID}

    # ---- 1. load + schema validation --------------------------------
    data = load_all()
    train_raw, eval_raw = data["train"], data["eval"]

    t = Table(title="1. Schema validation (Pydantic)")
    t.add_column("file"); t.add_column("lines", justify="right")
    t.add_column("valid", justify="right"); t.add_column("invalid", justify="right")
    t.add_column("unexpected fields")
    for name, rep in (("dating_pairs", data["train_report"]),
                      ("eval_pairs", data["eval_report"])):
        t.add_row(
            name, f"{rep.n_lines:,}", f"{rep.n_valid:,}",
            f"{rep.n_invalid:,}",
            ", ".join(rep.extra_fields) or "none",
        )
    console.print(t)
    for name, rep in (("train", data["train_report"]), ("eval", data["eval_report"])):
        for lineno, msg in rep.errors[:5]:
            console.print(f"  [red]{name} line {lineno}: {msg}[/red]")
    report["schema"] = {
        "train": {"lines": data["train_report"].n_lines,
                  "valid": data["train_report"].n_valid,
                  "invalid": data["train_report"].n_invalid},
        "eval": {"lines": data["eval_report"].n_lines,
                 "valid": data["eval_report"].n_valid,
                 "invalid": data["eval_report"].n_invalid},
    }

    # ---- 2. metadata reconciliation ---------------------------------
    console.print()
    t = Table(title="2. Metadata reconciliation (claimed vs re-derived)")
    t.add_column("split"); t.add_column("field"); t.add_column("claimed", justify="right")
    t.add_column("observed", justify="right"); t.add_column("", justify="center")
    meta_ok = True
    meta_rows = []
    for split, recs, meta in (("train", train_raw, data["train_meta"]),
                              ("eval", eval_raw, data["eval_meta"])):
        for chk in reconcile_metadata(recs, meta):
            if chk.field == "categories_used":
                claimed, observed = f"{len(chk.claimed)} cats", f"{len(chk.observed)} cats"
            else:
                claimed, observed = f"{chk.claimed:,}", f"{chk.observed:,}"
            meta_ok &= chk.matches
            meta_rows.append({"split": split, "field": chk.field,
                              "claimed": chk.claimed, "observed": chk.observed,
                              "matches": chk.matches})
            t.add_row(split, chk.field, claimed, observed,
                      "[green]✓[/green]" if chk.matches else "[red]✗[/red]")
    console.print(t)
    report["metadata_checks"] = meta_rows

    # ---- 3. duplicates + label contradictions -----------------------
    console.print()
    t = Table(title="3. Duplicates & degenerate records")
    t.add_column("check"); t.add_column("train", justify="right")
    t.add_column("eval", justify="right"); t.add_column("claim")
    dup_t, dup_e = check_duplicates(train_raw), check_duplicates(eval_raw)
    t.add_row("exact duplicate records",
              f"{dup_t.n_exact_duplicate_records:,} ({dup_t.exact_rate:.2%})",
              f"{dup_e.n_exact_duplicate_records:,} ({dup_e.exact_rate:.2%})",
              "< 1%")
    t.add_row("unordered duplicates (swapped)",
              f"{dup_t.n_unordered_duplicate_records:,} ({dup_t.unordered_rate:.2%})",
              f"{dup_e.n_unordered_duplicate_records:,} ({dup_e.unordered_rate:.2%})",
              "—")
    t.add_row("self-pairs (text_1 == text_2)",
              f"{dup_t.n_self_pairs:,}", f"{dup_e.n_self_pairs:,}", "0 expected")
    t.add_row("same pair, contradictory labels",
              f"{dup_t.n_conflicting_labels:,}", f"{dup_e.n_conflicting_labels:,}",
              "0 expected")
    console.print(t)
    for a, b in dup_t.conflicting_examples[:3]:
        console.print(f"  [yellow]conflict:[/yellow] {a[:58]} || {b[:58]}")
    report["duplicates"] = {
        "train": {"exact": dup_t.n_exact_duplicate_records,
                  "exact_rate": dup_t.exact_rate,
                  "unordered": dup_t.n_unordered_duplicate_records,
                  "self_pairs": dup_t.n_self_pairs,
                  "conflicting_labels": dup_t.n_conflicting_labels},
        "eval": {"exact": dup_e.n_exact_duplicate_records,
                 "exact_rate": dup_e.exact_rate,
                 "unordered": dup_e.n_unordered_duplicate_records,
                 "self_pairs": dup_e.n_self_pairs,
                 "conflicting_labels": dup_e.n_conflicting_labels},
    }

    # ---- 4. train/eval leakage --------------------------------------
    console.print()
    ov = check_overlap(train_raw, eval_raw)
    t = Table(title="4. Train/eval leakage")
    t.add_column("check"); t.add_column("value", justify="right"); t.add_column("", justify="center")
    t.add_row("exact pair overlap", f"{ov.n_exact_overlap:,}",
              "[green]✓[/green]" if ov.n_exact_overlap == 0 else "[red]✗[/red]")
    t.add_row("unordered pair overlap", f"{ov.n_unordered_overlap:,}",
              "[green]✓[/green]" if ov.n_unordered_overlap == 0 else "[red]✗[/red]")
    t.add_row("eval texts also seen in train",
              f"{ov.n_shared_texts:,} / {ov.n_eval_texts:,} ({ov.shared_text_rate:.1%})",
              "[yellow]note[/yellow]")
    console.print(t)
    for a, b in ov.examples[:3]:
        console.print(f"  [red]leak:[/red] {a} || {b}")
    report["overlap"] = {
        "exact_pair_overlap": ov.n_exact_overlap,
        "unordered_pair_overlap": ov.n_unordered_overlap,
        "shared_texts": ov.n_shared_texts,
        "eval_texts": ov.n_eval_texts,
        "shared_text_rate": ov.shared_text_rate,
    }

    # ---- 5. gender prefix format ------------------------------------
    console.print()
    missing = [r for r in train_raw + eval_raw
               if r.gender_1 is None or r.gender_2 is None]
    order = Counter(
        f"{r.gender_1}-first" for r in train_raw if r.gender_1
    )
    same_gender = sum(1 for r in train_raw if r.gender_1 == r.gender_2)
    t = Table(title="5. Gender prefix format (needed for the ablation in Phase 1)")
    t.add_column("check"); t.add_column("value", justify="right")
    t.add_row("records missing a boy:/girl: prefix", f"{len(missing):,}")
    for k, v in order.most_common():
        t.add_row(f"train {k}", f"{v:,} ({v/len(train_raw):.1%})")
    t.add_row("same-gender pairs (train)", f"{same_gender:,}")
    console.print(t)
    report["gender_prefix"] = {
        "missing_prefix": len(missing),
        "order_counts": dict(order),
        "same_gender_pairs_train": same_gender,
    }

    # ---- 6. clean the training set ----------------------------------
    console.print()
    train_clean, clean_rep = clean_training_set(train_raw, eval_raw)
    t = Table(title="6. Training-set cleaning (eval_pairs left untouched)")
    t.add_column("action"); t.add_column("records", justify="right"); t.add_column("why")
    t.add_row("removed: swapped-pair eval leakage",
              f"{clean_rep.n_removed_leaked:,}",
              "cosine is symmetric, so a swapped pair is the same example")
    t.add_row("removed: internal duplicates",
              f"{clean_rep.n_removed_duplicate:,}",
              "duplicates can straddle the train/val boundary")
    t.add_row("training pairs remaining", f"{clean_rep.n_after:,}",
              f"from {clean_rep.n_before:,}")
    console.print(t)
    for k, v in clean_rep.leaked_pair_types.most_common():
        console.print(f"  [yellow]leaked pair type:[/yellow] {k} × {v}")
    report["cleaning"] = {
        "n_before": clean_rep.n_before,
        "n_after": clean_rep.n_after,
        "removed_leaked": clean_rep.n_removed_leaked,
        "removed_duplicate": clean_rep.n_removed_duplicate,
        "leaked_pair_types": dict(clean_rep.leaked_pair_types),
    }

    ov_clean = check_overlap(train_clean, eval_raw)
    console.print(
        f"  post-clean train/eval overlap: exact {ov_clean.n_exact_overlap}, "
        f"unordered {ov_clean.n_unordered_overlap} "
        f"{'[green]✓[/green]' if ov_clean.is_clean else '[red]✗[/red]'}"
    )
    report["overlap_after_cleaning"] = {
        "exact_pair_overlap": ov_clean.n_exact_overlap,
        "unordered_pair_overlap": ov_clean.n_unordered_overlap,
    }

    # ---- 7. stratified train/val split ------------------------------
    console.print()
    train, val, manifest = stratified_split(
        train_clean, val_fraction=args.val_fraction, seed=args.seed
    )
    checks = verify_split(train, val, train_clean)
    paths = save_split(train, val, manifest)

    t = Table(title=f"7. Stratified split on (label, pair_type) — seed {args.seed}")
    t.add_column("check"); t.add_column("value", justify="right"); t.add_column("", justify="center")
    t.add_row("train / val", f"{manifest.n_train:,} / {manifest.n_val:,}", "")
    t.add_row("counts sum to original", str(checks["counts_sum_to_original"]),
              "[green]✓[/green]" if checks["counts_sum_to_original"] else "[red]✗[/red]")
    t.add_row("no train/val leakage",
              str(checks["no_leakage_between_train_and_val"]),
              "[green]✓[/green]" if checks["no_leakage_between_train_and_val"] else "[red]✗[/red]")
    t.add_row("label balance train / val",
              f"{checks['train_label_balance']:.4f} / {checks['val_label_balance']:.4f}", "")
    t.add_row("label balance drift", f"{checks['label_balance_drift']:.4f}",
              "[green]✓[/green]" if checks["label_balance_drift"] < 0.02 else "[yellow]![/yellow]")
    t.add_row("max pair_type drift", f"{checks['max_pair_type_drift']:.4f}",
              "[green]✓[/green]" if checks["max_pair_type_drift"] < 0.02 else "[yellow]![/yellow]")
    t.add_row("pair_types in train / val",
              f"{checks['train_pair_types_present']} / {checks['val_pair_types_present']}", "")
    console.print(t)
    if manifest.unsplit_strata:
        console.print(
            f"  [yellow]strata too small to split, kept wholly in train:[/yellow] "
            f"{', '.join(manifest.unsplit_strata)}"
        )
    report["split"] = {**manifest.to_json(), "checks": checks}

    # ---- summary ----------------------------------------------------
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "phase0_report.json"
    out.write_text(json.dumps(report, indent=2, default=str))

    gates = {
        "schema: 0 invalid records":
            data["train_report"].n_invalid == 0 and data["eval_report"].n_invalid == 0,
        "metadata: all counts reconcile": meta_ok,
        "duplicates < 1% (train)": dup_t.exact_rate < 0.01,
        "no label contradictions": dup_t.n_conflicting_labels == 0
            and dup_e.n_conflicting_labels == 0,
        "zero train/eval overlap AFTER cleaning": ov_clean.is_clean,
        "split verified": bool(checks["no_leakage_between_train_and_val"])
            and bool(checks["counts_sum_to_original"]),
    }
    body = "\n".join(
        f"{'[green]PASS[/green]' if v else '[red]FAIL[/red]'}  {k}"
        for k, v in gates.items()
    )
    console.print()
    console.print(Panel(body, title="Phase 0 gates",
                        border_style="green" if all(gates.values()) else "red"))
    console.print(f"\nwrote [bold]{out}[/bold]")
    console.print(f"wrote [bold]{paths['train']}[/bold]  ({manifest.n_train:,})")
    console.print(f"wrote [bold]{paths['val']}[/bold]  ({manifest.n_val:,})")


if __name__ == "__main__":
    main()
