# Dating Compatibility Fine-Tuning

Fine-tune a sentence transformer to distinguish compatible from incompatible
dating pairs, and prove the improvement with margin, Cohen's d, false positive
rate, and cluster purity against a pre-trained baseline.

**Dataset:** [`dipenbhuva/dating-compatibility-pairs`](https://huggingface.co/datasets/dipenbhuva/dating-compatibility-pairs)
(Apache-2.0) — 6,000 training + 1,469 evaluation pairs.

Built one phase at a time. Status below.

| Phase | What it does | Status |
|---|---|---|
| **0** | Acquire, schema-validate, verify metadata, split | ✅ done |
| **1** | Exploration + 5-dimension data quality evaluator | ✅ done |
| **2** | Baseline metrics with pre-trained all-MiniLM-L6-v2 | ✅ done |
| **3** | Fine-tune with CosineSimilarityLoss | ✅ done |
| **4** | Post-training evaluation + category breakdown | ✅ done |
| **5** | Visualizations, iteration log, reports | ✅ done |

See [FINDINGS.md](FINDINGS.md) for what the data actually turned out to be.

---

## Architecture

Each phase is a script that reads the previous phase's files; the shared logic lives in `src/dating_compat/`.

![Architecture](docs/architecture.png)

<details>
<summary>Diagram source (Mermaid)</summary>

```mermaid
flowchart LR

    subgraph P0["Phase 0 · phase0.py"]
        SCH["schema.py<br/>Pydantic validation"] --> CLN["dedupe + leakage removal"] --> SPL["splits.py<br/>stratified on label × pair_type"]
    end
    SPL --> TR[("train_split.jsonl")]
    SPL --> VA[("val_split.jsonl")]
    HF --> EV[("eval_pairs.jsonl<br/>never modified")]

    TR --> P1["Phase 1 · phase1.py<br/>explore.py + quality.py<br/>5 × 20-point quality score"]

    subgraph M["metrics.py (shared by phases 2-4)"]
        MET["margin · Cohen's d · FPR · AUC<br/>accuracy · cluster purity"]
    end

    EV --> P2["Phase 2 · phase2.py<br/>baseline all-MiniLM-L6-v2"] --> MET
    TR --> P3["Phase 3 · phase3.py<br/>training.py: CosineSimilarityLoss"]
    VA -->|"model selection"| P3
    P3 --> MOD[("models/run1..run3")]
    P3 --> LOG["ITERATION_LOG.md"]
    MOD --> P4["Phase 4 · phase4.py<br/>fine-tuned vs baseline on eval<br/>+ per-pair-type breakdown"]
    EV --> P4 --> MET
    MET --> RES[("results/*.json")]
    RES --> P5["Phase 5 · phase5.py<br/>7 figures"]
    HF[("HuggingFace<br/>dating-compatibility-pairs")] --> P0
```

</details>

## Setup

```bash
pip install -r requirements.txt
```

## Phase 0 — Acquire, validate, split

```bash
python phase0.py              # verify + build the train/val split
python phase0.py --download   # also re-fetch from HuggingFace
```

Outputs `data/splits/{train_split,val_split}.jsonl`, `split_manifest.json`,
and `results/phase0_report.json`. **Later phases read `data/splits/`, never
`data/raw/`** — the split files are the cleaned, leak-free data.

### What it checks

1. **Schema validation** — every record against a Pydantic model; collects
   per-line errors rather than aborting on the first bad line.
2. **Metadata reconciliation** — re-derives all 18 counts both metadata files
   claim, including the many-to-one `pair_type` → metadata-key mapping
   (`complex_*` → `complex_pairs`, `llm_judged_*` → `llm_judged_pairs`).
3. **Duplicates** — exact, unordered (swapped), self-pairs, and pairs carrying
   contradictory labels.
4. **Train/eval leakage** — at pair level (ordered *and* unordered) and at
   individual-text level.
5. **Gender prefix format** — presence, boy-first/girl-first balance,
   same-gender pairs. Needed for Phase 1's prefix ablation.
6. **Training-set cleaning** — removes eval leakage and internal duplicates
   from training only.
7. **Stratified split** — 10% validation, stratified on (label, pair_type),
   with post-conditions asserted rather than eyeballed.

### Results

All six gates pass. Two real problems were found and fixed:

- **9 training pairs leak into eval** with the two texts swapped — the card's
  "zero train/eval overlap" holds only for ordered comparison. All 9 are
  `dealbreaker`/`label=0`, i.e. 4.2% of eval's hardest category.
- **Duplicate records straddled the train/val boundary** (5 keys), because a
  split partitions records rather than distinct pairs.

Training set: 6,000 → **5,951** cleaned → **5,357 train / 594 val**.

### Design decisions

- **`eval_pairs.jsonl` is never modified.** It is the benchmark; contamination
  is removed from the training side instead.
- **Unordered pair identity.** Cosine similarity is symmetric, so
  `(a, b)` and `(b, a)` are the same example. Duplicate and leakage checks use
  `frozenset({text_1, text_2})`, not the ordered tuple.
- **Stratify on (label, pair_type) jointly.** Pair types differ sharply in
  difficulty, so a split balanced on label alone can still skew difficulty
  between train and validation.
- **A validation split exists at all.** The spec's iteration loop tunes
  hyperparameters against eval effect size, which is model selection on the
  test set. Tune on validation; report on eval.

## Phase 1 — Exploration + data quality evaluator

```bash
python phase1.py              # distributions, 5-dimension score, figures
python phase1.py --no-plots
```

Writes `results/phase1_quality.json` and four PNGs to `results/figures/`.

### Scoring scheme

5 dimensions x 20 points = 100. Gate: **>= 60 overall and >= 12 per
dimension**. (The spec describes a second, incompatible scheme — each
dimension 0-100 with thresholds 80/60/50/50, then averaged — which would ask
Data Quality for 80% where the 5x20 table asks 60%. The 5x20 scheme is used
because it is the one tied to the >= 60 gate and sums cleanly.)

### Result: 73.9/100 — PASS

| Dimension | Score | |
|---|---|---|
| Data Quality | 20.0/20 | pass |
| Diversity | 16.6/20 | pass |
| **Bias Detection** | **10.9/20** | **fails the 12/20 floor** |
| Linguistic Quality | 14.2/20 | pass |
| Real-life Matching | 12.3/20 | pass |

Bias Detection fails on **vocabulary leakage (0.0/5)**: single tokens predict
the label perfectly. See [FINDINGS.md](FINDINGS.md) findings 6-10 — the short
version is that `pair_type` fixes the label for 80% of the corpus, and the
generator's negative-phrasing templates (`draw`, `line`, `dealbreaker`,
`tendency`) have P(compatible|token) = 0.000.

**This changes how Phase 4 must be read.** A model can hit the >= 0.90
classification targets by memorising sentence scaffolding rather than learning
compatibility. The honest test is the `subtle_mismatch` slice (280 eval pairs)
— the only genuinely mixed pair type — reported separately from the aggregate.

## Phase 2 — Baseline

```bash
python phase2.py --ablation --cluster
```

Writes `results/baseline_metrics.json`. Must run before any training.

**The baseline margin is negative.** Pre-trained all-MiniLM-L6-v2 scores
incompatible pairs as *more* similar than compatible ones: margin **−0.0788**,
Cohen's d **−0.3640**, AUC **0.4008** — worse than chance.

`dealbreaker` pairs are the second-most-similar type in the corpus (mean cos
0.707) and the model calls **99.1% of them compatible**; `complex_incompatible`
scores **100% false positives**. "I smoke" and "no smokers" share nearly all
their vocabulary. See [FINDINGS.md](FINDINGS.md) findings 11-13.

## Phase 3 — Fine-tuning

```bash
python phase3.py --run-name run1                      # spec default
python phase3.py --run-name run2 --label-mode -11     # alternative target
python phase3.py --run-name run3 --epochs 8
python regen_log.py                                   # rebuild ITERATION_LOG.md
```

Trains on `data/splits/train_split.jsonl`, monitors `val_split.jsonl`, and
**never touches `eval_pairs.jsonl`**. ~106 s for 4 epochs on Apple MPS.

**Selected: `run1`** (4 epochs, batch 16, lr 2e-5, labels 0/1).

| Validation metric | baseline | run1 | Δ |
|---|---|---|---|
| margin | −0.088 | 0.596 | +0.684 |
| Cohen's d | −0.411 | **2.290** | +2.701 |
| FPR @0.5 | 0.507 | 0.207 | −0.299 |
| accuracy | 0.384 | 0.840 | +0.456 |
| AUC-ROC | 0.397 | **0.927** | +0.531 |

Three iterations are logged in [ITERATION_LOG.md](ITERATION_LOG.md) with the
reasoning for each keep/revert decision. Two findings worth reading before
Phase 4: the ±1 label target cuts FPR to 0.075 but collapses recall to 0.640
because it moves the compatible cluster onto the 0.5 threshold; and the
~0.845 accuracy ceiling is a property of the data, not the threshold
(sweeping the threshold gains 0.007).

## Phase 4 — Post-training evaluation

```bash
python phase4.py              # run1 vs baseline on eval
python phase4.py --run run3
```

Writes `results/finetuned_metrics.json`, `comparison.json`, and `arrays.npz`.
Imports the same metrics module as Phase 2 so the deltas are meaningful.

### Result: 4 of 9 targets met

| Metric | Baseline | Fine-tuned | Δ | Target | |
|---|---|---|---|---|---|
| margin | −0.0788 | **0.5682** | +0.647 | ≥ 0.10 | PASS |
| effect size (d) | −0.3640 | **2.1477** | +2.512 | ≥ 0.50 | PASS |
| cluster purity | 0.5174 | **0.8386** | +0.321 | ≥ 0.70 | PASS |
| AUC-ROC | 0.4008 | **0.9140** | +0.513 | ≥ 0.90 | PASS |
| false positive rate | 0.4803 | 0.2289 | −0.251 | ≤ 0.10 | FAIL |
| accuracy | 0.4050 | 0.8325 | +0.428 | ≥ 0.90 | FAIL |
| precision | 0.3540 | 0.7855 | +0.432 | ≥ 0.90 | FAIL |
| recall | 0.2821 | 0.8984 | +0.616 | ≥ 0.90 | FAIL |
| F1 | 0.3140 | 0.8382 | +0.524 | ≥ 0.90 | FAIL |

### The result that matters

`subtle_mismatch` (n=280) is the only genuinely mixed pair type in eval:

```
majority-class accuracy (always predict "compatible")  0.5679
fine-tuned accuracy                                    0.5679
fine-tuned FPR                                         1.0000
```

Accuracy equals the majority-class rate **exactly** and FPR is 1.000 — the
model predicts "compatible" for every pair in the slice. The aggregate 0.8325
is carried entirely by the seven pair types whose `pair_type` already fixes
the label.

Worse, on the two `llm_judged_*` types — whose labels the generator cannot
reproduce itself (55.9% self-agreement) — the model scores 0.603 and 0.703
against a majority-class baseline of 1.000, i.e. **worse than a constant
predictor**.

## Phase 5 — Visualizations

```bash
python phase5.py
```

Seven PNGs in `results/figures/` (six required plus the honest-test chart),
Set2 palette, gridded, ≥10pt fonts. Start with
`fig7_accuracy_vs_majority.png`.

## Verdict

Fine-tuning produced a **real, large** ranking improvement: it reversed an
anti-correlated baseline (AUC 0.40 → 0.91, d −0.36 → 2.15) and cleared the
margin, effect-size, cluster-purity and AUC targets.

It did **not** produce a compatibility model. On the only slice requiring
compatibility reasoning, performance is exactly the majority-class baseline.
The ≥0.90 classification targets are unreachable on this data: the remaining
17% is either genuinely mixed or labelled by `random.random()`.

## Interpreting the metrics (read before Phase 2)

Two things in the project spec do not hold arithmetically, and both affect how
results should be read. Details and the arithmetic are in
[FINDINGS.md](FINDINGS.md) once Phase 2 measures them; the short version:

1. **The quoted baseline is internally impossible.** Margin 0.0988 with
   Cohen's d 0.0147 implies a pooled SD of 6.72, but cosine similarity is
   bounded in [−1, 1] where the maximum possible SD is 1.0. One of the two
   numbers is wrong — Phase 2 measures both and reports the SD so the
   arithmetic is visible.
2. **The targets differ by 5× in implied difficulty.** Accuracy ≥ 0.90 implies
   Cohen's d ≈ 2.56, whereas the stated d ≥ 0.50 target implies accuracy
   ≈ 0.60. The binding constraints are FPR ≤ 0.10 and the classification
   quartet, not the effect size the spec calls "most important."
