# Data findings

Running record of what the data actually looks like, as each phase discovers
it. Phase 1's quality evaluator and Phase 4's failure analysis should both
read from here.

---

## Phase 0 — Acquire, validate, split

Dataset: `dipenbhuva/dating-compatibility-pairs` (HuggingFace, Apache-2.0),
revision `69b750dd024d`. The repo also ships `generate_dating_pairs.py`, the
generator script — worth reading in Phase 1, since it documents how labels
were actually assigned rather than leaving us to infer the weighting hierarchy.

### Verified claims

Every count in both metadata files re-derived and matched exactly:
6,000 train (2,997 compatible / 3,003 incompatible), 1,469 eval
(709 / 760), 900 / 215 dealbreaker, 1,180 / 280 subtle_mismatch,
12 / 11 categories. Schema validation: 0 invalid records across 7,469 lines,
no unexpected fields.

Gender prefixes are clean: 0 records missing a `boy:`/`girl:` marker,
3,009 boy-first vs 2,991 girl-first in train (50.1% / 49.9%).

### Finding 1 — the "zero train/eval overlap" claim does not hold

Exact (order-sensitive) overlap is 0, as advertised. But **9 training pairs
reappear in eval with `text_1`/`text_2` swapped**. Cosine similarity is
symmetric, so a swapped pair is the same example and the same leak.

What makes this worse than its size suggests: **all 9 are
`dealbreaker` / `label=0`** — the hardest pair type, and the one the project
spec singles out as testing the textual-similarity failure mode. That is
9 of eval's 215 dealbreaker pairs, or **4.2% of the hardest category**,
memorizable from training. Labels agree 9/9, so they are true duplicates
rather than deliberate relabelings.

**Resolution:** removed from the *training* side. `eval_pairs.jsonl` is the
benchmark and is never modified.

### Finding 2 — duplicate records can straddle a split

The training file contains 22 exact and 40 unordered duplicate records
(0.37% / 0.67% — within the card's "<1%" claim). A split partitions
*records*, not *distinct pairs*, so 5 duplicate keys initially landed with one
copy in train and another in validation.

**Resolution:** deduplicate by unordered key before splitting.
Training: 6,000 → **5,951** pairs (9 leaked + 40 duplicate removed).

### Finding 3 — 18.4% of eval texts also appear in training

527 of 2,863 distinct eval profile texts appear somewhere in the training
set. This is *not* pair-level leakage — a text can be recombined into a
genuinely novel pair — but it bounds how novel eval really is, and is worth
quoting next to any generalisation claim in Phase 4.

### Finding 4 — eval has no `realistic_example` category

`realistic_pairs: 0` in eval metadata, and eval carries 11 categories vs
train's 12. The `curated_realistic` pair type exists **only in training**
(20 records). So the category-wise breakdown in Phase 4 cannot report on it,
and no amount of per-category analysis will cover it.

### Finding 5 — every pair is boy + girl

0 same-gender pairs across all 7,469 records. The dataset models only
heterosexual pairings. Not an error, but a real coverage limit that belongs in
Phase 1's bias-detection dimension rather than being discovered later.

### Structural addition — a validation split

The dataset ships train + eval only. The spec asks us to "monitor validation
metrics to detect overfitting" while its Step 4 loop raises epochs in response
to *eval* effect size — that is hyperparameter selection on the test set,
contradicting the same spec's "never train on the evaluation set."

Resolution: a 10% validation split carved from training, stratified on
**(label, pair_type)** jointly — label alone would let pair-type difficulty
drift between the halves. Result: 5,357 train / 594 val, seed 42,
label-balance drift 0.0016, max pair_type drift 0.0019, all 9 pair types
present in both. One stratum (`label=0|curated_realistic`, 9 records after
cleaning) was too small to split and stays wholly in train.

Tune on validation; touch eval once per logged iteration.

---

## Phase 1 — Exploration and data quality

**Overall quality score: 73.9/100** (gate ≥60 → PASS). Per-dimension:
Data Quality 20.0, Diversity 16.6, **Bias Detection 10.9 (fails the 12/20
floor)**, Linguistic Quality 14.2, Real-life Matching 12.3.

### Finding 6 — `pair_type` determines the label for 80% of the corpus

The dataset card warns that "`pair_type` describes the type of compatibility
scenario, not the label." That is true for exactly two of nine types:

| pair_type | n | P(compatible) |
|---|---|---|
| `compatible` | 1,137 | 0.982 |
| `llm_judged_compatible` | 621 | **1.000** |
| `complex_compatible` | 330 | **1.000** |
| `dealbreaker` | 766 | **0.000** |
| `incompatible` | 753 | **0.000** |
| `llm_judged_incompatible` | 459 | **0.000** |
| `complex_incompatible` | 210 | **0.000** |
| `subtle_mismatch` | 1,062 | 0.584 ← genuinely mixed |
| `curated_realistic` | 19 | 0.526 ← genuinely mixed |

**79.8% of training pairs carry a `pair_type` that fixes the label.** Only
`subtle_mismatch` (1,062 train / 280 eval) and `curated_realistic` (train
only) require any actual judgement.

### Finding 7 — `subcategory` leaks the generator's internal score

For LLM-judged pairs the `subcategory` field stores `score_N` — the
generator's own compatibility score — and the label is simply `N >= 6`:

| score | n | P(compatible) |
|---|---|---|
| 3 | 170 | 0.053 |
| 4 | 158 | 0.070 |
| **5** | **343** | **0.566** ← reachable from both branches |
| 6 | 266 | 1.000 |
| 7–9 | 141 | 1.000 |

Score 5 is emitted by both a compatible branch (`moderate_compatibility`,
range 5–7) and an incompatible one (`weak_alignment`, range 3–5), so those
**343 pairs (6.4% of corpus)** carry labels no model can recover. That is the
defensible floor on achievable accuracy.

### Finding 8 — vocabulary leakage is total (this is the headline)

Bias Detection scores **0.0/5** on vocabulary leakage. Single tokens predict
the label *perfectly*: with a base rate of 0.503, these all have
P(compatible | token) = **0.000**:

`draw` (153 pairs) · `line` (153) · `dealbreaker` (141) · `be` (133) ·
`where` (83) · `i'll` (75) · `toward` (75) · `tendency` (75) · `admit` (75) ·
`complete` (75)

These are not topic words — they are fragments of the generator's *negative
phrasing templates* ("I draw the line at…", "I'll admit I have a tendency
toward…"). The spec worries a model will learn `smoking = incompatible`. The
actual exposure is worse and more subtle: a model can reach high accuracy by
memorising **sentence scaffolding**, with no compatibility reasoning at all.

**Consequence for Phase 4:** the classification targets (≥0.90) are very
likely reachable *for the wrong reason*. The honest test is the
`subtle_mismatch` slice — the only genuinely mixed type — where template
phrasing carries no label signal. Report that slice separately, not just the
aggregate.

### Finding 9 — `LLMJudge` is not an LLM, and its labels are not reproducible

`grep` for `openai|anthropic|requests|api_key|chat.completions` across all
1,558 lines of `generate_dating_pairs.py`: **zero matches**. The class named
`LLMJudge` calls `simulate_compatibility_analysis`, a rule-based heuristic.
So ~20% of the dataset advertised as "LLM-judged complex" with "intelligent
preference weighting and reasoning" was labelled by hand-written rules.

Worse, those rules are stochastic. `get_importance_score` draws
`random.randint(5, 7)` for lifestyle preferences and the branch conditions
test `importance >= 7`, so which branch fires is partly chance. Re-running the
generator's own judge over its own 1,080 LLM-judged pairs reproduces only
**55.9%** of the stored labels — barely above chance. Roughly 44% of those
labels would flip on a re-run.

### Finding 10 — the corpus is heavily templated

790 distinct tokens across 97,111 (type-token ratio 0.0081). **87.5% of
trigram occurrences are repeats.** The top 10 three-word openings cover 27.8%
of all texts ("i get excited" 343, "i genuinely appreciate" 341, "i thrive on"
337 …). 84.1% of profile texts are unique, so 16% are verbatim repeats.
Mean 9.0 words per text. Flesch reading ease 58.1 — plain English, which is
appropriate.

Only **37 genuine preference areas** exist; the raw `subcategory` count of 513
is inflated by `score_N` values and generated compound names.

### Mild signals (not disqualifying)

- **Length**: compatible pairs average 18.8 combined words vs 17.1 for
  incompatible — a 9.6% gap. Small but non-zero; distributions overlap heavily.
- **Gender**: P(compatible) is 0.509 boy-first vs 0.498 girl-first, gap 0.0103.
  Effectively independent.
- **Category**: mean |P(compatible|category) − base| = 0.119, driven almost
  entirely by `dealbreakers` at 0.000.

### Corrections to my own measurements

Three numbers in the first run were my bugs, not data findings, and were fixed:

1. **Flesch reading ease −179.3** — I concatenated 4,000 texts into one
   string. These profiles have no terminal punctuation, so textstat saw a
   single ~36,000-word sentence. Now computed per text and averaged: **58.1**.
2. **"94.1% of labels are coin flips"** — I re-executed the judge's branch
   logic across *all* pair types, but `simulate_compatibility_analysis` only
   labels the `llm_judged_*` types. Replaced with the stored-score-band
   analysis above: **6.4%**.
3. **"513 subcategories"** scored full marks for diversity. Now filtered to
   37 genuine preference areas.

---

## Phase 2 — Baseline (pre-trained all-MiniLM-L6-v2)

### Finding 11 — the baseline margin is NEGATIVE

| metric | eval (1,469) | val (594) |
|---|---|---|
| mean cos sim, compatible | 0.4350 | 0.4351 |
| mean cos sim, incompatible | **0.5137** | **0.5233** |
| **margin** | **−0.0788** | −0.0883 |
| pooled SD | 0.2163 | 0.2147 |
| **Cohen's d** | **−0.3640** | −0.4112 |
| FPR @0.5 | 0.4803 | 0.5068 |
| accuracy | 0.4050 | 0.3838 |
| AUC-ROC | **0.4008** | 0.3965 |
| cluster purity | 0.5174 (2 clusters, 0% noise) | 0.5591 (69% noise) |

The pre-trained model does not merely fail to separate the classes — it is
**anti-correlated**. AUC 0.40 is worse than chance. Incompatible pairs are
scored as *more* similar than compatible ones.

This is the textual-similarity trap in its purest form, and the per-pair-type
breakdown shows the mechanism exactly:

| pair_type | n | mean cos sim | FPR @0.5 |
|---|---|---|---|
| `complex_incompatible` | 58 | **0.8780** | **1.000** |
| `complex_compatible` | 92 | 0.8636 | 0.000 |
| `dealbreaker` | 215 | **0.7073** | **0.991** |
| `llm_judged_compatible` | 151 | 0.4598 | 0.000 |
| `incompatible` | 210 | 0.4051 | 0.190 |
| `compatible` | 315 | 0.3761 | 0.625 |
| `subtle_mismatch` | 280 | 0.2827 | 0.025 |

`dealbreaker` pairs are the *second most similar* type in the whole corpus
(0.707) and the model calls **99.1%** of them compatible. "I smoke" and "no
smokers" share almost all their vocabulary. `complex_incompatible` scores
100% false positives.

### Finding 12 — the spec's baseline is impossible, and probably sign-flipped

Spec: margin 0.0988, Cohen's d 0.0147. Since d = margin / pooled SD, that
implies **pooled SD = 6.72** — impossible for cosine similarity, bounded in
[−1, 1] where the maximum attainable SD is 1.0.

Measured: margin −0.0788, pooled SD 0.2163, d −0.3640. The magnitude
(0.079 vs 0.099) is in the right neighbourhood but the **sign is opposite**,
which suggests the spec computed `incompatible − compatible`. The quoted
d of 0.0147 does not correspond to any measurement here.

Of the spec's two baseline tables, the Step 2 one is closer: its cluster
purity ~0.52 matches the measured 0.5174 almost exactly.

### Finding 13 — the gender prefix contributes almost nothing

Stripping `boy:`/`girl:` moves the margin by −0.0052 and the effect size by
+0.0106. The prefix raises both classes' similarity about equally
(−0.018 / −0.013) and cancels out. Not a confound worth controlling for.

---

## Phase 3 — Fine-tuning (3 iterations, see ITERATION_LOG.md)

**Selected: `run1`** — CosineSimilarityLoss, 4 epochs, batch 16, lr 2e-5,
labels 0/1. Validation: d −0.411 → **2.290**, FPR 0.507 → 0.207, accuracy
0.384 → 0.840, AUC 0.397 → **0.927**. 106 s on MPS.

### Finding 14 — the loss function and the mandated threshold can disagree

`run2` mapped incompatible pairs to cosine −1 instead of 0. That cut FPR from
0.207 to **0.075** — the only run to meet that target — but pulled the
compatible mean down from 0.770 to 0.536, barely above the spec's fixed 0.5
threshold, so **recall collapsed 0.887 → 0.640**. With ±1 targets the natural
boundary is 0.0, not 0.5. Labels 0/1 put the clusters at 0.77 / 0.17, which
straddle 0.5 cleanly. Rejected and reverted.

### Finding 15 — the ~0.845 accuracy ceiling is the data, not the threshold

AUC 0.927 beside accuracy 0.843 looked like a misplaced threshold. Tested by
sweeping the threshold on validation: best accuracy is **0.847 at t = 0.42**
versus 0.840 at t = 0.50. The spec's threshold is already near-optimal, so the
gap to the ≥0.90 target is **not** recoverable by thresholding.

What remains is overlapping tails: **20.7% of incompatible pairs score above
0.5**, **11.3% of compatible pairs score below it**. That matches Phase 1:
`subtle_mismatch` is 19.8% of training and genuinely mixed (P(compatible) =
0.584), and 6.4% of pairs sit in the generator's score-5 band where the label
came partly from `random.random()`.

Doubling epochs to 8 (`run3`) bought d +0.012 and FPR −0.013 for 2× compute;
training loss had already plateaued at ~0.105 by epoch 2.

### Where Phase 1's prediction was right and wrong

Phase 1 predicted template leakage would make the targets easy. **Half right.**
Effect size (2.29 vs target 0.50) and AUC (0.927 vs 0.90) clear their bars
easily — consistent with the model learning phrasing scaffolding. But
**accuracy, precision, recall, F1 and FPR all miss**, capped by the genuinely
mixed subset. Template leakage buys ranking quality, not threshold accuracy.

---

## Phase 4 — Post-training evaluation on eval (1,469 pairs)

Model: `run1`. Same metrics module as Phase 2, imported rather than
reimplemented. **4 of 9 targets met.**

| Metric | Baseline | Fine-tuned | Δ | Target | |
|---|---|---|---|---|---|
| margin | −0.0788 | **0.5682** | +0.6470 | ≥ 0.10 | PASS |
| effect size (d) | −0.3640 | **2.1477** | +2.5118 | ≥ 0.50 | PASS |
| cluster purity | 0.5174 | **0.8386** | +0.3213 | ≥ 0.70 | PASS |
| AUC-ROC | 0.4008 | **0.9140** | +0.5133 | ≥ 0.90 | PASS |
| false positive rate | 0.4803 | 0.2289 | −0.2513 | ≤ 0.10 | FAIL |
| accuracy | 0.4050 | 0.8325 | +0.4275 | ≥ 0.90 | FAIL |
| precision | 0.3540 | 0.7855 | +0.4315 | ≥ 0.90 | FAIL |
| recall | 0.2821 | 0.8984 | +0.6164 | ≥ 0.90 | FAIL |
| F1 | 0.3140 | 0.8382 | +0.5242 | ≥ 0.90 | FAIL |

The separation is symmetric: compatible mean rose 0.435 → 0.763, incompatible
fell 0.514 → 0.195. The Phase 3 prediction written into `ITERATION_LOG.md`
before this ran — "d, margin and AUC clear comfortably; accuracy, precision,
recall and F1 land near 0.85 and miss; FPR near 0.20" — holds on every count.

### Finding 16 — the model learned nothing on the only slice that required it

`subtle_mismatch` is the one genuinely mixed pair type in eval (n=280,
159 compatible / 121 incompatible):

| | value |
|---|---|
| majority-class accuracy (always predict "compatible") | **0.5679** |
| fine-tuned accuracy | **0.5679** |
| fine-tuned FPR | **1.0000** |
| fine-tuned Cohen's d | 0.2351 (baseline 0.0526) |

Accuracy equals the majority-class rate **exactly**, and FPR is 1.000: the
model predicts "compatible" for every single pair in the slice. It did not
learn a weak signal — it learned none.

The aggregate 0.8325 is carried entirely by the seven pair types whose
`pair_type` already fixes the label (Phase 1, finding 6), where the
generator's phrasing templates are perfectly predictive (finding 8). This is
the Phase 1 prediction confirmed on held-out data.

### Finding 17 — on the noisiest labels the model is worse than trivial

| pair_type | majority-class acc | model acc |
|---|---|---|
| `llm_judged_compatible` | 1.000 | **0.603** |
| `llm_judged_incompatible` | 1.000 | **0.703** |

These are the pair types whose labels the generator cannot even reproduce
itself (55.9% self-agreement, finding 9). The model underperforms a constant
predictor on them — the expected result when fitting noise.

### Finding 18 — Cohen's d is unstable in small categories

Per-category d values of 17.9 (`values_and_interests`, n=31), 16.5 and 23.4
are **variance artifacts**, not effects: the fine-tuned model drives both
groups to near-constant cosine values, so the pooled SD collapses toward zero
and d explodes. Figure 3 is restricted to n ≥ 100 for this reason. Among
substantial categories, `values` gains least (d 1.45) and `interests` most
(d 2.25) — consistent with abstract values being harder to embed than
concrete shared hobbies.

---

## Phase 5 — Visualizations

Seven PNGs in `results/figures/` (six required + the honest-test chart), all
Set2 palette, gridded, ≥10pt fonts:

| File | Shows |
|---|---|
| `fig1_similarity_distributions.png` | cosine histograms before/after with the 0.5 threshold |
| `fig2_umap_projections.png` | UMAP of pair vectors `[\|e1−e2\|, e1*e2]`, coloured by label |
| `fig3_category_effect_size.png` | Cohen's d per category, grouped bars, n ≥ 100 |
| `fig4_roc_curves.png` | ROC overlay — the baseline curve sits *below* chance |
| `fig5_training_loss.png` | training + validation loss, flat after epoch 2 |
| `fig6_improvement_deltas.png` | per-metric delta, zero line, pass/fail colour |
| `fig7_accuracy_vs_majority.png` | accuracy vs majority-class baseline per pair_type |

Figure 7 is the one to read: for seven of eight pair types the majority-class
baseline is already 1.000, and the two bars for `subtle_mismatch` are
identical at 0.568.

## Overall verdict

Fine-tuning produced a **real and large** improvement on ranking: it reversed
an anti-correlated baseline (AUC 0.40 → 0.91, d −0.36 → 2.15) and more than
met the margin, effect-size, cluster-purity and AUC targets.

It did **not** produce a compatibility model. On the only eval slice where
compatibility reasoning is actually required, performance is exactly the
majority-class baseline. The dataset's `pair_type`-determined labels and
templated phrasing let a model reach 0.83 aggregate accuracy without learning
the task, and the ≥0.90 classification targets are unreachable because the
remaining 17% is either genuinely mixed or labelled by `random.random()`.
