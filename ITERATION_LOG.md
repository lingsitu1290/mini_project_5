# Iteration Log

Every training configuration change, why it was made, and the before/after delta — measured on the **validation** split carved out in Phase 0, never on `eval_pairs.jsonl`.

Regenerate with `python regen_log.py` (rebuilt from `results/phase3_run*.json`, so it cannot drift from the metrics).

| # | Run | Change | Reason | d | FPR | acc | F1 | AUC | Keep? |
|---|---|---|---|---|---|---|---|---|---|
| 0 | baseline | none (pre-trained all-MiniLM-L6-v2) | starting point | -0.411 | 0.507 | 0.384 | 0.312 | 0.396 | — |
| 1 | `run1` | spec default: 4ep, bs16, lr2e-5, labels 0/1 | starting configuration specified by the project | 2.290 | 0.207 | 0.840 | 0.848 | 0.927 | **Yes** — selected for Phase 4 |
| 2 | `run2` | labels 0/1 → −1/1 | run1 met d (2.29) and margin but missed FPR 0.207 (target 0.10); labels=0/1 only asks incompatible pairs to reach cosine 0, so target −1 for a wider gap | 2.271 | 0.075 | 0.781 | 0.747 | 0.923 | No, reverted (recall collapsed) |
| 3 | `run3` | epochs 4 → 8 | run2 cut FPR to 0.075 but recall collapsed to 0.640; revert to labels 0/1 and train longer to tighten the incompatible tail crossing 0.5 | 2.302 | 0.194 | 0.843 | 0.850 | 0.927 | No (2× compute for +0.012 d) |

## Per-run detail

### `run1` — spec default: 4ep, bs16, lr2e-5, labels 0/1

| Field | Value |
| --- | --- |
| Config | cosine, 4 epochs, batch 16, lr 2e-05, labels `01`, warmup 0.1, seed 42 |
| Reason | starting configuration specified by the project |
| Metric before | d -0.4112, FPR 0.5068, acc 0.3838, F1 0.3120 |
| Metric after | d 2.2902, FPR 0.2075, acc 0.8401, F1 0.8485 |
| Delta | d +2.7014, FPR -0.2993, acc +0.4562 |
| Similarity means | compatible 0.7701, incompatible 0.1740, pooled SD 0.2603 |
| Training loss | 0.28047 → 0.10512 over 1340 steps, 106s |
| Keep? | **Yes** — selected for Phase 4 |

### `run2` — labels 0/1 → −1/1

| Field | Value |
| --- | --- |
| Config | cosine, 4 epochs, batch 16, lr 2e-05, labels `-11`, warmup 0.1, seed 42 |
| Reason | run1 met d (2.29) and margin but missed FPR 0.207 (target 0.10); labels=0/1 only asks incompatible pairs to reach cosine 0, so target −1 for a wider gap |
| Metric before | d -0.4112, FPR 0.5068, acc 0.3838, F1 0.3120 |
| Metric after | d 2.2708, FPR 0.0748, acc 0.7811, F1 0.7471 |
| Delta | d +2.6820, FPR -0.4320, acc +0.3973 |
| Similarity means | compatible 0.5356, incompatible -0.5410, pooled SD 0.4741 |
| Training loss | 1.16820 → 0.44416 over 1340 steps, 102s |
| Keep? | No, reverted (recall collapsed) |

### `run3` — epochs 4 → 8

| Field | Value |
| --- | --- |
| Config | cosine, 8 epochs, batch 16, lr 2e-05, labels `01`, warmup 0.1, seed 42 |
| Reason | run2 cut FPR to 0.075 but recall collapsed to 0.640; revert to labels 0/1 and train longer to tighten the incompatible tail crossing 0.5 |
| Metric before | d -0.4112, FPR 0.5068, acc 0.3838, F1 0.3120 |
| Metric after | d 2.3020, FPR 0.1939, acc 0.8434, F1 0.8502 |
| Delta | d +2.7132, FPR -0.3129, acc +0.4596 |
| Similarity means | compatible 0.7653, incompatible 0.1758, pooled SD 0.2561 |
| Training loss | 0.29724 → 0.08312 over 2680 steps, 203s |
| Keep? | No (2× compute for +0.012 d) |

---

## Conclusion after 3 iterations

**Selected for Phase 4: `run1`** (CosineSimilarityLoss, 4 epochs, batch 16,
lr 2e-5, labels 0/1).

| Run | Change | d | FPR | acc | F1 | AUC | Keep? |
|---|---|---|---|---|---|---|---|
| baseline | none | −0.411 | 0.507 | 0.384 | 0.312 | 0.397 | — |
| run1 | spec default: 4ep, bs16, lr2e-5, labels 0/1 | **2.290** | 0.207 | 0.840 | **0.848** | 0.927 | **Yes** |
| run2 | labels → −1/1 | 2.271 | **0.075** | 0.781 | 0.747 | 0.923 | No, reverted |
| run3 | epochs 4 → 8 | 2.302 | 0.194 | 0.843 | 0.850 | 0.927 | No, not worth 2× compute |

### Why run2 was rejected

Targeting cosine −1 for incompatible pairs did cut FPR from 0.207 to 0.075 —
the only configuration to meet that target. But it pulled the compatible mean
down from 0.770 to 0.536, barely above the spec's fixed 0.5 threshold, so
**recall collapsed from 0.887 to 0.640**. With targets at ±1 the natural
decision boundary is 0.0, not 0.5; the loss function and the mandated
threshold disagree. Labels 0/1 place the two clusters at 0.77 / 0.17, which
straddle 0.5 cleanly.

### Why run3 was not kept

Doubling epochs bought d +0.012 and FPR −0.013 for 2× the compute. Training
loss had already plateaued around 0.105 by epoch 2 in run1 (0.280 → 0.105),
and 8 epochs only reached 0.083. The model had already extracted what this
data offers.

### The accuracy ceiling is the data, not the threshold

AUC 0.927 alongside accuracy 0.843 looked like a misplaced threshold, so it
was tested directly: sweeping the threshold on validation gives a best
accuracy of **0.847 at t=0.42**, versus 0.840 at the spec's t=0.50. The 0.5
threshold is already near-optimal — the gap to the ≥0.90 target is not
recoverable by thresholding.

What remains is overlapping tails: **20.7% of incompatible pairs score above
0.5** and **11.3% of compatible pairs score below it**. That is consistent
with the Phase 1 findings — `subtle_mismatch` is 19.8% of training and
genuinely mixed (P(compatible) = 0.584), and 6.4% of pairs sit in the
generator's ambiguous score-5 band where labels were set partly by
`random.random()`. Those pairs are unlearnable in principle.

**Prediction for Phase 4 (to be checked on eval):** d, margin and AUC clear
their targets comfortably; accuracy, precision, recall and F1 land near 0.85
and miss the 0.90 bar; FPR lands near 0.20 and misses 0.10. The per-pair-type
breakdown should show the misses concentrated in `subtle_mismatch`.
