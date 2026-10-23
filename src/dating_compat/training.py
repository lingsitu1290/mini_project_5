"""Fine-tuning with sentence-transformers.

CosineSimilarityLoss regresses cos_sim(a, b) toward the label, so the choice of
label target matters and is exposed as a hyperparameter:

  label_mode="01"  -> incompatible targets cosine 0.0 (orthogonal)
  label_mode="-11" -> incompatible targets cosine -1.0 (anti-parallel)

The "01" mapping is what the spec implies, but note what it asks of the model:
random short-text pairs already sit near 0.1-0.5 cosine, so pushing
incompatible pairs to 0.0 is a small move. Targeting -1.0 demands a much
larger separation and is the cheaper route to a low false positive rate. Both
are logged as iteration entries rather than assumed.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Sequence

from .schema import PairRecord

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"


@dataclass
class TrainConfig:
    base_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    epochs: int = 4
    batch_size: int = 16
    learning_rate: float = 2e-5
    warmup_ratio: float = 0.1
    label_mode: str = "01"            # "01" or "-11"
    loss: str = "cosine"              # "cosine" or "mnrl"
    strip_prefix: bool = False
    seed: int = 42
    max_grad_norm: float = 1.0
    run_name: str = "run1"

    def to_json(self) -> dict:
        return asdict(self)

    @property
    def output_dir(self) -> Path:
        return MODELS_DIR / self.run_name


def label_to_target(label: int, mode: str) -> float:
    if mode == "01":
        return float(label)
    if mode == "-11":
        return 1.0 if label == 1 else -1.0
    raise ValueError(f"unknown label_mode: {mode}")


def build_dataset(records: Sequence[PairRecord], cfg: TrainConfig):
    """Build a HF Dataset in the column layout CosineSimilarityLoss expects."""
    from datasets import Dataset

    get = (lambda r: (r.body_1, r.body_2)) if cfg.strip_prefix else (
        lambda r: (r.text_1, r.text_2)
    )
    return Dataset.from_dict({
        "sentence1": [get(r)[0] for r in records],
        "sentence2": [get(r)[1] for r in records],
        "score": [label_to_target(r.label, cfg.label_mode) for r in records],
    })


@dataclass
class TrainResult:
    config: dict
    output_dir: str
    loss_history: list[dict] = field(default_factory=list)
    eval_history: list[dict] = field(default_factory=list)
    train_seconds: float = 0.0
    steps: int = 0

    def to_json(self) -> dict:
        return asdict(self)


def train(
    cfg: TrainConfig,
    train_records: Sequence[PairRecord],
    val_records: Sequence[PairRecord],
    console=None,
) -> tuple[object, TrainResult]:
    """Fine-tune and return (model, result).

    Validation is the *val* split carved from training data in Phase 0 -- not
    eval_pairs. Using eval for checkpoint or hyperparameter selection would be
    model selection on the test set.
    """
    import time

    import torch
    from sentence_transformers import (
        SentenceTransformer,
        SentenceTransformerTrainer,
        SentenceTransformerTrainingArguments,
    )
    from sentence_transformers.sentence_transformer import losses
    from sentence_transformers.sentence_transformer.evaluation import (
        EmbeddingSimilarityEvaluator,
    )

    def say(msg: str) -> None:
        (console.print if console else print)(msg)

    torch.manual_seed(cfg.seed)

    model = SentenceTransformer(cfg.base_model)
    train_ds = build_dataset(train_records, cfg)
    val_ds = build_dataset(val_records, cfg)

    if cfg.loss == "cosine":
        loss = losses.CosineSimilarityLoss(model)
    elif cfg.loss == "mnrl":
        # MultipleNegativesRankingLoss needs (anchor, positive) pairs only;
        # it derives negatives in-batch, so incompatible rows are dropped.
        loss = losses.MultipleNegativesRankingLoss(model)
        pos = [r for r in train_records if r.label == 1]
        say(f"  [yellow]mnrl: using {len(pos):,} compatible pairs only "
            f"(of {len(train_records):,}); in-batch negatives[/yellow]")
        from datasets import Dataset
        get = (lambda r: (r.body_1, r.body_2)) if cfg.strip_prefix else (
            lambda r: (r.text_1, r.text_2))
        train_ds = Dataset.from_dict({
            "anchor": [get(r)[0] for r in pos],
            "positive": [get(r)[1] for r in pos],
        })
    else:
        raise ValueError(f"unknown loss: {cfg.loss}")

    evaluator = EmbeddingSimilarityEvaluator(
        sentences1=val_ds["sentence1"],
        sentences2=val_ds["sentence2"],
        scores=val_ds["score"],
        name="val",
    )

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    steps_per_epoch = math.ceil(len(train_ds) / cfg.batch_size)
    args = SentenceTransformerTrainingArguments(
        output_dir=str(cfg.output_dir / "checkpoints"),
        num_train_epochs=cfg.epochs,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=64,
        learning_rate=cfg.learning_rate,
        # transformers v5 deprecated `warmup_ratio`; a float `warmup_steps`
        # is interpreted as a ratio of total steps.
        warmup_steps=cfg.warmup_ratio,
        max_grad_norm=cfg.max_grad_norm,
        logging_steps=max(1, steps_per_epoch // 4),
        eval_strategy="epoch",
        save_strategy="no",
        report_to=[],
        seed=cfg.seed,
        disable_tqdm=False,
    )

    trainer = SentenceTransformerTrainer(
        model=model, args=args, train_dataset=train_ds,
        eval_dataset=val_ds if cfg.loss == "cosine" else None,
        loss=loss, evaluator=evaluator,
    )

    t0 = time.perf_counter()
    trainer.train()
    elapsed = time.perf_counter() - t0

    result = TrainResult(
        config=cfg.to_json(),
        output_dir=str(cfg.output_dir),
        train_seconds=elapsed,
        steps=int(trainer.state.global_step),
    )
    for entry in trainer.state.log_history:
        if "loss" in entry:
            result.loss_history.append(
                {"step": entry.get("step"), "epoch": entry.get("epoch"),
                 "loss": entry["loss"]}
            )
        if any(k.startswith("eval_") for k in entry):
            result.eval_history.append(
                {k: v for k, v in entry.items()
                 if k.startswith("eval_") or k in ("epoch", "step")}
            )

    model.save(str(cfg.output_dir / "final"))
    (cfg.output_dir / "train_result.json").write_text(
        json.dumps(result.to_json(), indent=2, default=str)
    )
    return model, result
