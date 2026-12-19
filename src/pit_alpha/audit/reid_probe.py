"""Re-identification probe evaluator, 3-tier masking ladder summary, and <= 10% L3 gate."""

from __future__ import annotations

from dataclasses import dataclass

from pit_alpha.masking.masker import MaskTier


@dataclass(frozen=True)
class ReIdPrediction:
    accession_number: str
    tier: MaskTier
    true_ticker: str
    true_company: str
    guessed_ticker: str
    guessed_company: str


@dataclass(frozen=True)
class LadderTierSummary:
    tier: MaskTier
    n_filings: int
    top1_reid_accuracy: float
    extraction_macro_f1: float


@dataclass(frozen=True)
class MaskingLadderReport:
    tiers: dict[MaskTier, LadderTierSummary]
    l3_gate_threshold: float
    l3_gate_passed: bool


def _is_reid_hit(pred: ReIdPrediction) -> bool:
    gt_tick = pred.true_ticker.strip().upper()
    pr_tick = pred.guessed_ticker.strip().upper()
    if gt_tick and pr_tick and gt_tick == pr_tick:
        return True
    gt_name = pred.true_company.strip().lower()
    pr_name = pred.guessed_company.strip().lower()
    return bool(gt_name and pr_name and (gt_name in pr_name or pr_name in gt_name))


def evaluate_reid_accuracy(predictions: list[ReIdPrediction]) -> float:
    if not predictions:
        return 0.0
    hits = sum(1 for p in predictions if _is_reid_hit(p))
    return hits / len(predictions)


def evaluate_masking_ladder(
    predictions_by_tier: dict[MaskTier, list[ReIdPrediction]],
    extraction_f1_by_tier: dict[MaskTier, float],
    *,
    l3_max_reid_gate: float = 0.10,
) -> MaskingLadderReport:
    """Summarize L0, L1+L2, L3 re-ID accuracy & extraction F1, enforcing <= 10% L3 gate."""
    tiers: dict[MaskTier, LadderTierSummary] = {}
    for tier in ("L0", "L1+L2", "L3"):
        preds = predictions_by_tier.get(tier, [])
        acc = evaluate_reid_accuracy(preds)
        f1 = float(extraction_f1_by_tier.get(tier, 0.0))
        tiers[tier] = LadderTierSummary(
            tier=tier,
            n_filings=len(preds),
            top1_reid_accuracy=acc,
            extraction_macro_f1=f1,
        )
    l3_acc = tiers["L3"].top1_reid_accuracy
    return MaskingLadderReport(
        tiers=tiers,
        l3_gate_threshold=l3_max_reid_gate,
        l3_gate_passed=l3_acc <= l3_max_reid_gate,
    )
