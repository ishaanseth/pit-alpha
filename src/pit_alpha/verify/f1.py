"""Field-level precision, recall, and F1 computation across models and masking tiers."""

from __future__ import annotations

from dataclasses import dataclass

from pit_alpha.extract.schema import FilingExtraction
from pit_alpha.masking.magnitudes import unscale_currency
from pit_alpha.verify.xbrl_crosscheck import NUMERIC_FIELDS, relative_match

CATEGORICAL_FIELDS: tuple[str, ...] = (
    "guidance_direction",
    "liquidity_concern",
    "going_concern",
)


@dataclass(frozen=True)
class FieldF1Score:
    field: str
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


def compute_field_f1(
    gold_items: list[FilingExtraction],
    pred_items: list[FilingExtraction],
    *,
    scale_factors: list[float] | None = None,
    rel_tol: float = 0.01,
) -> dict[str, FieldF1Score]:
    """Compute field-level precision, recall, and F1 over numeric and categorical fields."""
    if len(gold_items) != len(pred_items):
        raise ValueError("gold_items and pred_items must have identical length")
    scales = scale_factors if scale_factors is not None else [1.0] * len(gold_items)
    scores: dict[str, FieldF1Score] = {}

    for field in NUMERIC_FIELDS:
        tp = fp = fn = 0
        for gold, pred, sc in zip(gold_items, pred_items, scales, strict=True):
            g_val: float | None = getattr(gold, field)
            p_val = unscale_currency(getattr(pred, field), sc)
            if g_val is None and p_val is None:
                continue
            if g_val is not None and p_val is None:
                fn += 1
            elif g_val is None and p_val is not None:
                fp += 1
            elif g_val is not None and p_val is not None:
                ok, _ = relative_match(g_val, p_val, rel_tol=rel_tol)
                if ok:
                    tp += 1
                else:
                    fp += 1
                    fn += 1
        prec, rec, f1 = _prf(tp, fp, fn)
        scores[field] = FieldF1Score(field, tp, fp, fn, prec, rec, f1)

    for field in CATEGORICAL_FIELDS:
        tp = fp = fn = 0
        for gold, pred in zip(gold_items, pred_items, strict=True):
            if getattr(gold, field) == getattr(pred, field):
                tp += 1
            else:
                fp += 1
                fn += 1
        prec, rec, f1 = _prf(tp, fp, fn)
        scores[field] = FieldF1Score(field, tp, fp, fn, prec, rec, f1)

    return scores


def compute_field_f1_by_form(
    gold_items: list[FilingExtraction],
    pred_items: list[FilingExtraction],
    forms: list[str],
    *,
    scale_factors: list[float] | None = None,
    rel_tol: float = 0.01,
) -> dict[str, dict[str, FieldF1Score]]:
    """Compute aggregate Gold F1 plus explicit 10-K vs. 10-Q form breakout."""
    if not (len(gold_items) == len(pred_items) == len(forms)):
        raise ValueError("gold_items, pred_items, and forms must have identical length")
    scales = scale_factors if scale_factors is not None else [1.0] * len(gold_items)

    out: dict[str, dict[str, FieldF1Score]] = {
        "overall": compute_field_f1(gold_items, pred_items, scale_factors=scales, rel_tol=rel_tol)
    }
    for form_bucket in ("10-K", "10-Q"):
        idxs = [i for i, f in enumerate(forms) if f.upper().startswith(form_bucket)]
        if idxs:
            out[form_bucket] = compute_field_f1(
                [gold_items[i] for i in idxs],
                [pred_items[i] for i in idxs],
                scale_factors=[scales[i] for i in idxs],
                rel_tol=rel_tol,
            )
    return out
