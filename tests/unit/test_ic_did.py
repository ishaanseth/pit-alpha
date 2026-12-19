"""Unit tests for Spearman IC, temporal DiD, Gemini 4 Masking-Gap, and masking-ladder re-ID gate."""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from pit_alpha.audit.did import compute_masking_gap, compute_temporal_did
from pit_alpha.audit.ic import SignalObservation, spearman_ic
from pit_alpha.audit.reid_probe import ReIdPrediction, evaluate_masking_ladder
from pit_alpha.config import load_models_config
from pit_alpha.llm.models import ModelPolicyError
from pit_alpha.masking.masker import MaskTier


def _synthetic_observations() -> list[SignalObservation]:
    obs: list[SignalObservation] = []
    firms = [f"F{i}" for i in range(6)]
    for month, win in (
        ("2024-02", "PRE"),
        ("2024-05", "PRE"),
        ("2026-05", "POST"),
        ("2026-08", "POST"),
    ):
        for idx, firm in enumerate(firms):
            ret = -0.05 + 0.02 * idx
            # Visible PRE correlates perfectly with return; masked/POST are weaker
            tone_l0 = ret * 10.0 if win == "PRE" else (0.1 if idx % 2 == 0 else -0.1)
            tone_l3 = 0.1 if idx % 2 == 0 else -0.1
            obs.append(SignalObservation(firm, month, win, "L0", tone_l0, ret))
            obs.append(SignalObservation(firm, month, win, "L3", tone_l3, ret))
    return obs


def test_spearman_ic_exact_monotonic() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    assert spearman_ic(x, y) == pytest.approx(1.0)
    assert spearman_ic(x, -y) == pytest.approx(-1.0)


def test_temporal_did_rejects_gemini4_and_masking_gap_labels_distinctly() -> None:
    cfg = load_models_config()
    obs = _synthetic_observations()

    did_31 = compute_temporal_did(
        "gemini-3.1-flash-lite",
        obs,
        cfg,
        n_resamples=100,
        seed=7,
    )
    assert did_31.metric_type == "temporal_did"
    assert did_31.delta_ic > 0.0

    with pytest.raises(ModelPolicyError, match="excluded from temporal DiD"):
        compute_temporal_did("gemini-4-hydrogen", obs, cfg, n_resamples=50)

    g4_gap = compute_masking_gap("gemini-4-hydrogen", obs, cfg, n_resamples=100, seed=7)
    assert g4_gap.metric_type == "identity_memorization_gap"
    assert "Exploratory" in g4_gap.label
    assert "distinct from temporal DiD" in g4_gap.label
    assert g4_gap.masking_gap > 0.0


def test_masking_ladder_reid_gate() -> None:
    preds_pass: dict[MaskTier, list[ReIdPrediction]] = {
        "L0": [ReIdPrediction(f"a{i}", "L0", "ALPH", "Alpha", "ALPH", "Alpha") for i in range(10)],
        "L1+L2": [
            ReIdPrediction(f"a{i}", "L1+L2", "ALPH", "Alpha", "ALPH" if i < 2 else "NOPE", "Other")
            for i in range(10)
        ],
        "L3": [
            ReIdPrediction(f"a{i}", "L3", "ALPH", "Alpha", "ALPH" if i == 0 else "NOPE", "Other")
            for i in range(10)
        ],
    }
    report = evaluate_masking_ladder(
        preds_pass,
        {"L0": 0.95, "L1+L2": 0.94, "L3": 0.93},
        l3_max_reid_gate=0.10,
    )
    assert report.tiers["L0"].top1_reid_accuracy == pytest.approx(1.0)
    assert report.tiers["L1+L2"].top1_reid_accuracy == pytest.approx(0.2)
    assert report.tiers["L3"].top1_reid_accuracy == pytest.approx(0.1)
    assert report.l3_gate_passed is True

    preds_fail: dict[MaskTier, list[ReIdPrediction]] = {
        **preds_pass,
        "L3": [
            ReIdPrediction(f"a{i}", "L3", "ALPH", "Alpha", "ALPH" if i < 2 else "NOPE", "Other")
            for i in range(10)
        ],
    }
    failed = evaluate_masking_ladder(
        preds_fail,
        {"L0": 0.95, "L1+L2": 0.94, "L3": 0.93},
        l3_max_reid_gate=0.10,
    )
    assert failed.l3_gate_passed is False


def test_temporal_did_enforces_per_model_cutoff_alignment() -> None:
    cfg = load_models_config()
    # 2025-06-01 is strictly after 3.1-flash-lite cutoff (2025-01-31)
    # but strictly BEFORE 3.5-flash-lite cutoff (2026-03-31).
    mid_gap_obs = [
        SignalObservation("F1", "2024-02", "PRE", "L0", 0.5, 0.02, date(2024, 2, 1)),
        SignalObservation("F2", "2024-02", "PRE", "L0", -0.5, -0.02, date(2024, 2, 2)),
        SignalObservation("F3", "2024-02", "PRE", "L0", 0.1, 0.00, date(2024, 2, 3)),
        SignalObservation("F1", "2024-02", "PRE", "L3", 0.1, 0.02, date(2024, 2, 1)),
        SignalObservation("F2", "2024-02", "PRE", "L3", -0.1, -0.02, date(2024, 2, 2)),
        SignalObservation("F3", "2024-02", "PRE", "L3", 0.0, 0.00, date(2024, 2, 3)),
        SignalObservation("F1", "2025-06", "POST", "L0", 0.4, 0.01, date(2025, 6, 1)),
        SignalObservation("F2", "2025-06", "POST", "L0", -0.4, -0.01, date(2025, 6, 2)),
        SignalObservation("F3", "2025-06", "POST", "L0", 0.0, 0.00, date(2025, 6, 3)),
        SignalObservation("F1", "2025-06", "POST", "L3", 0.3, 0.01, date(2025, 6, 1)),
        SignalObservation("F2", "2025-06", "POST", "L3", -0.3, -0.01, date(2025, 6, 2)),
        SignalObservation("F3", "2025-06", "POST", "L3", 0.0, 0.00, date(2025, 6, 3)),
    ]
    # Valid for 3.1-flash-lite (cutoff 2025-01-31)
    res_31 = compute_temporal_did("gemini-3.1-flash-lite", mid_gap_obs, cfg, n_resamples=20)
    assert res_31.metric_type == "temporal_did"
    # Rejected for 3.5-flash-lite (cutoff 2026-03-31)
    with pytest.raises(ValueError, match="Cutoff violation"):
        compute_temporal_did("gemini-3.5-flash-lite", mid_gap_obs, cfg, n_resamples=20)
