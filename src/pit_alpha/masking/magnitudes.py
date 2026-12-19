"""L3 deterministic log-uniform per-firm currency scaling s_i in [0.2, 5.0].

Consistency rule (documented in ARCHITECTURE.md §5):
- All currency-denominated figures — both aggregate dollar totals (revenue, operating
  income, cash, debt, market cap) and per-share dollar figures (EPS, DPS, stock price) —
  are multiplied uniformly by s_i.
- Share counts remain unscaled.
- Percentages, margins, growth rates, basis points, and dimensionless ratios remain verbatim.
"""

from __future__ import annotations

import hashlib
import math
import re

SCALE_MIN = 0.2
SCALE_MAX = 5.0

# Matches dollar-prefixed currency literals (e.g. $1,234.56, -$45.2 million, $4.25 per share)
# and USD-prefixed currency literals (e.g. USD 500 million),
# while never matching percentages or share counts.
_CURRENCY_RE = re.compile(
    r"(?P<sign>-?)"
    r"(?P<prefix>\$|USD\s+)"
    r"(?P<num>\d{1,3}(?:,\d{3})+|\d+)(?P<frac>\.\d+)?"
)


def compute_firm_scale_factor(
    cik: str,
    *,
    salt: str,
    scale_min: float = SCALE_MIN,
    scale_max: float = SCALE_MAX,
) -> float:
    """Compute a deterministic log-uniform per-firm scalar s_i in [scale_min, scale_max].

    Using log-uniform sampling (s_i = scale_min * (scale_max / scale_min) ** u) guarantees
    an exact 50/50 probability of scaling down vs. up when scale_min * scale_max == 1.0
    (e.g., 0.2 * 5.0 == 1.0).
    """
    if scale_min <= 0 or scale_max <= scale_min:
        raise ValueError(f"Invalid scale bounds: [{scale_min}, {scale_max}]")
    normalized_cik = str(cik).strip().zfill(10)
    digest = hashlib.sha256(f"{salt}:{normalized_cik}".encode()).digest()
    # Map top 64 bits uniformly to [0, 1)
    u = int.from_bytes(digest[:8], "big") / float(1 << 64)
    return float(scale_min * math.exp(u * math.log(scale_max / scale_min)))


def scale_factor_hash(cik: str, scale_factor: float) -> str:
    """Return a non-reversible audit hash of (cik, scale_factor) for BigQuery provenance."""
    payload = f"{str(cik).zfill(10)}:{scale_factor:.12f}".encode()
    return hashlib.sha256(payload).hexdigest()


def _format_scaled_number(original_int: str, original_frac: str | None, scaled_val: float) -> str:
    use_commas = "," in original_int
    decimals = len(original_frac) - 1 if original_frac else 0
    if decimals > 0:
        fmt = f"{{:,.{decimals}f}}" if use_commas else f"{{:.{decimals}f}}"
        return fmt.format(scaled_val)
    # Integer dollar figure: keep 2 decimals only if scaled value is small (< 10) and non-integer
    if abs(scaled_val) < 10.0 and not math.isclose(scaled_val, round(scaled_val), abs_tol=1e-6):
        return f"{scaled_val:.2f}"
    rounded = round(scaled_val)
    return f"{rounded:,d}" if use_commas else f"{rounded:d}"


def scale_currency_amounts(text: str, scale_factor: float) -> tuple[str, int]:
    """Scale all currency magnitudes (aggregate & per-share $) by scale_factor.

    Share counts, percentages (%), basis points (bps), and ratios (x) are untouched.
    """
    if scale_factor <= 0:
        raise ValueError(f"scale_factor must be positive, got {scale_factor}")
    count = 0

    def _replace(m: re.Match[str]) -> str:
        nonlocal count
        count += 1
        sign = m.group("sign")
        prefix = m.group("prefix")
        int_part = m.group("num")
        frac_part = m.group("frac")
        raw_val = float(int_part.replace(",", "") + (frac_part or ""))
        scaled = raw_val * scale_factor
        formatted = _format_scaled_number(int_part, frac_part, scaled)
        return f"{sign}{prefix}{formatted}"

    return _CURRENCY_RE.sub(_replace, text), count


def unscale_currency(value: float | None, scale_factor: float) -> float | None:
    """Invert L3 currency scaling when verifying extracted numerics against XBRL/gold."""
    if value is None:
        return None
    if scale_factor <= 0:
        raise ValueError(f"scale_factor must be positive, got {scale_factor}")
    return float(value) / float(scale_factor)
