"""Unit tests for TOC-safe MD&A and Risk Factors section extraction."""

from __future__ import annotations

from pit_alpha.edgar.sections import extract_sections


def test_10k_extractor_skips_short_toc_and_extracts_body() -> None:
    body_risk = "Supply chain concentration and semiconductor fab delays " * 25
    body_mda = "Consolidated revenue increased 14.2% to $4.5 billion driven by cloud demand. " * 25
    html_doc = f"""
    <html>
      <head><style>.toc {{ color: black; }}</style></head>
      <body>
        <div>Table of Contents</div>
        <p>Item 1A. Risk Factors .... 12</p>
        <p>Item 1B. Unresolved Staff Comments .... 28</p>
        <p>Item 7. Management's Discussion and Analysis .... 41</p>
        <p>Item 7A. Quantitative Disclosures .... 60</p>
        <h2>Item 1A. Risk Factors</h2>
        <p>{body_risk}</p>
        <h2>Item 1B. Unresolved Staff Comments</h2>
        <p>None.</p>
        <h2>Item 7. Management's Discussion and Analysis</h2>
        <p>{body_mda}</p>
        <h2>Item 7A. Quantitative and Qualitative Disclosures About Market Risk</h2>
        <p>Interest rate risk.</p>
      </body>
    </html>
    """
    sections = extract_sections(html_doc, "10-K")
    assert "Consolidated revenue increased 14.2%" in sections.mda_text
    assert ".... 41" not in sections.mda_text
    assert "Supply chain concentration" in sections.risk_factors_text
    assert ".... 12" not in sections.risk_factors_text
