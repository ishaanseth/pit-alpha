"""Gold-set manifest and structured label loader."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

from pit_alpha.extract.schema import FilingExtraction


@dataclass(frozen=True)
class GoldManifestRow:
    accession_number: str
    cik: str
    ticker: str
    form: str
    acceptance_date: str
    window: str
    sector: str
    size_tercile: str
    label_path: str


def load_gold_manifest(manifest_path: Path) -> list[GoldManifestRow]:
    rows: list[GoldManifestRow] = []
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for item in reader:
            rows.append(
                GoldManifestRow(
                    accession_number=item["accession_number"],
                    cik=item["cik"],
                    ticker=item["ticker"],
                    form=item["form"],
                    acceptance_date=item["acceptance_date"],
                    window=item["window"],
                    sector=item["sector"],
                    size_tercile=item["size_tercile"],
                    label_path=item["label_path"],
                )
            )
    return rows


def load_gold_label(label_path: Path) -> FilingExtraction:
    payload = json.loads(label_path.read_text(encoding="utf-8"))
    return FilingExtraction.model_validate(payload)
