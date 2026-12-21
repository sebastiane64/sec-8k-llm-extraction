"""Unit tests for deterministic QA checks and integrity tests on recorded artifacts."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sec8k_qa import (
    Product,
    chunks,
    deduplicate_candidates,
    enforce_description_limit,
    normalized,
    product_identity,
    validate_candidate,
)

META = {
    "company_name": "NVIDIA Corporation",
    "stock_name": "NVDA",
    "filing_time": "2026-10-15T20:15:00.000Z",
}


class TestNormalizationAndIdentity:
    def test_normalized_collapses_whitespace_and_case(self) -> None:
        assert normalized("  NVIDIA   Blackwell\n\tUltra ") == "nvidia blackwell ultra"

    def test_product_identity_strips_leading_brand_prefixes(self) -> None:
        assert product_identity("AMD Helion", "AMD") == "helion"
        assert product_identity("NVIDIA Blackwell Ultra", "NVDA") == "blackwell ultra"
        assert product_identity("Microsoft Azure Copilot", "MSFT") == "azure copilot"

    def test_product_identity_handles_punctuation(self) -> None:
        assert product_identity("Intel® Xeon-6", "INTC") == "xeon 6"


class TestChunking:
    def test_overlapping_chunks_preserve_tail(self) -> None:
        text = "0123456789" * 5  # 50 chars
        parts = list(chunks(text, size=20, overlap=5))
        assert parts[0] == text[0:20]
        assert parts[1] == text[15:35]
        assert parts[-1].endswith(text[-5:])
        assert text[-1] == parts[-1][-1]

    def test_invalid_chunk_params_raise(self) -> None:
        with pytest.raises(ValueError):
            list(chunks("abc", size=0))
        with pytest.raises(ValueError):
            list(chunks("abc", size=10, overlap=10))


class TestCandidateValidation:
    def test_accepts_verbatim_evidence_with_product_name(self) -> None:
        chunk = "Today the company unveiled the Vera Rubin NVL72 platform for AI factories."
        cand = Product(
            new_product="Vera Rubin NVL72",
            product_description="Platform for AI factories unveiled in the filing.",
            evidence_quote="unveiled the Vera Rubin NVL72 platform for AI factories",
        )
        accepted, rejected = validate_candidate(cand, chunk, META)
        assert rejected is None
        assert accepted is not None
        assert accepted["company_name"] == META["company_name"]
        assert accepted["stock_name"] == META["stock_name"]
        assert accepted["filing_time"] == META["filing_time"]

    def test_rejects_fabricated_quote_not_in_chunk(self) -> None:
        chunk = "Quarterly revenue increased year over year."
        cand = Product(
            new_product="Ghost Chip",
            product_description="Fabricated launch.",
            evidence_quote="We launched Ghost Chip today.",
        )
        accepted, rejected = validate_candidate(cand, chunk, META)
        assert accepted is None
        assert rejected is not None
        assert "not verified" in rejected["reason"]

    def test_rejects_quote_missing_product_name(self) -> None:
        chunk = "Today we launched our next-generation accelerator."
        cand = Product(
            new_product="Missing Name X1",
            product_description="Mentions launch without naming product.",
            evidence_quote="Today we launched our next-generation accelerator.",
        )
        accepted, rejected = validate_candidate(cand, chunk, META)
        assert accepted is None
        assert rejected is not None

    def test_enforces_strict_under_180_character_limit(self) -> None:
        long_desc = " ".join(["word"] * 60)
        limited = enforce_description_limit(long_desc, limit=180)
        assert len(limited) < 180
        assert limited.endswith("...")


class TestDeduplicationAndLaunchFilter:
    def test_rejects_non_launch_mention(self) -> None:
        candidates = [
            {
                "new_product": "Widget Pro",
                "product_description": "Existing product reference.",
                "evidence_quote": "Customers continue to use Widget Pro across regions.",
            }
        ]
        kept, rejected = deduplicate_candidates(candidates, "NVDA")
        assert kept == []
        assert len(rejected) == 1
        assert "announcement language" in rejected[0]["reason"]

    def test_deduplicates_brand_prefixed_alias_within_filing(self) -> None:
        candidates = [
            {
                "new_product": "AMD Helion",
                "product_description": "First mention.",
                "evidence_quote": "Today we introduced AMD Helion for developers.",
            },
            {
                "new_product": "Helion",
                "product_description": "Duplicate alias.",
                "evidence_quote": "We also announced Helion with broad support.",
            },
        ]
        kept, rejected = deduplicate_candidates(candidates, "AMD")
        assert len(kept) == 1
        assert len(rejected) == 1
        assert "Duplicate product alias" in rejected[0]["reason"]


class TestRecordedArtifactsIntegrity:
    def test_summary_matches_exported_csv_counts(self) -> None:
        summary = json.loads((ROOT / "results" / "run_summary_reviewed.json").read_text())
        with (ROOT / "results" / "products.csv").open(encoding="utf-8") as f:
            products = list(csv.DictReader(f))
        with (ROOT / "results" / "review_log.csv").open(encoding="utf-8") as f:
            review_log = list(csv.DictReader(f))
        with (ROOT / "review_decisions.csv").open(encoding="utf-8") as f:
            decisions = list(csv.DictReader(f))

        assert summary["selected_filings"] == 200
        assert summary["successful_filings"] == 200
        assert summary["failed_filings"] == 0
        assert len(products) == summary["reviewed_product_rows"] == 145
        assert len(review_log) == summary["raw_candidate_rows"] == 178
        assert len(decisions) == 178
        assert sum(d["decision"] != "retain" for d in decisions) == summary["excluded_in_review"] == 33
        assert all(len(row["product_description"]) < 180 for row in products)
        assert list(products[0].keys()) == [
            "company_name",
            "stock_name",
            "filing_time",
            "new_product",
            "product_description",
        ]
