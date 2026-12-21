"""Deterministic validation and QA checks extracted from SEC_8K_Colab.ipynb.

These helpers enforce evidence-grounded guardrails between structured LLM output
and the final dataset, requiring no OpenAI API key or network access to test.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Mapping
from typing import Any

from pydantic import BaseModel

LAUNCH_LANGUAGE = re.compile(
    r"\b(introduc(?:e[ds]?|ing)|launch(?:ed|es|ing)?|releas(?:e[ds]?|ing)|"
    r"debut(?:ed|s|ing)?|unveil(?:ed|s|ing)?|now available|newly available|"
    r"began sampling|begin(?:s|ning)? sampling|announc(?:e[ds]?|ing))\b",
    re.I,
)

DEFAULT_BRANDS = frozenset(
    {
        "amd",
        "nvidia",
        "intel",
        "apple",
        "microsoft",
        "amazon",
        "google",
        "alphabet",
        "meta",
        "tesla",
        "qualcomm",
    }
)


class Entity(BaseModel):
    """Named entity extracted by the LLM (ORGANIZATION or PRODUCT)."""

    text: str
    label: str


class Product(BaseModel):
    """Structured product-announcement candidate from an 8-K chunk."""

    new_product: str
    product_description: str
    evidence_quote: str


class Extraction(BaseModel):
    """Top-level structured output schema for a single filing chunk."""

    entities: list[Entity]
    products: list[Product]


def normalized(text: str) -> str:
    """Normalize case and whitespace for literal evidence comparisons."""
    return re.sub(r"\s+", " ", text).strip().casefold()


def product_identity(name: str, ticker: str) -> str:
    """Normalize company-prefix aliases for within-filing deduplication."""
    words = re.sub(r"[^\w\s]", " ", name.casefold()).split()
    brands = DEFAULT_BRANDS | {ticker.casefold()}
    while words and words[0] in brands:
        words.pop(0)
    return " ".join(words)


def chunks(text: str, size: int = 24000, overlap: int = 1500) -> Iterator[str]:
    """Yield overlapping text windows without discarding the document tail."""
    if size <= 0:
        raise ValueError("size must be positive")
    if overlap < 0 or overlap >= size:
        raise ValueError("overlap must be >= 0 and < size")
    for start in range(0, len(text), size - overlap):
        yield text[start : start + size]
        if start + size >= len(text):
            break


def enforce_description_limit(desc: str, limit: int = 180) -> str:
    """Ensure descriptions stay strictly under ``limit`` characters."""
    cleaned = desc.strip()
    if len(cleaned) >= limit:
        head = cleaned[: limit - 4].rsplit(" ", 1)[0]
        return head + "..."
    return cleaned


def validate_candidate(
    product: Product | Mapping[str, Any],
    chunk_text: str,
    meta: Mapping[str, str],
) -> tuple[dict[str, str] | None, dict[str, Any] | None]:
    """Verify a single candidate against literal chunk evidence.

    Returns ``(accepted_row, rejected_row)`` with exactly one element non-None.
    """
    row = product.model_dump() if isinstance(product, BaseModel) else dict(product)
    name, desc, quote = (
        str(row.get(k, "")).strip()
        for k in ("new_product", "product_description", "evidence_quote")
    )
    if (
        not name
        or not desc
        or not quote
        or normalized(quote) not in normalized(chunk_text)
        or normalized(name) not in normalized(quote)
    ):
        return None, {
            **row,
            "reason": "Missing field or evidence/product name not verified",
        }

    desc = enforce_description_limit(desc)
    accepted = {
        "company_name": meta["company_name"],
        "stock_name": meta["stock_name"],
        "filing_time": meta["filing_time"],
        "new_product": name,
        "product_description": desc,
        "evidence_quote": quote,
    }
    return accepted, None


def deduplicate_candidates(
    candidates: Iterable[Mapping[str, str]],
    ticker: str,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Filter for explicit launch language and merge brand-prefix duplicates."""
    unique: dict[str, dict[str, str]] = {}
    rejected: list[dict[str, str]] = []
    for row in candidates:
        row_dict = dict(row)
        if not LAUNCH_LANGUAGE.search(row_dict["evidence_quote"]):
            rejected.append(
                {**row_dict, "reason": "No explicit announcement language in evidence"}
            )
            continue
        identity = product_identity(row_dict["new_product"], ticker)
        if identity in unique:
            rejected.append(
                {**row_dict, "reason": "Duplicate product alias in same filing"}
            )
            continue
        unique[identity] = row_dict
    return list(unique.values()), rejected
