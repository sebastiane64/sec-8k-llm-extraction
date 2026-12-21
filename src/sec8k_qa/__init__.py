"""Deterministic QA and validation helpers for SEC 8-K LLM extraction."""

from .validation import (
    DEFAULT_BRANDS,
    LAUNCH_LANGUAGE,
    Entity,
    Extraction,
    Product,
    chunks,
    deduplicate_candidates,
    enforce_description_limit,
    normalized,
    product_identity,
    validate_candidate,
)

__all__ = [
    "DEFAULT_BRANDS",
    "LAUNCH_LANGUAGE",
    "Entity",
    "Extraction",
    "Product",
    "chunks",
    "deduplicate_candidates",
    "enforce_description_limit",
    "normalized",
    "product_identity",
    "validate_candidate",
]
