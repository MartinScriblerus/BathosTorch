"""
Literary-level work slices for Scriblerus search.

Collections (source lumps) are the default scope. Individual works refine
within a collection using category filters.
"""

from __future__ import annotations

from typing import Any

LiteraryWork = dict[str, Any]

# Individual works keyed by id; each belongs to one source collection.
LITERARY_WORKS: dict[str, LiteraryWork] = {
    "essay_on_man": {
        "id": "essay_on_man",
        "title": "Essay on Man",
        "source": "essay_on_man_1751",
        "categories": [
            "epistle_1", "epistle_2", "epistle_3", "epistle_4", "universal_prayer",
            "warburton_essay_on_man_appendix", "warburton_essay_on_man_notes",
            "warburton_universal_prayer_notes",
        ],
    },
    "dunciad": {
        "id": "dunciad",
        "title": "The Dunciad",
        "source": "dunciad",
        "category_prefixes": [
            "threebk_dunciad.dunciad_poem",
            "threebk_dunciad.dunciad_ftns",
            "threebk_dunciad.dunciad_summaries",
            "fourbk_dunciad.dunciad_",
            "fourbk_dunciad.advert",
            "fourbk_dunciad.by_authority",
            "fourbk_dunciad.letter_to_the_publisher",
            "fourbk_dunciad.martinus_scriblerus",
            "fourbk_dunciad.testimonies",
            "fourbk_dunciad.scriblerus_of_the_poem",
            "fourbk_dunciad.aristarchus",
            "fourbk_dunciad.appendix_",
            "fourbk_dunciad.declaration",
        ],
    },
    "rape_of_the_lock": {
        "id": "rape_of_the_lock",
        "title": "The Rape of the Lock",
        "source": "elwin_popeworks",
        "category_prefixes": ["rol_"],
    },
    "eloisa": {
        "id": "eloisa",
        "title": "Eloisa to Abelard",
        "source": "elwin_popeworks",
        "category_prefixes": ["eloisa_"],
    },
    "essay_on_criticism": {
        "id": "essay_on_criticism",
        "title": "An Essay on Criticism",
        "source": "elwin_popeworks",
        "category_prefixes": ["essay_on_criticism_"],
        "categories": ["warburton_essay_on_eoc"],
    },
    "early_shorter_poems": {
        "id": "early_shorter_poems",
        "title": "Early Shorter Poems",
        "source": "elwin_popeworks",
        "category_prefixes": ["universal_prayer_", "unfortunate_lady_"],
    },
    "pastorals": {
        "id": "pastorals",
        "title": "Pastorals",
        "source": "volume_one",
        "category_prefixes": ["pastorals_"],
    },
    "windsor_forest": {
        "id": "windsor_forest",
        "title": "Windsor Forest",
        "source": "volume_one",
        "category_prefixes": ["windsor_forest_"],
    },
    "temple_of_fame": {
        "id": "temple_of_fame",
        "title": "The Temple of Fame",
        "source": "volume_one",
        "category_prefixes": ["temple_of_fame_"],
    },
    "messiah": {
        "id": "messiah",
        "title": "Messiah",
        "source": "volume_one",
        "category_prefixes": ["messiah_"],
    },
    "iliad": {
        "id": "iliad",
        "title": "The Iliad",
        "source": "pope_iliad",
        "category_prefixes": ["book_"],
    },
    "iliad_preface": {
        "id": "iliad_preface",
        "title": "Pope's Preface to the Iliad",
        "source": "pope_iliad",
        "categories": ["preface"],
    },
}


def _normalize_prefixes(prefixes: list[str]) -> list[str]:
    return [p if p.endswith("%") else f"{p}%" for p in prefixes]


def _work_clause(work: LiteraryWork, idx: int) -> tuple[str, dict[str, Any]]:
    params: dict[str, Any] = {}
    parts: list[str] = []

    source = work.get("source")
    if source:
        key = f"work_source_{idx}"
        params[key] = source
        parts.append(f"source = :{key}")

    categories = work.get("categories") or []
    prefixes = _normalize_prefixes(work.get("category_prefixes") or [])
    cat_parts: list[str] = []
    if categories:
        key = f"work_categories_{idx}"
        params[key] = categories
        cat_parts.append(f"category = ANY(:{key})")
    if prefixes:
        key = f"work_prefixes_{idx}"
        params[key] = prefixes
        cat_parts.append(f"category LIKE ANY(:{key})")
    if cat_parts:
        parts.append("(" + " OR ".join(cat_parts) + ")")

    return "(" + " AND ".join(parts) + ")", params


def build_works_filter(works: list[str] | None) -> tuple[str | None, dict[str, Any]]:
    if not works:
        return None, {}

    clauses: list[str] = []
    params: dict[str, Any] = {}
    for idx, work_id in enumerate(works):
        work = LITERARY_WORKS.get(work_id)
        if not work:
            continue
        clause, clause_params = _work_clause(work, idx)
        clauses.append(clause)
        params.update(clause_params)

    if not clauses:
        return None, {}
    return "(" + " OR ".join(clauses) + ")", params


def build_scope_filter(
    sources: list[str] | None = None,
    works: list[str] | None = None,
) -> tuple[str | None, dict[str, Any]]:
    """OR together whole-source lumps and individual literary works."""
    clauses: list[str] = []
    params: dict[str, Any] = {}

    if sources:
        clauses.append("source = ANY(:scope_sources)")
        params["scope_sources"] = sources

    works_clause, works_params = build_works_filter(works)
    if works_clause:
        clauses.append(works_clause)
        params.update(works_params)

    if not clauses:
        return None, {}
    return "(" + " OR ".join(clauses) + ")", params
