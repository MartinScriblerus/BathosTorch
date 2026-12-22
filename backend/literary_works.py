"""
Literary-level work slices for Scriblerus search.

Collections (source lumps) are the default scope. Individual works refine
within a collection using category filters.
"""

from __future__ import annotations

import re
from typing import Any

LiteraryWork = dict[str, Any]

SOURCE_TITLES: dict[str, str] = {
    "elwin_popeworks": "Pope Early Poems",
    "rape_of_the_lock": "The Rape of the Lock",
    "volume_one": "Pope Volume One",
    "essay_on_man_1751": "Essay on Man",
    "moral_essays": "Moral Satires and Epistles",
    "pope_iliad": "Pope's Iliad",
    "dunciad": "The Dunciad",
    "gulliver": "Gulliver's Travels",
    "peri_bathous": "Peri Bathous",
    "memoirs_scriblerus": "Scriblerus's Memoirs",
    "pope_letters": "Pope's Letters",
    "miscellanies": "Miscellanies",
    "beggars_opera": "Beggar's Opera",
    "three_hours": "Three Hours After Marriage",
    "tale_of_a_tub": "A Tale of a Tub",
    "parnell_hermit": "Parnell — The Hermit",
    "gay_trivia": "Trivia",
    "gay_shepherds_week": "The Shepherd's Week",
    "mechanical_operation": "Mechanical Operation of the Spirit",
    "battle_of_the_books": "Battle of the Books",
}

# Category key → poem/epistle title. book_number is reused across works (Arbuthnot is also 1).
CATEGORY_TITLES: dict[str, str] = {
    "essay_on_criticism_poem": "An Essay on Criticism",
    "essay_on_criticism_contents": "An Essay on Criticism",
    "elwin_preface_essay_on_criticism": "An Essay on Criticism",
    "warburton_essay_on_eoc": "Warburton's Notes on An Essay on Criticism",
    "warburton_essay_on_eoc_elwin_intro": "An Essay on Criticism",
    "rol_1712_poem": "The Rape of the Lock (1712 first edition)",
    "epistle_1": "Essay on Man, Epistle I",
    "epistle_2": "Essay on Man, Epistle II",
    "epistle_3": "Essay on Man, Epistle III",
    "epistle_4": "Essay on Man, Epistle IV",
    "warburton_essay_on_man_appendix": "Warburton's Notes on Essay on Man",
    "warburton_essay_on_man_notes": "Warburton's Notes on Essay on Man",
    "warburton_universal_prayer_notes": "Warburton's Notes on Universal Prayer",
    "universal_prayer": "Universal Prayer",
    "universal_prayer_poem": "Universal Prayer",
    "universal_prayer_elwin_intro": "Universal Prayer",
    "eloisa_poem": "Eloisa to Abelard",
    "eloisa_elwin_intro": "Eloisa to Abelard",
    "eloisa_argument": "Eloisa to Abelard",
    "unfortunate_lady_poem": "Elegy to the Memory of an Unfortunate Lady",
    "unfortunate_lady_elwin_intro": "Elegy to the Memory of an Unfortunate Lady",
    "epistle_to_cobham": "Epistle to Cobham",
    "epistle_to_cobham_intro": "Epistle to Cobham",
    "epistle_to_a_lady": "Epistle to a Lady",
    "epistle_to_bathurst": "Epistle to Bathurst",
    "epistle_to_bathurst_intro": "Epistle to Bathurst",
    "epistle_to_burlington": "Epistle to Burlington",
    "epistle_to_burlington_intro": "Epistle to Burlington",
    "epistle_to_addison": "Epistle to Addison",
    "epistle_to_arbuthnot": "Epistle to Dr Arbuthnot",
    "epistle_to_arbuthnot_intro": "Epistle to Dr Arbuthnot",
    "epistle_to_fortescue": "To Fortescue",
    "epistle_to_bethel": "To Bethel",
    "epistle_to_bolingbroke": "To Bolingbroke",
    "epistle_to_murray": "To Murray",
    "epistle_to_augustus": "To Augustus",
    "epistle_to_augustus_advertisement": "To Augustus",
    "second_horatian_epistle": "Horatian Imitations",
    "epilogue_dialogue_one": "Epilogue to the Satires, I",
    "epilogue_dialogue_two": "Epilogue to the Satires, II",
    "donne_satire_two": "Imitation of Donne, Satire II",
    "donne_satire_four": "Imitation of Donne, Satire IV",
    "horatian_satires_advertisement": "Horace imitations",
    "cannot_rain": "It Cannot Rain but It Pours",
    "modest_proposal": "A Modest Proposal",
    "origin_of_sciences": "Pope & Arbuthnot: Origin of Sciences",
    # Tub section keys (avoid generic "preface"/"advertisement" — those collide with other sources)
    "dedication_somers": "A Tale of a Tub — Dedication to Somers",
    "dedication_posterity": "A Tale of a Tub — Dedication to Posterity",
    "section_1": "A Tale of a Tub — Section I",
    "section_2": "A Tale of a Tub — Section II",
    "section_3": "A Tale of a Tub — Section III",
    "section_4": "A Tale of a Tub — Section IV",
    "section_5": "A Tale of a Tub — Section V",
    "section_6": "A Tale of a Tub — Section VI",
    "section_7": "A Tale of a Tub — Section VII",
    "section_8": "A Tale of a Tub — Section VIII",
    "section_9": "A Tale of a Tub — Section IX",
    "section_10": "A Tale of a Tub — Section X",
    "section_11": "A Tale of a Tub — Section XI",
    "the_history_of_martin": "A Tale of a Tub — History of Martin",
    "universal_benefit": "A Tale of a Tub — Universal Benefit",
    "hermit": "The Hermit",
    "trivia_1": "Trivia, Book I",
    "trivia_2": "Trivia, Book II",
    "trivia_3": "Trivia, Book III",
    "shepherds_prologue": "Shepherd's Week — Prologue",
    "shepherds_monday": "Shepherd's Week — Monday",
    "shepherds_tuesday": "Shepherd's Week — Tuesday",
    "shepherds_wednesday": "Shepherd's Week — Wednesday",
    "shepherds_thursday": "Shepherd's Week — Thursday",
    "shepherds_friday": "Shepherd's Week — Friday",
    "shepherds_saturday": "Shepherd's Week — Saturday",
    "mech_op_discourse": "Mechanical Operation of the Spirit",
    "battle_account": "Battle of the Books",
}

# Individual works keyed by id; each belongs to one source collection.
LITERARY_WORKS: dict[str, LiteraryWork] = {
    "essay_on_man": {
        "id": "essay_on_man",
        "title": "Essay on Man",
        "source": "essay_on_man_1751",
        # Universal Prayer is its own work (Warburton prints it apart from the Epistles).
        "categories": [
            "epistle_1", "epistle_2", "epistle_3", "epistle_4",
        ],
    },
    "universal_prayer": {
        "id": "universal_prayer",
        "title": "Universal Prayer",
        "source": "essay_on_man_1751",
        "categories": ["universal_prayer"],
    },
    "warburton_essay_on_man_notes": {
        "id": "warburton_essay_on_man_notes",
        "title": "Warburton's Notes on Essay on Man",
        "source": "essay_on_man_1751",
        "categories": ["warburton_essay_on_man_notes", "warburton_essay_on_man_appendix"],
    },
    "warburton_universal_prayer_notes": {
        "id": "warburton_universal_prayer_notes",
        "title": "Warburton's Notes on Universal Prayer",
        "source": "essay_on_man_1751",
        "categories": ["warburton_universal_prayer_notes"],
    },
    "universal_prayer_elwin": {
        "id": "universal_prayer_elwin",
        "title": "Universal Prayer",
        "source": "elwin_popeworks",
        "categories": ["universal_prayer_poem"],
        "category_prefixes": ["universal_prayer_"],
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
        "source": "rape_of_the_lock",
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
    },
    "warburton_essay_on_criticism": {
        "id": "warburton_essay_on_criticism",
        "title": "Warburton's Notes on An Essay on Criticism",
        "source": "elwin_popeworks",
        "categories": ["warburton_essay_on_eoc"],
    },
    "early_shorter_poems": {
        "id": "early_shorter_poems",
        "title": "Early Shorter Poems",
        "source": "elwin_popeworks",
        "category_prefixes": ["unfortunate_lady_"],
    },
    "pastorals": {
        "id": "pastorals",
        "title": "Pastorals",
        "source": "volume_one",
        "category_prefixes": ["pastorals_"],
    },
    "discourse_on_pastorals": {
        "id": "discourse_on_pastorals",
        "title": "A Discourse on Pastoral Poetry",
        "source": "volume_one",
        "categories": ["discourse_on_pastorals"],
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
    # --- Moral Essays / Horatian / Donne (source: moral_essays) ---
    "epistle_to_cobham": {
        "id": "epistle_to_cobham",
        "title": "Epistle to Cobham",
        "source": "moral_essays",
        "category_prefixes": ["epistle_to_cobham"],
    },
    "epistle_to_a_lady": {
        "id": "epistle_to_a_lady",
        "title": "Epistle to a Lady",
        "source": "moral_essays",
        "categories": ["epistle_to_a_lady"],
    },
    "epistle_to_bathurst": {
        "id": "epistle_to_bathurst",
        "title": "Epistle to Bathurst",
        "source": "moral_essays",
        "category_prefixes": ["epistle_to_bathurst"],
    },
    "epistle_to_burlington": {
        "id": "epistle_to_burlington",
        "title": "Epistle to Burlington",
        "source": "moral_essays",
        "category_prefixes": ["epistle_to_burlington"],
    },
    "epistle_to_addison": {
        "id": "epistle_to_addison",
        "title": "Epistle to Addison",
        "source": "moral_essays",
        "categories": ["epistle_to_addison"],
    },
    "epistle_to_arbuthnot": {
        "id": "epistle_to_arbuthnot",
        "title": "Epistle to Dr Arbuthnot",
        "source": "moral_essays",
        "category_prefixes": ["epistle_to_arbuthnot"],
    },
    "epistle_to_fortescue": {
        "id": "epistle_to_fortescue",
        "title": "To Fortescue",
        "source": "moral_essays",
        "categories": ["epistle_to_fortescue"],
    },
    "epistle_to_bethel": {
        "id": "epistle_to_bethel",
        "title": "To Bethel",
        "source": "moral_essays",
        "categories": ["epistle_to_bethel"],
    },
    "epistle_to_bolingbroke": {
        "id": "epistle_to_bolingbroke",
        "title": "To Bolingbroke",
        "source": "moral_essays",
        "categories": ["epistle_to_bolingbroke"],
    },
    "epistle_to_murray": {
        "id": "epistle_to_murray",
        "title": "To Murray",
        "source": "moral_essays",
        "categories": ["epistle_to_murray"],
    },
    "epistle_to_augustus": {
        "id": "epistle_to_augustus",
        "title": "To Augustus",
        "source": "moral_essays",
        "category_prefixes": ["epistle_to_augustus"],
    },
    "second_horatian_epistle": {
        "id": "second_horatian_epistle",
        "title": "Horatian Imitations",
        "source": "moral_essays",
        "categories": ["second_horatian_epistle", "horatian_satires_advertisement"],
    },
    "epilogue_to_the_satires": {
        "id": "epilogue_to_the_satires",
        "title": "Epilogue to the Satires",
        "source": "moral_essays",
        "categories": ["epilogue_dialogue_one", "epilogue_dialogue_two"],
    },
    "donne_imitations": {
        "id": "donne_imitations",
        "title": "Imitations of Donne",
        "source": "moral_essays",
        "categories": ["donne_satire_two", "donne_satire_four"],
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
    "tale_of_a_tub": {
        "id": "tale_of_a_tub",
        "title": "A Tale of a Tub",
        "source": "tale_of_a_tub",
    },
    "cannot_rain": {
        "id": "cannot_rain",
        "title": "It Cannot Rain but It Pours",
        "source": "miscellanies",
        "categories": ["cannot_rain"],
    },
    "modest_proposal": {
        "id": "modest_proposal",
        "title": "A Modest Proposal",
        "source": "miscellanies",
        "categories": ["modest_proposal"],
    },
    "origin_of_sciences": {
        "id": "origin_of_sciences",
        "title": "Pope & Arbuthnot: Origin of Sciences",
        "source": "miscellanies",
        "categories": ["origin_of_sciences"],
    },
    "parnell_hermit": {
        "id": "parnell_hermit",
        "title": "The Hermit",
        "source": "parnell_hermit",
    },
    "gay_trivia": {
        "id": "gay_trivia",
        "title": "Trivia",
        "source": "gay_trivia",
    },
    "gay_shepherds_week": {
        "id": "gay_shepherds_week",
        "title": "The Shepherd's Week",
        "source": "gay_shepherds_week",
    },
    "mechanical_operation": {
        "id": "mechanical_operation",
        "title": "Mechanical Operation of the Spirit",
        "source": "mechanical_operation",
    },
    "battle_of_the_books": {
        "id": "battle_of_the_books",
        "title": "Battle of the Books",
        "source": "battle_of_the_books",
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


def title_for_hit(
    source: str = "",
    category: str = "",
    *,
    book_number: Any = None,
    act_number: Any = None,
    scene_number: Any = None,
) -> str:
    """Poem/epistle title for a row — never a reused book_number as the name."""
    source = str(source or "")
    cat = str(category or "")
    cat_key = cat.split(".")[-1] if cat else ""
    named = CATEGORY_TITLES.get(cat) or CATEGORY_TITLES.get(cat_key)
    if named:
        return named

    lump = SOURCE_TITLES.get(source) or (source.replace("_", " ").title() if source else "")
    work_title = ""
    for work in LITERARY_WORKS.values():
        if work.get("source") != source:
            continue
        cats = [str(c) for c in (work.get("categories") or [])]
        prefixes = [str(p) for p in (work.get("category_prefixes") or [])]
        if cat in cats or cat_key in cats:
            work_title = str(work.get("title") or "")
            break
        if any(cat.startswith(p) or cat_key.startswith(p) for p in prefixes):
            work_title = str(work.get("title") or "")
            break
    title = work_title or lump or cat_key.replace("_", " ").title() or "Untitled"

    book = book_number if source in {"pope_iliad", "dunciad"} else None
    if book in (None, "", 0) and source in {"pope_iliad", "dunciad"}:
        m = re.search(r"book[_ ]?(\d+)", cat, re.I)
        if m:
            book = m.group(1)
    if book not in (None, "", 0):
        return f"{title}, Book {book}"
    if act_number not in (None, "", 0) and scene_number not in (None, "", 0):
        return f"{title}, Act {act_number} · Scene {scene_number}"
    if act_number not in (None, "", 0):
        return f"{title}, Act {act_number}"
    return title


def stamp_work_title(hit: dict[str, Any], seed: dict[str, Any] | None = None) -> str:
    """Set hit['work_title'] from source/category (and seed book/act when present)."""
    row = seed or hit
    title = title_for_hit(
        str(hit.get("source") or row.get("source") or ""),
        str(hit.get("category") or row.get("category") or ""),
        book_number=row.get("book_number"),
        act_number=row.get("act_number"),
        scene_number=row.get("scene_number"),
    )
    hit["work_title"] = title
    return title


def _is_universal_prayer_category(category: str) -> bool:
    cat = str(category or "")
    key = cat.split(".")[-1] if cat else ""
    return key in {
        "universal_prayer",
        "universal_prayer_poem",
        "universal_prayer_elwin_intro",
        "warburton_universal_prayer_notes",
    } or cat.startswith("universal_prayer_")


def lump_title_for_hit(hit: dict[str, Any]) -> str:
    """Collection lump for work breakdowns — features roll into their source.

    Hit cards keep the fine ``work_title`` (Modest Proposal, Tub §VII, …);
    Matches-by-work bars / looking_at must not count those beside the parent.
    Universal Prayer stays its own lump (not Essay on Man / Early Poems).
    """
    if _is_universal_prayer_category(str(hit.get("category") or "")):
        return "Universal Prayer"
    fine = str(hit.get("work_title") or "").strip()
    if fine.lower() == "universal prayer":
        return "Universal Prayer"
    source = str(hit.get("source") or "").strip()
    if source and source in SOURCE_TITLES:
        return SOURCE_TITLES[source]
    if source:
        return source.replace("_", " ").title()
    fine = str(hit.get("work_title") or "").strip()
    if not fine:
        return "Untitled"
    # "A Tale of a Tub — Section VII"
    m = re.match(r"^(.+?)\s*[—–]\s+", fine)
    if m:
        return m.group(1).strip()
    m = re.match(
        r"^(Essay on Man|Trivia|Epilogue to the Satires|Shepherd's Week)\s*,",
        fine,
        re.I,
    )
    if m:
        return m.group(1).strip()
    return fine
