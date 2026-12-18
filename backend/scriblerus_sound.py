"""Sound search used by the API and by Agent 3 (corpus close-reader)."""

from __future__ import annotations

import heapq
import re
from collections import Counter
from difflib import SequenceMatcher
from typing import Any, Mapping, Optional, Sequence

import literary_works
import prosody_analyzer
import scriblerus_search
from sqlalchemy import text as sql_text


# Duplicate cuts for Sound retrieval. exclude_id is applied by the caller.
# Exact text after edition normalization always drops. These two cuts used
# to be 0.75, which also dropped a frame that swaps two or three words
# (the short pest line measures 0.952 and 0.976). 0.98 keeps those
# near-exact variants. Word overlap still drops only at 0.95.
_CHAR_NEAR_COPY = 0.98
_WORD_NEAR_COPY = 0.95


def _sound_near_self(
    query: str,
    candidate: str,
    *,
    query_analysis: Optional[Mapping[str, Any]] = None,
) -> bool:
    """Drop edition duplicates and lines that are almost the same text.

    A shared syntactic frame, a quoted line inside a longer passage, and a
    phonetic echo are kept. The 20/24-character nesting floor lives on
    ``text_overlap_ratio`` and is not used here.
    """
    del query_analysis  # phones score the line; they do not decide a duplicate
    na = scriblerus_search.normalize_for_dedupe(query)
    nb = scriblerus_search.normalize_for_dedupe(candidate)
    if na == nb:
        return True
    if na and nb and SequenceMatcher(None, na, nb).ratio() >= _CHAR_NEAR_COPY:
        return True

    def words(text: str) -> Counter[str]:
        return Counter(re.findall(r"[a-zA-Z']+", (text or "").lower()))

    a, b = words(query), words(candidate)
    union = set(a) | set(b)
    if not union:
        return False
    token_jaccard = (
        sum(min(a.get(k, 0), b.get(k, 0)) for k in union)
        / sum(max(a.get(k, 0), b.get(k, 0)) for k in union)
    )
    return token_jaccard >= _WORD_NEAR_COPY


# Hop / shortlist full-score cap. Cold Sound Search scores every eligible line.
MAX_SCORE = 2500


def sound_search_tier(req) -> str:
    """Two live Sound tiers.

    hop: Explore-from-line, or a Sense-card follow-up that asks for the
    2,500 shortlist. thorough: cold Sound Search scores every eligible line.
    """
    if bool(getattr(req, "from_line", False)):
        return "hop"
    if getattr(req, "thorough", None) is False:
        return "shortlist"
    return "thorough"


def _resolve_sound_ranker(req) -> Optional[dict[str, Any]]:
    """Channel-level Sound ranker for Ask-adjacent search and Explore-from-line.

    Explicit ``req.sound_ranker`` wins. Otherwise load ``sound_ranker`` from
    ``training/out/active_round.json``. If that file is missing or has no
    usable ranker, return None so the builtin Defaults scorer runs.
    Mix-bar ``sound_weights`` stay a separate path and are not replaced here.
    """
    override = getattr(req, "sound_ranker", None)
    if isinstance(override, Mapping) and override.get("weights"):
        return dict(override)
    try:
        from training import round as train_round

        active = train_round.load_active_round()
        ranker = (active or {}).get("sound_ranker")
        if isinstance(ranker, Mapping) and ranker.get("weights"):
            return dict(ranker)
    except Exception:
        pass
    return None


def _resolve_sound_weights(req) -> tuple[Optional[dict[str, float]], Optional[str]]:
    """
    Prefer explicit req.sound_weights; else active training round; else defaults.

    Explore-from-line (from_line=True) does NOT auto-apply active_round weights —
    that path keeps the legacy poetic scorer unless the client passes an explicit
    sound_weights override (Train smoke-test). Auto-apply was collapsing Explore
    into rhyme/meter dumps from one early work.
    """
    override = getattr(req, "sound_weights", None)
    if isinstance(override, Mapping) and override:
        return prosody_analyzer.normalize_sound_weights(override), None
    from_line = bool(getattr(req, "from_line", False))
    if from_line:
        return None, None
    try:
        from training import round as train_round

        active = train_round.load_active_round()
    except Exception:
        active = None
    if active and isinstance(active.get("sound_weights"), Mapping):
        weights = prosody_analyzer.normalize_sound_weights(active["sound_weights"])
        if max(weights.values()) >= 0.90:
            return prosody_analyzer.normalize_sound_weights(None), None
        return (
            weights,
            str(active.get("round_id") or "") or None,
        )
    return prosody_analyzer.normalize_sound_weights(None), None


def _resolve_rhyme_prior(req) -> Optional[dict]:
    """Chicago expected/rare rhyme-class table from active round or disk."""
    override = getattr(req, "rhyme_prior", None)
    if isinstance(override, Mapping) and override.get("class_rarity"):
        return dict(override)
    try:
        from training import round as train_round

        active = train_round.load_active_round()
        prior = (active or {}).get("rhyme_prior")
        if isinstance(prior, Mapping) and prior.get("class_rarity"):
            return dict(prior)
    except Exception:
        pass
    try:
        from training.chicago_rhyme import load_saved_rhyme_prior

        prior = load_saved_rhyme_prior()
        if prior.get("class_rarity"):
            return prior
    except Exception:
        pass
    return None


def _resolve_scansion_prior(req) -> Optional[dict[str, Any]]:
    override = getattr(req, "scansion_prior", None)
    if isinstance(override, Mapping) and (
        override.get("by_form") or override.get("follow")
    ):
        return dict(override)
    try:
        from training import round as train_round

        active = train_round.load_active_round()
        prior = (active or {}).get("scansion_prior")
        if isinstance(prior, Mapping) and (
            prior.get("by_form") or prior.get("follow")
        ):
            return dict(prior)
    except Exception:
        pass
    return None


# End-rhyme rows scored in addition to the phone shortlist. A court/sport
# line loses the phone heap to thousands of shared AO/AW/V hits; those
# rhymes still need a full score. The phonetic floor still decides display.
RHYME_SHORTLIST = 400


def offer_sound_candidate(
    heap: list,
    cand: Mapping[str, Any],
    analyses: Sequence[Mapping[str, Any]],
    limit: int,
    seq_box: list,
    rhyme_heap: Optional[list] = None,
) -> None:
    """Keep the best `limit` rows by word / rhyme / rare-phone priority.

    When `rhyme_heap` is passed, an exact or near end-rhyme is also kept
    in that heap (capped at RHYME_SHORTLIST). It does not displace a
    stronger phone row in `heap`.
    """
    text = str(cand.get("text") or "")
    pri = 0.0
    for analysis in analyses:
        pri = max(pri, prosody_analyzer.cheap_sound_priority(analysis, text))
    if pri > 0.0:
        seq_box[0] += 1
        item = (-pri, seq_box[0], dict(cand))
        if len(heap) < limit:
            heapq.heappush(heap, item)
        elif pri > -heap[0][0]:
            heapq.heapreplace(heap, item)
    if rhyme_heap is None:
        return
    grade = 0.0
    for analysis in analyses:
        grade = max(grade, prosody_analyzer.end_rhyme_grade(analysis, text))
    if grade >= prosody_analyzer.NEAR_RHYME_GRADE:
        seq_box[0] += 1
        rare = 0.0
        for analysis in analyses:
            rare = max(rare, prosody_analyzer.rare_phone_overlap(analysis, text))
        item = (-grade, -rare, seq_box[0], dict(cand))
        if len(rhyme_heap) < RHYME_SHORTLIST:
            heapq.heappush(rhyme_heap, item)
        elif (grade, rare) > (-rhyme_heap[0][0], -rhyme_heap[0][1]):
            heapq.heapreplace(rhyme_heap, item)


def sound_shortlist(heap: list, rhyme_heap: Optional[list] = None) -> list[dict[str, Any]]:
    """End-rhymes first, then phone rows not already kept."""
    # Rhymes first, so a full phone accept-cap cannot skip the ending matches.
    rows: list[dict[str, Any]] = []
    seen: set = set()
    if rhyme_heap:
        for item in sorted(rhyme_heap, key=lambda item: item[:-1]):
            row = item[-1]
            key = (row.get("table"), row.get("id"))
            if key in seen:
                continue
            seen.add(key)
            rows.append(row)
    for item in sorted(heap, key=lambda item: item[:-1]):
        row = item[-1]
        key = (row.get("table"), row.get("id"))
        if key in seen:
            continue
        seen.add(key)
        rows.append(row)
    return rows


def run_sound_search(db, req) -> dict[str, Any]:
    """Phonetic search over the Scriblerus tables. `req` is attribute-shaped (Pydantic or SimpleNamespace)."""
    import literary_works
    import prosody_analyzer
    from sqlalchemy import text as sql_text

    from_line = bool(getattr(req, "from_line", False))
    search_tier = sound_search_tier(req)
    thorough = search_tier == "thorough"
    query_units = scriblerus_search.sound_query_units(req.query) or [req.query]
    unit_analyses = [
        prosody_analyzer.analyze_prosody(unit, include_phoneme_sequence=True)
        for unit in query_units
    ]
    query_analysis = unit_analyses[0]
    exclude_key = None
    if getattr(req, "exclude_id", None) is not None:
        exclude_key = (getattr(req, "exclude_table", None), int(req.exclude_id))
    named_query = False if from_line else scriblerus_search.query_has_distinctive_names(req.query)
    verse_like = len((req.query or "").split()) <= 30
    verse_only = from_line or (verse_like and not named_query)
    allow_windows = named_query and not verse_like
    cascade_query = any(a.get("repeated_word_counts") for a in unit_analyses)
    # Length is not an automatic gate. A short pattern may sit in a longer
    # line or sentence. An explicit client band is still honored.
    min_syllables = getattr(req, "min_syllables", None)
    max_syllables = getattr(req, "max_syllables", None)
    candidate_pool = max(req.limit * 10, 200)
    # Hop / shortlist: full phonetic scoring stays capped at the best word /
    # rhyme / rare-phone rows. Thorough cold search scores every eligible line.
    score_cap = None if thorough else MAX_SCORE

    sound_weights, weights_round_id = _resolve_sound_weights(req)
    sound_ranker = _resolve_sound_ranker(req)
    rhyme_prior = _resolve_rhyme_prior(req)
    scansion_prior = _resolve_scansion_prior(req)
    # Display ints ~100 for the UI (fractions → percents).
    display_weights = sound_weights or prosody_analyzer.normalize_sound_weights(None)
    weights_display = {
        k: int(round(100 * v)) for k, v in display_weights.items()
    }

    scored_results = []
    seen_keys = set()
    BATCH = 512
    scored_count = 0
    examined_count = 0

    def _score_candidate(text_content, row_map, table_name):
        stress = row_map.get('stress_notation') if hasattr(row_map, 'get') else row_map['stress_notation']
        syllables = row_map.get('syllable_count') if hasattr(row_map, 'get') else row_map['syllable_count']
        meter = row_map.get('meter') if hasattr(row_map, 'get') else row_map['meter']
        phonetics = []
        match_span = text_content
        best_ph = -1.0
        for analysis in unit_analyses:
            phonetic, span = prosody_analyzer.windowed_phonetic_match(
                analysis,
                text_content,
                candidate_stress_notation=stress,
                candidate_syllables=syllables,
                candidate_meter=meter,
                allow_windows=allow_windows,
                poetic=from_line,
                sound_weights=sound_weights,
                rhyme_prior=rhyme_prior,
                sound_ranker=sound_ranker,
                scansion_prior=scansion_prior,
                # Explore Pass A: frame first; in-line chime re-ranks later.
                defer_inline=from_line,
            )
            phonetics.append(phonetic)
            if phonetic > best_ph:
                best_ph = phonetic
                match_span = span
        # A pasted couplet is two lines. Keep the line that matches.
        # Averaging in the other line ("priest" against a "pest" neighbor)
        # drags a real hit under the floor.
        phonetic = max(phonetics) if phonetics else 0.0
        lexical = scriblerus_search.lexical_match_score(req.query, text_content)
        name_echo = prosody_analyzer.name_echo_score(req.query, text_content)
        poetic = 0.0
        if from_line:
            try:
                from training.sound_tape import poetic_similarity

                poetic = float(
                    poetic_similarity(
                        req.query,
                        text_content,
                        scansion_prior=scansion_prior,
                        meter=str(meter or "iambic"),
                        defer_inline=True,
                    )
                )
            except Exception:
                poetic = 0.0
        if from_line:
            # Pass A: frame (rhyme / phones / meter tape) — not mid-line chime.
            score = (0.70 * phonetic + 0.30 * poetic) if poetic else phonetic
        else:
            score = scriblerus_search.blend_sound_score(phonetic, lexical, name_echo)
        bump = 0.0
        for analysis in unit_analyses:
            bump = max(bump, prosody_analyzer.sound_match_bump(analysis, text_content))
        score = min(1.0, float(score) + bump)
        return score, phonetic, lexical, name_echo, match_span, poetic, bump

    def _clears_floor(phonetic, lexical, name_echo, bump) -> bool:
        # Explore no longer treats a common ending as half the score, so the
        # old 0.52 floor was sitting on top of that inflation.
        floor = 0.42 if from_line else (0.50 if cascade_query else 0.55)
        if phonetic >= floor or prosody_analyzer.bump_keeps_candidate(bump):
            return True
        if from_line:
            return False
        return lexical >= 0.5 or name_echo >= 0.55

    def _accept(score, phonetic, lexical, name_echo, match_span, poetic, bump, row, table_name, text_content):
        nonlocal scored_count
        if not _clears_floor(phonetic, lexical, name_echo, bump):
            return
        key = (table_name, row.get("id") if isinstance(row, dict) else row["id"])
        if key in seen_keys or key == exclude_key:
            return
        if _sound_near_self(req.query, text_content, query_analysis=query_analysis):
            return
        if score_cap is not None and scored_count >= score_cap:
            return
        seen_keys.add(key)
        scored_count += 1
        meter = row.get("meter") if isinstance(row, dict) else row["meter"]
        syllables = row.get("syllable_count") if isinstance(row, dict) else row["syllable_count"]
        stress = row.get("stress_notation") if isinstance(row, dict) else row["stress_notation"]
        display = row.get("display_text") if isinstance(row, dict) else None
        scored_results.append({
            "table": table_name,
            "id": key[1],
            "source": row.get("source") if isinstance(row, dict) else row["source"],
            "category": row.get("category") if isinstance(row, dict) else row["category"],
            "text": display if display is not None else text_content,
            "match_text": match_span,
            "similarity": score,
            "meter": meter,
            "syllable_count": syllables,
            "stress_notation": stress,
            "_phonetic": phonetic,
            "_lexical": lexical,
            "_name_echo": name_echo,
            "_poetic": poetic,
            "_bump": bump,
        })

    # Verse first. Paragraph tables only for named queries that need a window.
    # Explore-from-line: poem + play lines only — short_general essays were
    # flooding "sound" matches with prose that cleared a weak floor.
    tables = [
        ('poem_nodes', 'line'),
        ('play_nodes', 'line'),
    ]
    if not verse_only:
        tables.append(('short_general_nodes', 'text'))
    if not verse_like and not from_line:
        tables.append(('chapter_prose_nodes', 'text'))
    if not from_line:
        for hit in scriblerus_search.fetch_lexical_hits(
            db, req.query, req.sources, req.works, req.categories
        ):
            if verse_only and not scriblerus_search.is_verse_sound_candidate(
                hit['table'], hit['text'], hit.get('category')
            ):
                continue
            score, phonetic, lexical, name_echo, match_span, poetic, bump = _score_candidate(
                hit['text'], hit, hit['table']
            )
            if lexical < 0.5 and name_echo < 0.55:
                continue
            _accept(
                score, phonetic, lexical, name_echo, match_span, poetic, bump,
                {**hit, "display_text": hit["text"]},
                hit["table"],
                hit["text"],
            )

    shortlist_heap: list = []
    rhyme_heap: list = []
    shortlist_seq = [0]
    thorough_rows: list[dict[str, Any]] = []

    def _stage_candidate(cand: dict[str, Any]) -> None:
        if thorough:
            thorough_rows.append(cand)
            return
        offer_sound_candidate(
            shortlist_heap,
            cand,
            unit_analyses,
            MAX_SCORE,
            shortlist_seq,
            rhyme_heap,
        )

    for table_name, text_field in tables:
        filters = [f"{text_field} IS NOT NULL"]
        fragment_filters = [f"{text_field} IS NOT NULL"]
        params: dict = {}

        scope_clause, scope_params = literary_works.build_scope_filter(req.sources, req.works)
        if scope_clause:
            filters.append(scope_clause)
            fragment_filters.append(scope_clause)
            params.update(scope_params)
        elif req.categories:
            filters.append("category = ANY(:categories)")
            fragment_filters.append("category = ANY(:categories)")
            params["categories"] = req.categories
        if req.meter_filter:
            filters.append("meter = :meter")
            fragment_filters.append("meter = :meter")
            params["meter"] = req.meter_filter
        if min_syllables:
            filters.append("(syllable_count IS NULL OR syllable_count >= :min_syl)")
            params["min_syl"] = min_syllables
        if max_syllables:
            filters.append("(syllable_count IS NULL OR syllable_count <= :max_syl)")
            params["max_syl"] = max_syllables

        where_clause = " AND ".join(filters)
        offset = 0

        while True:
            batch_params = {**params, "lim": BATCH, "off": offset}
            query_sql = f"""
                SELECT id, source, category, {text_field} AS text,
                       meter, syllable_count, stress_notation
                FROM {table_name}
                WHERE {where_clause}
                ORDER BY id
                LIMIT :lim OFFSET :off
            """
            rows = db.execute(sql_text(query_sql), batch_params).fetchall()
            if not rows:
                break

            for row in rows:
                row_map = row._mapping
                category = row_map['category'] or ""
                if scriblerus_search.is_excluded_sound_category(category):
                    continue

                display_text = str(row_map['text'] or "")
                text_content = scriblerus_search.clean_display_text(display_text)
                if verse_only and not scriblerus_search.is_verse_sound_candidate(
                    table_name, text_content, category
                ):
                    continue
                if not scriblerus_search.is_searchable_sound_text(text_content):
                    continue

                key = (table_name, row_map['id'])
                if key in seen_keys or key == exclude_key:
                    continue
                if _sound_near_self(req.query, text_content, query_analysis=query_analysis):
                    continue
                _stage_candidate(
                    {
                        "table": table_name,
                        "id": row_map["id"],
                        "source": row_map["source"],
                        "category": row_map["category"],
                        "text": text_content,
                        "display_text": display_text,
                        "meter": row_map["meter"],
                        "syllable_count": row_map["syllable_count"],
                        "stress_notation": row_map["stress_notation"],
                    }
                )

            offset += len(rows)
            if len(rows) < BATCH:
                break

        # Some verse imports split one metrical line across adjacent rows
        # (e.g. "True wit is nature" / "to advantage dressed;"). Join the
        # pieces when each is shorter than a line. This does not depend on
        # the query's length. An explicit syllable band still uses that band.
        if table_name in {"poem_nodes", "play_nodes"}:
            if min_syllables and max_syllables:
                piece_cap = min_syllables
                join_min = min_syllables
                join_max = max_syllables
            else:
                piece_cap = 8
                join_min = 8
                join_max = 20
            fragment_sql = f"""
                WITH scoped AS (
                    SELECT id, source, category, {text_field} AS text,
                           meter, syllable_count, stress_notation
                    FROM {table_name}
                    WHERE {" AND ".join(fragment_filters)}
                )
                SELECT a.id, a.source, a.category,
                       a.text AS first_text, b.text AS second_text,
                       a.syllable_count AS first_syllables,
                       b.syllable_count AS second_syllables
                FROM scoped a
                JOIN scoped b ON b.id = a.id + 1
                    AND b.source IS NOT DISTINCT FROM a.source
                    AND b.category IS NOT DISTINCT FROM a.category
                WHERE a.syllable_count IS NOT NULL
                  AND b.syllable_count IS NOT NULL
                  AND a.syllable_count < :piece_cap
                  AND b.syllable_count < :piece_cap
                  AND a.syllable_count + b.syllable_count >= :join_min
                  AND a.syllable_count + b.syllable_count <= :join_max
                ORDER BY a.id
            """
            fragment_params = {
                **params,
                "piece_cap": piece_cap,
                "join_min": join_min,
                "join_max": join_max,
            }
            fragment_rows = db.execute(
                sql_text(fragment_sql), fragment_params
            ).fetchall()
            for fragment in fragment_rows:
                fragment_map = fragment._mapping
                first = str(fragment_map["first_text"] or "").strip()
                second = str(fragment_map["second_text"] or "").strip()
                if not first or not second or re.search(r"[.!?…]\s*$", first):
                    continue
                category = str(fragment_map["category"] or "")
                if scriblerus_search.is_excluded_sound_category(category):
                    continue
                combined = scriblerus_search.clean_display_text(
                    f"{first} {second}"
                )
                if not scriblerus_search.is_verse_sound_candidate(
                    table_name, combined, category
                ):
                    continue
                key = (table_name, int(fragment_map["id"]))
                if key in seen_keys or key == exclude_key:
                    continue
                if _sound_near_self(
                    req.query, combined, query_analysis=query_analysis
                ):
                    continue
                analysis = prosody_analyzer.analyze_prosody(
                    combined, include_phoneme_sequence=False
                )
                _stage_candidate(
                    {
                        "table": table_name,
                        "id": int(fragment_map["id"]),
                        "source": fragment_map["source"],
                        "category": fragment_map["category"],
                        "text": combined,
                        "display_text": combined,
                        "meter": analysis["meter"],
                        "syllable_count": analysis["syllable_count"],
                        "stress_notation": analysis["stress_notation"],
                    }
                )

    to_score = thorough_rows if thorough else sound_shortlist(shortlist_heap, rhyme_heap)
    for cand in to_score:
        if score_cap is not None and scored_count >= score_cap:
            break
        text_content = str(cand.get("text") or "")
        table_name = str(cand.get("table") or "")
        examined_count += 1
        score, phonetic, lexical, name_echo, match_span, poetic, bump = _score_candidate(
            text_content, cand, table_name
        )
        _accept(
            score, phonetic, lexical, name_echo, match_span, poetic, bump,
            cand, table_name, text_content,
        )

    total_candidates = len(scored_results)
    relation = (req.relation or "similar").lower()
    has_name_hits = any((r.get("_lexical") or 0) >= 0.5 for r in scored_results)
    phonetic_floor = 0.42 if from_line else (0.50 if cascade_query else 0.55)
    if from_line:
        scored_results = [
            r for r in scored_results
            if (
                (r.get("_phonetic") or 0) >= phonetic_floor
                or prosody_analyzer.bump_keeps_candidate(r.get("_bump") or 0)
            )
            and (r.get("table"), r.get("id")) != exclude_key
            and not _sound_near_self(
                req.query, r.get("text") or "", query_analysis=query_analysis
            )
        ]
        # Pass B: in-line chime as evidence among Pass A survivors only.
        try:
            from training.sound_passes import apply_inline_pass_b

            scored_results = apply_inline_pass_b(
                scored_results, str(req.query or "")
            )
        except Exception:
            pass
    else:
        scored_results = [
            r for r in scored_results
            if scriblerus_search.sound_hit_is_relevant(
                r.get("_phonetic") or 0,
                r.get("_lexical") or 0,
                name_echo=r.get("_name_echo") or 0,
                named_query=named_query,
                has_name_hits=has_name_hits,
                min_phonetic=phonetic_floor,
            )
            or (
                prosody_analyzer.bump_keeps_candidate(r.get("_bump") or 0)
                and not (named_query and has_name_hits)
            )
        ]
    ranked = scriblerus_search.rank_by_relation(scored_results, relation, candidate_pool)
    if ranked and relation == "similar" and not from_line:
        name_or_echo = [
            r for r in ranked
            if (r.get("_lexical") or 0) >= 0.5 or (r.get("_name_echo") or 0) >= 0.55
        ]
        others = [r for r in ranked if r not in name_or_echo]
        if others:
            best_other = others[0].get("similarity", 0) or 0
            floor = max(phonetic_floor, best_other - 0.12)
            others = [r for r in others if (r.get("similarity") or 0) >= floor]
        ranked = name_or_echo + others
        ranked.sort(key=lambda x: x.get("similarity", 0), reverse=True)
    elif from_line:
        ranked.sort(key=lambda x: x.get("similarity") or 0, reverse=True)
        # Diversify: Explore-from-line should not dump one work's meter clones.
        seed_source = getattr(req, "exclude_source", None) or None
        diversified: list[dict[str, Any]] = []
        per_source: dict[str, int] = {}
        for r in ranked:
            src = str(r.get("source") or "")
            if seed_source and src == seed_source:
                continue
            n = per_source.get(src, 0)
            if n >= 2:
                continue
            per_source[src] = n + 1
            diversified.append(r)
        if len(diversified) < min(4, req.limit or 8):
            for r in ranked:
                if r in diversified:
                    continue
                src = str(r.get("source") or "")
                n = per_source.get(src, 0)
                if n >= 2:
                    continue
                per_source[src] = n + 1
                diversified.append(r)
                if len(diversified) >= (req.limit or 8):
                    break
        ranked = diversified
    for r in ranked:
        r["channel"] = "sound"
        r["role"] = "sound"
        # Keep score parts for ranking / Train calibration — do not strip.
        ph = float(r.get("_phonetic") or 0)
        lx = float(r.get("_lexical") or 0)
        ne = float(r.get("_name_echo") or 0)
        poetic = float(r.get("_poetic") or 0)
        r["phonetic"] = round(ph, 4)
        if from_line:
            if r.get("_pass_a") is not None:
                r["pass_a"] = float(r.get("_pass_a") or 0)
            if r.get("_inline") is not None:
                r["inline"] = float(r.get("_inline") or 0)
        if from_line and poetic:
            r["poetic"] = round(poetic, 4)
            try:
                from training.sound_tape import (
                    box_labels,
                    line_tape,
                    tape_overlap,
                    tension_boxes,
                )

                seed_t = line_tape(
                    text=str(req.query or ""),
                    meter="iambic",
                    scansion_prior=scansion_prior,
                )
                cand_t = line_tape(
                    text=str(r.get("text") or r.get("match_text") or ""),
                    meter=str(r.get("meter") or "iambic"),
                    scansion_prior=scansion_prior,
                )
                ov = tape_overlap(seed_t, cand_t)
                keys = tension_boxes(ov, sound_score=ph)
                labs = box_labels(keys)
                if labs:
                    r["sound_boxes"] = labs
            except Exception:
                pass
        if not from_line:
            r["lexical"] = round(lx, 4)
            r["name_echo"] = round(ne, 4)
        r.pop("_phonetic", None)
        r.pop("_lexical", None)
        r.pop("_name_echo", None)
        r.pop("_poetic", None)
        r.pop("_bump", None)
        r.pop("_pass_a", None)
        r.pop("_inline", None)
    # Strict score order before dedupe/cluster (rank is the contract).
    ranked.sort(
        key=lambda x: float(x.get("similarity") or x.get("phonetic") or 0),
        reverse=True,
    )
    clustered = scriblerus_search.dedupe_results(ranked)
    if not from_line:
        clustered = scriblerus_search.cluster_overlapping_results(clustered)
    clustered.sort(
        key=lambda x: float(x.get("similarity") or x.get("phonetic") or 0),
        reverse=True,
    )
    take = req.limit if not from_line else min(req.limit or 8, 8)
    # Explore-from-line: adjacent couplet mates often both score, then expand to the
    # same rhyme round — pull a wider pool, enrich, then collapse identical display units.
    pool_n = min(len(clustered), take * 3 if from_line else take)
    final_results = scriblerus_search.enrich_results_with_sentence_context(
        db, clustered[:pool_n], query=req.query
    )
    if from_line:
        final_results = scriblerus_search.dedupe_results(final_results)
        final_results.sort(
            key=lambda x: float(x.get("similarity") or x.get("phonetic") or 0),
            reverse=True,
        )
        final_results = final_results[:take]
    for i, r in enumerate(final_results, start=1):
        r["rank"] = i
        r["sound_score"] = round(float(r.get("similarity") or 0), 4)
    
    return {
        "query": req.query,
        "query_prosody": {
            "meter": query_analysis['meter'],
            "syllables": query_analysis['syllable_count'],
            "stress": query_analysis['stress_notation'],
        },
        "results": final_results,
        "count": len(final_results),
        "total_candidates": total_candidates,
        "examined_count": examined_count,
        "search_tier": search_tier,
        "score_cap": score_cap,
        "ranked_by": "sound_score_pass_b" if from_line else "sound_score",
        "candidate_gate": (
            (
                "every eligible line"
                if thorough
                else "content word, rhyme, or rare phones"
            )
            + ("; explicit syllable band" if (min_syllables or max_syllables) else "")
        ),
        "sound_passes": (
            {
                "pass_a": "frame (end-rhyme, distinctive phones, meter tape)",
                "pass_b": "in-line chime re-rank among Pass A survivors",
            }
            if from_line
            else None
        ),
        "sound_weights": weights_display if sound_weights is not None else None,
        "sound_weights_round_id": weights_round_id,
        "sound_weights_source": (
            "active_round" if weights_round_id else (
                "request" if getattr(req, "sound_weights", None) else (
                    "legacy_poetic" if from_line else "defaults"
                )
            )
        ),
    }
